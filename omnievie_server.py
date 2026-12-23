#!/usr/bin/env python3
"""
FastAPI HTTP inference server for OmniEVIE-4B.

Exposes:
  - GET  /health
  - POST /encode_texts       -> ST-HAC int8 [K<=128, 64] + float16 avg [64]
  - POST /encode_images      -> ST-HAC int8 [K<=128, 64] + float16 avg [64]
  - POST /encode_video_clip  -> ST-HAC int8 [K<=128, 64] + float16 avg [64] + cluster_spans + group_times
  - POST /encode_query       -> query float32 [L, 64] + QueryGate weights [L] + content_mask [L]
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import os
import threading
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

from omnievie import OmniEVIE, QueryGate, media, pooling
from omnievie.index import SCALE

DEFAULT_MODEL = os.environ.get("OMNIEVIE_MODEL_DIR", "tencent/OmniEVIE-4B")
DEFAULT_HOST = os.environ.get("OMNIEVIE_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.environ.get("OMNIEVIE_PORT", "8092"))

gpu_lock = threading.Lock()
model: Optional[OmniEVIE] = None
gate: Optional[QueryGate] = None
_configured_model_dir: str = DEFAULT_MODEL
_configured_device: str = os.environ.get("OMNIEVIE_DEVICE", "cuda")


def load_model(model_dir: str, device: str = "cuda") -> None:
    global model, gate
    if model is not None and gate is not None:
        return
    print(f"[OmniEVIE] Loading model from {model_dir} on {device} ...", flush=True)
    t0 = time.time()
    model = OmniEVIE.from_pretrained(model_dir, device=device)
    gate = QueryGate.from_pretrained(model_dir)
    print(f"[OmniEVIE] Ready in {time.time() - t0:.2f}s", flush=True)


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI):
    load_model(_configured_model_dir, device=_configured_device)
    yield


app = FastAPI(title="OmniEVIE-4B Retrieval Server", lifespan=_lifespan)


def _pack_doc_vectors(vectors: torch.Tensor) -> dict:
    v = vectors.float()
    v = v[v.norm(dim=-1) > 0]
    v = F.normalize(v, dim=-1)
    avg = F.normalize(v.mean(dim=0), dim=0).numpy().astype(np.float16)
    codes = torch.round(v * SCALE).clamp(-127, 127).to(torch.int8).numpy()
    return {
        "k": int(codes.shape[0]),
        "dim": int(codes.shape[1]),
        "codes_b64": base64.b64encode(codes.tobytes()).decode("ascii"),
        "avg_f16_b64": base64.b64encode(avg.tobytes()).decode("ascii"),
    }


def _decode_image_b64(b64_str: str) -> Image.Image:
    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


class TextsRequest(BaseModel):
    texts: list[str]


class ImagesRequest(BaseModel):
    images_b64: list[str]


class VideoClipRequest(BaseModel):
    frames_b64: list[str]
    frame_times: Optional[list[float]] = None
    token_cap: int = media.VIDEO_TOKEN_CAP
    budget: int = pooling.BUDGET


class QueryRequest(BaseModel):
    text: str
    targets: list[str] = ["video", "text"]


@app.get("/health")
def health():
    return {"status": "ok", "model": "OmniEVIE-4B", "dim": 64}


@app.post("/encode_texts")
def encode_texts(req: TextsRequest):
    assert model is not None
    out = []
    with gpu_lock:
        for t in req.texts:
            vecs = model.encode_text(t)
            out.append(_pack_doc_vectors(vecs))
    return {"items": out}


@app.post("/encode_images")
def encode_images(req: ImagesRequest):
    assert model is not None
    out = []
    imgs = [_decode_image_b64(b) for b in req.images_b64]
    with gpu_lock:
        for im in imgs:
            vecs = model.encode_image(im)
            out.append(_pack_doc_vectors(vecs))
    return {"items": out}


@app.post("/encode_video_clip")
def encode_video_clip(req: VideoClipRequest):
    assert model is not None
    if not req.frames_b64:
        raise HTTPException(status_code=400, detail="frames_b64 must not be empty")
    frames = [media.scale_frame(_decode_image_b64(b)) for b in req.frames_b64]
    ftimes = (
        list(req.frame_times)
        if req.frame_times and len(req.frame_times) == len(frames)
        else [float(i) for i in range(len(frames))]
    )
    if len(frames) % 2 == 1:
        # prepare_frames duplicates the last frame when odd
        ftimes.append(ftimes[-1])

    with gpu_lock:
        tokens, grids = model.video_tokens(frames, token_cap=req.token_cap)

    centroids, labels = pooling.video_segment(tokens, grids, budget=req.budget, return_labels=True)
    num_groups = len(grids)
    group_ids = torch.cat([
        torch.full(
            (int(g[1]) // pooling.MERGE_SIZE * (int(g[2]) // pooling.MERGE_SIZE),),
            i,
            dtype=torch.long,
        )
        for i, g in enumerate(grids)
    ])
    cluster_spans = []
    for k in range(centroids.shape[0]):
        g = group_ids[labels == k]
        if g.numel() > 0:
            cluster_spans.append([int(g.min()), int(g.max())])
        else:
            cluster_spans.append([0, 0])

    group_times = []
    for i in range(num_groups):
        t0_idx = min(2 * i, len(ftimes) - 1)
        t1_idx = min(2 * i + 1, len(ftimes) - 1)
        group_times.append([round(float(ftimes[t0_idx]), 3), round(float(ftimes[t1_idx]), 3)])

    packed = _pack_doc_vectors(centroids)
    packed["cluster_spans"] = cluster_spans
    packed["group_times"] = group_times
    return packed


@app.post("/encode_query")
def encode_query(req: QueryRequest):
    assert model is not None and gate is not None
    results = {}
    # Note: "text" and "image" share identical query encoding; "video" prepends INSTR_TEXT_TO_VIDEO
    cache_by_mode = {}
    with gpu_lock:
        for tgt in req.targets:
            mode = "video" if tgt == "video" else "text"
            if mode not in cache_by_mode:
                q = model.encode_query(text=req.text, target=mode)
                w = gate.weights(q.vectors, q.vision_mask, q.aug_mask, q.has_text)
                vecs_np = F.normalize(q.vectors.float(), dim=-1).numpy().astype(np.float32)
                w_np = w.float().numpy().astype(np.float32)
                cmask_np = (~q.aug_mask).to(torch.uint8).numpy()
                cache_by_mode[mode] = {
                    "length": int(vecs_np.shape[0]),
                    "dim": int(vecs_np.shape[1]),
                    "vectors_f32_b64": base64.b64encode(vecs_np.tobytes()).decode("ascii"),
                    "weights_f32_b64": base64.b64encode(w_np.tobytes()).decode("ascii"),
                    "content_mask_u8_b64": base64.b64encode(cmask_np.tobytes()).decode("ascii"),
                }
            results[tgt] = cache_by_mode[mode]
    return {"queries": results}


def main() -> None:
    global _configured_model_dir, _configured_device
    parser = argparse.ArgumentParser(description="FastAPI HTTP inference server for OmniEVIE-4B.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Path or HuggingFace repo ID for OmniEVIE-4B weights (or OMNIEVIE_MODEL_DIR)",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 8092)")
    parser.add_argument("--device", default=_configured_device, help="Torch device (default: cuda)")
    args = parser.parse_args()

    _configured_model_dir = args.model
    _configured_device = args.device
    load_model(_configured_model_dir, device=_configured_device)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
