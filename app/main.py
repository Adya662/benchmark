# sea/app/main.py
import os, time
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .model import TinyBertService

# 1) Set your HF repo id here or via env var MODEL_ID
MODEL_ID = os.getenv("MODEL_ID", "Adya662/bert-tiny-amd")

app = FastAPI(title="TinyBERT API (HF Hub)")

class PredictIn(BaseModel):
    text: Optional[str] = None
    texts: Optional[List[str]] = None

service: Optional[TinyBertService] = None
startup_ms: float = 0.0

@app.on_event("startup")
def _startup():
    global service, startup_ms
    t0 = time.time()
    service = TinyBertService(model_id=MODEL_ID)
    startup_ms = (time.time() - t0) * 1000

@app.get("/health")
def health():
    return {
        "ok": True,
        "model_id": MODEL_ID,
        "device": service.device.type if service else "uninitialized",
        "startup_ms": startup_ms,
    }

@app.post("/predict")
def predict(inp: PredictIn):
    if not inp.text and not inp.texts:
        raise HTTPException(400, "Send 'text' or 'texts'.")
    texts = inp.texts if inp.texts else [inp.text]
    t0 = time.time()
    out = service.predict(texts)
    out["meta"]["endpoint_latency_ms"] = (time.time() - t0) * 1000
    return out