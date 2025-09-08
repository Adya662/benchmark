from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class PredictRequest(BaseModel):
    text: Optional[str] = None           # single text
    texts: Optional[List[str]] = None    # batch

class PredictResponse(BaseModel):
    logits: List[List[float]]
    probabilities: List[List[float]]
    labels: Optional[List[int]] = None   # if argmax returned
    meta: Dict[str, Any]