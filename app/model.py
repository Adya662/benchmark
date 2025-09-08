# sea/app/model.py
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class TinyBertService:
    """
    Minimal TinyBERT inference wrapper loading directly from Hugging Face Hub.
    Example model_id: "your-username/tinybert-finetuned"
    """

    def __init__(self, model_id: str, device: Optional[str] = None, max_length: int = 256):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.eval()

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.max_length = max_length

    @torch.inference_mode()
    def predict(self, texts: List[str]) -> Dict[str, Any]:
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)

        logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1)

        return {
            "logits": logits.detach().cpu().tolist(),
            "probabilities": probs.detach().cpu().tolist(),
            "labels": torch.argmax(probs, dim=-1).detach().cpu().tolist(),
            "meta": {
                "device": self.device.type,
                "batch_size": len(texts),
                "num_labels": int(self.model.config.num_labels),
            },
        }