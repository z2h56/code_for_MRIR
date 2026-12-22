from __future__ import annotations
from typing import Iterable
from ..models.ollama_client import LlamaOllamaClient
import re

def get_pred_label(text: str):
    match = re.match(
        r"^\s*(?:answer\s*:\s*)?(yes|no)\b",
        text,
        re.IGNORECASE
    )
    if match is None:
        raise ValueError(f"Invalid prediction: {text}")
    return int(match.group(1).lower() == "yes")


def stream_predict_label(chunks):
    response = "".join(chunks)
    return get_pred_label(response)


def infer_one(prompt: str, client: LlamaOllamaClient, temperature: float = 0.0) -> int:
    chunks = client.stream_text(prompt, temperature=temperature)
    return stream_predict_label(chunks)
