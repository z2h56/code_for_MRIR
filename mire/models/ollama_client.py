from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Iterable, Optional
import ollama

@dataclass(frozen=True)
class LlamaOllamaClient:
    model_name: str = "llama3.1:8b"

    def chat(self, user_prompt: str, system_prompt: Optional[str] = None, temperature: float = 0.0, stream: bool = False):
        messages = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return ollama.chat(
            model=self.model_name,
            stream=stream,
            messages=messages,
            options={"temperature": float(temperature)},
        )

    def complete_text(self, user_prompt: str, temperature: float = 0.0) -> str:
        resp = self.chat(user_prompt, temperature=temperature, stream=False)
        return resp.message.content

    def stream_text(self, user_prompt: str, temperature: float = 0.0) -> Iterable[str]:
        resp = self.chat(user_prompt, temperature=temperature, stream=True)
        for chunk in resp:
            yield chunk.message.content
