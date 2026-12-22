from __future__ import annotations
from typing import List, Literal
from ..models.ollama_client import LlamaOllamaClient
from .. import prompts

Task = Literal["EL", "EA"]

def transfer_task_rules(meta_rules: List[str], task: Task, client: LlamaOllamaClient, temperature: float = 0.1):
    """Task-adaptive rewriting"""
    task_rules = []
    for er_rule in meta_rules:
        if task == "EL":
            q = prompts.TRANSFER_EL_TEMPLATE.format(er_rule=er_rule)
        elif task == "EA":
            q = prompts.TRANSFER_EA_TEMPLATE.format(er_rule=er_rule)
        else:
            raise ValueError(f"Unsupported task: {task}")

        try:
            a = client.complete_text(q, temperature=temperature)
            task_rules.append(a.split("\n")[-1])
        except Exception:
            pass
    return task_rules
