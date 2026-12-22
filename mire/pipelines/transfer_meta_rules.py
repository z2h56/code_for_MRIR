from __future__ import annotations
import json
from pathlib import Path
from ..models.ollama_client import LlamaOllamaClient
from ..rules.transfer import transfer_task_rules

def run(meta_rules_path: str, target_task: str, out_dir: str = "artifacts/rules/meta_task_rules"):
    meta_rules = json.load(open(meta_rules_path, encoding="utf-8"))
    client = LlamaOllamaClient(model_name="llama3.1:8b")
    meta_task_rules = transfer_task_rules(meta_rules, target_task, client)

    task_dir = Path(out_dir) / target_task
    task_dir.mkdir(parents=True, exist_ok=True)
    save_path = task_dir / (Path(meta_rules_path).stem + f"__to_{target_task}.json")

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(meta_task_rules, f, ensure_ascii=False, indent=2)

    return str(save_path)
