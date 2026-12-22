from __future__ import annotations
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

from ..data.loaders import load_all_splits
from ..sampling.bags import get_balanced_active_training_set
from ..models.ollama_client import LlamaOllamaClient
from ..rules.irge import get_reason_process, get_er_rules

def run(demo_size: int = 700, limit: int = 10000, encoder_path: str = "./all-MiniLM-L6-v2", out_dir: str = "artifacts/rules/er_rules"):
    train_sets, _, _, _ = load_all_splits(limit=limit)
    encoder = SentenceTransformer(encoder_path)

    demo_instance_space = get_balanced_active_training_set(train_sets[:4], encoder, budget=demo_size)

    client = LlamaOllamaClient(model_name="llama3.1:8b")
    reason_process = get_reason_process(demo_instance_space, client)
    er_rules = get_er_rules(demo_instance_space, reason_process, client)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    save_path = Path(out_dir) / f"llama3.1_8b_balancedAL_demosize{len(demo_instance_space)}.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(er_rules, f, ensure_ascii=False, indent=2)

    return str(save_path)
