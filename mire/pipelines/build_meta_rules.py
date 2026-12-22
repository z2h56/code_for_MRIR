from __future__ import annotations
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

from ..models.ollama_client import LlamaOllamaClient
from ..rules.hamg import graph_guided_kmeans_grouped_rules_louvain, induce_meta_rules

def run(er_rules_path: str, demo_size: int = 700, encoder_path: str = "./all-MiniLM-L6-v2", out_dir: str = "artifacts/rules/meta_rules"):
    er_rules = json.load(open(er_rules_path, encoding="utf-8"))
    er_rules = [r for r in er_rules if isinstance(r, str) and len(r.strip()) > 0]

    encoder = SentenceTransformer(encoder_path)
    clustered = graph_guided_kmeans_grouped_rules_louvain(er_rules, encoder)

    client = LlamaOllamaClient(model_name="llama3.1:8b")
    meta_rules = induce_meta_rules(clustered, client)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    save_path = Path(out_dir) / f"llama3.1_8b_balancedAL_demosize{demo_size}.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(meta_rules, f, ensure_ascii=False, indent=2)

    return str(save_path)
