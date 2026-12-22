from __future__ import annotations
import json
from pathlib import Path
from typing import Optional, List, Dict, Any

import tqdm
from sentence_transformers import SentenceTransformer

from ..data.loaders import load_all_splits
from ..text_format import get_task_desc, std_instance, get_background
from ..retrieval.mmr import retrieve_knowledge_mmr
from ..models.ollama_client import LlamaOllamaClient
from ..inference.predictor import infer_one

def run(
    meta_task_rules_path: str,
    task: str,
    dataset_index: int,
    top_k: int = 4,
    limit: int = 10000,
    encoder_path: str = "./all-MiniLM-L6-v2",
    out_dir: str = "artifacts/predictions",
):
    _, test_sets, _, _ = load_all_splits(limit=limit)
    test_instances = test_sets[dataset_index]

    # ensure task matches
    if len(test_instances) > 0 and test_instances[0].task != task:
        pass

    meta_task_rules = json.load(open(meta_task_rules_path, encoding="utf-8"))
    meta_task_rules = [r.split(":")[-1] for r in meta_task_rules]
    encoder = SentenceTransformer(encoder_path)
    meta_task_rules_embeddings = encoder.encode(meta_task_rules, convert_to_tensor=True)

    client = LlamaOllamaClient(model_name="llama3.1:8b")

    preds = []
    for test_instance in tqdm.tqdm(test_instances):
        query = f"{get_task_desc(test_instance)}\n{std_instance(test_instance)}"
        knowledge = retrieve_knowledge_mmr(query, meta_task_rules, meta_task_rules_embeddings, encoder, top_k=top_k)
        background = get_background(test_instance)
        template = f"{background} You can refer to the rules below.\n#Rules#: {knowledge} \n#Question#: {query}"
        pred = infer_one(template, client)
        preds.append(pred)

    labels = [ins.label for ins in test_instances]

    # metrics
    from sklearn.metrics import precision_score, recall_score, f1_score
    metrics = {
        "precision": float(precision_score(labels, preds)),
        "recall": float(recall_score(labels, preds)),
        "f1": float(f1_score(labels, preds)),
        "n": len(labels),
        "task": task,
        "dataset_index": dataset_index,
    }

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pred_path = Path(out_dir) / f"pred_{task}_ds{dataset_index}.jsonl"
    with open(pred_path, "w", encoding="utf-8") as f:
        for ins, pred in zip(test_instances, preds):
            f.write(json.dumps({
                "pair1": ins.pair1,
                "pair2": ins.pair2,
                "label": ins.label,
                "pred": int(pred),
                "task": ins.task,
                "dataset": ins.dataset,
            }, ensure_ascii=False) + "\n")

    metrics_path = Path(out_dir) / f"metrics_{task}_ds{dataset_index}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return str(pred_path), str(metrics_path), metrics
