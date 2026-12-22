from __future__ import annotations
from typing import List
import torch
from sentence_transformers import util, SentenceTransformer

def retrieve_knowledge_mmr(
    query: str,
    knowledge_list: List[str],
    knowledge_embeddings,
    model: SentenceTransformer,
    top_k: int = 5,
    candidate_k: int = 20,
    lambda_param: float = 0.7,
) -> str:
    """MMR retrieval"""
    if top_k <= 0:
        return ""
    n = len(knowledge_list)
    if n == 0:
        return ""
    top_k = min(top_k, n)
    candidate_k = min(max(candidate_k, top_k), n)

    query_embedding = model.encode(query, convert_to_tensor=True)
    sim_to_query = util.pytorch_cos_sim(query_embedding, knowledge_embeddings)[0]
    candidate_indices = torch.argsort(sim_to_query, descending=True)[:candidate_k].tolist()

    candidate_embs = knowledge_embeddings[candidate_indices]
    sim_between_candidates = util.pytorch_cos_sim(candidate_embs, candidate_embs)

    selected = []
    selected_pos = []

    first = 0
    selected.append(candidate_indices[first])
    selected_pos.append(first)

    while len(selected) < top_k:
        best_score = None
        best_pos = None
        for pos in range(candidate_k):
            if pos in selected_pos:
                continue
            relevance = sim_to_query[candidate_indices[pos]].item()
            redundancy = sim_between_candidates[pos, selected_pos].max().item()
            mmr_score = lambda_param * relevance - (1 - lambda_param) * redundancy
            if (best_score is None) or (mmr_score > best_score):
                best_score = mmr_score
                best_pos = pos
        if best_pos is None:
            break
        selected.append(candidate_indices[best_pos])
        selected_pos.append(best_pos)

    retrieved = [knowledge_list[idx] for idx in selected]
    return "\n".join(retrieved)
