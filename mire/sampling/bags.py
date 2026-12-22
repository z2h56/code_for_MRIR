import random
from typing import List
import numpy as np
from sklearn.metrics.pairwise import pairwise_distances
from sentence_transformers import SentenceTransformer

from ..types_utils import Instance

def _diff_by_identity(pool: List[Instance], selected: List[Instance]) -> List[Instance]:
    sel_ids = {id(x) for x in (selected or [])}
    return [x for x in pool if id(x) not in sel_ids]


def distribute_integers(l: int, n: int):
    avg = l // n
    remainder = l % n
    result = [avg] * n
    for i in range(remainder):
        result[i] += 1
    return result

def k_center_greedy(embeddings_np: np.ndarray, k: int):
    """K-Center Greedy selection"""
    n_samples = embeddings_np.shape[0]
    selected_indices = []
    remaining_indices = set(range(n_samples))

    first_index = np.random.choice(list(remaining_indices))
    selected_indices.append(first_index)
    remaining_indices.remove(first_index)

    for _ in range(1, k):
        distances = pairwise_distances(
            embeddings_np[list(remaining_indices)],
            embeddings_np[selected_indices],
        )
        min_distances = np.min(distances, axis=1)
        farthest_index = list(remaining_indices)[np.argmax(min_distances)]
        selected_indices.append(farthest_index)
        remaining_indices.remove(farthest_index)

    return selected_indices

def _safe_select_by_kcenter(model: SentenceTransformer, samples: List[Instance], k: int):
    if k <= 0 or len(samples) == 0:
        return []
    k = min(k, len(samples))
    try:
        embs = model.encode([ins.serialized_pairs for ins in samples], convert_to_tensor=True).cpu().numpy()
        idxs = k_center_greedy(embs, k)
        if not idxs or len(idxs) < k:
            remain = [i for i in range(len(samples)) if i not in set(idxs or [])]
            random.shuffle(remain)
            idxs = (idxs or []) + remain[: (k - len(idxs or []))]
    except Exception:
        idxs = list(range(len(samples)))
        random.shuffle(idxs)
        idxs = idxs[:k]
    return [samples[i] for i in idxs]

def get_balanced_active_training_set(buckets: List[List[Instance]], model: SentenceTransformer, budget: int = 500):
    """Balanced Active Learning sample selection."""
    res: List[Instance] = []
    n_bucket = len(buckets)
    B_list = distribute_integers(budget, n_bucket)

    # split by label
    bucket_splits = []
    for bucket in buckets:
        s0 = [ins for ins in bucket if getattr(ins, "label", None) == 0]
        s1 = [ins for ins in bucket if getattr(ins, "label", None) == 1]
        bucket_splits.append({"s0": s0, "s1": s1})

    chosen0 = [[] for _ in range(n_bucket)]
    chosen1 = [[] for _ in range(n_bucket)]

    total_extra = 0
    rem0_by_bucket = []
    rem1_by_bucket = []

    for i in range(n_bucket):
        s0, s1 = bucket_splits[i]["s0"], bucket_splits[i]["s1"]
        Bi = B_list[i]
        t0 = Bi // 2
        t1 = Bi - t0

        k0 = min(t0, len(s0))
        k1 = min(t1, len(s1))

        c0 = _safe_select_by_kcenter(model, s0, k0)
        c1 = _safe_select_by_kcenter(model, s1, k1)

        chosen0[i].extend(c0)
        chosen1[i].extend(c1)

        deficit = (t0 - k0) + (t1 - k1)
        total_extra += max(0, deficit)

        rem0 = _diff_by_identity(s0, c0)
        rem1 = _diff_by_identity(s1, c1)
        rem0_by_bucket.append(rem0)
        rem1_by_bucket.append(rem1)

    total_pairs_need = total_extra // 2
    global_rem0 = sum(len(rem0_by_bucket[i]) for i in range(n_bucket))
    global_rem1 = sum(len(rem1_by_bucket[i]) for i in range(n_bucket))
    max_pairs_possible = min(total_pairs_need, global_rem0, global_rem1)

    pairs_left = max_pairs_possible

    bucket_order = sorted(
        range(n_bucket),
        key=lambda i: min(len(rem0_by_bucket[i]), len(rem1_by_bucket[i])),
        reverse=True,
    )

    for i in bucket_order:
        if pairs_left <= 0:
            break
        cap_pairs_i = min(len(rem0_by_bucket[i]), len(rem1_by_bucket[i]))
        if cap_pairs_i <= 0:
            continue
        add_pairs = min(cap_pairs_i, pairs_left)

        add0 = _safe_select_by_kcenter(model, rem0_by_bucket[i], add_pairs)
        rem0_by_bucket[i] = _diff_by_identity(rem0_by_bucket[i], add0)

        add1 = _safe_select_by_kcenter(model, rem1_by_bucket[i], add_pairs)
        rem0_by_bucket[i] = _diff_by_identity(rem0_by_bucket[i], add0)

        chosen0[i].extend(add0)
        chosen1[i].extend(add1)
        pairs_left -= add_pairs

    for i in range(n_bucket):
        res.extend(chosen0[i])
        res.extend(chosen1[i])

    return res
