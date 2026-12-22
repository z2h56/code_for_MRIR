from __future__ import annotations
from typing import List, Tuple
from sentence_transformers import SentenceTransformer

from . import dataformat
from .io import get_data
from ..types_utils import data2instances, Instance

def load_all_splits(limit: int = 10000):
    train_sets: List[List[Instance]] = []
    test_sets: List[List[Instance]] = []
    valid_sets: List[List[Instance]] = []
    metrics: List[str] = []

    for _, p in dataformat.new_deepmatcher_data.items():  # ER
        train_sets.append(data2instances(get_data(p[1] + "train.json", num=limit), "ER", p[1]))
        test_sets.append(data2instances(get_data(p[1] + "test.json"), "ER", p[1]))
        valid_sets.append(data2instances(get_data(p[1] + "valid.json", num=limit), "ER", p[1]))
        metrics.append(p[2])

    for _, p in dataformat.entity_linking_data.items():  # EL
        train_sets.append(data2instances(get_data(p[1] + "train.json", num=limit), "EL", p[1]))
        test_sets.append(data2instances(get_data(p[1] + "test.json"), "EL", p[1]))
        valid_sets.append(data2instances(get_data(p[1] + "valid.json", num=limit), "EL", p[1]))
        metrics.append(p[2])

    for _, p in dataformat.entity_alignment_data.items():  # EA
        train_sets.append(data2instances(get_data(p[1] + "train.json", num=limit), "EA", p[1]))
        test_sets.append(data2instances(get_data(p[1] + "test.json"), "EA", p[1]))
        valid_sets.append(data2instances(get_data(p[1] + "valid.json", num=limit), "EA", p[1]))
        metrics.append(p[2])

    return train_sets, test_sets, valid_sets, metrics
