from dataclasses import dataclass
from typing import List

@dataclass
class Instance:
    pairs: List[str]
    label: int
    task: str
    dataset: str
    pred_label: int = 0

    def __post_init__(self):
        self.serialized_pairs = "[SEP]".join(self.pairs)
        self.pair1 = self.pairs[0]
        self.pair2 = self.pairs[1]

    def __str__(self) -> str:
        return f"Pair1: {self.pair1}\nPair2: {self.pair2}\nLabel: {self.label}"

def pairs2instance(l, task: str, dataset: str) -> Instance:
    return Instance(l[:2], int(l[2]), task, dataset)

def data2instances(data, task: str, dataset: str):
    return [pairs2instance(pairs, task, dataset) for pairs in data]
