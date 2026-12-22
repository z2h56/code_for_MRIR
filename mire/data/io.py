import json
import random
from pathlib import Path
from typing import List, Any, Optional

def get_data(filename: str, num: int = -1, seed: int = 42) -> List[Any]:
    data = json.load(open(filename, encoding="utf-8"))
    if num != -1 and num < len(data):
        random.seed(seed)
        data = random.sample(data, num)
    return data

def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)
