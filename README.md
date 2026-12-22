# MRIR — Meta-rule Induction and Retrieval for Unified Entity Matching
![alt text](image.png)
MRIR is a unified framework for **entity matching** across heterogeneous settings. It follows the four-stage pipeline described in the paper:

1. **BAGS** — Balanced Active Greedy Sampling  
2. **IRGE** — Interpretable Rule Generation and Extraction  
3. **HAMG** — Hierarchical Abstraction for Meta-Rule Generation  
4. **TARR** — Task-Adaptive Rule Retrieval  

---

## Repository Structure

```text
mire/
  cli.py
  prompts.py
  types.py
  text_format.py

  data/
  models/
  sampling/
  rules/
  retrieval/
  inference/
  pipelines/

requirements.txt
README.md
```


---

## The Four Stages

### 1) BAGS — Balanced Active Greedy Sampling

**Goal:** Select a compact, balanced, and diverse labeled subset for rule induction.

- `mire/sampling/`
- `bags.py`  

BAGS is used to reduce redundancy and improve rule coverage with a limited sample budget.

---

### 2) IRGE — Interpretable Rule Generation and Extraction 

**Goal:** Convert labeled pairs into human-readable **instance-level rules**.

- `mire/rules/`
- `irge.py`  

- **Supporting files:**
  - `mire/prompts.py`: All prompt templates used across the system.
  - `mire/text_format.py`: Standardizes examples into consistent text input formats.
  - `mire/models/ollama_client.py`: LLM client wrapper for text generation.

---

### 3) HAMG — Hierarchical Abstraction for Meta-Rule Generation (`mire/rules/hamg.py`)

**Goal:** Compress many instance rules into a smaller set of more general **meta-rules**.

- `mire/rules/`
- `hamg.py`  

This step reduces redundancy and improves generalization and transferability.

---

### 4) TARR — Task-Adaptive Rule Retrieval (`mire/rules/transfer.py`, `mire/retrieval/`, `mire/inference/`)

**Goal:** Adapt rules to the target task, retrieve relevant rules for a query, then infer match / non-match.

- `mire/rules/transfer.py`: Rewrites meta-rules into task-specific rules suitable for the target setting.
- `mire/retrieval/mmr.py`: Implements MMR retrieval to select a diverse top-k set of rules.
- `mire/inference/predictor.py`: Builds inference prompts with retrieved rules and calls the LLM to predict.

---

## Model Backend 

- `mire/models/`
- `ollama_client.py`  
    
Minimal wrapper for LLM calls through Ollama. In our work, the experiments were run using **`llama3.1:8b`** via Ollama.

---



## Datasets

We adopt eight datasets from the [Unicorn benchmark](https://github.com/ruc-datalab/Unicorn).

| Task | Dataset | Directory |
|------|---------|-----------|
| Entity Resolution | Walmart-Amazon | em-wa |
| Entity Resolution | DBLP-Scholar | em-ds |
| Entity Resolution | Fodors-Zagats | em-fz |
| Entity Resolution | iTunes-Amazon | em-ia |
| Entity Linking | T2D | t2d |
| Entity Linking | Limaye | Limaye |
| Entity Alignment | DBP-YG | dbp_yg |
| Entity Alignment | DBP-WD | dbp_wd |

Please download the corresponding datasets from the
[original repository](https://github.com/ruc-datalab/Unicorn/tree/main/data)
and place them under the `data/` directory.

Each dataset contains three files: `train.json`, `valid.json`,
and `test.json`.



## Installation

### 1) Python Dependencies

Recommended: Python 3.10+

```bash
pip install -r requirements.txt
```

## 2) Ollama Setup

Install Ollama and pull the model used in this demo:

```bash
ollama pull llama3.1:8b
```


## Run Pipelines

### 1) BAGS & IRGE
```bash
python -m mire.cli build-er-rules --demo-size 700
```

### 2) HAMG
```bash
python -m mire.cli build-meta-rules --demo-size 700
```

### 3) TARR
```bash
python -m mire.cli transfer-meta-rules --target-task EL
python -m mire.cli infer --task EA --dataset-index 6 --top-k 4
```
