from __future__ import annotations
from typing import List, Tuple
from ..types_utils import Instance
from ..text_format import std_instance
from ..models.ollama_client import LlamaOllamaClient
from .. import prompts

def get_pred_label(s: str):
    if "yes" in s or "Yes" in s or "YES" in s:
        return 1
    return 0

def get_reason_process(
    demo_instance_space: List[Instance],
    client: LlamaOllamaClient,
    temperature: float = 0.1,
):
    """IRGE step 1+2: get reasoning, and revise if inconsistent with label"""
    reason_process, error_instance, error_process = [], [], []
    task_desc = prompts.ER_TASK_DESC_WITH_REASON

    for test_instance in demo_instance_space:
        label = "yes" if test_instance.label == 1 else "no"
        r1_q = (
            "This is an entity resolution task. You need to judge whether two entity descriptions refer to the same entity.\n"
            f"{task_desc}\n{std_instance(test_instance)}"
        )
        try:
            r1_a = client.complete_text(r1_q, temperature=temperature)
        except Exception:
            r1_a = ""

        if test_instance.label != get_pred_label(r1_a):
            error_instance.append(test_instance)
            error_process.append(r1_a)
            try:
                if label == "yes":
                    r1_q2 = f"Why do the two following entity descriptions refer to the same entity?\n{std_instance(test_instance)}\n"
                    r1_a2 = client.complete_text(r1_q2, temperature=temperature)
                else:
                    r1_q2 = f"Why do the two following entity descriptions refer to different entities?\n{std_instance(test_instance)}\n"
                    r1_a2 = client.complete_text(r1_q2, temperature=temperature)
            except Exception:
                r1_a2 = ""
            reason_process.append(r1_a2)
            continue

        reason_process.append(r1_a)

    return reason_process

def get_er_rules(
    demo_instance_space: List[Instance],
    reason_process: List[str],
    client: LlamaOllamaClient,
    temperature: float = 0.01,
):
    """IRGE step 3: reasoning -> instance-level rules"""
    er_rules = []
    for i in range(len(demo_instance_space)):
        test_instance = demo_instance_space[i]
        if reason_process[i] == "":
            er_rules.append("")
            continue
        r2_q = (
            prompts.RULE_INDUCTION_PREFIX
            + "\n"
            + f"{std_instance(test_instance)}\n{reason_process[i]}"
        )
        try:
            r2_a = client.complete_text(r2_q, temperature=temperature)
        except Exception:
            r2_a = ""
        er_rules.append(r2_a)
    return er_rules
