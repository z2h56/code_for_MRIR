ER_TASK_DESC_WITH_REASON = (
    "Output format:\n"
    "Line 1: Answer: yes OR Answer: no\n"
    "After that: Provide a short evidence-based explanation.\n "
)


# -------------------------
# IRGE-2: Instance reasoning -> schema-agnostic rule
# Used in rules/irge.py -> get_er_rules()
# -------------------------
RULE_INDUCTION_PREFIX = (
    "You are writing a reusable decision rule for entity matching.\n"
    "Given an entity pair and a reasoning explanation, synthesize ONE general rule.\n\n"
    "Output ONE sentence only. Do not include any specific entity values.\n"
    "Make it concrete: describe what evidence suggests match vs non-match.\n"
    "Output ONLY the rule sentence."
)

# -------------------------
# HAMG: Cluster -> meta-rule summarization
# Used in rules/hamg.py -> induce_meta_rules()
# -------------------------
META_RULE_SYNTHESIS_SYSTEM = (
    "You are an expert in entity matching. Your job is to abstract reusable matching principles."
)

META_RULE_SYNTHESIS_USER_TEMPLATE = (
    "Below is a set of rules that share a similar decision pattern:\n"
    "{rules}\n\n"
    "Task:\n"
    "- Abstract them into ONE high-level meta-rule capturing their common logic.\n\n"
    "Constraints:\n"
    "- Output ONE sentence only.\n"
    "- Must be task-invariant and schema-agnostic.\n"
    "- Must not mention concrete entity values or dataset-specific details.\n"
    "Output ONLY the meta-rule sentence."
)

# -------------------------
# TARR: Rewrite meta-rule for target task
# Used in rules/transfer.py -> trasnfer_task_rules()
# NOTE: transfer.py takes the LAST LINE as the rule, so keep output single-line.
# -------------------------
TRANSFER_EL_TEMPLATE = (
    "You are adapting a meta-rule for ENTITY LINKING.\n"
    "Entity Linking setting:\n"
    "- Input A: an entity description (from a knowledge base)\n"
    "- Input B: a text/context snippet\n"
    "- Goal: decide whether the text is about the entity.\n\n"
    "Meta-rule:\n"
    "{er_rule}\n\n"
    "Rewrite the meta-rule into ONE task-specific rule that uses only evidence available in entity linking "
    "(mentions, aliases, attributes described in text, contextual consistency).\n\n"
    "Constraints:\n"
    "- Output ONE sentence only.\n"
    "- Keep the same decision logic, but map it to EL evidence.\n"
    "- No examples, no extra words.\n\n"
    "Output ONLY the rewritten rule."
)

TRANSFER_EA_TEMPLATE = (
    "You are adapting a meta-rule for ENTITY ALIGNMENT.\n"
    "Entity Alignment setting:\n"
    "- Input A and B: two KG entities from different graphs\n"
    "- Evidence: names/aliases, attributes, types, and neighborhood relations\n"
    "- Goal: decide whether they refer to the same real-world entity.\n\n"
    "Meta-rule:\n"
    "{er_rule}\n\n"
    "Rewrite the meta-rule into ONE task-specific rule that uses only evidence available in entity alignment "
    "(name/alias similarity, attribute/type consistency, relation-neighborhood compatibility).\n\n"
    "Constraints:\n"
    "- Output ONE sentence only.\n"
    "- Keep the same decision logic, but map it to EA evidence.\n"
    "- No examples, no extra words.\n\n"
    "Output ONLY the rewritten rule."
)