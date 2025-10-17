"""
Prompt generator for TABMWP  (Table-based Math Word Problems)
─────────────────────────────────────────────────────────────
• Lets the model explain its reasoning.
• Enforces JSON answer: {{"answer": "YOUR ANSWER"}}.
• Handles presence/absence of an explicit unit hint.
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ───────────────────────────────────────────────────
QUESTION_PREFIX = [
    "",                                 # bare question
    "Problem:", "Question:", "Solve:",
]

# Unit display block (when a unit is supplied)
UNIT_PATTERNS = [
    "(Unit: {unit})",
    "[Unit: {unit}]",
    "(Units: {unit})",
    "- Unit: {unit}",
]

# Table citation wording
TABLE_MENTION = [
    "based on the table titled '{table_title}'",
    "using the table named '{table_title}'",
    "referring to the table '{table_title}'",
    "from the table captioned '{table_title}'",
    "with data in the '{table_title}' table",
    "according to the table called '{table_title}'",
]

REASONING_DIRECTIVE = [
    "Show your calculation steps, then",
    "Write down your working and finally",
    "Explain your steps and then",
    "Include your reasoning, after which",
    "Outline the steps taken, and finally",
    "Detail the computation steps and then",
]

JSON_REQUIREMENT = [
    'give the answer in JSON: {{"answer": "YOUR ANSWER"}}.',
    'return the result as JSON object {{"answer": "YOUR ANSWER"}}.',
    'finish with the JSON {{"answer": "YOUR ANSWER"}}.',
    'output a JSON object {{"answer": "YOUR ANSWER"}}.',
    'conclude with {{"answer": "YOUR ANSWER"}}.',
    'output your final answer as {{"answer": "YOUR ANSWER"}}.',
]

OUTPUT = [
    '{solution} Therefore {{"answer": {answer}}}'
]

# ── 2. Prompt-building core ──────────────────────────────────────────────────
def prompt_variations(
    include_unit: bool = True,
    shuffle: bool = True,
    max_prompts: int | None = None,
) -> Tuple[List[str], List[str]]:
    """
    Generate TABMWP instruction templates.
    • include_no_unit – include variants without an explicit unit tag.
    • max_prompts     – cap the output list length.
    """

    # Build a list of unit display choices:
    unit_blocks = UNIT_PATTERNS if include_unit else [""]

    pattern = (
        "{q_pref}{question} {unit_block}\n"
        "Solve the above problem {table_ref}. "
        "{reason} {json_req}"
    )
    """
    combos: Iterable[
        tuple[str, str, str, str, str]
    ] = itertools.product(
        QUESTION_PREFIX,
        unit_blocks,
        TABLE_MENTION,
        REASONING_DIRECTIVE,
        JSON_REQUIREMENT,
    )

    prompts = [
        pattern.format(
            q_pref=(qp + " " if qp and not qp.endswith(":") else qp + " ") if qp else "",
            question="{question}",
            unit_block=ub if ub else "",
            table_ref=tm,
            reason=rd,
            json_req=jr,
            table_title="{table_title}",   # literal placeholder
            unit="{unit}",                 # literal placeholder (may be "")
        ).replace("  ", " ").strip()
        for qp, ub, tm, rd, jr in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        qp = random.choice(QUESTION_PREFIX)
        ub = random.choice(unit_blocks)
        tm = random.choice(TABLE_MENTION)
        rd = random.choice(REASONING_DIRECTIVE)
        jr = random.choice(JSON_REQUIREMENT)
        prompts.append(
            pattern.format(
                q_pref=(qp + " " if qp and not qp.endswith(":") else qp + " ") if qp else "",
                question="{question}",
                unit_block=ub if ub else "",
                table_ref=tm,
                reason=rd,
                json_req=jr,
                table_title="{table_title}",  # literal placeholder
                unit="{unit}",  # literal placeholder (may be "")
            ).replace("  ", " ").strip())
    outputs = [random.choice(OUTPUT)] * max_prompts
    return prompts, outputs


# ── 3. Quick sampler helper ───────────────────────────────────────────────────
def sample_prompts(k: int = 10) -> None:
    for p in random.sample(prompt_variations(), k):
        print("•", p)


# ── 4. CLI demo (optional) ────────────────────────────────────────────────────
if __name__ == "__main__":
    prompts = prompt_variations()
    print(f"{len(prompts):,} unique templates generated!")
    sample_prompts(15)