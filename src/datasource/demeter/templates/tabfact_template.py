"""
Prompt generator for TabFact (table-fact verification)
──────────────────────────────────────────────────────
• The model must output either 'entailed' or 'refuted'
• Place-holders kept: {table_title}  {statement}
• Default banks ⇒ about 43 k distinct templates
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
INTROS = [
    "Determine", "Decide", "Assess", "Judge", "Identify",
    "Indicate", "Work out", "Tell",
]

TASK_DESC = [
    "whether the statement is entailed or refuted by the table",
    "if the statement is supported (entailed) or contradicted (refuted) by the table",
    "whether the table makes the statement true or false",
    "whether the statement holds (entailed) or does not hold (refuted) given the table",
    "whether the table confirms or denies the statement",
    "whether the statement is correct (entailed) or incorrect (refuted) according to the table",
]

OUTPUT_RULE = [
    'Answer only with the word "entailed" or "refuted" within the following JSON object {{"answer": "YOUR ANSWER"}}.',
    'Respond using exactly one word: "entailed" or "refuted" within the following JSON object {{"answer": "YOUR ANSWER"}}.',
    'Return just "entailed" or "refuted" within the following JSON object {{"answer": "YOUR ANSWER"}}.',
    'Output only the single word "entailed" or "refuted" in JSON format as {{"answer": "YOUR ANSWER"}}.',
    'Your answer must be either "entailed" or "refuted" as {{"answer": "YOUR ANSWER"}}.',
]

CAPTION_INTRO = [
    "The table caption is '{table_title}'.",
    "Caption of the table: '{table_title}'.",
    "The table is titled '{table_title}'.",
    "Table title: '{table_title}'.",
    "'{table_title}' is the caption of the table.",
    "Table caption: '{table_title}'.",
]

STATEMENT_INTRO = [
    "The statement is:",
    "Statement:",
    "Given statement:",
    "Here is the statement:",
]

GUARDRAILS = [
    "",  # keep some prompts compact
    "Base your decision strictly on the table.",
    "Use only the information in the table.",
    "Stick to the information within the table. Do not rely on outside knowledge.",
    "Focus on the information in the table and avoid using external knowledge.",
]

OUTPUT = [
    '{{"answer": {answer}}}'
]

# ── 2. Prompt-building core ───────────────────────────────────────────────────
def prompt_variations(
    shuffle: bool = True,
    max_prompts: int | None = None,
) -> Tuple[List[str], List[str]]:
    """
    Generate TabFact instruction templates.
    • max_prompts → cap list length (handy for sampling).
    """
    pattern = (
        "{intro} {task_desc}. {output_rule} "
        "{caption_intro} {statement_intro} {statement}. {guard}"
    )

    """
    combos: Iterable[tuple[str, str, str, str, str, str]] = itertools.product(
        INTROS,
        TASK_DESC,
        OUTPUT_RULE,
        CAPTION_INTRO,
        STATEMENT_INTRO,
        GUARDRAILS,
    )

    prompts = [
        pattern.format(
            intro=i,
            task_desc=td,
            output_rule=orule,
            caption_intro=ci,
            statement_intro=si,
            statement="'{statement}'",        # literal placeholder
            guard=(" " + g.strip()) if g else "",
        ).replace("  ", " ").strip()
        for i, td, orule, ci, si, g in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        i = random.choice(INTROS)
        td = random.choice(TASK_DESC)
        orule = random.choice(OUTPUT_RULE)
        ci = random.choice(CAPTION_INTRO)
        si = random.choice(STATEMENT_INTRO)
        g = random.choice(GUARDRAILS)
        prompts.append(
            pattern.format(
                intro=i,
                task_desc=td,
                output_rule=orule,
                caption_intro=ci,
                statement_intro=si,
                statement="'{statement}'",  # literal placeholder
                guard=(" " + g.strip()) if g else "",
            ).replace("  ", " ").strip())

    outputs = [random.choice(OUTPUT)] * max_prompts
    return prompts, outputs


# ── 3. Quick sampler helper ───────────────────────────────────────────────────
def sample_prompts(k: int = 10) -> None:
    """Print `k` random template examples."""
    for p in random.sample(prompt_variations(), k):
        print("•", p)


# ── 4. CLI demo (optional) ────────────────────────────────────────────────────
if __name__ == "__main__":
    all_prompts = prompt_variations()
    print(f"{len(all_prompts):,} unique templates generated!")
    sample_prompts(15)