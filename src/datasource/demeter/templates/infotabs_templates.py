"""
Prompt generator for InfoTabs  (Table Fact Verification)
────────────────────────────────────────────────────────
• Guarantees the JSON-answer instruction in every prompt
• Place-holder kept literal:  {statement}
"""
from __future__ import annotations
import random, itertools
from typing import List, Iterable, Tuple

# ── 1. Word-banks ────────────────────────────────────────────────────────────
INTRO_TABLE = [
    "Using the given table,", "Based on the table,", "Consulting the table,",
    "With reference to the table,", "From the table,", "Looking at the table,",
]

TASK_DIRECTIVE = [
    "determine whether the statement is entailed, neutral, or refuted.",
    "decide if the statement is entailed, neutral, or refuted by the data.",
    "judge whether the statement is entailed, neutral, or refuted according to the table.",
    "identify if the claim is entailed, neutral, or refuted.",
    "state whether the hypothesis is entailed, neutral, or refuted.",
    "assess whether the statement is entailed, neutral, or refuted.",
]

JSON_REQUIRE = [
    'Return the result as JSON: {{"answer": "YOUR ANSWER"}}.',
    'Output only the JSON object {{"answer": "YOUR ANSWER"}}.',
    'Give your final answer in JSON format {{"answer": "YOUR ANSWER"}}.',
    'Conclude with JSON {{"answer": "YOUR ANSWER"}} — nothing else.',
    'Provide the verdict inside {{"answer": "YOUR ANSWER"}} as JSON.',
]

CLAIM_LABEL = [
    "Statement:", "Claim:", "Hypothesis:", "Assertion:", "Sentence:",
]

CLOSING_REMINDER = [
    "",  # minimal
    #"Do not add extra text beyond the JSON.",
    #"The last line of your response must be the JSON object.",
    #"No explanation after the JSON.",
    #"Only the JSON object should appear in the answer.",
]

OUTPUT = [
    '{{"answer": {answer}}}'
]

# ── 2. Prompt-builder ────────────────────────────────────────────────────────
def prompt_variations(
    shuffle: bool = True,
    max_prompts: int | None = None,
) -> Tuple[List[str], List[str]]:
    """
    Generate InfoTabs prompt templates.
    """
    pattern = (
        "{intro} {task} {json_req}\n\n"
        "{label} {statement} {closing}"
    )
    """
    combos: Iterable[tuple[str, str, str, str, str]] = itertools.product(
        INTRO_TABLE,
        TASK_DIRECTIVE,
        JSON_REQUIRE,
        CLAIM_LABEL,
        CLOSING_REMINDER,
    )

    prompts = [
        pattern.format(
            intro=i,
            task=t,
            json_req=jr,
            label=lab,
            statement="{statement}",   # literal placeholder
            closing=(" " + c.strip()) if c else "",
        ).replace("  ", " ").strip()
        for i, t, jr, lab, c in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        i = random.choice(INTRO_TABLE)
        t = random.choice(TASK_DIRECTIVE)
        jr = random.choice(JSON_REQUIRE)
        lab = random.choice(CLAIM_LABEL)
        c = random.choice(CLOSING_REMINDER)
        prompts.append(
            pattern.format(
                intro=i,
                task=t,
                json_req=jr,
                label=lab,
                statement="{statement}",  # literal placeholder
                closing=(" " + c.strip()) if c else "",
            ).replace("  ", " ").strip())
    outputs = [random.choice(OUTPUT)] * max_prompts
    return prompts, outputs

# ── 3. Quick sampler (optional) ──────────────────────────────────────────────
def sample_prompts(k: int = 10):
    for p in random.sample(prompt_variations(), k):
        print("•", p)

# ── 4. CLI demo ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    all_prompts = prompt_variations()
    print(f"{len(all_prompts):,} unique templates generated!")
    sample_prompts(15)