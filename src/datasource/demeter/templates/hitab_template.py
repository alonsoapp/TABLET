"""
Prompt generator for HiTab instructions
───────────────────────────────────────
• Highlights that the task is table-QA with possible hierarchical structure
• Enforces a concise <ANSWER> (comma-separated) format
• Generates ≈100 k distinct templates by default; edit the banks to scale further
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
INTROS = [
    ""
]

TASK_DESC = [
    "Answer the given question as concisely as possible using information from the table.",
    "Provide the shortest accurate answer you can to the following question, based only on the table data.",
    "Give a concise answer to this question supported by the table contents.",
    "Give a precise answer to the following question using only the table information.",
    "Respond the following question with the most concise answer possible from the table.",
]

# Include blank string so some prompts skip the hierarchy reminder
HIERARCHY_NOTE = [
    "",
]

FORMAT_INSTR = [
    'Format your answer like this: {{"answer": ["YOUR ANSWER"]}}. If multiple items are correct, separate them with commas.',
    'Use the JSON format {{"answer": ["YOUR ANSWER"]}}. When several items apply, list them comma-separated.',
    'Return the answer in the JSON form {{"answer": ["YOUR ANSWER"]}}; for multiple items, use commas.',
    'Answers must be within a JSON object e.g. {{"answer": ["YOUR ANSWER"]}}. List multiple answers with commas inside the list object.',
    'Your output should look like {{"answer": ["YOUR ANSWER"]}}. For several items, comma-separate them within the list.',
    'Enclose the answer in the list of the following JSON object {{"answer": ["YOUR ANSWER"]}}. If more than one item applies, separate items with commas.',
]

CAPTION_INTRO = [
    "The table caption is '{table_title}'.",
    "Here is the table caption: '{table_title}'.",
    "The table is captioned '{table_title}'.",
    "Table caption: '{table_title}'.",
    "'{table_title}' is the caption of the table.",
    "Caption of the table: '{table_title}'.",
]

QUESTION_DIRECTIVE = [
    "Now answer the following question based on the table information:",
    "Answer this question using the table data:",
    "Using the table, respond to this question:",
    "Refer to the table to answer the question below:",
    "Based on the table, answer the question:",
    "Please answer the question according to the table:",
    "Relying on the table, answer the following:",
    "Answer the following table-based question:",
]

GUARDRAILS = [
    "",  # keep some prompts minimal
]

OUTPUT = [
    '{{"answer": {answer}}}'
]

# ── 2. Prompt-building core ──────────────────────────────────────────────────
def prompt_variations(
    shuffle: bool = True,
    max_prompts: int | None = None,
) -> Tuple[List[str], List[str]]:
    """
    Generate HiTab instruction templates.
    • `max_prompts` – cap the returned list (handy for sampling).
    """
    pattern = (
        "{intro} {task_desc} {hierarchy} {format_instr} {caption_intro} "
        "{q_directive} {question}{guard}"
    )
    """
    combos: Iterable[tuple[str, str, str, str, str, str, str]] = itertools.product(
        INTROS,
        TASK_DESC,
        HIERARCHY_NOTE,
        FORMAT_INSTR,
        CAPTION_INTRO,
        QUESTION_DIRECTIVE,
        GUARDRAILS,
    )

    prompts = [
        pattern.format(
            intro=i,
            task_desc=t,
            hierarchy=h,
            format_instr=f,
            caption_intro=c,
            q_directive=q,
            question="{question}",       # keep literal placeholder
            guard=(" " + g.strip()) if g else "",
        ).replace("  ", " ").strip()
        for i, t, h, f, c, q, g in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        i = random.choice(INTROS)
        t = random.choice(TASK_DESC)
        h = random.choice(HIERARCHY_NOTE)
        f = random.choice(FORMAT_INSTR)
        c = random.choice(CAPTION_INTRO)
        q = random.choice(QUESTION_DIRECTIVE)
        g = random.choice(GUARDRAILS)
        prompts.append(
            pattern.format(
                intro=i,
                task_desc=t,
                hierarchy=h,
                format_instr=f,
                caption_intro=c,
                q_directive=q,
                question="{question}",  # keep literal placeholder
                guard=(" " + g.strip()) if g else "",
            ).replace("  ", " ").strip())
    outputs = [random.choice(OUTPUT)] * max_prompts
    return prompts, outputs


# ── 3. Quick sampler ──────────────────────────────────────────────────────────
def sample_prompts(k: int = 10) -> None:
    """Print `k` random template examples."""
    for p in random.sample(prompt_variations(), k):
        print("•", p)


# ── 4. CLI demo (optional) ────────────────────────────────────────────────────
if __name__ == "__main__":
    all_prompts = prompt_variations()
    print(f"{len(all_prompts):,} unique templates generated!")
    sample_prompts(15)