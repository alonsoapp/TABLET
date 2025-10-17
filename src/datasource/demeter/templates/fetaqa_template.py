"""
Prompt generator for FeTaQA instructions
────────────────────────────────────────
• Keeps {table_page_title}  (required)
• Handles {table_section_title}         (optional)
• Always appends the {question}
• >60 k unique templates with the default banks; add to any list to scale higher.
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
INTROS = [
    "Based on", "Using", "From", "With reference to", "Considering",
    "Examining", "Looking at", "Taking into account",
    "According to", "Drawing on", "Referring to", "By analysing",
]

TABLE_CTX = [
    "the table titled", "the table called", "the table named",
    "the data within the table titled", "the following table labelled",
    "the information in the given table titled",
]

PAGE_SECTION_NEEDS_SEC = [
    "{table_page_title} in the \"{table_section_title}\" section",
    "\"{table_section_title}\" section of {table_page_title}",
    "{table_page_title} — section \"{table_section_title}\"",
    "{table_page_title}, section {table_section_title}",
    "section \"{table_section_title}\" within {table_page_title}",
]
PAGE_SECTION_NO_SEC = [
    "{table_page_title}",
    "the article {table_page_title}",
    "page \"{table_page_title}\"",
    "dataset \"{table_page_title}\"",
]

QUESTION_DIRECTIVE = [
    "write a short sentence answering the following question:",
    "provide an answer in a short sentence to the question below:",
    "respond to this question in a short sentence:",
    "give a short sentence answer to:",
    "answer the following question with a short sentence:",
    "write a short sentence answer to the question:",
]

OUTPUT_FORMAT = [
	'Return your answer as JSON: {{"answer": "YOUR ANSWER"}}.',
	'Provide just your answer in a JSON object {{"answer": "YOUR ANSWER"}}.',
	'Respond with the correct answer in JSON format as {{"answer": "YOUR ANSWER"}}.',
	'Output only the correct answer as {{"answer": "YOUR ANSWER"}}.',
]

GUARDRAILS = [
    "",  # leave blank for compact prompts
    "— rely solely on the table data",
    "using only the information in the table",
    "without introducing outside facts",
    "and base your answer exclusively on the table contents",
]

OUTPUT = [
    '{{"answer": {answer}}}'
]

# ── 2. Prompt-building core ──────────────────────────────────────────────────
def prompt_variations(
    include_section: bool = True,
    shuffle: bool = True,
    max_prompts: int | None = None,
) -> Tuple[List[str], List[str]]:
    """
    Generate FeTaQA instruction templates.

    • `include_no_section` – also produce variants that omit {table_section_title}.
    • `max_prompts`       – cap the returned list (for sampling/batching).
    """
    page_sec_bank = (
        PAGE_SECTION_NEEDS_SEC
        if include_section
        else  PAGE_SECTION_NO_SEC
    )

    pattern = (
        "{intro} {table_ctx} {page_sec}, {q_directive} {question} {output_format}"
    )
    """
    combos: Iterable[tuple[str, str, str, str, str]] = itertools.product(
        INTROS, TABLE_CTX, page_sec_bank, QUESTION_DIRECTIVE, OUTPUT_FORMAT
    )

    prompts = [
        pattern.format(
            intro=i,
            table_ctx=t,
            page_sec=s,
            q_directive=q,
            question="{question}",   # keep literal placeholder here
            output_format=o
        ).replace("  ", " ").strip()
        for i, t, s, q, o in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        i = random.choice(INTROS)
        t = random.choice(TABLE_CTX)
        s = random.choice(page_sec_bank)
        q = random.choice(QUESTION_DIRECTIVE)
        o = random.choice(OUTPUT_FORMAT)
        prompts.append(
            pattern.format(
                intro=i,
                table_ctx=t,
                page_sec=s,
                q_directive=q,
                question="{question}",  # keep literal placeholder here
                output_format=o
            ).replace("  ", " ").strip())
    outputs = [random.choice(OUTPUT)] * max_prompts
    return prompts, outputs


# ── 3. Quick sampler helper ───────────────────────────────────────────────────
def sample_prompts(k: int = 10) -> None:
    """Print `k` random sample templates."""
    for p in random.sample(prompt_variations(), k):
        print("•", p)


# ── 4. CLI demo (optional) ────────────────────────────────────────────────────
if __name__ == "__main__":
    all_prompts = prompt_variations()
    print(f"{len(all_prompts):,} unique templates generated!")
    sample_prompts(15)