"""
Prompt generator for ToTTo-style instructions
─────────────────────────────────────────────
• Always keeps {table_page_title}; {table_section_title} becomes optional.
• ~200 k variations with the default banks below.
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
INTROS = [
    "Considering", "Given", "Based on", "Taking into account", "With reference to",
    "Looking at", "Examining", "From", "Consulting", "Reviewing", "Observing",
    "Using", "Having looked at", "Referring to", "Studying", "Per the details in",
]

TABLE_CTX = [
    "the table information on", "the data table for", "the tabular data covering",
    "the following table concerning", "the table that covers",
]

# Two groups: 1 needs section 2 works when no section is supplied -------------
PAGE_SECTION_NEEDS_SEC = [
    "'{table_page_title}' titled '{table_section_title}'",
    "'{table_page_title}', section '{table_section_title}'",
    "'{table_page_title}' — \"{table_section_title}\" section",
    "'{table_page_title}' in the '{table_section_title}' section",
    "the '{table_section_title}' part of '{table_page_title}'",
    "'{table_page_title}' (see '{table_section_title}')",
]
PAGE_SECTION_NO_SEC   = [
    "'{table_page_title}'",  # sectionless
    "the article '{table_page_title}'",
    "page '{table_page_title}'",
    "dataset '{table_page_title}'",
]

TASK_DIRECTIVE = [
    "write a one-sentence description of the highlighted cells",
    "compose one sentence describing only the highlighted cells",
    "produce a single-sentence summary focused on the highlighted cells",
    "draft a brief sentence that explains what the highlighted cells show",
    "create one factual sentence about the highlighted cells, without adding extra data",
    "summarise the highlighted cells in a single sentence",
    "give a one-line statement limited to the highlighted cells",
    "formulate a single-sentence overview of the highlighted cells",
]

OUTPUT_FORMAT = [
	'and return it as JSON: {{"answer": "YOUR ANSWER"}}.',
	'and provide it inside the JSON object {{"answer": "YOUR ANSWER"}}.',
	'and format it within the following JSON object {{"answer": "YOUR ANSWER"}}.',
]

GUARDRAILS = [
    "",  # keep some prompts terse
    #"Limit yourself strictly to the highlighted cells.",
    #"Avoid mentioning non-highlighted data.",
    #"Do it without introducing information beyond the highlighted cells.",
]

OUTPUT = [
    '{{"answer": {answer}}}'
]

# ── 2. Prompt-building core ───────────────────────────────────────────────────
def prompt_variations(include_section: bool = True, shuffle: bool = True, max_prompts: int | None = None) -> Tuple[List[str], List[str]]:
    """
    Returns a list of prompt templates.
    • `include_no_section` → also emit variants that omit {table_section_title}.
    • `max_prompts`       → cap output length (useful for sampling/batching).
    """
    # Choose appropriate page-section patterns
    page_sec_bank = PAGE_SECTION_NEEDS_SEC if include_section else PAGE_SECTION_NO_SEC

    pattern = "{intro} {table_ctx} {page_sec}, {directive} {output_format} {guard}"
    """
    combos: Iterable[tuple[str, str, str, str, str, str]] = itertools.product(
        INTROS, TABLE_CTX, page_sec_bank, TASK_DIRECTIVE, OUTPUT_FORMAT, GUARDRAILS
    )

    prompts = [
        pattern.format(
            intro=i,
            table_ctx=t,
            page_sec=s,
            directive=d,
            output_format=o,
            guard=(" " + g.strip()) if g else ""
        ).replace("  ", " ").strip()
        for i, t, s, d, o, g in combos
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
        d = random.choice(TASK_DIRECTIVE)
        o = random.choice(OUTPUT_FORMAT)
        g = random.choice(GUARDRAILS)
        prompts.append(
            pattern.format(
                intro=i,
                table_ctx=t,
                page_sec=s,
                directive=d,
                output_format=o,
                guard=(" " + g.strip()) if g else ""
            ).replace("  ", " ").strip())
    outputs = [random.choice(OUTPUT)] * max_prompts
    return prompts, outputs

# ── 3. Quick sampler ──────────────────────────────────────────────────────────
def sample_prompts(k: int = 10) -> None:
    """Print `k` random examples."""
    for p in random.sample(prompt_variations(), k):
        print("•", p)

# ── 4. CLI execution (optional) ───────────────────────────────────────────────
if __name__ == "__main__":
    all_prompts = prompt_variations()
    print(f"{len(all_prompts):,} unique templates generated!")
    sample_prompts(15)