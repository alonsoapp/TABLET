"""
Prompt generator for TURL column-type-annotation instructions
─────────────────────────────────────────────────────────────
• Handles optional {table_section_title}
• Wikipedia mention is optional & varied
• Targets “highlighted column → choose types from {type_candidates}”
• Default banks ⇒ ~120 k variations (edit lists to scale further)
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
# 1A. How we introduce the table (some mention Wikipedia, some don’t)
INTRO_TABLE = [
    "For the Wikipedia table from the article",
    "Given the Wikipedia table in the article",
    "Considering the table from the Wikipedia page",
    "With reference to the table in the article",
    "Regarding the table contained in",
    "For the table found in",
    "In the table of the article",
    "Looking at the table on",
]

# 1B. Optional suffix that explicitly says “Wikipedia” or stays silent
WIKI_SUFFIX = [
    "on Wikipedia",                # keeps “Wikipedia” explicit
    "",                            # omits any Wikipedia mention
]

# 1C. Page-section patterns → two banks: needs section vs. no-section
PAGE_SEC_NEEDS_SEC = [
    "'{table_page_title}' (section '{table_section_title}')",
    "the article '{table_page_title}', section '{table_section_title}'",
    "'{table_page_title}' - \"{table_section_title}\" section",
    "'{table_page_title}' in the '{table_section_title}' section",
    "'{table_page_title}' – see '{table_section_title}'",
]
PAGE_SEC_NO_SEC = [
    "'{table_page_title}'",
    "the article '{table_page_title}'",
    "page '{table_page_title}'",
]

# 1D. Task directive: what to do with highlighted column
TASK_DIRECTIVE = [
    "choose the correct column type(s) for the highlighted column",
    "select the appropriate types for the highlighted column",
    "identify the correct column type labels for the highlighted column",
    "pick the right types for the highlighted column",
    "determine the column type(s) that best describe the highlighted column",
    "assign the correct type(s) to the highlighted column",
]

# 1E. Candidate intro
CANDIDATE_INTRO = [
    "from the following candidates:",
    "among these candidate types:",
    "using this list of possible types:",
    "from the type candidates provided:",
    "given the following type options:",
]

# 1F. Output / guard-rail hints
OUTPUT_FORMAT = [
    'Provide only the chosen type(s), separated by commas if multiple, within the list in this JSON: {{"answer": ["ANSWER"]}}.',
    'Return the selected type name(s) only, comma-separated when necessary, in the list of this JSON object {{"answer": ["ANSWER"]}}.',
    'Give your final answer with the correct type(s), comma-separated if there are multiple, in the list of the following object {{"answer": ["ANSWER"]}}.',
    'Output just the chosen type(s) (comma-separate multiple values) inside the list of {{"answer": ["ANSWER"]}}.',
]

GUARDRAILS = [
    "",  # minimal
]

OUTPUT = [
    '{{"answer": {answer}}}'
]

# ── 2. Prompt-building core ───────────────────────────────────────────────────
def prompt_variations(
    include_section: bool = True,
    shuffle: bool = True,
    max_prompts: int | None = None,
) -> Tuple[List[str], List[str]]:
    """
    Generate TURL instruction templates.

    • include_no_section – also emit variants that omit {table_section_title}
    • max_prompts        – cap length (handy for sampling)
    """
    page_sec_bank = (
        PAGE_SEC_NEEDS_SEC
        if include_section
        else PAGE_SEC_NO_SEC
    )

    pattern = (
        "{intro_table} {page_sec}{wiki_suffix}, {task_directive} "
        "{candidate_intro} {type_candidates}. {output}{guard}"
    )
    """
    combos: Iterable[
        tuple[str, str, str, str, str, str, str]
    ] = itertools.product(
        INTRO_TABLE,
        page_sec_bank,
        WIKI_SUFFIX,
        TASK_DIRECTIVE,
        CANDIDATE_INTRO,
        OUTPUT_FORMAT,
        GUARDRAILS,
    )

    prompts = [
        pattern.format(
            intro_table=it,
            page_sec=ps,
            wiki_suffix=(" " + ws.strip()) if ws else "",
            task_directive=td,
            candidate_intro=ci,
            type_candidates="{type_candidates}",  # literal placeholder
            output=of,
            guard=(" " + g.strip()) if g else "",
        ).replace("  ", " ").strip()
        for it, ps, ws, td, ci, of, g in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        it = random.choice(INTRO_TABLE)
        ps = random.choice(page_sec_bank)
        ws = random.choice(WIKI_SUFFIX)
        td = random.choice(TASK_DIRECTIVE)
        ci = random.choice(CANDIDATE_INTRO)
        of = random.choice(OUTPUT_FORMAT)
        g = random.choice(GUARDRAILS)
        prompts.append(
            pattern.format(
                intro_table=it,
                page_sec=ps,
                wiki_suffix=(" " + ws.strip()) if ws else "",
                task_directive=td,
                candidate_intro=ci,
                type_candidates="{type_candidates}",  # literal placeholder
                output=of,
                guard=(" " + g.strip()) if g else "",
            ).replace("  ", " ").strip())
    outputs = [random.choice(OUTPUT)] * max_prompts
    return prompts, outputs

# ── 3. Quick sampler helper ───────────────────────────────────────────────────
def sample_prompts(k: int = 10) -> None:
    """Print k random template examples."""
    for p in random.sample(prompt_variations(), k):
        print("•", p)

# ── 4. CLI demo (optional) ────────────────────────────────────────────────────
if __name__ == "__main__":
    all_prompts = prompt_variations()
    print(f"{len(all_prompts):,} unique templates generated!")
    sample_prompts(15)