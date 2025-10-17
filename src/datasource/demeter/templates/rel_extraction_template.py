"""
Prompt generator for TURL – Relation Extraction (multi-relation aware)
──────────────────────────────────────────────────────────────────────
• Optional Wikipedia mention
• Optional {table_section_title}
• Explicitly states: if more than one relation is correct, list them comma-separated
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
INTRO_TABLE = [
    "For the table from the article",
    "Given the table in the article",
    "Considering the table from the Wikipedia page",
    "With reference to the table in the article",
    "Regarding the table contained in the article",
    "Looking at the table in the article",
    "For the table found in the article",
    "In the table of the article",
]

WIKI_SUFFIX = ["on Wikipedia", ""]

PAGE_SEC_NEEDS_SEC = [
    "'{table_page_title}' (section '{table_section_title}')",
    "'{table_page_title}' — \"{table_section_title}\" section",
    "'{table_page_title}' in the '{table_section_title}' section",
    "'{table_page_title}' – see '{table_section_title}'",
]
PAGE_SEC_NO_SEC = [
    "'{table_page_title}'",
    "page '{table_page_title}'",
    "'{table_page_title}' article",
]

TASK_DIRECTIVE = [
    "choose the correct relation between the two highlighted columns of the table",
    "identify the proper relation linking the two highlighted columns",
    "select the relation that best describes the mapping between the highlighted columns",
    "determine which relation holds between the two highlighted columns",
    "pick the correct relational label for the highlighted column pair",
    "decide on the appropriate relation for the two highlighted columns",
]

CANDIDATE_INTRO = [
    "from the following candidates:",
    "among these relation candidates:",
    "using this list of possible relations:",
    "from the relation options provided:",
    "given the following relation candidates:",
]

#  formats always mention comma separation if multiple relations apply
OUTPUT_FORMAT = [
    'Return the chosen relation name inside this {{"answer": ["RELATION"]}} JSON. If more than one relation is correct, separate them with commas inside the JSON list.',
    'Provide the correct relation as JSON: {{"answer": ["RELATION"]}} - list multiple relations comma-separated if necessary.',
    'Respond with the correct relation label(s), comma-separated when there is more than one in the JSON object {{"answer": ["RELATION"]}}.',
    'Output the relation identifier(s) in the following JSON format {{"answer": ["RELATION"]}}; use commas between multiple relations.',
    'Return the relation name(s) in JSON format {{"answer": ["RELATION"]}}. Use commas to separate multiple correct relations.',
]

GUARDRAILS = [
    "",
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
    page_sec_bank = (
        PAGE_SEC_NEEDS_SEC if include_section else PAGE_SEC_NO_SEC
    )

    pattern = (
        "{intro} {page_sec}{wiki_suffix}, {task} "
        "{cand_intro} {relation_candidates}. {output}{guard}"
    )
    """
    combos: Iterable[tuple[str, str, str, str, str, str, str]] = itertools.product(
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
            intro=i,
            page_sec=ps,
            wiki_suffix=(" " + ws.strip()) if ws else "",
            task=td,
            cand_intro=ci,
            relation_candidates="{relation_candidates}",  # placeholder stays
            output=of,
            guard=(" " + g.strip()) if g else "",
        ).replace("  ", " ").strip()
        for i, ps, ws, td, ci, of, g in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        i = random.choice(INTRO_TABLE)
        ps = random.choice(page_sec_bank)
        ws = random.choice(WIKI_SUFFIX)
        td = random.choice(TASK_DIRECTIVE)
        ci = random.choice(CANDIDATE_INTRO)
        of = random.choice(OUTPUT_FORMAT)
        g = random.choice(GUARDRAILS)
        prompts.append(
            pattern.format(
                intro=i,
                page_sec=ps,
                wiki_suffix=(" " + ws.strip()) if ws else "",
                task=td,
                cand_intro=ci,
                relation_candidates="{relation_candidates}",  # placeholder stays
                output=of,
                guard=(" " + g.strip()) if g else "",
            ).replace("  ", " ").strip())
    outputs = [random.choice(OUTPUT)] * max_prompts
    return prompts, outputs

# ── 3. Quick sampler ─────────────────────────────────────────────────────────
def sample_prompts(k: int = 10) -> None:
    for p in random.sample(prompt_variations(), k):
        print("•", p)

# ── 4. CLI demo (optional) ───────────────────────────────────────────────────
if __name__ == "__main__":
    all_prompts = prompt_variations()
    print(f"{len(all_prompts):,} unique templates generated!")
    sample_prompts(15)