"""
Prompt generator for WikiBIO  (Infobox → Biography)  –  Style-hint enforced
───────────────────────────────────────────────────────────────────────────
• Every template tells the model to write a short, neutral, third-person
  Wikipedia-style bio (1–2 sentences, begins with the person’s full name).
• Single placeholder: {table_title}
• ≈48 k distinct templates with the default banks below.
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
INTRO = [
    "Based on", "Using", "Drawing upon", "With reference to",
    "Considering", "Taking into account",
]

TABLE_MENTION = [
    "the given image with information about",
    "the infobox table for",
    "the given data table about",
    "the provided infobox of",
    "the accompanying table with information of",
    "the following table detailing information about",
]

OPTIONAL_SOURCE = [
    "",                 # some prompts omit any data-source mention
]

#  Every task directive ALREADY contains the mandatory style hint
TASK_DIRECTIVE = [
    "write a third-person, encyclopedic biography ",
    "generate a neutral-style bio ",
    "draft a biography in an encyclopedic tone ",
    "write a neutral, third-person biography ",
    "create a biography in encyclopedic style ",
    "produce a compact, factual bio ",
]

OUTPUT_FORMAT = [
	'and return inside this JSON object: {{"answer": "YOUR BIOGRAPHY"}}.',
	'and provide it inside the JSON object {{"answer": "YOUR BIOGRAPHY"}}.',
	'and format it within the following JSON object {{"answer": "YOUR BIOGRAPHY"}}.',
]

OUTPUT = [
    '{{"answer": {answer}}}'
]

# ── 2. Prompt-building core ───────────────────────────────────────────────────
def prompt_variations(
    shuffle: bool = True,
    max_prompts: int | None = None,
) -> Tuple[List[str], List[str]]:
    pattern = (
        "{intro} {table_mention} {table_title} {optional_source}, {task} {output_format}"
    )
    """
    combos: Iterable[tuple[str, str, str, str]] = itertools.product(
        INTRO,
        TABLE_MENTION,
        OPTIONAL_SOURCE,
        TASK_DIRECTIVE,
    )

    prompts = [
        pattern.format(
            intro=i,
            table_mention=tm,
            table_title="{table_title}",     # literal placeholder
            optional_source=(" " + os.strip()) if os else "",
            task=td,
        ).replace("  ", " ").replace(" ,", ",").strip()
        for i, tm, os, td in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        i = random.choice(INTRO)
        tm = random.choice(TABLE_MENTION)
        os = random.choice(OPTIONAL_SOURCE)
        td = random.choice(TASK_DIRECTIVE)
        of = random.choice(OUTPUT_FORMAT)
        prompts.append(
            pattern.format(
                intro=i,
                table_mention=tm,
                table_title="{table_title}",  # literal placeholder
                optional_source=(" " + os.strip()) if os else "",
                task=td,
                output_format=of
            ).replace("  ", " ").replace(" ,", ",").strip())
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