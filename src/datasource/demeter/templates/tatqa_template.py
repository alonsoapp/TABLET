"""
Prompt generator for TAT-QA  (table + text QA with optional reasoning)
──────────────────────────────────────────────────────────────────────
• Every prompt:
  1) asks the model to consult BOTH table and text
  2) permits chain-of-thought or explanation
  3) demands that the final output include

     {"answer": [ANSWER/S], "scale": "SCALE"}

     …with "scale" = "" when no unit applies.
• Place-holders kept literal:  {text}   {question}
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
PRE_INTRO = [
    "Answer the following question"
]
INTRO = [
    "using", "based on", "considering", "drawing on",
    "leveraging", "taking into account",
]

INFO_SOURCE = [
    "the given table and text",
    "the provided table together with the text",
    "both the table and the accompanying text",
    "the table plus the background text",
    "the following table and its related text",
    "the tabular data along with the context text",
]

# Each directive now explicitly ALLOWS reasoning, but insists on the JSON answer
ANSWER_DIRECTIVE = [
    ('answer the question. You may include your reasoning, but be sure to finish '
     'with a JSON block exactly like {{"answer": ["ANSWER"], "scale": "SCALE"}} (leave "scale" empty if not applicable).'),
    ('produce your answer and, if helpful, briefly explain your calculation. Conclude with '
     'JSON: {{"answer": ["ANSWER"], "scale": "SCALE"}} ("scale" = "" if no unit).'),
    ('respond with any necessary explanation, then provide the JSON object '
     '{{"answer": ["ANSWER"], "scale": "SCALE"}} as the final output (use an empty string for scale if irrelevant).'),
    ('include the steps to get the answer if you wish, but end your response with '
     '{{"answer": ["ANSWER"], "scale": "SCALE"}} (scale blank when not needed).'),
    ('feel free to explain how you reached the answer, then present the result in JSON '
     'format {{"answer": ["ANSWER"], "scale": "SCALE"}} (leave scale empty if none).'),
]

TEXT_LABEL = [
    "Text:", "Context:", "Background:", "Supporting text:",
]

QUESTION_LABEL = [
    "Question:",
]

# Closing reminder (optional)
CLOSING_REMINDER = [
    "",  # some prompts end right after the question
    #"Remember to finish with the JSON object.",
    #"Be sure the JSON answer appears at the end.",
    #"Conclude your response with the required JSON.",
    #"The last part of your output must be the JSON object.",
]

OUTPUT_DERIVATION = [
    '{derivation}, therefore '
]

OUTPUT = [
    '{{"answer": {answer}, "scale": {scale}}}'
]

# ── 2. Prompt-building core ───────────────────────────────────────────────────
def prompt_variations(
    include_derivation: bool = True,
    shuffle: bool = True,
    max_prompts: int | None = None,
) -> Tuple[List[str], List[str]]:
    pattern = (
        "{pre_intro} {intro} {info_src}, {ans_dir}\n\n"
        "{text_label}\n{text}\n\n"
        "{question_label} {question} {closing}"
    )
    """
    combos: Iterable[tuple[str, str, str, str, str, str]] = itertools.product(
        INTRO,
        INFO_SOURCE,
        ANSWER_DIRECTIVE,
        TEXT_LABEL,
        QUESTION_LABEL,
        CLOSING_REMINDER,
    )

    prompts = [
        pattern.format(
            intro=i,
            info_src=src,
            ans_dir=ad,
            text_label=tl,
            text="{text}",          # literal placeholder
            question_label=ql,
            question="{question}",  # literal placeholder
            closing=(" " + c.strip()) if c else "",
        ).replace("  ", " ").strip()
        for i, src, ad, tl, ql, c in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        pi = random.choice(PRE_INTRO)
        i = random.choice(INTRO)
        src = random.choice(INFO_SOURCE)
        ad = random.choice(ANSWER_DIRECTIVE)
        tl = random.choice(TEXT_LABEL)
        ql = random.choice(QUESTION_LABEL)
        c = random.choice(CLOSING_REMINDER)
        prompts.append(
            pattern.format(
                pre_intro=pi,
                intro=i,
                info_src=src,
                ans_dir=ad,
                text_label=tl,
                text="{text}",  # literal placeholder
                question_label=ql,
                question="{question}",  # literal placeholder
                closing=(" " + c.strip()) if c else "",
            ).replace("  ", " ").strip())

    output_pattern = "{out_derivation} {output}"
    outputs = []
    for _ in range(max_prompts):
        d = random.choice(OUTPUT_DERIVATION) if include_derivation else ""
        o = random.choice(OUTPUT)
        outputs.append(
            output_pattern.format(out_derivation=d,
                           output=o).replace("  ", " ").strip())
    return prompts, outputs


# ── 3. Quick sampler ----------------------------------------------------------
def sample_prompts(k: int = 10) -> None:
    for p in random.sample(prompt_variations(), k):
        print("•", p)


# ── 4. CLI demo ---------------------------------------------------------------
if __name__ == "__main__":
    prompts = prompt_variations()
    print(f"{len(prompts):,} unique templates generated!")
    sample_prompts(15)