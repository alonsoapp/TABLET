"""
Prompt generator for WikiTableQuestions
───────────────────────────────────────
• Produces diversified instructions that
  — present the question
  — tell the model to answer *using only the table*
• Place-holder kept literal: {question}
• Default banks ⇒ 600 unique templates (extend lists to scale)
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
QUESTION_PREFIX = [
    "",                       # keep some prompts minimal
    "Question: ",
    "Here is the question: ",
    "Consider the question: ",
    "Answer this: ",
]

ANSWER_DIRECTIVE = [
    "Answer using the information in the table.",
    "Using only the table, provide your answer.",
    "Based solely on the table, respond.",
    "From the table data, give the answer.",
    "Consult the table and answer.",
    "Rely on the table to answer.",
]

OUTPUT_HINT = [
    'Return your answer as JSON: {{"answer": "YOUR ANSWER"}}.',
    'Provide just your answer in a JSON object {{"answer": "YOUR ANSWER"}}.',
    'Respond with the correct answer (omit explanations) in JSON format as {{"answer": "YOUR ANSWER"}}.',
    'Output only the correct answer as {{"answer": "YOUR ANSWER"}}.',
]

GUARDRAILS = [
    "",                                  # minimal
    "Do not use external knowledge.",
    "Avoid including information not present in the table.",
    "Base your answer strictly on the table.",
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
    Generate WikiTableQuestions instruction templates.
    • `max_prompts` – cap output length (handy for sampling).
    """
    pattern = (
        "{q_pref}{question} {ans_dir} {output}{guard}"
    )
    """
    combos: Iterable[tuple[str, str, str, str]] = itertools.product(
        QUESTION_PREFIX,
        ANSWER_DIRECTIVE,
        OUTPUT_HINT,
        GUARDRAILS,
    )

    prompts = [
        pattern.format(
            q_pref=qp,
            question="{question}",          # literal placeholder
            ans_dir=ad,
            output=(" " + oh.strip()) if oh else "",
            guard=(" " + g.strip()) if g else "",
        ).replace("  ", " ").strip()
        for qp, ad, oh, g in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        qp = random.choice(QUESTION_PREFIX)
        ad = random.choice(ANSWER_DIRECTIVE)
        oh = random.choice(OUTPUT_HINT)
        g = random.choice(GUARDRAILS)
        prompts.append(
            pattern.format(
                q_pref=qp,
                question="{question}",  # literal placeholder
                ans_dir=ad,
                output=(" " + oh.strip()) if oh else "",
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
    sample_prompts(12)