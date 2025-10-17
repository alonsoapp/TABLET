"""
Prompt generator for HybridQA — context-aware version
─────────────────────────────────────────────────────
• Varies how the textual context is referenced (passages, context paragraphs, etc.)
• Generates ≈140 k unique templates with defaults below.
"""
from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
INTROS = [
    "Using", "Based on", "Considering", "With reference to",
    "Drawing on", "Leveraging", "From", "Consulting",
    "Taking into account", "By analysing", "Looking at",
]

TABLE_CTX = [
    "the table", "the provided table", "the accompanying table",
    "the tabular data", "the following table", "the given table",
]

# 1A. Synonyms for “passages” (label only — the placeholder stays {passages})
CONTEXT_LABEL = [
    "passages", "context paragraphs", "supporting text", "article excerpts",
    "background passages", "context snippets", "supporting evidence",
    "relevant paragraphs", "textual context", "supplementary paragraphs",
]

# 1B. Phrases that introduce the context, parameterised by {ctx_label}
PASSAGE_JOIN_TEMPL = [
    "and the {ctx_label} listed below.",
    "along with the {ctx_label} listed at the end.",
    "together with the {ctx_label} below.",
    "plus the {ctx_label} provided.",
    "as well as the {ctx_label} provided at the end.",
    "and the {ctx_label} listed.",
]

QUESTION_DIRECTIVE = [
    "Answer the following question:",
    "Provide an answer to this question:",
    "Respond to the question below:",
    "Give the answer to the question:",
    "State the answer to the question:",
    "Solve the question:",
]

OUTPUT_HINT = [
    'Return your answer as JSON: {{"answer": "YOUR ANSWER"}}.',
	'Provide just your answer in a JSON object {{"answer": "YOUR ANSWER"}}.',
	'Respond with the correct answer (omit explanations) in JSON format as {{"answer": "YOUR ANSWER"}}.',
	'Output only the correct answer as {{"answer": "YOUR ANSWER"}}.',
]

GUARDRAILS = [
    "",
    "Base your answer solely on the given information.",
    "Do not introduce information beyond the provided sources.",
    "Use only the information given.",
    "Avoid adding external knowledge.",
]

OUTPUT = [
    '{{"answer": {answer}}}'
]

# ── 2. Prompt-building core ───────────────────────────────────────────────────
def prompt_variations(
    include_passages: bool = True,
    shuffle: bool = True,
    max_prompts: int | None = None,
) -> Tuple[List[str], List[str]]:
    """
    Generate HybridQA prompt templates with varied context labels.
    """
    # Pre-materialise passage-join phrases with their specific context label
    if include_passages:
        passage_joins: list[str] = [templ.format(ctx_label=label) for label in CONTEXT_LABEL for templ in PASSAGE_JOIN_TEMPL]
    else:
        passage_joins = [""]

    pattern = "{intro} {table_ctx}"
    if include_passages:
        pattern += " {passage_join}\n\n"
    else:
        pattern += ". "
    pattern += "{q_dir} {question} {output}{guard}"
    if include_passages:
        pattern += "\n\n{passages}"

    """
    combos: Iterable[tuple[str, str, str, str, str, str]] = itertools.product(
        INTROS,
        TABLE_CTX,
        passage_joins,        # already diversified
        QUESTION_DIRECTIVE,
        OUTPUT_HINT,
        GUARDRAILS,
    )

    prompts = [
        pattern.format(
            intro=i,
            table_ctx=tc,
            passage_join=pj,
            passages="{passages}",          # literal placeholder
            q_dir=qd,
            question="{question}",          # literal placeholder
            output=(" " + oh.strip()) if oh else "",
            guard=(" " + g.strip()) if g else "",
        ).replace("  ", " ").strip()
        for i, tc, pj, qd, oh, g in combos
    ]

    if shuffle:
        random.shuffle(prompts)
    return prompts[:max_prompts] if max_prompts else prompts
    """
    prompts = []
    for _ in range(max_prompts):
        i = random.choice(INTROS)
        tc = random.choice(TABLE_CTX)
        pj = random.choice(passage_joins)
        qd = random.choice(QUESTION_DIRECTIVE)
        oh = random.choice(OUTPUT_HINT)
        g = random.choice(GUARDRAILS)
        prompts.append(
            pattern.format(
                intro=i,
                table_ctx=tc,
                passage_join=pj,
                passages="{passages}" if include_passages else '',  # literal placeholder
                q_dir=qd,
                question="{question}",  # literal placeholder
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
    all_prompts = prompt_variations(max_prompts=10)
    print(f"{len(all_prompts):,} unique templates generated!")
    sample_prompts(15)