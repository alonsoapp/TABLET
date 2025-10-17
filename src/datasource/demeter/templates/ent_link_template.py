"""
Prompt generator for TURL - Entity Linking
──────────────────────────────────────────
• Handles optional {table_section_title}
• Wikipedia mention is optional & varied
• Task: link the selected (highlighted) table entity to one of {entity_candidates}
"""

from __future__ import annotations
import itertools, random
from typing import Iterable, List, Tuple

# ── 1. Word / phrase banks ────────────────────────────────────────────────────
INTRO_TABLE = [
	"For the Wikipedia table from the article",
	"Given the Wikipedia table in the article",
	"Considering the table from the Wikipedia page",
	"With reference to the table in the article",
	"Regarding the table contained in the document",
	"Looking at the table about",
	"For the table found in an article about",
	"In the table of the article",
]

WIKI_SUFFIX = [
	"on Wikipedia",  # explicit
	"",  # silent
]

PAGE_SEC_NEEDS_SEC = [
	"'{table_page_title}' (section '{table_section_title}')",
	"the article '{table_page_title}', section '{table_section_title}'",
	"'{table_page_title}' — \"{table_section_title}\" section",
	"'{table_page_title}' in the '{table_section_title}' section",
	"'{table_page_title}' – see '{table_section_title}'",
]
PAGE_SEC_NO_SEC = [
	"'{table_page_title}'",
	"the article '{table_page_title}'",
	"page '{table_page_title}'",
	"'{table_page_title}' article",
	"article '{table_page_title}'",
]

TASK_DIRECTIVE = [
	"link the selected entity in the table to its correct referent",
	"match the highlighted table entity to its corresponding real-world entity",
	"identify which candidate entity the highlighted table entry refers to",
	"choose the correct referent entity for the highlighted table cell",
	"select the proper entity that matches the highlighted table value",
	"determine which candidate corresponds to the highlighted entity",
]

CANDIDATE_INTRO = [
	"from the following list of candidates (<name / description / type>):",
	"among these candidate entities (<name / description / type>):",
	"using this list of entity candidates (<name / description / type>):",
	"from the entity candidates (<name / description / type>) provided below:",
	"given the following possible entities (<name / description / type>):",
]

OUTPUT_FORMAT = [
	'Return only the identifier or name of the chosen entity as JSON: {{"answer": "YOUR ANSWER"}}.',
	'Provide just the selected entity name in a JSON object {{"answer": "YOUR ANSWER"}}.',
	'Respond with the correct entity in JSON format as {{"answer": "YOUR ANSWER"}}.',
	'Output only the matching entity inside this JSON {{"answer": "YOUR ANSWER"}}.',
]

GUARDRAILS = [
	"",  # minimal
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
	"""Generate TURL entity-linking instruction templates."""

	page_sec_bank = (
		PAGE_SEC_NEEDS_SEC
		if include_section
		else PAGE_SEC_NO_SEC
	)

	pattern = (
		"{intro} {page_sec}{wiki_suffix}, {task} "
		"{cand_intro} {entity_candidates}. {output}{guard}"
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
			intro=it,
			page_sec=ps,
			wiki_suffix=(" " + ws.strip()) if ws else "",
			task=td,
			cand_intro=ci,
			entity_candidates="{entity_candidates}",  # keep literal placeholder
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
				intro=it,
				page_sec=ps,
				wiki_suffix=(" " + ws.strip()) if ws else "",
				task=td,
				cand_intro=ci,
				entity_candidates="{entity_candidates}",  # keep literal placeholder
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