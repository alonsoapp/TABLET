import os
import re
from collections import defaultdict

from bs4 import BeautifulSoup
from click import pass_context

from datasource.totto.utils import extract_table_cells, highlighted_cell_accuracy
from tools.image_engine import H_CELL_CLASS

DATASET_NAME= "WikiBIO"
ROOT_PATH = "data/WikiBio"

FILE_NAMES = {
	"train": {
		"data": "wikibio_train.jsonl",
		"box": "train/train.box",
		"contributors": "train/train.contributors",
		"id": "train/train.id",
		"nb": "train/train.nb",
		"sent": "train/train.sent",
		"title": "train/train.title",
		"url": "train/train.url",
	},
	"dev": {
		"data": "wikibio_valid.jsonl",
		"box": "valid/valid.box",
		"contributors": "valid/valid.contributors",
		"id": "valid/valid.id",
		"nb": "valid/valid.nb",
		"sent": "valid/valid.sent",
		"title": "valid/valid.title",
		"url": "valid/valid.url",
	},
	"test": {
		"data": "wikibio_test.jsonl",
		"box": "test/test.box",
		"contributors": "test/test.contributors",
		"id": "test/test.id",
		"nb": "test/test.nb",
		"sent": "test/test.sent",
		"title": "test/test.title",
		"url": "test/test.url",
	}
}

def get_path(split: str, variant: str = None):
	if variant is None:
		variant = "data"
	return os.path.join(ROOT_PATH, FILE_NAMES[split][variant])

def get_id_key_name(variant: str = None):
	return "id"

def build_merged_dataset(split:str):
	file_paths = {key: get_path(split, key) for key in FILE_NAMES[split].keys() if key != "data"}
	all_files_content = {}
	for key, path in file_paths.items():
		with open(path, 'r', encoding='utf-8') as f:
			lines = f.read().splitlines()
			all_files_content[key] = lines
	# Merge sentences based on 'nb'
	all_sent = all_files_content.pop("sent")
	all_files_content["sent"] = []
	total = 0
	for nb in all_files_content["nb"]:
		sentences = all_sent[total:total+int(nb)]
		sent = detokenize_wikibio(sentences=sentences)
		# -lrb- born october 14 , 1935 -rrb-
		all_files_content["sent"].append(sent)
		total += int(nb)
	lens = set([len(v) for v in all_files_content.values()])
	assert len(lens) == 1
	examples = []
	for i in range(next(iter(lens))):
		# Add here any other data pre-processing of the values. We don't need it for now so we will treat them like str
		example = {k: v[i] for k, v in all_files_content.items()}
		example[get_id_key_name()] = f"{split}:{i}"
		examples.append(example)
	return examples

import re
from typing import List

# -- inner helper -------------------------------------------------------------

_PUNCT_FIX     = re.compile(r"\s+([,.;:?!])")      # space before punctuation
_PAREN_OPEN    = re.compile(r"\(\s+")              # space *after* “(”
_PAREN_CLOSE   = re.compile(r"\s+\)")              # space *before* “)”
_BRACKET_OPEN  = re.compile(r"\[\s+")
_BRACKET_CLOSE = re.compile(r"\s+\]")
_DASH_SPACES   = re.compile(r"\s+--\s+")           # spaces around “--”
_MULTI_SPACE   = re.compile(r"\s{2,}")             # collapse >1 space
_CONTRACTIONS  = ("n't", "'m", "'re", "'ve", "'d", "'ll")

def _detok_sentence(sent: str) -> str:
	"""
	Re-assemble one tokenised WikiBIO sentence.
	"""
	# 1. normalise CoreNLP bracket markers
	sent = (sent
			.replace(" -lrb- ", " (")
			.replace(" -rrb-", ")")
			.replace(" -lsb- ", " [")
			.replace(" -rsb-", "]"))

	# 2. tighten spacing around punctuation / brackets
	sent = _PUNCT_FIX.sub(r"\1",       sent)
	sent = _PAREN_OPEN.sub("(",        sent)
	sent = _PAREN_CLOSE.sub(")",       sent)
	sent = _BRACKET_OPEN.sub("[",      sent)
	sent = _BRACKET_CLOSE.sub("]",     sent)
	sent = _DASH_SPACES.sub(" -- ",    sent)

	# 3. fuse common contractions (don’t touch “ 's ” – WikiBIO keeps the space)
	for c in _CONTRACTIONS:
		sent = sent.replace(f" {c}", c)

	# 4. clean-up and capitalise sentence-initial letter
	sent = _MULTI_SPACE.sub(" ", sent).strip()
	return sent[0].upper() + sent[1:] if sent else sent


# -- public API ---------------------------------------------------------------

def detokenize_wikibio(sentences: List[str]) -> str:
	"""
	Convert a list of WikiBIO tokenised sentences back to plain text.

	Parameters
	----------
	sentences : list[str]
		Each element is a **single** sentence exactly as it appears in the
		WikiBIO JSON or TSV files.

	Returns
	-------
	str
		The detokenised paragraph.
	"""
	return " ".join(_detok_sentence(s) for s in sentences)


def infobox_to_markdown(infobox_line: str) -> str:
	"""
	Convert a linearized Wikipedia infobox (tab-separated key:value pairs,
	keys may have numeric suffixes) into a Markdown table.
	"""
	# Split into individual key:value entries
	entries = infobox_line.strip().split('\t')

	# Group values by their base key (before any "_<number>")
	groups = defaultdict(list)
	for entry in entries:
		# Split only on the first ':'
		key, value = entry.split(':', 1)

		# Check for a numeric suffix
		m = re.match(r'^(.*)_(\d+)$', key)
		if m:
			base_key, idx = m.group(1), int(m.group(2))
		else:
			base_key, idx = key, 0

		groups[base_key].append((idx, value))

	# Build rows: sort segments by index, join them, drop "<none>" pieces
	rows = []
	for base_key, fragments in groups.items():
		# Sort by index to reassemble multi-part fields
		fragments.sort(key=lambda x: x[0])
		# Concatenate non-<none> fragments with spaces
		full_value = ' '.join(val for _, val in fragments if val != '<none>')
		# Pretty up the property name
		property_name = base_key.replace('_', ' ').title()
		rows.append((property_name, full_value))

	# Assemble the Markdown table
	md = []#["| Property | Value |", "|---|---|"]
	for prop, val in rows:
		md.append(f"| {prop} | {val} |")

	return "\n".join(md)

import re
from collections import defaultdict
from html import escape

def infobox_to_html(infobox_line: str) -> str:
	"""
	Convert a linearized Wikipedia infobox (tab-separated key:value pairs,
	keys may have numeric suffixes) into an HTML table.
	"""
	entries = infobox_line.strip().split('\t')
	groups = defaultdict(list)

	for entry in entries:
		if ':' not in entry:
			continue  # skip malformed entries
		key, value = entry.split(':', 1)
		m = re.match(r'^(.*)_(\d+)$', key)
		if m:
			base_key, idx = m.group(1), int(m.group(2))
		else:
			base_key, idx = key, 0
		groups[base_key].append((idx, value))

	rows = []
	for base_key, fragments in groups.items():
		fragments.sort(key=lambda x: x[0])
		full_value = ' '.join(val for _, val in fragments if val != '<none>')
		property_name = base_key.replace('_', ' ').title()
		rows.append((property_name, full_value))

	html = ['<table class="infobox">']
	for prop, val in rows:
		html.append(f'  <tr><th>{escape(prop)}</th><td>{escape(val)}</td></tr>')
	html.append('</table>')

	return '\n'.join(html)

def linearize_table(example, linearization="markdown"):
	if linearization == "html":
		return infobox_to_html(example["box"])
	elif linearization == "markdown":
		return infobox_to_markdown(example["box"])
	else:
		raise ValueError(f"'{linearization}' linearization not supported.")