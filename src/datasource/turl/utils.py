import html
import json
import os
import re
from typing import List, Optional, Dict, Any

import jsonlines
import six
from bs4 import BeautifulSoup
from tqdm import tqdm

from datasource.utils import load_json
from tools.image_engine import H_CELL_CLASS
from tools.utils import get_most_similar_str, markdown_table_to_html

DATASET_NAME = "TURL"
ROOT_PATH = "data/TURL"

FILE_NAMES = {
	"train": {
		"table_col_type": {
			"org": "train.table_col_type.json",
			"fixed": "train.table_col_type.jsonl"
		},
		"table_entity_linking": {
			"org": "train.table_entity_linking.json",
			"fixed": "train.table_entity_linking.jsonl"
		},
		"table_rel_extraction": {
			"org": "train.table_rel_extraction.json",
			"fixed": "train.table_rel_extraction.jsonl"
		},
		"headers": {
			"org": "train_headers.json",
			"fixed": "train_headers.jsonl"
		},
		"tables": {
			"org": "train_tables.jsonl",
			"fixed": "train_tables.jsonl"
		},
	},
	"dev": {
		"table_col_type": {
			"org": "dev.table_col_type.json",
			"fixed": "dev.table_col_type.jsonl"
		},
		"table_entity_linking": {
			"org": "dev.table_entity_linking.json",
			"fixed": "dev.table_entity_linking.jsonl"
		},
		"table_rel_extraction": {
			"org": "dev.table_rel_extraction.json",
			"fixed": "dev.table_rel_extraction.jsonl"
		},
		"headers": {
			"org": "dev_headers.json",
			"fixed": "dev_headers.jsonl"
		},
		"tables": {
			"org": "dev_tables.jsonl",
			"fixed": "dev_tables.jsonl"
		},
	},
	"test": {
		"table_col_type": {
			"org": "test.table_col_type.json",
			"fixed": "test.table_col_type.jsonl"
		},
		"table_entity_linking": {
			"org": "test_own.table_entity_linking.json",
			"fixed": "test.table_entity_linking.jsonl"
		},
		"table_rel_extraction": {
			"org": "test.table_rel_extraction.json",
			"fixed": "test.table_rel_extraction.jsonl"
		},
		"headers": {
			"org": "test_headers.json",
			"fixed": "test_headers.jsonl"
		},
		"tables": {
			"org": "test_tables.jsonl",  # org tables are already fixed
			"fixed": "test_tables.jsonl"
		},
	}
}

VARIANTS = [
	"table_col_type",
	"table_entity_linking",
	"table_rel_extraction"
]

def get_path(split: str, variant: str = None, mode: str = "fixed"):
	if variant is None:
		variant = "tables"
	return os.path.join(ROOT_PATH, FILE_NAMES[split][variant][mode])

def get_id_key_name(variant: str = None, mode: str = "fixed"):
	if variant == "tables":
		return "_id"
	elif mode == "fixed":
		return "example_id"
	else:
		return 0

def fix_dataset(split:str, variant:str):
	# Get this dataset, turn it into a jsonl with id "ent_link:test:0:0", with keys:values according to https://github.com/sunlab-osu/TURL
	dataset = load_json(get_path(split, variant, mode="org"))
	with jsonlines.open(get_path(split, variant, mode="fixed"), mode='w') as writer:
		for ex_idx, example in tqdm(enumerate(dataset), desc=f"Fixing TURL:{split}:{variant}", total=len(dataset)):
			subexamples = []
			# Take the variant into consideration to process each example. Then do the unwrapping with sub_index as in tabinst_utils generate example
			match variant:
				case "table_col_type":
					# We generate one example for each column to query in this seed_example
					for sub_idx, column_name in enumerate(example[5]):
						subexamples.append({
							"example_id": f"{variant}:{split}:{ex_idx}:{sub_idx}",  # ent_link:test:0:0
							"table_id": str(example[0]),
							"page_title": str(example[1]),
							"wiki_page_id": int(example[2]),
							"section_title": str(example[3]),
							"caption": str(example[4]),
							"headers": example[5],
							"cells": example[6],  # cells, [index, [entity id, entity mention (cell text)]]
							"col_types": example[7][sub_idx], # column type annotations, a column may have multiple types.
							"col_to_query": sub_idx
						})
				case "table_entity_linking":
					# The task: given a cell "cell_to_query", the model needs to choose among "candidates_for_cell_to_query" the correct entity (which is: example[7][sub_idx])
					if len(example) == 8:
						# Train and dev doesn't have the 8th item in the list (test does) so we create it
						# This extra item contains, for each cell, the idx of the possible entity candidates we will offer the model to chose from
						# In the case of test this list was selected by the authors of TURL and it contains a subset of candidates. But for training I guess we are meant to use all the candidate entities in the example (example[6])
						# Later on (in Demeter instruction creation) we will cut down this list to upto 100 candidates
						all_candidate_idxs = [i for i in range(len(example[6]))]
						example.append([all_candidate_idxs.copy() for _ in example[5]])

					for sub_idx, candidates_for_cell in enumerate(example[8]):
						subexamples.append({
							"example_id": f"{variant}:{split}:{ex_idx}:{sub_idx}",  # table_entity_linking:test:0:0
							"table_id": str(example[0]),
							"page_title": str(example[1]), # page title
							"section_title": str(example[2]), # section title
							"caption": str(example[3]), # caption
							"headers": example[4], # headers
							"cells": example[5],  # cells, [index, entity mention (cell text)]
							"all_candidate_entities": example[6],  # candidate entities, this the merged set for all cells. [entity name, entity description, entity types]
							"gold_entity": example[7][sub_idx], # labels, this is the index of the gold entity in the candidate entities
							"candidates_for_cell_to_query": candidates_for_cell, # candidates for the cell to query in this subexample
							"cell_to_query": sub_idx # Added by demeter. Idx of the cell we want the model to choose the entity for
						})
				case "table_rel_extraction":
					# Task: relation between columns. Each subsample asks for the relation of the leftmost column with each other column (TURL authors say that they do this to avoid a large amount oc combinations)
					for sub_idx, object_col_idx in enumerate(range(1, len(example[5]))):
						subexamples.append({
							"example_id": f"{variant}:{split}:{ex_idx}:{sub_idx}",  # table_rel_extraction:test:0:0
							"table_id": str(example[0]),
							"page_title": str(example[1]),  # page title
							"wiki_page_id": str(example[2]),  # wiki page id
							"section_title": str(example[3]),  # section title
							"caption": str(example[4]),  # caption
							"headers": example[5],  # headers
							"entities": example[6],  # entities
							"relations": example[7][sub_idx],  # relation between leftmost and current col
							"col_pair_to_query": [0, object_col_idx],  # idx of the two headers to query for their relation
						})
				case "headers":
					pass
				case "tables":
					pass
			for subexample in subexamples:
				writer.write(subexample)

def load_tables_in(indexed_dataset, split:str):
	"""
	:param indexed_dataset: a loaded dataset like table_col_type indexed by _id
	:param split:
	:return:
	"""
	result = []
	with open(get_path(split, "tables"), "r", encoding="utf-8") as f:
		for line in tqdm(f, desc="Loading TURL tables in dataset"):
			line = six.ensure_text(line, "utf-8")
			example = json.loads(line)
			if example["_id"] in indexed_dataset:
				result.append(example)
	return result

def _make_anchor(surface: str, link_dict: Dict[str, Any], wiki_base: str) -> str:
	"""
	Build an <a> element for one surfaceLink.
	Currently supports INTERNAL links only (out-links are rare in TURL).
	"""
	if link_dict.get("linkType") != "INTERNAL":
		return html.escape(surface, quote=True)

	target = link_dict.get("target", {})
	title  = target.get("title") or surface           # graceful fallback
	href   = f"{wiki_base}{title}"
	return f'<a href="{html.escape(href, quote=True)}">{html.escape(surface, quote=True)}</a>'


def _cell_html(cell: Dict[str, Any], wiki_base: str, escape: bool) -> str:
	"""
	Convert one TURL cell dict to HTML (text or anchor tag).
	If the cell has ≥1 surfaceLinks we render the *first* as a hyperlink.
	"""
	text = cell.get("text", "")
	links = cell.get("surfaceLinks", [])
	if links:
		# First link covers the full cell surface in MAIN_TABLE.
		return _make_anchor(text, links[0], wiki_base)
	return html.escape(text, quote=True) if escape else text


def table_to_html(
	table: Dict[str, Any],
	*,
	caption: Optional[str] = None,
	table_class: str = "",
	wiki_base: str = "https://en.wikipedia.org/wiki/",
	escape: bool = True,
    cell_padding: str = "6px 10px",
    border_spacing: str = "0",
    cell_align: str = "center",
) -> str:
	"""
	Convert a TURL-style dict to an HTML <table> string.

	Parameters
	----------
	table : dict
		A record straight from the TURL corpus (keys 'tableHeaders', 'tableData').
	caption : str, optional
		<caption> text to appear on top of the table.
	table_class : str, default "turl"
		Value for the class="" attribute on the <table>.
	wiki_base : str, default Wikipedia full article prefix
		Base URL prepended when turning INTERNAL links into anchors.
	escape : bool, default True
		Controls HTML-escaping of plain cell text.

	Returns
	-------
	str
		Ready-to-embed HTML fragment.
	"""
	# 1) Pull headers (TURL stores them as a list containing one list)
	header_rows: List[List[str]] = table.get("tableHeaders", [])
	headers: List[str] = header_rows[0] if header_rows else []

	# Compose common cell style
	pad_style = f"padding:{cell_padding};" if cell_padding else ""
	align_style = f"text-align:{cell_align};" if cell_align else ""
	cell_style = f' style="{pad_style}{align_style}"' if (pad_style or align_style) else ""

	table_style = f' style="border-collapse:separate;border-spacing:{border_spacing};"' \
		if border_spacing is not None else ""

	# 2) Extract body rows
	data_rows: List[List[Dict[str, Any]]] = table.get("tableData", [])

	# 3) Assemble HTML
	parts: List[str] = []
	class_attr = f'class="{table_class}"' if table_class else ""
	parts.append(f"<table{class_attr}{table_style}>")

	if caption:
		parts.append(f"<caption>{html.escape(caption, quote=True)}</caption>")

	if headers:
		parts.append("<thead>")
		parts.append("<tr>")
		for h in headers:
			parts.append(f"<th{cell_style}>{html.escape(str(h), quote=True)}</th>")
		parts.append("</tr>")
		parts.append("</thead>")

	parts.append("<tbody>")
	for row in data_rows:
		parts.append("<tr>")
		for cell in row:
			parts.append(f"<td{cell_style}>{_cell_html(cell, wiki_base, escape)}</td>")
		parts.append("</tr>")
	parts.append("</tbody>")

	parts.append("</table>")
	return "\n".join(parts)

def table_to_markdown(turl_table_example):
	"""
	Converts a single table's data into a Markdown representation.

	Args:
		table_data (dict): A dictionary representing a single table.

	Returns:
		str: The Markdown representation of the table.
	"""

	markdown_table = ""

	# Table Caption (if available)
	#if 'tableCaption' in table_data:
	#	markdown_table += f"**{table_data['tableCaption']}**\n\n"

	# Table Headers
	if 'tableHeaders' in turl_table_example:
		headers = turl_table_example['tableHeaders'][0]  # Assuming headers in the first row
		markdown_table += "|" + " | ".join(headers) + " |\n"
		#markdown_table += "|" + "---" * len(headers) + "|\n"

	# Table Rows
	if 'tableData' in turl_table_example:
		for row in turl_table_example['tableData']:
			row_cells = [cell['text'] for cell in row]  # Extract cell text
			markdown_table += "|" + " | ".join(row_cells) + " |\n"

	return markdown_table

def linearize_table(turl_table_example, linearization:str="markdown"):
	match linearization:
		case "markdown":
			return table_to_markdown(turl_table_example)
		case "html":
			return table_to_html(turl_table_example)

def disambiguate_demeter_example(turl_example_pull:list, demeter_example:dict, src_sub_example_id:str, verbose:bool = False):
	# We didn't originally account for multiple examples pointing at the same table in TURL, this leads, in some cases, to
	# multiple examples under the same id with no way to know to which one does each demeter example belongs to
	# This is a HIGHLY UNSTABLE FUNCTION this problem should be fixed form the root at table_instruct utils example generator. Fixed
	if len(turl_example_pull) == 1:
		return turl_example_pull[0]
	demeter_entity_text = demeter_example['output'].split("[DESCRIPTION]")[0].strip()[1:]
	candidates = []
	for i, turl_example in enumerate(turl_example_pull):
		if int(src_sub_example_id) >= len(turl_example[5]):
			# The src_sub_example_id is already higher than TURL entity list, it can't be this one
			continue
		for turl_entity in turl_example[5]:
			if turl_entity[1] == demeter_entity_text:
				candidates.append(i)
	if len(set(candidates))==1:
		return turl_example_pull[candidates[0]]
	elif len(set(candidates))!=1:
		if verbose:
			print("Can't find to which TURL example corresponds this dem example")
		# return candidate with largest list
		largest = -1
		result = None
		for turl_example in turl_example_pull:
			if len(turl_example[5]) > largest:
				result = turl_example
				largest = len(turl_example[5])
		return result
	return turl_example_pull[candidates[0]]

def build_table_variant(demeter_example:dict, seed_example:dict, variant:str, html_table:str, type="html", calc_acc:bool = False, verbose:bool = False):
	"""
	:param demeter_example:
	:param idx_seed_dataset: seed dataset (the totto dataset this demeter_example belongs to) indexec by it primary id (example_id)
	:param variant: table variant we want to produce
	:param raw_path: path to the raw table to be modified
	:param out_path: path where we will save the produced table file
	:param type: format of the table
	:return:
	"""
	acc = None
	if variant == "highlighted":
		"""
		seed_examples = idx_seed_dataset[src_example_id]
		# We didn't originally account for multiple examples pointing at the same table in TURL, this leads in some cases
		# to multiple examples under the same id with no way to know to which one does each demeter example belongs to
		seed_example = disambiguate_demeter_example(seed_examples, demeter_example, src_sub_example_id, verbose=verbose)
		"""
		#seed_example = idx_seed_dataset[demeter_example['src_example_ids'][DATASET_NAME]]
		h_cells_turl = get_highlighted_cells(seed_example, task=demeter_example["task"])
		h_cells_html, highlighted_html = extract_table_cells(html_table=html_table, turl_highlighted_cells=h_cells_turl, task=demeter_example["task"], add_highlighting=True)
		if calc_acc:
			acc = 0.0 if len(h_cells_html) == 0 else len(h_cells_html) / len(h_cells_turl)
			if acc != 1.0 and verbose:
				print(f"TURL: {seed_example['example_id']} Dem: {demeter_example['demeter_table_id']}\n{h_cells_turl}\n{h_cells_html}\n")
		return acc, highlighted_html
	else:
		raise Exception(f"Variant {variant} not supported.")


def get_highlighted_cells(seed_example, task:str="col_type"):
	"""
	Gets the value of the highlighted cells
	:param seed_example:
	:param sub_example_id:
	:param task:
	:param verbose:
	:return:
	"""
	"""
	if task == "col_type":
		if sub_example_id >= len(seed_example[5]):
			if verbose:
				print(f"Sub-example id out of bounds: {seed_example[0]}_{sub_example_id}")
			return []
		return [seed_example[5][sub_example_id]]
	elif task == "ent_link":
		# In test entities are in 8, while in train/dev are in 5
		entity_idx = 5# if len(seed_example) == 8 else 8
		if sub_example_id >= len(seed_example[entity_idx]):
			if verbose:
				print(f"Sub-example id out of bounds: {seed_example[0]}_{sub_example_id}")
			return []
		return [seed_example[entity_idx][sub_example_id][1]]
	elif task == "rel_extraction":
		if sub_example_id >= len(seed_example[5]):
			if verbose:
				print(f"Sub-example id out of bounds: {seed_example[0]}_{sub_example_id}")
			return []
		first_col = seed_example[5][0]
		second_col = seed_example[5][sub_example_id+1]
		return [first_col, second_col]
	return None
	"""
	match task:
		case "col_type":
			return [seed_example["headers"][seed_example["col_to_query"]]]
		case "ent_link":
			return [seed_example["cells"][seed_example["cell_to_query"]][1]]
		case "rel_extraction":
			return [seed_example["headers"][seed_example["col_pair_to_query"][0]], seed_example["headers"][seed_example["col_pair_to_query"][1]]]
		case _:
			return None



def highlighted_cell_accuracy(predictions, ground_truth):
	"""
	Calculate the exact match accuracy between two lists of strings.

	Args:
		predictions (list): A list of predicted strings
		ground_truth (list): A list of ground truth strings

	Returns:
		float: The exact match accuracy as a value between 0.0 and 1.0

	Raises:
		ValueError: If the lists have different lengths
	"""
	# Check if the lists have the same length
	if len(predictions) != len(ground_truth):
		raise ValueError(
			f"Lists must have the same length. Got {len(predictions)} predictions and {len(ground_truth)} ground truth values.")

	# If the lists are empty, return 1.0 (perfect accuracy)
	if len(predictions) == 0:
		return 1.0

	# Count the number of exact matches
	correct_count = sum(1 for pred, truth in zip(predictions, ground_truth) if pred == truth)

	# Calculate accuracy
	accuracy = correct_count / len(predictions)

	return accuracy

def clean_fn(a):
	pattern = r'\[.+?\]'
	return re.sub(pattern, '', a.strip().replace(u'\xa0', u' ').replace(u'\u2009', u'').replace(' ', '').replace('†', '')).lower()

def extract_table_cells(html_table:str, turl_highlighted_cells:list, task, add_highlighting:bool = False):
	"""
	Load an HTML file and extract values from a table at specific row and column indexes.

	Args:
		html_file_path (str): Path to the HTML file containing the table
		cell_indexes (list): List of [row, column] indexes to extract
			Note: Indexes are 0-based (first row/column is index 0)
		:param totto_first_row: We need the frst row of the ToTTo table to see whether they added the caption as the first row or the ignored it

	Returns:
		dict: Dictionary mapping the input indexes to their corresponding cell values
	"""
	# Parse HTML using BeautifulSoup
	soup = BeautifulSoup(html_table, 'html.parser')

	# Find the first table in the document
	# You can modify this to target a specific table if needed
	table = soup.find('table')

	if not table:
		raise ValueError("No table found in the HTML file")

	# Get all rows in the table
	rows = table.find_all('tr')

	# Dictionary to store results
	h_cell_values = []

	# Limit search range base on task
	#rows = rows[1:] if task == "ent_link" else [rows[0]]
	for turl_highlighted_cell in turl_highlighted_cells:
		if task != "ent_link":
			# when there are multiple rows of columns TURL duplicates the colum name
			turl_highlighted_cell = remove_repeated_terms(turl_highlighted_cell)
		turl_highlighted_cell = clean_fn(turl_highlighted_cell)
		for i, row in enumerate(rows):
			cells = row.find_all(['td', 'th'])
			for j, cell in enumerate(cells):
				cell_value = cell.get_text(strip=True)
				cell_value = clean_fn(cell_value)
				if cell_value == turl_highlighted_cell:
					h_cell_values.append(cell.get_text(strip=True))
					if add_highlighting:
						cell['class'] = cell.get('class', []) + [H_CELL_CLASS]
					break  # Break out of the cell loop
				elif cell_value in turl_highlighted_cell:# and cell.has_attr('colspan') and int(cell['colspan']) > 1:
					colspan = int(cell['colspan']) if cell.has_attr('colspan') else 1
					new_text = turl_highlighted_cell.replace(cell_value, '')
					result = dive(rows, i+1, j, new_text, colspan-j, add_highlighting)
					if result is not None:
						if add_highlighting:
							cell['class'] = cell.get('class', []) + [H_CELL_CLASS]
						h_cell_values.append(f"{cell.get_text(strip=True)} {result}")
						break
			else:
				continue  # Continue if the inner loop wasn't broken
			break  # Inner loop was broken, break the row loop too
	# Many cells in ent_link are substrings like "BG George Skyes" in the html is "George Skyes" in TURL
	# so we run a contains pass and if we have only one match we consider it valid
	if len(h_cell_values) != len(turl_highlighted_cells) and task == "ent_link":
		for turl_highlighted_cell in turl_highlighted_cells:
			candidates = []
			clean_turl_highlighted_cell = clean_fn(turl_highlighted_cell)
			for i, row in enumerate(rows):
				cells = row.find_all(['td', 'th'])
				for j, cell in enumerate(cells):
					cell_value = cell.get_text(strip=True)
					cell_value = clean_fn(cell_value)
					if clean_turl_highlighted_cell in cell_value:
						candidates.append(cell)
			if len(candidates) == 1:
				cell = candidates[0]
				h_cell_values.append(cell.get_text(strip=True))
				if add_highlighting:
					cell['class'] = cell.get('class', []) + [H_CELL_CLASS]
			elif len(candidates) > 1:
				i, _ , sim_score = get_most_similar_str(turl_highlighted_cell, [cell.get_text(strip=True) for cell in candidates])
				if sim_score >= 0.5:
					cell = candidates[0]
					h_cell_values.append(cell.get_text(strip=True))
					if add_highlighting:
						if len(set([cell.get_text(strip=True) for cell in candidates])) == 1:
							# Both cells are equal, highlight both
							for cell in candidates:
								cell['class'] = cell.get('class', []) + [H_CELL_CLASS]
						else:
							cell['class'] = cell.get('class', []) + [H_CELL_CLASS]
	return h_cell_values, str(soup)

def dive(rows, tgt_row, tgt_col_start, text:str, colspan, add_highlighting):
	if tgt_row >= len(rows):
		return None
	row = rows[tgt_row]
	cells = row.find_all(['th'])
	# Get cells that fall under the column span of our target cell
	#cells = cells[tgt_col_start: tgt_col_start + colspan]
	for j, cell in enumerate(cells):
		cell_value = cell.get_text(strip=True)
		cell_value = clean_fn(cell_value)
		if cell_value == '':
			return None
		elif cell_value == text:
			if add_highlighting:
				cell['class'] = cell.get('class', []) + [H_CELL_CLASS]
			return cell.get_text(strip=True)
		elif cell_value in text:
			new_text = text.replace(cell_value, '')
			result = dive(rows, tgt_row+1, tgt_col_start+j, new_text, colspan-j, add_highlighting)
			if result is not None:
				if add_highlighting:
					cell['class'] = cell.get('class', []) + [H_CELL_CLASS]
				return f"{cell.get_text(strip=True)} {result}"
	return None

def remove_repeated_terms(text):
	words = text.split()
	if not words:
		return ""
	if len(set(words)) == 1:
		return words[0]

	# Try different pattern lengths
	for pattern_length in range(1, len(words) // 2 + 1):
		pattern = words[:pattern_length]

		# Check if the entire string is just repetitions of this pattern
		is_repetition = True
		for i in range(0, len(words), pattern_length):
			if i + pattern_length <= len(words) and words[i:i + pattern_length] != pattern:
				is_repetition = False
				break
			elif i + pattern_length > len(words) and words[i:] != pattern[:len(words) - i]:
				is_repetition = False
				break

		if is_repetition:
			return " ".join(pattern)

	# If no repetition found, return the original string
	return text