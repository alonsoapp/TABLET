import glob
import json
import os
import html
from pathlib import Path

from datasource.utils import NpEncoder

DATASET_NAME = "HiTab"
ROOT_PATH = "data/HiTab"
TABLES_PATH = f"{ROOT_PATH}/tables/raw"
TABLE_MANIFEST_PATH = f"{ROOT_PATH}/tables/manifest.jsonl"
IMG_PATH = f"{ROOT_PATH}/tables/img"

FILE_NAMES = {
	"train": {
		"data": "train_samples.jsonl",
	},
	"dev": {
		"data": "dev_samples.jsonl",
	},
	"test": {
		"data": "test_samples.jsonl",
	}
}


SEED_DATASET_NAMES = {
	"totto": "ToTTo",
	"nsf": "NSF",
	"statcan": "StatCan"
}

HITAB_TOTTO_MANUAL_EQUIVALENCES = {
	'none':'',
	'serbian sandzak':'serbian sandžak',
	'total overall percentage of weight loss': 'total overall percentage of weight loss (biggest loser on campus)',
	'consonant and i-stem adjectives': 'consonant and ī-stem adjectives'
}

def get_path(split: str, variant:str = None, table_manifest_path=TABLE_MANIFEST_PATH):
	variant = variant or "data"
	if variant == "tables":
		return table_manifest_path
	else:
		return os.path.join(ROOT_PATH, FILE_NAMES[split][variant])

def get_id_key_name():
	return "id"

def gen_table_manifest(tables_path=TABLES_PATH, table_manifest_path=TABLE_MANIFEST_PATH):
	# Create the directories if they do not exist
	manifest_path = table_manifest_path
	with open(manifest_path, 'w', encoding='utf8') as outfile:
		table_paths = load_table_paths(tables_path=tables_path)
		id_key = get_id_key_name()
		for table_id, _ in table_paths.items():
			json.dump({id_key: table_id}, outfile, ensure_ascii=False, cls=NpEncoder)
			outfile.write('\n')

def load_table(table_id:str, seed_dataset:str=DATASET_NAME, tables_path=TABLES_PATH):
	tables_path = tables_path
	with open(os.path.join(tables_path, f"{table_id}.json")) as f:
		return json.load(f)


def load_table_paths(tables_path= TABLES_PATH):
	return {tab_path.split('/')[-1].replace('.json', ''): tab_path for tab_path in glob.glob(os.path.join(tables_path, "*"))}

def load_image_paths(img_path=IMG_PATH):
	return {f.split(".")[0]: os.path.join(img_path, f) for f in os.listdir(img_path) if os.path.isfile(os.path.join(img_path, f))}

"""
def load_table_html(table_id):
	table = load_table(table_id)
	tmp = generate_html_table(table)
	return tmp

def load_table_htmls(dataset_name):
	result = {}
	table_paths = load_table_paths(dataset_name)
	for table_id, table_path in table_paths.items():
		result[table_id] = load_table_html(table_id)
	return result
"""

"""
def generate_html_table(hi_tab_table):
	title = hi_tab_table['title']
	texts = hi_tab_table['texts']
	merged_regions = hi_tab_table['merged_regions']
	top_header_rows_num = hi_tab_table['top_header_rows_num']
	left_header_columns_num = hi_tab_table['left_header_columns_num']

	# Start HTML table
	#html_code = f'<table border="1"><caption>{html.escape(title)}</caption>'
	html_code = f'<table>'

	# Function to check if a cell is merged
	def is_merged(row, col):
		for region in merged_regions:
			if (region['first_row'] <= row <= region['last_row'] and
					region['first_column'] <= col <= region['last_column']):
				return region
		return None

	# Generate HTML table rows
	num_rows = len(texts)
	num_columns = len(texts[0]) if num_rows > 0 else 0

	for row in range(num_rows):
		html_code += '<tr>'
		for col in range(num_columns):
			region = is_merged(row, col)
			if region:
				# Only start a new cell if it's the top-left corner of the merged region
				if row == region['first_row'] and col == region['first_column']:
					row_span = region['last_row'] - region['first_row'] + 1
					col_span = region['last_column'] - region['first_column'] + 1
					cell_data = html.escape(texts[row][col])
					html_code += f'<td rowspan="{row_span}" colspan="{col_span}">{cell_data}</td>'
			else:
				# Add cell only if it's not covered by any merged region
				if not any((region['first_row'] <= row <= region['last_row'] and
							region['first_column'] <= col <= region['last_column'])
						   for region in merged_regions):
					cell_data = html.escape(texts[row][col])
					html_code += f'<td>{cell_data}</td>'
		html_code += '</tr>'

	html_code += '</table>'
	return html_code
"""

"""
def generate_html_table(hi_tab_table):
	import html
	title = hi_tab_table['title']
	texts = hi_tab_table['texts']
	merged_regions = hi_tab_table['merged_regions']
	top_header_rows_num = hi_tab_table['top_header_rows_num']
	left_header_columns_num = hi_tab_table['left_header_columns_num']

	# Start HTML table with the title
	html_code = f'<table>'

	# Function to check if a cell is merged
	def is_merged(row, col):
		for region in merged_regions:
			if (region['first_row'] <= row <= region['last_row'] and
					region['first_column'] <= col <= region['last_column']):
				return region
		return None

	# Generate HTML table rows
	num_rows = len(texts)
	num_columns = len(texts[0]) if num_rows > 0 else 0

	for row in range(num_rows):
		html_code += '<tr>'
		for col in range(num_columns):
			region = is_merged(row, col)
			if region:
				# Only start a new cell if it's the top-left corner of the merged region
				if row == region['first_row'] and col == region['first_column']:
					row_span = region['last_row'] - region['first_row'] + 1
					col_span = region['last_column'] - region['first_column'] + 1
					cell_data = html.escape(texts[row][col])
					cell_type = 'th' if (row < top_header_rows_num or col < left_header_columns_num) else 'td'
					html_code += f'<{cell_type} rowspan="{row_span}" colspan="{col_span}">{cell_data}</{cell_type}>'
			else:
				# Add cell only if it's not covered by any merged region
				if not any((region['first_row'] <= row <= region['last_row'] and
							region['first_column'] <= col <= region['last_column'])
						   for region in merged_regions):
					cell_data = html.escape(texts[row][col])
					cell_type = 'th' if (row < top_header_rows_num or col < left_header_columns_num) else 'td'
					html_code += f'<{cell_type}>{cell_data}</{cell_type}>'
		html_code += '</tr>'

	html_code += '</table>'
	return html_code
"""

def table_to_html(path: str | Path,
				  cell_padding: str = "6px 10px",
				  border_spacing: str = "0",
				  cell_align: str = "center") -> str:
	"""
	Convert a HiTab JSON file to an HTML <table> string.

	Parameters
	----------
	path : str | pathlib.Path
		File system path pointing to a HiTab-style JSON file.

	Returns
	-------
	str
		A complete HTML table (including <table> tags; no CSS).
	"""
	path = Path(path)
	data = json.loads(path.read_text(encoding="utf-8"))

	texts = data["texts"]
	n_rows = len(texts)
	n_cols = max(len(r) for r in texts)

	# Compose common cell style
	pad_style = f"padding:{cell_padding};" if cell_padding else ""
	align_style = f"text-align:{cell_align};" if cell_align else ""
	cell_style = f' style="{pad_style}{align_style}"' if (pad_style or align_style) else ""

	table_style = f' style="border-collapse:separate;border-spacing:{border_spacing};"' \
		if border_spacing is not None else ""

	# --- build merge bookkeeping ------------------------------------------
	merged = {}          # (row, col) -> (rowspan, colspan)
	skip_cells = set()   # all coordinates hidden by a merge
	for region in data.get("merged_regions", []):
		r1, r2 = region["first_row"], region["last_row"]
		c1, c2 = region["first_column"], region["last_column"]
		merged[(r1, c1)] = (r2 - r1 + 1, c2 - c1 + 1)
		skip_cells.update(
			(r, c) for r in range(r1, r2 + 1)
					for c in range(c1, c2 + 1)
					if (r, c) != (r1, c1)
		)

	top_header_rows  = data.get("top_header_rows_num", 0)
	left_header_cols = data.get("left_header_columns_num", 0)

	# Naive bug fix for bug where most top headers cover one extra row
	if top_header_rows > 1:
		top_header_rows -= 1

	# --- emit HTML ---------------------------------------------------------
	out = []
	out.append(f"<table {table_style}>")

	# optional caption
	#if "title" in data and data["title"]:
	#	out.append(f"  <caption>{html.escape(data['title'])}</caption>")

	for r in range(n_rows):
		out.append("  <tr>")
		row = texts[r]
		for c in range(n_cols):
			if (r, c) in skip_cells:
				continue

			cell_text = row[c] if c < len(row) else ""
			tag = "th" if (r < top_header_rows or c < left_header_cols) else "td"

			attrs = []
			if (r, c) in merged:
				rowspan, colspan = merged[(r, c)]
				if rowspan > 1:
					attrs.append(f'rowspan="{rowspan}"')
				if colspan > 1:
					attrs.append(f'colspan="{colspan}"')
			attr_str = (" " + " ".join(attrs)) if attrs else ""

			out.append(
				f"    <{tag}{attr_str}{cell_style}>{html.escape(str(cell_text))}</{tag}>"
			)
		out.append("  </tr>")
	out.append("</table>")

	return "\n".join(out)

def linearize_table(hitab_table_example, linearization:str="markdown", tables_path=TABLES_PATH):
	"""
	hitab_table_example is a manifest example {'id': table_id}, See gen_table_manifest()
	:param hitab_table_example:
	:param linearization:
	:return:
	"""
	match linearization:
		case "markdown":
			raise ValueError(f"Makrdown linearization not supported in {DATASET_NAME}")
		case "html":
			return table_to_html(os.path.join(tables_path, f"{hitab_table_example['id']}.json"))