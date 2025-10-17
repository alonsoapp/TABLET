import glob
import json
import os

from tools.utils import markdown_table_to_html

DATASET_NAME = "TABMWP"
ROOT_PATH = "data/TABMWP"
IMG_PATH = "data/TABMWP/tables"
SPLITS_PATH = "data/TABMWP/splits.json"

FILE_NAMES = {
	"train": "problems_train.json",
	"dev": "problems_dev.json",
	"test": "problems_test.json"
}

def table_exists(table_id):
	return os.path.isfile(os.path.join(IMG_PATH, f"{table_id}.png"))


def load_image_paths(split=None):
	"""
	:param split: None = all
	:return: {table_id: path}
	"""
	table_paths = {}
	if split is not None:
		with open(SPLITS_PATH, 'r') as file:
			split_ids = json.load(file)[split]

	for file_name in glob.glob(os.path.join(IMG_PATH, fr'*.png')):
		table_id = file_name.split("/")[-1].split(".")[0]
		if split is None or int(table_id) in split_ids:
			table_paths[table_id] = file_name
	return table_paths


def get_path(split, variant):
	return os.path.join(ROOT_PATH, FILE_NAMES[split])

def table_to_markdown(example):
	md_rows = example["table"].split("\n")
	if len(md_rows) == 1:
		return example["table"]
	else:
		header_sep = [' | '.join(['-']*len(example['table_for_pd']))]
		md_table = [md_rows[0]] + header_sep + md_rows[1:]
		md_table = [f"| {row} |" for row in md_table]
		return '\n'.join(md_table)
	"""
	column_dict = example["table_for_pd"]
	# 1. Preserve original column order (Python 3.7+ dicts keep insertion order)
	cols = list(column_dict.values())

	# 2. Build header row
	header_cells = [col[0] for col in cols]
	header_line = "| " + " | ".join(header_cells) + " |"

	# 3. Build the Markdown “---” separator (one `-` per header char is overkill;
	#    three is the minimum, so use len(cell) or 3 – whichever is larger)
	separator_cells = ["-" * max(3, len(cell)) for cell in header_cells]
	separator_line = "| " + " | ".join(separator_cells) + " |"

	# 4. Determine number of data rows (after header) and build them
	row_count = max(len(col) for col in cols) - 1
	data_lines = []
	for r in range(1, row_count + 1):
		row_cells = [(col[r] if r < len(col) else "") for col in cols]
		data_lines.append("| " + " | ".join(f"{cell}" for cell in row_cells) + " |")

	# 5. Stitch it all together
	return "\n".join([header_line, separator_line, *data_lines])
	"""

def linearize_table(example, linearization:str="markdown"):
	md_table = table_to_markdown(example)
	match linearization:
		case "markdown":
			return md_table
		case "html":
			return markdown_table_to_html(md_table)