import os
import re

from bs4 import BeautifulSoup

from datasource.totto.utils import extract_table_cells, highlighted_cell_accuracy
from tools.image_engine import H_CELL_CLASS

DATASET_NAME= "FeTaQA"
ROOT_PATH = "data/FeTaQA"

FILE_NAMES = {
	"train": {
		"data": "fetaQA-v1_train.jsonl",
	},
	"dev": {
		"data": "fetaQA-v1_dev.jsonl",
	},
	"test": {
		"data": "fetaQA-v1_test.jsonl",
	}
}

def get_path(split: str, variant: str = None):
	if variant is None:
		variant = "data"
	return os.path.join(ROOT_PATH, FILE_NAMES[split][variant])

def get_id_key_name(variant: str = None):
	return "feta_id"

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
		#seed_example = idx_seed_dataset[demeter_example["src_example_ids"][DATASET_NAME]]
		h_cells_totto = get_highlighted_cells(seed_example)
		h_cells_html, highlighted_html = extract_table_cells(html_table, seed_example['highlighted_cell_ids'], seed_example['table_array'][0], add_highlighting=True)
		if calc_acc:
			pattern = r'\[.+?\]'
			h_cells_totto = [re.sub(pattern, '', h_cell_totto.replace(u'\xa0', u' ').replace(' ', '').replace('†', '')) for h_cell_totto in h_cells_totto]
			h_cells_html = [re.sub(pattern, '', h_cell_html.replace(u'\xa0', u' ').replace(' ', '').replace('†', '')) for h_cell_html in h_cells_html.values()]

			acc = highlighted_cell_accuracy(h_cells_totto, h_cells_html)
			if acc != 1.0 and verbose:
				print(f"FeTaQA: {seed_example['feta_id']} Dem: {demeter_example['demeter_table_id']}\n{h_cells_totto}\n{h_cells_html}\n")
		return acc, highlighted_html
	else:
		raise Exception(f"Variant {variant} not supported.")

def get_highlighted_cells(example):
	"""
	Gets the value of the cells highlighted
	:param example:
	:return:
	"""
	values = []
	highlighted_cells = example['highlighted_cell_ids']
	table = example['table_array']
	for h_cell in highlighted_cells:
		values.append(table[h_cell[0]][h_cell[1]])
	return values
