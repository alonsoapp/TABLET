import json
import os

from tqdm import tqdm

from tools.utils import linearize_lists_to_markdown, lists_to_html

DATASET_NAME = "HybridQA"
ROOT_PATH = "data/HybridQA"
ORIGINAL_DATASET_PATH = f"{ROOT_PATH}"
TABLE_PATH = f"{ROOT_PATH}/tables_tok"
CONTEXT_PATH = f"{ROOT_PATH}/request_tok"
MAX_ROWS = 21
MAX_COLS = 6

FILE_NAMES = {
	"train": {
		"released_data": "released_data/train.json",
		"preprocessed_data": "preprocessed_data/stage3_training_data.json",
	},
	"dev": {
		"released_data": "released_data/dev.json",
		"preprocessed_data": "preprocessed_data/stage3_dev_data.json",
	},
	"test": {
		"released_data": "released_data/test.json",
		"preprocessed_data": "preprocessed_data/test_step2.json",
		"answers": "released_data/test_answers.json",
	},
}

def get_path(split: str, variant: str = None):
	if variant is None:
		variant = "released_data"
	return os.path.join(ORIGINAL_DATASET_PATH, FILE_NAMES[split][variant])

def get_id_key_name(variant:str=None):
	variant = "tables" if variant is None else variant
	return "table_id" if variant == "tables" else "question_id"

def load_table_tok(table_id:str, resource_dir:str=TABLE_PATH):
	table_path = os.path.join(resource_dir, f"{table_id}.json")
	if not os.path.isfile(table_path):
		table_path = os.path.join(resource_dir, f"{table_id.lower()}.json")
	with open(table_path) as f:
		return json.load(f)

def load_table(table_id:str, table_format:str="list"):
	table_tok = load_table_tok(table_id)
	if table_format == "tok":
		return table_tok
	row_list = [[item[0] for item in table_tok["header"]]]
	for row in table_tok["data"]:
		row_list.extend([[item[0] for item in row]])
	if table_format == "markdown":
		return linearize_lists_to_markdown(row_list)
	elif table_format == "html":
		return lists_to_html(row_list)
	return row_list

def load_context(table_id:str):
	return load_table_tok(table_id, resource_dir=CONTEXT_PATH)

def load_all_tables(indexed:bool=False, linearized:bool=False, table_format:str="simple"):
	directory = os.fsencode(TABLE_PATH)
	tables = {} if indexed else []
	for file in tqdm(os.listdir(directory), "Loading all HybridQA tables"):
		filename = os.fsdecode(file)
		if filename.endswith(".json"):
			table_id = filename.replace('.json','')
			table = load_table(table_id, table_format)
			if linearized:
				if table_format == "simple":
					table = ' [SEP] '.join([' | '.join([cell for cell in row]) for row in table])
			if indexed:
				tables[table_id] = table
			else:
				tables.append(table)
	return tables

def linearize_table(example, linearization:str="markdown"):
	return load_table(example["table_id"], table_format=linearization)