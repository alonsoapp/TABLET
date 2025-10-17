import glob
import json
import os
import pandas as pd

from tqdm import tqdm

from tools.utils import html_table_to_markdown

DATASET_NAME = "InfoTabs"
ROOT_PATH = "data/InfoTabs"
TABLE_PATH = "data/InfoTabs/tables"


FILE_NAMES = {
	"train": {
		"tsv": "infotabs_train.tsv",
		"json": "infotabs_train.jsonl",
	},
	"dev": {
		"tsv": "infotabs_dev.tsv",
		"json": "infotabs_dev.jsonl"
	},
	"test": {
		"tsv": "infotabs_test_alpha1.tsv",
		"json": "infotabs_test_all.jsonl",
	}
}

LABELS = {
	"E": 'entailed',
	"N": 'neutral',
	"C": 'refuted'
}

def get_path(split:str, mode: str="json"):
	return os.path.join(ROOT_PATH, FILE_NAMES[split][mode])

def get_table(table_id=None, file_path=None, table_format="json"):
	if table_id is None and file_path is None:
		raise Exception("Either table_id or file_path must be provided to get the table")
	elif table_id is not None:
		file_path = os.path.join(TABLE_PATH, table_format, f"{table_id}.{table_format}")
	if not os.path.isfile(file_path):
		return None
	with open(file_path, 'r') as file:
		if table_format == "json":
			table = json.load(file)
		elif table_format == "html":
			table = file.readline()
	return table

def load_all_tables(indexed:bool=False, table_format:str="json", linearization="simple"):
	result = {}
	table_format = "html" if linearization in ["markdown", "html"] else table_format
	for file_name in tqdm(glob.glob(os.path.join(TABLE_PATH, table_format, fr'*.{table_format}')), f"Loading {DATASET_NAME} tables"):
		table_id = file_name.split("/")[-1].split(".")[0]
		table = get_table(file_path=file_name, table_format=table_format)
		if linearization == "markdown":
			table = html_table_to_markdown(str_html=table)
		elif linearization == "tabins" and table_format == "json":
			table = f"| {' | '.join(table.keys())} | [SEP] | {' | '.join([', '.join(values) for values in table.values()])} |"
		result[table_id] = table
	if not indexed:
		return list(result.values())
	else:
		return result


def tsv_to_json(json_file_path:str):
	df = pd.read_csv(json_file_path.replace(".jsonl", ".tsv"), sep='\t')
	return df.to_dict(orient='records')


def linearize_table(example=None, table_id:str=None, linearization:str="markdown"):
	if example is not None:
		table_id = example["table_id"]
	table = get_table(table_id=table_id, table_format="html")
	if linearization == "html":
		return table
	elif linearization == "markdown":
		return html_table_to_markdown(str_html=table)
	else:
		raise ValueError(f"Linearization {linearization} not suported.")


def get_id_key_name():
	return "table_id"