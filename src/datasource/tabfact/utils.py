import json
import os
import csv
from itertools import zip_longest
import urllib.parse

from tqdm import tqdm

from tools.utils import linearize_lists_to_markdown, lists_to_html

DATASET_NAME = "TabFact"
ROOT_PATH = "data/TabFact"
CSV_PATH = f"{ROOT_PATH}/all_csv"
NON_EXISTENT_TABLE_IDS_PATH = f"{ROOT_PATH}/non_existent_table_ids.json"

FILE_NAMES = {
	"tables": "table_to_page.json",
	"train": "train_examples.json",
	"dev": "val_examples.json",
	"test": "test_examples.json",
}

def get_path(split: str, variant: str = None):
	return os.path.join(ROOT_PATH, FILE_NAMES[split])

def get_id_key_name():
	return "id"


def load_table_to_page():
	non_existent_table_ids = []
	with open(os.path.join(NON_EXISTENT_TABLE_IDS_PATH)) as f:
		non_existent_table_ids = json.load(f)
	non_existent_table_ids = set(non_existent_table_ids)
	with open(os.path.join(ROOT_PATH, FILE_NAMES["tables"])) as f:
		json_raw = json.load(f)
		return [{"table_id":key, "table_title":title_from_url(value[1]) if value[1]!='' else value[0], "page_wikipedia_url":value[1]} for key,value in json_raw.items() if key not in non_existent_table_ids]


def load_table(table_id:str):
	"""
	Reads the csv as a list of lists [['6', '5', '7'], ['2', '2'], ['4']]
	:param table_id:
	:return:
	"""
	with open(os.path.join(CSV_PATH, table_id)) as csvfile:
		rows = csv.reader(csvfile, delimiter='#')
		res = list(zip_longest(*rows))
		res = list(map(list, zip(*res)))
		return [list(filter(None.__ne__, l)) for l in res]


def load_all_tables(indexed:bool=False, linearized:bool=False, linearization:str="simple"):
	directory = os.fsencode(CSV_PATH)
	tables = {} if indexed else []
	for file in tqdm(os.listdir(directory), "Loading all TabFact tables"):
		filename = os.fsdecode(file)
		if filename.endswith(".csv"):
			table = load_table(filename)
			if linearized:
				if linearization == "markdown":
					table = linearize_lists_to_markdown(table)
				elif linearization == "html":
					table = lists_to_html(table)
				else:
					table = ' [SEP] '.join([' | '.join([cell for cell in row]) for row in table])
			if indexed:
				tables[filename] = table
			else:
				tables.append(table)
	return tables

def title_from_url(url:str):
	# 'https://en.wikipedia.org/wiki/Ghost_Whisperer_%28season_3%29'
	decoded_url = urllib.parse.unquote(url)
	parsed_url = urllib.parse.urlparse(decoded_url)
	return parsed_url.path.replace('/wiki/', '').replace('_', ' ')