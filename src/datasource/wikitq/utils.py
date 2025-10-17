import csv
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from datasource.docstruct4m import utils as docstruct_utils
import re
import urllib.parse

from tools.utils import linearize_lists_to_markdown, markdown_table_to_html

DATASET_NAME = "WikiTableQuestions"

ROOT_PATH = "data/WikiTableQuestions"

FILE_NAMES = {
	"train": "data/training.tsv",
	"metadata": "misc/table-metadata.tsv",
	"dev": "data/pristine-seen-tables.tsv",
	"test": "data/pristine-unseen-tables.tsv",
}

def get_path(split: str, variant:str=None):
	return os.path.join(ROOT_PATH, FILE_NAMES[split])

def reformat_table_id(table_id:str, id_format:str = DATASET_NAME):
	if id_format is docstruct_utils.DATASET_NAME:
		# csv_204-csv_590_page0 -> csv/204-csv/590.csv
		pattern = r"csv_(\d{3})-csv_(\d{1,3})_page.*"
		result = re.search(pattern, table_id)
		if result is None:
			raise Exception(f"Id doesn't match the pattern: '{table_id}'")
		return f"csv/{result.group(1)}-csv/{result.group(2)}.csv"
	elif id_format is DATASET_NAME:
		return table_id

def load_dataset(path):
	data = []
	with open(path, 'r') as f:
		# Skip the header row
		next(f)
		for line in f:
			# Split the line by tabs
			fields = line.strip().split('\t')
			# Create a dictionary from the fields
			row = {
				'id': fields[0],
				'utterance': fields[1],
				'context': fields[2],
				'targetValue': fields[3]
			}
			data.append(row)
	return data

def get_table(table_id:str, id_format:str = DATASET_NAME, add_url:bool=False):
	# csv/204-csv/590.csv
	result = {}
	table_id = reformat_table_id(table_id, id_format)
	table_path = os.path.join(ROOT_PATH, table_id)
	# TODO some tables have a heterogeneous format (we don't need the tables now but this should be fixed when we do)
	#result["table"] = pd.read_csv(table_path)
	result["contextId"] = table_id
	# Get metadata
	metadata_df = pd.read_csv(os.path.join(ROOT_PATH, FILE_NAMES["metadata"]), sep='\t', header=0)
	metadata_df = metadata_df.set_index('contextId')
	metadata = metadata_df.loc[table_id]
	metadata = metadata.replace({np.nan: ""})
	for col_name in metadata_df.columns:
		result[col_name] = metadata[col_name]
	if add_url:
		table_path_html = table_path.replace("csv", "page").replace(".page", ".html")
		with open(table_path_html) as f:
			first_line = f.readline().strip('\n')
			decoded_url = urllib.parse.unquote(first_line.split(" ")[1])
			parsed_url = urllib.parse.urlparse(decoded_url)
			query_params = urllib.parse.parse_qs(parsed_url.query)
			base_url = f"{parsed_url.scheme}://{parsed_url.netloc}{parsed_url.path}"
			url = f"{base_url}?curid={query_params['curid'][0]}"
			result["page_wikipedia_url"] = url
			result["oldid"] = query_params['oldid'][0]
	return result

def get_all_tables(wikitq_dataset, add_url:bool=False):
	all_tables = []
	for example in tqdm(wikitq_dataset, desc="Loading all WikiTableQuestions tables"):
		all_tables.append({"id":example['context'], "table": get_table(example['context'], add_url=add_url)})
	return all_tables

def get_id_key_name():
	return "id"

def table_to_markdown(table_data, add_header_sep=True):
	"""
	Converts a WikiTableQuestions table (including header) into Markdown format.

	Args:
		table_data (list): A list of rows from the TSV file.

	Returns:
		str: The Markdown-formatted table.
	"""
	markdown_table = linearize_lists_to_markdown(table_data, add_header_sep=add_header_sep)

	# Handle special WikiTableQuestions encoding
	markdown_table = re.sub(r"\\n", "<br>", markdown_table)  # Newlines
	#markdown_table = re.sub(r"\\\\", "\\", markdown_table)  # Escaped backslashes
	markdown_table = re.sub(r"\\p", "|", markdown_table)  # Escaped pipes

	return markdown_table


def linearize_table(example, linearization="markdown"):
	table_path = os.path.join(ROOT_PATH, example["context"])
	with open(table_path, 'r') as csvfile:
		reader = csv.reader(csvfile)
		all_rows = list(reader)
		markdown_table = table_to_markdown(all_rows, add_header_sep=True)
		if linearization == "html":
			return markdown_table_to_html(markdown_table)
		else:
			return markdown_table