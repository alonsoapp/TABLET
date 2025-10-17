import glob
import json
import os

from datasource.utils import NpEncoder
from tools.utils import linearize_lists_to_markdown, markdown_table_to_html, lists_to_html

DATASET_NAME = "TAT-QA"
ROOT_PATH = "data/TAT-QA"
TABLE_MANIFEST_PATH = f"{ROOT_PATH}/tables/manifest.jsonl"
IMG_PATH = f"{ROOT_PATH}/tables/img" # Path to the images we render

FILE_NAMES = {
	"train": {
		"raw":"dataset_raw/tatqa_dataset_train.json",
		"tagop":"dataset_tagop/tatqa_dataset_train.json",
		"tables": "ordered_by_table/tatqa_dataset_train.jsonl"
	},
	"dev": {
		"raw": "dataset_raw/tatqa_dataset_dev.json",
		"tagop": "dataset_tagop/tatqa_dataset_dev.json",
		"tables": "ordered_by_table/tatqa_dataset_dev.jsonl"
	},
	"test": {
		"raw":"dataset_raw/tatqa_dataset_test_gold.json", # MMTab test set is actually TAT-QA dev set, it would be beneficial to turn tatqa_dataset_test_gold.json (now that it has been released) into our test set and move MMTab "test" set to dev
		"tagop":"",
		"tables": "ordered_by_table/tatqa_dataset_test_gold.jsonl"
	}
}

def get_path(split: str, variant=None):
	variant = variant or "raw"
	return os.path.join(ROOT_PATH, FILE_NAMES[split][variant])

def get_id_key_name():
	# TAT-QA has the table uid deep in two levels [{"table":{"uid"
	return "uid" # Onlu works for tables

def load_image_paths():
	return {f.split(".")[0]: os.path.join(IMG_PATH, f) for f in os.listdir(IMG_PATH) if os.path.isfile(os.path.join(IMG_PATH, f))}

"""
def load_table(table, out_format:str="raw"):
	""
	We expect the table as it is in the dataset
	tatqa_idx['c4b92833-5c85-4bf4-b493-bc7741d759df'][0]["table"]["table"]
	:param table:
	:param out_format:
	:return:
	""
	match out_format:
		case "markdown":
			return linearize_lists_to_markdown(table, add_header_sep=True)
		case "html":
			return lists_to_html(table, header=True)
		case _:
			return table
"""

def linearize_table(example, linearization:str="markdown"):
	"""
	example is a TAT-QA example
	:param hitab_table_example:
	:param linearization:
	:return:
	"""
	table = example["table"]["table"]
	match linearization:
		case "markdown":
			return linearize_lists_to_markdown(table, add_header_sep=True)
		case "html":
			return lists_to_html(table, header=True)

def clean_and_guess_scale(pred:str):
	scales = {"%":"percent", "percent":"percent", "thousand":"thousand", "million":"million", "billion":"billion"}
	pred = str(pred).split("=")[-1].strip()
	for keyword, scale in scales.items():
		if keyword in pred:
			return (pred.replace(keyword, ''), scale)
	return (pred, '')

def clean_ref(pair:tuple[str, str]):
	if len(pair) == 1:
		# MMTab doesn't ask for scale so we consider all scales ''
		return ([str(e) for e in pair[0]] if isinstance(pair[0], list) else pair[0] , '')
	elif isinstance(pair[0], list) and len(pair[0]) == 1:
		clean_scaled = clean_and_guess_scale(pair[0][0])
		return (clean_scaled[0], pair[1] if pair[1] != "" else clean_scaled[1])
	elif isinstance(pair[0], list):
		return ([str(e) for e in pair[0]], pair[1])
	else:
		return (str(pair[0]), str(pair[1]))