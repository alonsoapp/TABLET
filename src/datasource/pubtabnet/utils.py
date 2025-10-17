import glob
import json
import os

import six
from tqdm import tqdm

from tools.utils import html_table_to_markdown

DATASET_NAME = "PubTabNet"

ROOT_PATH = "data/PubTabNet"

FILE_NAMES = {
	"raw":"PubTabNet_2.0.0.jsonl",
	"train":"train.jsonl",
	"test":"val.jsonl",
}

FILE_SIZES = {
	"raw":509892,
	"train":500777,
	"test":9115,
}

IMG_PATHS = {
	"train":f"{ROOT_PATH}/imgs/train/",
	"test":f"{ROOT_PATH}/imgs/val/",
}

def get_path(split:str, variant:str=None):
	split = "test" if split == "dev" else split # PubTabNet doesn't have dev, we refer dev as test like in DocSTruc4M
	return os.path.join(ROOT_PATH, FILE_NAMES[split])

def get_id_key_name(variant:str ="data"):
	variant = variant or "data"
	if variant == "data":
		return "orig_idx"
	elif variant == "tables":
		return "imgid"

def split_dataset(split:str):
	requested_dataset = []
	raw_path = get_path(split="raw")
	with open(os.path.join(ROOT_PATH, FILE_NAMES["train"]), 'a') as out_train:
		with open(os.path.join(ROOT_PATH, FILE_NAMES["test"]), 'a') as out_test:
			with open(raw_path, "r", encoding="utf-8") as f:
				for i, line in tqdm(enumerate(f), total=FILE_SIZES["raw"]):
					line = six.ensure_text(line, "utf-8")
					example = json.loads(line)
					example["orig_idx"] = str(i)
					if example["split"] == "train":
						json.dump(example, out_train, ensure_ascii=False)
						out_train.write('\n')
					elif example["split"] == "val":
						json.dump(example, out_test, ensure_ascii=False)
						out_test.write('\n')
					if example["split"] == split:
						requested_dataset.append(example)
	return requested_dataset

def load_image_paths(split=None):
	splits = list(IMG_PATHS.keys()) if split is None else [split]
	found = {}
	not_found = {}
	for split in splits:
		file_paths = {tab_path.split('/')[-1]: tab_path for tab_path in glob.glob(os.path.join(IMG_PATHS[split], "*"))}
		with open(get_path(split), "r", encoding="utf-8") as f:
			for line in tqdm(f):
				line = six.ensure_text(line, "utf-8")
				example = json.loads(line)
				if example["filename"] in file_paths:
					# Only paths we know exist
					found[example["imgid"]] = file_paths[example["filename"]]
				else:
					not_found[example["imgid"]] = file_paths[example["filename"]]
	return found
	#return {example["imgid"]: file_paths[SPLITS_TRANSLATION[example["split"]]] for example in found}

def extract_text(tokens, clean_cell:bool = True):
	if clean_cell:
		return ''.join(token for token in tokens if token not in {"<b>", "</b>"})
	else:
		return ''.join(tokens)

def table_to_htm(raw_table, clean_cell:bool=True):
	cells = [extract_text(cell["tokens"], clean_cell=clean_cell) for cell in raw_table["cells"]]
	counter = 0
	html_text = ""
	for token in raw_table["structure"]["tokens"]:
		if token in {"<td>", "<th>", ">"}:
			html_text += f"{token}{cells[counter]}"
			counter +=1
		else:
			html_text += token

	return f"<table>{html_text}</table>"


def linearize_table_markdown(example):
	raw_table = example["html"]
	html_txt = table_to_htm(raw_table)
	return html_table_to_markdown(str_html=html_txt, add_header_sep=True)

def linearize_table(example, linearization:str="markdown"):
	"""
	hitab_table_example is a manifest example {'id': table_id}, See gen_table_manifest()
	:param hitab_table_example:
	:param linearization:
	:return:
	"""
	match linearization:
		case "markdown":
			raise linearize_table_markdown(example)
		case "html":
			return table_to_htm(example["html"], clean_cell=False)