import csv
import hashlib
import json
import os.path
import shutil
from pathlib import Path
import re
from typing import Dict

from PIL import Image
from matplotlib import pyplot as plt

from tqdm import tqdm
from transformers import AutoTokenizer

from datasource.demeter.resource_dao import get_db, get_key
from datasource.demeter.templates.template_factory import generate_random_template
from datasource.utils import load_jsonl, save_jsonl, save_json, load_json
from tools.paths import MANIFEST_PATH, CACHE_PATH
from tools.utils import find_index
from tools.visual_complexity_analysis import plot_distribution

DATASET_NAME = "TABLET-Bench"

ROOT_PATH = "data/TABLET_Bench"

FILE_NAMES = {
	"test": "tabletbench_test.jsonl",
}

CATEGORIES_V1 = {
	"C1": "Lookup",
	"C2": "Visual Recognition",
	"C3": "Table Layout",
	"C4": "Numerical",
	"C5": "Multi-Hop",
	"C6": "Boolean",
	"C7": "Visual-Semantic",
	"C8": "Temporal",
}

CATEGORIES = {
	"V1":   "Img Attr",
	"V2":   "Formatting",
	"S1":   "Structural / Positional Reasoning",
	"R1":   "Numerical & Agg.",
	"R2a":  "Single-Hop",
	"R2b":  "Multi-Hop",
	"B1":   "Mult. Choice",
}

def get_path(split: str, variant:str=None):
	return os.path.join(ROOT_PATH, FILE_NAMES[split])

def get_id_key_name():
	return "example_id"

def get_image_size(path):
	with Image.open(path) as img:
		width, height = img.size
	return width, height

def _get_metadata(parent_metadata, example):
	metadata = {}
	for key, value in parent_metadata.items():
		if isinstance(value, dict) and {'idx', 'in'} <= value.keys():
			str_src = example[value['in']]
			idx = value['idx']
			if all(isinstance(i, int) for i in idx):
				metadata[key] = str_src[idx[0]:idx[1]]
			elif all(isinstance(i, list) for i in idx):
				metadata[key] = [str_src[idx_n[0]:idx_n[1]] for idx_n in idx]
		elif isinstance(value, dict):
			metadata[key] = _get_metadata(value, example)
		else:
			metadata[key] = value
	return metadata

def get_metadata(example) -> Dict:
	"""
	COPIED FORM api.py to avoid circular import
	Transform metadata indexes (found in the released examples of TABLET) into values
	:param example: TABLET dataset example
	:return:
	"""
	ex_metadata = example["metadata"]
	if isinstance(ex_metadata, str):
		ex_metadata = json.loads(ex_metadata)
	return _get_metadata(ex_metadata, example)

def calc_tok_len(force_run:bool=False, base_model:str = "Qwen/Qwen2.5-VL-7B-Instruct"):
	cache_file_path = os.path.join(CACHE_PATH, f"{DATASET_NAME.lower()}_test_tokens.json")
	results = load_json(cache_file_path) if not force_run and os.path.isfile(cache_file_path) else None
	if results is not None:
		return results
	else:
		results = {}
	# Load the tokenizer
	tokenizer = AutoTokenizer.from_pretrained(base_model)
	dataset = load_jsonl(get_path("test"))
	for idx, example in tqdm(enumerate(dataset)):
		example_id = example["example_id"]
		results[example_id] = {
			"question": len(tokenizer(get_metadata(example)["question"], padding=False)["input_ids"]),
			"answer": len(tokenizer(get_metadata(example)["answer"], padding=False)["input_ids"])
		}
	save_json(cache_file_path, results)
	return results

def token_len_stats(force_run:bool=False, base_model:str = "Qwen/Qwen2.5-VL-7B-Instruct"):
	tokens = calc_tok_len(force_run, base_model)
	fig, axes = plt.subplots(1, 2, figsize=(5 * 2, 5 * 1))
	axes = axes.flatten() if 2 > 1 else [axes]
	plot_distribution(axes[0], [ex["question"] for ex in tokens.values()], title="Question", num_bins=10, log_scale=False)
	plot_distribution(axes[1], [ex["answer"] for ex in tokens.values()], title="Answer", num_bins=10, log_scale=False)
	plt.show()

# IDs of examples that are solvable with no visual info (in the blind test)
SKIP_IDS = ['844ca9b9b5c4f3d73967cd7a9d313a57', '63a57f35cdfccd106d074ca55c21eb69',
			 '9b922c3d9d45379c1427a017f6ce2777', '41e4e92c60ebc480d32416f2c9d06e5e',
			 'f85b51154be95cd00e8f11db1c2d8547', 'f9a7a2e149ccca38a013d3c87fb5955b',
			 'a27d1a6bab5f9c9f6ba2b2eee5be935e', 'e20b737ad21bbf1ebd8fca48effc5888',
			 '616681f098b4171b0f215abc9a6bad64', '84a44670d7cea80234cb56f94ebdf64f',
			 '5f8195411e7e01282c93e55fa0e7f498', '2740154b934c5c5ea3274b4c503af691',
			 'a984bc0817ba717e4e3274adef663274', '5944ed09de4f634af75c87f8b715285f',
			 'b73b2b1716ee43e7910037f7fd3ac6af', 'bab6ca42ff28ef28c9a9e9a6898e2521',
			 'c6e59d10e6681a8f80a5bec4796df32d', '34ec981dfffd86332c88b8147cb4fbe1',
			 'a73fd444140e90790c3280be953b77a1', '227d458bbe4ba6f05ae91c91c35d9b5a',
			 'ae1efb872335b6d1e2d8c3c47b72f5ba', '6301ba380c09c2bb5cee0d42cca0691a',
			'177bd144427d25e11a2d69539366f3fc', '4f2d5c8fcec93c706da230863268d1cc',
			'bf38fa7752997e1c9d6baec23d120fcf', '6bcfb333a024ee4a68c747a25b62da09',
			'391fd635b47a0de4f0a0e1b1f2bc39a4', 'e6271c30cb88c1b59d9ebd113b4f6474',
			'f7ad47146b2cce4eeb84e50baf17a666', 'a7cfd720f09a9b588ed6a988b2c6941e',
			'385d8fe6805cc1b7ecdaf9eb71adf896', '5d3fe6b8dfe8042c8701ecc62cfa82b7',
			'ca73c8a2c07ce2c944d98570e801641c', '57bbeeafb37cb3f04a0cdfae61110461',
			'8061d5237f3b52e5f68a3c955ea29701', '4efe34d7b2b755fcbe8d2cffaffeb14d',
			'39a821f564ea7839e3370234c9d6818e', '787bbb96db2942ab5f841542b48a4f67',
			'ac9b5b01995a99cc28172a2f195ba2f1', '4387af67488021603e85535be60b5c66',
			'96743ef7eb03181ac9a7cae97fe39361', 'a9403f67bd29cdd5499440daa1257715',
			'4085c2b8b0872d51e9905a8ff41ba684', '43d66bdfc80a0bbbf2517f718cf4dcdc',
			'558207b4d96a7f10ef60a095e124472a', '413453cb45daba3ceb613ea4dab6db37',
			'a771d58d2b34b55e5a8fdaa4adcad263', 'cf95e9328a591a05b90e8e116e3dfb60',
			'2a33b23221db886a355b1e14ac9e0e27', '94e2fbae4e2752ffd48830396c890be6',
			'7646c172a4557661903c3d6ae99917f9', 'eb21cadff48083dc522020fec68b1277',
			'7d88c30defe7184a38fe67090fb58356', '8ef005c7e54998f7fa7805b995091cf1',
			'be3a38f2d179939873429fd7450e292b', 'a86223b6048276612cbedc170fc30c4f',
			'f27bf98e42721debe27e86260ee3e859', '12d3b67164d81e1a89b1d05f133e042a',
			'a6e1ad1c7e631411c0b19e413687b2d5', '0d08e46d34bb22d03ef3f13b8cdecd64',
			'4aec46c279a5661a69f5a19648fe0b90', '47fd1fb0e4e68c34b43c9a1835ec4cc1',
			'3d67cf6cd30b18c2554efc98d71b5994', 'dec08899e005ca6691fa8c8267c18bcd',
			'98641cb6868e9ea0d9115fd6ed5ae18c',
			'bdf791a26a00fe720ae6c5d48a95f440', 'b7ec1c98f6a366c917835543822fcf7c',
			'27e6369f40e642785a22c5aee321f691', '8ab19dbde3d42f2016011eacbc803c3f',
			'cc4c26c68596945ec47108e454ef607d', '82719e86dcf11e30cda8c329fec046af',
			'1173887bd8d168abf667ee89a0be64bd', '83827bf853108f25422697191f5a72b4',
			'7d7932e1048d91f5e2785514d891873f', '6fade41b30fd585c35601fe9b3e947a5',
			'c920193fedc9bcc045888983bf302480', 'ab045a96ac49fd4abd067f5ece9d56e0',
			'1b44232736c27d83455396c59a524a8d', '9e1ff5d505e3f9dafe0800915736d5b1',
			'faca9e1d7d3ed4c174c80dee1d771e28', '6815d83d6371d2ef06668fb3e859fba5',
			'd8787b7b42e7f308059fac75a81f8ed8', '5142136e694906c40b8aa4ae744ababb',
			'abfb6bee4e8378543ce1f39763570c33', '40a78369af85c9259895285ea7fabd79',
			'1771b5ee462859c9eb53c9da0aa07ed3', '83be1282920d0b834987876030d445af',
			'ba483b0c755bf6d231c87465e2f70be5', 'b4668b75a66536d306dcd61c1605356a',
			'480a9feb3e12d42b4eb9aae9b34148d5', '9da4ad7b1ea9596ca9d6aebb1d76a3fe',
			'54aea0b53e1a068ba5a872620713aaad', '0aa8442d4652c6e94919d8fb1bb73104',
			'2bc47d1c38ab2528391639a8c00a2445']

def build(source_path:str, template:str="wikitq", skip_solvable_blind:bool = True):
	data = []
	with open(source_path, newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		data = list(reader)

	dataset = []
	idx_manifest = load_jsonl(MANIFEST_PATH, indexed=True, id_key_name="demeter_table_id", append_duplicates=False)
	task = "tablet_bench"

	#token_lengths = calc_tok_len(data)
	with get_db() as db:
		for idx, example in enumerate(data):
			if skip_solvable_blind and example["example_id"] is not None and example["example_id"] in SKIP_IDS:
				continue
			man = idx_manifest[example["demeter_table_id"]]
			i_template, o_template = generate_random_template(task=template, include_no_section=man['table_section_title'])
			input_str = i_template.format(table_page_title=man['table_page_title'],
										  table_section_title=man['table_section_title'],
										  question=example["question"])

			output_str = o_template.format(answer=json.dumps(example["answer"], ensure_ascii=False))
			if "categories" in example:
				#example["categories"] = [CATEGORIES[cat] for cat in json.loads(example["categories"])]
				example["categories"] = json.loads(example["categories"])
			img_path= get_key(demeter_table_id=example["demeter_table_id"], seed_dataset=man["seed_dataset"], db=db, table_type="img")
			w, h = get_image_size(os.path.join("/media/hdd/Developer/Demeter/resources/tables/", img_path))

			dataset.append({
				"example_id": hashlib.md5(f"{idx}:{task}:test".encode('utf-8')).hexdigest() if example["example_id"] is None or example["example_id"] == '' else example["example_id"],
				"task": task,
				"src_example_ids": None,
				"table_id": example["demeter_table_id"],
				"table_seed_id": man["seed_table_id"],
				"table_seed_dataset": man["seed_dataset"],
				"table_page_title": man["table_page_title"],
				"table_section_title": man["table_section_title"],
				"table_variant": "raw",
				"table_html_path": get_key(demeter_table_id=example["demeter_table_id"], seed_dataset=man["seed_dataset"], db=db, table_type="html"),
				"img_path": img_path,
				"table_raw_html_path": get_key(demeter_table_id=example["demeter_table_id"], seed_dataset=man["seed_dataset"], db=db, table_type="html"),
				"table_raw_img_path": get_key(demeter_table_id=example["demeter_table_id"], seed_dataset=man["seed_dataset"], db=db, table_type="img"),
				"img_source": man["img_source"],
				"input": input_str,
				"output": output_str,
				"split": "test",
				"metadata": {
					"question":{'idx': find_index(input_str, example["question"]), 'in': 'input'},
					"answer":{'idx': find_index(output_str, example["answer"]), 'in': 'output'},
					"old_category": example["old_category"],
					"lvl": example["lvl"],
					"categories": example["categories"],
					"img_size": w*h
				},
				"table_wiki_page_id": None if man is None else man['table_page_id'],
				"table_wiki_old_id": None if man is None else man['oldid']
			})
	save_jsonl(os.path.join(os.path.dirname(source_path), f"tabletbench_test.jsonl"), dataset)#_{template}_{len(dataset)}.jsonl"), dataset)

def update_metadata(pred_dir:str):
	"""
	We didn't add the metadata to the jsonl when we made the predictions, this function updates the metadata info of the
	examples in prediction files for easier analysis
	:param pred_dir:
	:return:
	"""
	idx_tabletbench = load_jsonl(get_path("test"), indexed=True, id_key_name="example_id", append_duplicates=False)
	directory_path = Path(pred_dir)
	for pred_path in tqdm(list(directory_path.glob('*.jsonl'))):
		pred_dataset = load_jsonl(str(pred_path))
		for example in pred_dataset:
			example["metadata"] = idx_tabletbench[example["example_id"]]["metadata"]
		save_jsonl(str(pred_path), pred_dataset)

def combine_seeds(directory: str, seeds=(42, 43, 44)):
	"""
	Combine JSONL files ending in _s42.jsonl, _s43.jsonl, _s44.jsonl
	into a single *_s42-43-44.jsonl file, preserving order.
	"""
	directory = Path(directory)

	# Regex to capture base name and seed
	pattern = re.compile(r"^(.*)_s(\d+)\.jsonl$")

	groups = {}

	for file in directory.iterdir():
		if not file.name.endswith(".jsonl"):
			continue

		match = pattern.match(file.name)
		if not match:
			continue

		base, seed = match.groups()
		seed = int(seed)

		if seed in seeds:
			groups.setdefault(base, {})[seed] = file

	for base, seed_files in groups.items():
		missing = [s for s in seeds if s not in seed_files]
		if missing:
			print(f"Skipping {base}: missing seeds {missing}")
			continue

		output_file = directory / f"{base}_s{'-'.join(map(str, seeds))}.jsonl"

		with output_file.open("w", encoding="utf-8") as out_f:
			for seed in seeds:
				with seed_files[seed].open("r", encoding="utf-8") as in_f:
					for line in in_f:
						out_f.write(line)

		print(f"Written: {output_file.name}")

def export_images():
	dataset = load_jsonl(get_path("test"))
	os.makedirs("out/tabletbench_imgs", exist_ok=True)
	for ex in tqdm(dataset, desc="Exporting imgs", total=len(dataset)):
		shutil.copy(os.path.join("/media/hdd/Developer/Demeter/resources/tables/", ex["img_path"]), f"out/tabletbench_imgs/{os.path.basename(ex['img_path'])}")

if __name__ == '__main__':
	build("data/TABLET_Bench/vc_eval_batch_demeter.csv")
	#token_len_stats()
	#export_images()
	#update_metadata("out/predictions/tabletbench_wikitq/")
	#combine_seeds("out/predictions/tabletbench_wikitq/400_seeds/")
