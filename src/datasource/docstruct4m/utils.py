import json
import os
import random

import datasource.tabfact.utils as tabfact_utils
import datasource.pubtabnet.utils as pubtabnet_utils

import six
from tqdm import tqdm

from datasource.utils import reindex_by
from tools.utils import find_index

DATASET_NAME = "DocStruct4M"
ROOT_PATH = "data/DocStruct4M"

FILE_NAMES = {
	"train": {
		"multi_grained_text_localization": {
			"raw": "multi_grained_text_localization.jsonl",
			"simplified": "multi_grained_text_localization_demeter.jsonl"
		},
		"struct_aware_parse": {
			"raw": "struct_aware_parse.jsonl",
			"simplified": "struct_aware_parse_demeter.jsonl"
		}
	},
	"test": {
		"multi_grained_text_localization": {
			"raw": "val.jsonl",
			"simplified": "multi_grained_text_localization_demeter_test.jsonl"
		},
		"struct_aware_parse": {
			"raw": "val.jsonl",
			"simplified": "struct_aware_parse_demeter_test.jsonl"
		}
	}
}

SUB_DATASETS = {
	"multi_grained_text_localization": ["WikiTableQuestions", "TabFact"],
	"struct_aware_parse": ["WikiTableQuestions", "TabFact", "TURL", "PubTabNet"]
}

VAL_TASKS = {
	"multi_grained_text_localization": ["t2bbox_sft", "bbox2t_sft"],
	"struct_aware_parse": ["mp_sft", "tr_sft"]
}

# struct_aware_parse
# mp_sft {'PubTabNet', 'TURL'} <- parse to markdown mp = markdown parsing
# tr_sft {'TabFact', 'WikiTableQuestions'} <- parse to custom format tr = text recognition

# moved to demeter_utils
"""
TASK_TO_SEED_VARIANT = {
	"struct_aware_parse": "",
}
"""

FILE_SIZES = {
	"train": {
		"multi_grained_text_localization": {
			"raw": 1000000,
			"simplified": 160641,
			"simplified_subsamples": 254919,
		},
		"struct_aware_parse": {
			"raw": 3036402,
			"simplified": 412705,
			"simplified_subsamples": 412705,
		}
	},
	"test": {
		"multi_grained_text_localization": {
			"raw": 9450,
			"simplified": 123,
			"simplified_subsamples": 123,
		},
		"struct_aware_parse": {
			"raw": 9450,
			"simplified": 1959,
			"simplified_subsamples": 1959,
		}
	}
}

IMG_FILE_PATHS = {
	"train": {
		"TabFact": f"{ROOT_PATH}/imgs/DUE_Benchmark/TabFact/pages/"
	},
	"test": {
		"TabFact": f"{ROOT_PATH}/val_imgs/DUE_Benchmark/TabFact/pages/"
	}
}

TEMPLATES = {
	"struct_aware_parse": {
		"input": "what does the image read?",
		"output": "{output}"
	},
	pubtabnet_utils.DATASET_NAME: {
		"input": "{verb} the {noun} {to_into} Markdown {format}.",
		"output": "<md> {markdown_table} </md>",
		"word_verb": ["Convert", "Encode", "Render", "Transcribe", "Transform", "Translate"],
		"word_noun": ["figure", "image", "picture", "table"],
		"word_into": ["as", "into", "in", "to"],
		"word_format": ["format", "code", "syntax"],
	}
}

def get_path(split:str, variant:str, mode: str):
	return os.path.join(ROOT_PATH, FILE_NAMES[split][variant][mode])


def simplify(split:str, variant:str):
	"""
	Reduces the size of DocStruc4M datasets keeping only the examples from the datasets in SUB_DATASETS
	for the test set, in addition to that, separates the tasks into multi_grained_text_localization or struct_aware_parse
	:param split:
	:param variant: multi_grained_text_localization | struct_aware_parse
	:return:
	"""
	simplified_dataset = []
	raw_len = 0
	raw_path = get_path(split=split, variant=variant, mode="raw")
	with open(raw_path, "r", encoding="utf-8") as f:
		for i, line in tqdm(enumerate(f), total=FILE_SIZES[split][variant]["raw"]):
			line = six.ensure_text(line, "utf-8")
			example = json.loads(line)
			example["orig_idx"] = str(i)
			# (!a or b)
			#a = split is "test"
			#b = example["task_name"] in VAL_TASKS[variant]
			if example["dataset_name"] in SUB_DATASETS[variant] and (split != "test" or example["task_name"] in VAL_TASKS[variant]):
				simplified_dataset.append(example)
			raw_len += 1
	print(f"DocStruct4M ({variant}:{split}) simplified from {raw_len} -> {len(simplified_dataset)}")
	return simplified_dataset

def divide_into_subsamples(example):
	# Assert len messages is even and is a user-assistant-user-assistant chain
	subsamples = []
	assert len(example["messages"]) % 2 == 0
	for user, assistant in zip(*[iter(example["messages"])] * 2):
		assert user["role"] == "user" and assistant["role"] == "assistant"
		new_example = example.copy()
		new_example["messages"] = [user, assistant]
		subsamples.append(new_example)
	return subsamples

def load_image_paths(dataset_name:str, split:str=None):
	"""
	dictionary key = image name (without _page0.png +.html.csv should be id for TabFact) value = image path
	:param dataset_name:
	:param split:
	:return:
	"""
	splits = list(IMG_FILE_PATHS.keys()) if split is None else [split]
	result = {}
	for split in splits:
		img_path = IMG_FILE_PATHS[split][dataset_name]
		result |= dict([(f.replace('_page0.png','.html.csv'), os.path.join(img_path, f)) for f in os.listdir(img_path) if os.path.isfile(os.path.join(img_path, f))])
	return result

def load_jsonl(jsonl_path: str, indexed: bool = False):
	result = {} if indexed else []
	with open(jsonl_path, "r", encoding="utf-8") as f:
		for line in tqdm(f):
			line = six.ensure_text(line, "utf-8")
			example = json.loads(line)
			result.append(example)
	return result

# not in use anymore because we counted and hardcoded the results (original dataset won't change unless we change the simplify function)
def count_demeter_examples(split:str, task:str):
	total = 0
	dataset = load_jsonl(get_path(split, task, "simplified"))
	seed_datasets = {}
	for example in dataset:
		subsamples = len(divide_into_subsamples(example))
		total += subsamples
		if example["dataset_name"] not in seed_datasets:
			seed_datasets[example["dataset_name"]] = 0
		seed_datasets[example["dataset_name"]] += subsamples
	return total, seed_datasets

def generate_examples(man_example, task:str, seed_dataset, split:str):
	# Given the table id of the seed dataset, and the variant, generates all instruct examples possible from the original datset
	# This is a generic function implemented in all instruct_dataset_utils that, given a seed_table_id (of a table)
	# - gets all examples in the seed_dataset using that table
	# - for each example generates an instruction (input, output) in the style of the ins_variant
	# - also returns the dataset that was loaded so it doesn't have to load it again
	if isinstance(seed_dataset, list):
		index_key = None
		key_process_fn = None
		if man_example['seed_dataset'] == tabfact_utils.DATASET_NAME:
			index_key = 0
		elif man_example['seed_dataset'] == pubtabnet_utils.DATASET_NAME:
			index_key = "imgid"
			key_process_fn = lambda a:str(a)
		seed_dataset = reindex_by(seed_dataset, index_key, key_process_fn=key_process_fn)
	instruct_examples = []
	if split == "test" or man_example['seed_table_id'] not in seed_dataset: # We don't generate test examples for DocStruct as its test set is already the final test set
		# This table wasn't mentioned in this split or variant (avoid contamination)
		return instruct_examples, seed_dataset
	for i, seed_example in enumerate(seed_dataset[man_example['seed_table_id']]):
		if task == "struct_aware_parse":
			if man_example['seed_dataset'] == tabfact_utils.DATASET_NAME:
				# Generation of tr_sft examples was canceled due to the lack of time to replicate their custom literalization process
				pass
			elif man_example['seed_dataset'] == pubtabnet_utils.DATASET_NAME:
				example_id = f"{seed_example['orig_idx']}_{seed_example['imgid']}"
				if len(seed_dataset[man_example['seed_table_id']]) > 1:
					example_id += f"_{i}"
				template = TEMPLATES[man_example['seed_dataset']]
				input_str = template["input"].format(verb=random.choice(template["word_verb"]),
													 noun=random.choice(template["word_noun"]),
													 to_into=random.choice(template["word_into"]),
													 format=random.choice(template["word_format"]))
				markdown_table = pubtabnet_utils.linearize_table_markdown(seed_example)
				output_str = template["output"].format(markdown_table=markdown_table)
				metadata = {
					'markdown_table': {'idx': find_index(output_str, markdown_table), 'in': 'output'},
				}
				instruct_examples.append({"input": input_str, "output": output_str, "example_id": example_id, "table_variant":"raw", "metadata": metadata})
	return instruct_examples, seed_dataset


if __name__ == '__main__':
	for split, tasks in FILE_NAMES.items():
		for task, modes in tasks.items():
			num, seed_data = count_demeter_examples(split, task)
			print(f"{split}, {task}: {num}")
			for key, value in seed_data.items():
				print(f"- {key}: {value}")