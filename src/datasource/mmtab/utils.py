import glob
import os
import random
import ast
import re
from typing import Dict, Any

import datasource.infotabs.utils as infotabs_utils
from datasource.utils import reindex_by

DATASET_NAME = "MMTab"
ROOT_PATH = "data/MMTab"

FILE_NAMES = {
	"train": "MMTab-instruct_sft_data_llava_format_232K.json",
	#"dev": "MMTab-eval_dev_data.json",
	"test": "MMTab-eval_test_data_49K.json",
}

FILE_SIZES = {
	"train":{
		"original": 232879,
		"unwrapped": 329427, # Accounting each round of multi-round examples as individual examples (only for task "table_instructVmulti_round")
		#"table_numerical_reasoning":36665,
		"tabmwp": 30745,
		"tat-qa": 5920,
		"infotabs": 18338
	},
	"test":{
		"original": 49976,
		"unwrapped": 49976,
		#"table_numerical_reasoning": 8458,
		"tabmwp": 7686,
		"tat-qa": 772,
		"infotabs": 5400
	}
}

IMG_PATHS = {
	"train": "data/MMTab/IID_train_image",
	"test": "data/MMTab/all_test_image",
}

# Moved to demeter_utils
"""
TASK_TO_SEED_VARIANT = {
	"infotabs": None,
}
"""

TEMPLATES = {
	"infotabs": {
		"instruct": [
			"With the table provided, ascertain whether the {word_claim} is '{word_entailed}' or '{word_contradiction}' by the table, or if inconclusive, categorize it as '{word_neutral}'.",
			"Using the given table, determine if the {word_claim} is '{word_entailed}' or '{word_contradiction}'. If the table does not provide sufficient information, the answer should be '{word_neutral}'.",
			"Use the given table image to evaluate if the {word_claim} is '{word_entailed}' or '{word_contradiction}' by the table, or if the {word_claim} may or may not be true, classify it as '{word_neutral}'.",
			"Refer to the table to decide if the following {word_claim} is '{word_entailed}', '{word_contradiction}' by the given table, or if unclear, regard it as '{word_neutral}'.",
			# There are even more variations but this will do for now
		],
		"question": [
			'Format your final answer as a JSON, using the structure {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
			'Output the final answer as JSON in the format {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
			'Present the final answer in a JSON format {{"answer": "<YOUR ANSWER>"}} like {{"answer": "entailed"}}.\n{hypothesis}',
			'Provide the final answer in the JSON structure, using the format {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
			'Return the result as JSON in the format {{"answer": "<YOUR ANSWER>"}}, e.g., {{"answer": "deputed"}}.\n{hypothesis}',
			'Show your final answer in the JSON format {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
			'The final result should be presented in the JSON format of {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
			'Your final answer should be in the JSON structure, formatted as {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
		],
		"output": {
			"E": [
				'According to the table, the provided {word_claim} is true. Therefore, the final answer is {{"answer": "{word_entailed}"}}.',
				'Based on the table information, the given {word_claim} is true. Thus, the answer is {{"answer": "{word_entailed}"}}.',
				'The provided table confirms the given {word_claim}. Thus, the answer is {{"answer": "{word_entailed}"}}.',
				'Using the table as reference, the table confirms the {word_claim}. So, the final answer is {{"answer": "{word_entailed}"}}.',
			],
			"N": [
				'According to the table, the {word_claim} may or may not be true. So, the answer is {{"answer": "{word_neutral}"}}.',
				'Based on the table information, we can not determine whether the claim is true or false. Thus, the answer is {{"answer": "{word_neutral}"}}.',
			],
			"C": [
				'According to the given table, the {word_claim} is false. So, the final answer: {{"answer": "{word_contradiction}"}}.',
				'According to the table, the provided {word_claim} is opposed by the table. Therefore, the final answer is {{"answer": "{word_contradiction}"}}.',
				'Based on the evidence in the table, the {word_claim} is not true. Thus, the final answer is {{"answer": "{word_contradiction}"}}.',
				'Based on the table information, the given {word_claim} is opposed by the table. Thus, the answer is {{"answer": "{word_contradiction}"}}.',
				'Using the table as reference, the {word_claim} is false. Thus, the final answer is {{"answer": "{word_contradiction}"}}.',
			],
		},
		"word_claim": ['claim', 'hypothesis', 'sentence', 'statement'],
		"word_entailed" : ['affirmed', 'confirmed', 'entailed', 'substantiated', 'supported', 'upheld'],
		"word_neutral" : ['not enough evidence', 'neutral', 'not sure', 'not enough information'],
		"word_contradiction" : ['challenged', 'contradicted', 'disproved', 'refuted', 'disputed', 'opposed'],
	}
}

def get_path(split: str):
	return os.path.join(ROOT_PATH, FILE_NAMES[split])

def get_id_key_name():
	return "id"


def load_image_paths(dataset_name:str):
	result = {}
	for split in IMG_PATHS.keys():
		for file_name in glob.glob(os.path.join(IMG_PATHS[split], fr'{dataset_name}_*.jpg')):
			# Only working for TAT-QA. Should be adapted if we plan to support more formats
			table_id = file_name.split("/")[-1].replace(f"{dataset_name}_", "").split(".")[0]
			result[table_id] = file_name
	return result

def generate_examples(man_example, task:str, seed_dataset, split):
	# Given the table id of the seed dataset, and the variant, generates all instruct examples possible from the original datset
	# This is a generic function implemented in all instruct_dataset_utils that, given a seed_table_id (of a table)
	# - gets all examples in the seed_dataset using that table
	# - for each example generates an instruction (input, output) in the style of the ins_variant
	# - also returns the dataset that was loaded so it doesn't have to load it again
	if isinstance(seed_dataset, list):
		index_key = None
		if man_example['seed_dataset'] == infotabs_utils.DATASET_NAME:
			index_key = "table_id"
		seed_dataset = reindex_by(seed_dataset, index_key)
	instruct_examples = []
	if man_example['seed_table_id'] not in seed_dataset:
		# This table wasn't mentioned in this split or variant
		return instruct_examples, seed_dataset
	if task == "infotabs":
		annotator_idx_examples = reindex_by(seed_dataset[man_example['seed_table_id']], "annotater_id")
		for annotater_id, seed_examples in annotator_idx_examples.items():
			for i, seed_example in enumerate(seed_examples):
				example_id = f"{seed_example['table_id']}_{annotater_id}_{i}"
				template = TEMPLATES[task]
				word_claim = random.choice(template["word_claim"])
				word_entailed = random.choice(template["word_entailed"])
				word_neutral = random.choice(template["word_neutral"])
				word_contradiction = random.choice(template["word_contradiction"])
				instruct_str = random.choice(template["instruct"]).format(word_claim=word_claim, word_entailed=word_entailed, word_neutral=word_neutral, word_contradiction=word_contradiction)
				question_str =  random.choice(template["question"]).format(hypothesis=seed_example["hypothesis"])
				output_str = random.choice(template["output"][seed_example["label"]]).format(word_claim=word_claim, word_entailed=word_entailed, word_neutral=word_neutral, word_contradiction=word_contradiction)
				input_str = f"{instruct_str} {question_str}"
				instruct_examples.append({"input": input_str, "output": output_str, "example_id": example_id, "table_variant":"raw"})
	return instruct_examples, seed_dataset
"""
def parse_cell_locations(input_str: str) -> dict:
	result = {}
	for line in input_str.splitlines():
		line = line.strip()
		if line.startswith("CELL LOCATION"):
			# Split at the first ":" to separate key and dictionary
			prefix, dict_str = line.split(":", 1)
			# Extract the number from "CELL LOCATION N"
			cell_number = prefix.split()[-1]
			# Convert the dictionary string into a Python dict
			try:
				cell_dict = ast.literal_eval(dict_str.strip())
			except Exception:
				cell_dict = dict_str.strip()  # fallback if it can't parse
			result[cell_number] = cell_dict
	return result
"""


def parse_cell_locations(text: str, keys_as_int: bool = False) -> Dict[Any, dict]:
	"""
	Parse a text containing one-or-more Python-style dicts with keys 'value' and 'location'.
	Supports formats like:
	  "CELL LOCATION 1: {'value': 'a', 'location': (1,2)}"
	  "1. {'value': 'a', 'location': (1,2)}"
	  "... {'value': 'a', 'location': (1,2)} ..." (no explicit index -> enumerated)

	Returns a dict keyed by the cell index (string by default, or int if keys_as_int=True),
	with values equal to the parsed dictionaries. Only parsed dicts containing both
	'value' and 'location' are returned.
	"""
	results = {}
	# find all top-level {...} substrings by matching braces
	starts = [m.start() for m in re.finditer(r"\{", text)]
	dict_spans = []
	for st in starts:
		# find the matching closing brace using a simple stack (handles nested braces)
		depth = 0
		for i in range(st, len(text)):
			if text[i] == "{":
				depth += 1
			elif text[i] == "}":
				depth -= 1
				if depth == 0:
					dict_spans.append((st, i + 1))
					break

	# helper to extract a nearby index (if present)
	idx_pattern_cell = re.compile(r"CELL\s+LOCATION\s+(\d+)\s*:\s*$", re.IGNORECASE)
	idx_pattern_numdot = re.compile(r"(\d+)\s*\.\s*$")

	next_auto_idx = 1
	seen_indices = set()

	for st, ed in dict_spans:
		dict_str = text[st:ed]
		# look back up to 40 chars for a preceding "N." or "CELL LOCATION N:" that refers to this dict
		lookback_start = max(0, st - 80)
		prefix = text[lookback_start:st]

		number = None
		# try to find "CELL LOCATION N:" (prefer this)
		m = idx_pattern_cell.search(prefix)
		if m:
			number = int(m.group(1))
		else:
			# try the "N." pattern
			m2 = idx_pattern_numdot.search(prefix)
			if m2:
				number = int(m2.group(1))

		# if no explicit number, use next_auto_idx (but ensure we don't collide with explicit numbers)
		if number is None:
			# advance next_auto_idx until unused
			while next_auto_idx in seen_indices:
				next_auto_idx += 1
			number = next_auto_idx
			next_auto_idx += 1

		# parse the dict string
		try:
			parsed = ast.literal_eval(dict_str)
		except Exception:
			# skip un-parseable dicts
			continue

		# only keep dicts that actually contain 'value' and 'location'
		if isinstance(parsed, dict) and 'value' in parsed and 'location' in parsed:
			seen_indices.add(number)
			key = number if keys_as_int else str(number)
			results[key] = parsed

	# Return results sorted by numeric index (stable)
	# Build ordered dict-like regular dict with sorted keys
	def numeric_key(k):
		return int(k) if not keys_as_int else k

	sorted_items = sorted(results.items(), key=lambda kv: int(kv[0]) if not keys_as_int else kv[0])
	return {k: v for k, v in sorted_items}