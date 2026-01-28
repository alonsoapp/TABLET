import json
import os
import subprocess
from typing import Optional
import numpy as np

import six
from tqdm import tqdm
import random

def load_jsonl(jsonl_path: str, indexed: bool = False, id_key_name: Optional[str] = "example_id", desc:str=None, append_duplicates: bool = True, load_only_these_fields: set = None):
	"""
	Loads the jsonl dataset into an indexed dictionary with the following structure {example_id: example}
	:param jsonl_path: path to jsonl dataset
	:param indexed:
	:param id_key_name:
	:param desc: description for tqdm
	:param append_duplicates: if True, examples with same id_key_name will be appended on a list
	:return:
	"""
	result = {} if indexed else []
	with open(jsonl_path, "r", encoding="utf-8") as f:
		for line in tqdm(f, desc=desc):
			line = six.ensure_text(line, "utf-8")
			example = json.loads(line)
			if load_only_these_fields is not None:
				example = {k: example[k] for k in example if k in load_only_these_fields}
			if indexed:
				if append_duplicates:
					if example[id_key_name] in result:
						result[example[id_key_name]].append(example)
					else:
						result[example[id_key_name]] = [example]
				else:
					result[example[id_key_name]] = example

			else:
				result.append(example)
	return result

def load_json(json_path: str, indexed: bool = False, id_key_name: str | int = "example_id", append_duplicates: bool = True):
	"""
	Loads the json dataset into a list of indexed dictionary
	:param json_path: path to jsonl dataset
	:param indexed:
	:param id_key_name:
	:return:
	"""
	with open(json_path) as f:
		json_file = json.load(f)
		if not indexed and isinstance(json_file, list):
			return json_file
		elif not indexed and isinstance(json_file, dict):
			unindexed_json = []
			for key, val in json_file.items():
				if isinstance(val, list):
					unindexed_json.append([key]+val)
				else:
					val["id"] = key
					unindexed_json.append(val)
			return unindexed_json
		elif indexed and isinstance(json_file, dict):
			return json_file
		else:
			if not isinstance(json_file, list):
				raise Exception("Only json lists can be indexed")
			d = {}
			for element in json_file:
				if append_duplicates:
					if element[id_key_name] in d:
						d[element[id_key_name]].append(element)
					else:
						d[element[id_key_name]] = [element]
				else:
					d[element[id_key_name]] = element
			return d

def save_jsonl(out_path: str, dataset: list):
	# Create the directories if they do not exist
	if not os.path.exists(os.path.dirname(out_path)):
		os.makedirs(os.path.dirname(out_path))
	with open(os.path.join(out_path), 'w', encoding='utf8') as outfile:
		for sample in dataset:
			json.dump(sample, outfile, ensure_ascii=False, cls=NpEncoder)
			outfile.write('\n')

def save_json(out_path: str, json_object):
	# Create the directories if they do not exist
	if not os.path.exists(os.path.dirname(out_path)):
		os.makedirs(os.path.dirname(out_path))
	with open(os.path.join(out_path), 'w', encoding='utf8') as outfile:
		json.dump(json_object, outfile, ensure_ascii=False, cls=NpEncoder)

def reindex_by(dataset:list, new_index_key: str=None, key_process_fn=None, key_factory_fn=None, append_duplicates:bool=True) -> dict:
	"""
	:param dataset:
	:param new_index_key: Requires unless you prodice a key_factory_fn
	:param key_process_fn: function to mutate the key (e.g. set low lower a property of example[new_index_key]
	:param key_factory_fn: lambda function that receives the example and produces the key
	:param append_duplicates:
	:return:
	"""
	if key_process_fn is None:
		key_process_fn = lambda a : a
	if new_index_key is None and key_factory_fn is None:
		raise ValueError("If new_index_key is None you must provide a key_factory_fn")
	if key_factory_fn is None:
		key_factory_fn = lambda a: a[new_index_key]
	d = {}
	for example in dataset:
		key = key_process_fn(key_factory_fn(example))
		if append_duplicates:
			if key in d:
				d[key].append(example)
			else:
				d[key] = [example]
		else:
			d[key] = example
	return d

def split_into_tokens(text, tokenizer):
	"""
	This is a more sophisticated way of splitting a string into tokens than using split by ' '. It mimics the token split
	that the subword tokenizer would do. We merge part '##' tokens into the same token. This is commonly used for
	spliting the topìc into tokens
	:param text:
	:return:
	"""
	all_sub_token = tokenizer.tokenize(text)

	no_subword_tokens = []

	for sub_token in all_sub_token:
		if len(sub_token) > 2 and sub_token[0:2] == '##':
			no_subword_tokens[-1] += sub_token[2:]
		else:
			no_subword_tokens.append(sub_token)
	return no_subword_tokens


class NpEncoder(json.JSONEncoder):
	def default(self, obj):
		if isinstance(obj, np.integer):
			return int(obj)
		if isinstance(obj, np.floating):
			return float(obj)
		if isinstance(obj, np.ndarray):
			return obj.tolist()
		return super(NpEncoder, self).default(obj)

def sample_jsonl(path: str, k: int = 5000, seed: int = 117):
	"""
	Very wacky vibe-coded function but interesting nevertheless Randomly sample k lines from a JSONL file without loading the entire file into memory.

	Args:
		path (str): Path to the JSONL file.
		k (int): Number of lines to sample. Default is 5000.
		seed (int): random seed
	Returns:
		list: A list of parsed JSON objects sampled from the file.
	"""
	random.seed(seed)
	reservoir = []
	with open(path, "r", encoding="utf-8") as f:
		for i, line in enumerate(f, 1):
			if i <= k:
				reservoir.append(json.loads(line))
			else:
				j = random.randint(1, i)
				if j <= k:
					reservoir[j-1] = json.loads(line)
	return reservoir

def get_num_lines(path: str) -> int:
	result = subprocess.run(["wc", "-l", path], capture_output=True, text=True)
	return int(result.stdout.strip().split()[0])