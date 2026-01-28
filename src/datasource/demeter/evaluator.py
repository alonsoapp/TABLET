import glob
import json
import os.path
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
from attr.validators import instance_of
from tqdm import tqdm
from typing_extensions import deprecated
from typing import Dict, Any, Tuple, List

import ast

from datasource.dataset_loader import datasets_utils_factory, load_dataset
from datasource.demeter.resource_dao import get_db, get_key
from datasource.tablet_bench.utils import SKIP_IDS
from datasource.utils import load_jsonl, reindex_by, save_jsonl
from datasource.totto import utils as totto_utils
from datasource.table_instruct import utils as tabins_utils
from datasource.turl import utils as turl_utils
from datasource.hitab import utils as hitab_utils
from datasource.fetaqa import utils as fetaqa_utils
from datasource.tabfact import utils as tabfact_utils
from datasource.docstruct4m import utils as docstruct_utils
from datasource.wikitq import utils as wikitq_utils
from datasource.pubtabnet import utils as pubtabnet_utils
from datasource.demeter import utils as demeter_utils
from datasource.hybridqa import utils as hybridqa_utils
from datasource.mmtab import utils as mmtab_utils
from datasource.tatqa import utils as tatqa_utils
from datasource.wikibio import utils as wikibio_utils
from datasource.tabmwp import utils as tabmwp_utils
from datasource.infotabs import utils as infotabs_utils
from datasource.tablet_bench import utils as tabletbench_utils

from tools.significance import create_model_dataframe

from tools.teds import TEDS
from tools.utils import bin_by_equal_mass_log, save_pkl, load_pkl, get_bin_limits, assign_to_bins
from tools.visual_complexity_analysis import plot_model_performance, generate_vc_manifest, \
	update_image_presence_score, PLOT_MODEL_CONFIG


def extract_json_answer_old(text):
	match = re.search(r'(\{.*\})\.{0,1}$', text)
	try:
		if match:
			json_part = match.group(1)
			json_part = json_part.replace("['", '["').replace("']", '"]')
			data = json.loads(json_part)
			text = data.get("answer")
			if isinstance(text, list):
				text = text[0]
			# Try converting it to float and back to str (for TABMWP)
			return str(float(text))
		else:
			return str(float(text))
	except:
		return text

def table_llama_clean(dataset_name, prediction, reference):
	# Deprecated
	match dataset_name:
		case None: #hitab_utils.DATASET_NAME | totto_utils.DATASET_NAME: # This is too much handholding
			if len(prediction.strip("</s>").split(">, <")) > 1:
				instance_pred_list = prediction.strip("</s>").split(">, <")
				return instance_pred_list, reference.strip("</s>").split(">, <")
			else:
				return prediction.strip("</s>"), reference.strip("</s>")
		case _:
			# fetaqa_utils.DATASET_NAME | tabfact_utils.DATASET_NAME totto...
			return prediction.strip("</s>"), reference

def get_pred_ref(example, model_name) -> (str, str):
	"""
	Return prediction, reference
	:param example:
	:return:
	"""
	match model_name:
		case "table_llama":
			dataset_name = example["seed_dataset"] if "seed_dataset" in example else example["dataset_name"]
			prediction, reference = example["predict"].strip("</s>"), example["output"]#table_llama_clean(dataset_name, example["predict"], example["output"])
		case "table_llava":
			dataset_name = example["dataset_name"]
			prediction, reference = example["prediction"], example["reference"]
			if example["task_name"].lower() == tabfact_utils.DATASET_NAME.lower():
				match_text = re.search(r'Thus, the answer is "([^"]*)"', prediction)
				if match_text:
					prediction = match_text.group(1).strip(".")
			elif example["task_name"].lower() in {"hitab", "wikitq"}:
				prediction = extract_json_answer_old(prediction)
				if isinstance(prediction, list):
					prediction = prediction[0]
		case _:
			# DocOwl
			reference = [mess["content"] for mess in example["messages"] if mess["role"] == "assistant"][0]
			prediction = example["prediction"]
			dataset_name = example["dataset_name"]
	match dataset_name:
		case tabmwp_utils.DATASET_NAME | tatqa_utils.DATASET_NAME | infotabs_utils.DATASET_NAME:
			return extract_json_answer_old(prediction), extract_json_answer_old(reference)
		case _:
			# TabFact, HiTab, FeTaQA, wikitq, totto, hybridqa
			return prediction, reference

def run_deprecated(eval_files_dir:str="data/Demeter/alternative_formats/docstruct4m/stage2"):
	print(f"Evaluating {eval_files_dir}")
	model_name = eval_files_dir.split("/")[-1]
	if model_name == "table_llava":
		preprocess_table_llava(eval_files_dir)
	eval_file_paths = glob.glob(f"{eval_files_dir}/*.jsonl")
	results = {}
	for file_path in eval_file_paths:
		report = {"score": None, "metric": None}
		dataset = load_jsonl(file_path)
		match model_name:
			case "table_llama":
				task = dataset[0]["task"]
			case _:
				task = dataset[0]["task_name"]
		#if dataset_name != tatqa_utils.DATASET_NAME and dataset_name != tabmwp_utils.DATASET_NAME:
		#	continue
		all_pred_ref = [get_pred_ref(example, model_name) for example in dataset]
		if task.lower() in {totto_utils.DATASET_NAME.lower(), fetaqa_utils.DATASET_NAME.lower()}:
			# Calculate BLEU
			predictions = [pred for pred, ref in all_pred_ref]
			references = [[ref for pred, ref in all_pred_ref]]  # sacrebleu expects references as a list of lists
			bleu = sacrebleu.corpus_bleu(predictions, references)
			report["score"] = bleu.score
			report["metric"] = "bleu"
		elif task.lower() == hybridqa_utils.DATASET_NAME.lower():
			report["score"] = np.mean([1 if ref in pred or str(ref).lower() in str(pred).lower()  else 0 for pred, ref in all_pred_ref])
			report["metric"] = "acc_contains"
			pass
		elif task.lower() == hitab_utils.DATASET_NAME.lower():
			# hitab expects to generate 1 to multiple answers formated as <ANSWER 1>, <ANSWER 2> etc...
			all_scores = []
			for pred, ref in all_pred_ref:
				pred_list = [str(pred).lower() for pred in re.findall(r'<(.*?)>', pred)]
				ref_list = [str(ref).lower() for ref in re.findall(r'<(.*?)>', ref)]
				all_scores.append(f1_score(pred_list, ref_list))
			report["score"] = np.mean(all_scores)
			report["metric"] = "f1"
			pass
		else:
			#report["score"] = np.mean([1 if pred==ref else 0 for pred, ref in all_pred_ref])
			report["score"] = np.mean([1 if pred==ref or str(pred).lower()==str(ref).lower() else 0 for pred, ref in all_pred_ref])
			report["metric"] = "acc"
		results[os.path.basename(file_path)] = report
		#results[dataset_name] = report
	print(results)


def f1_score(predicted, reference):
	try:
		predicted_set = set(predicted)
		reference_set = set(reference)
	except:
		return 0

	true_positives = len(predicted_set & reference_set)
	precision = true_positives / len(predicted_set) if predicted_set else 0
	recall = true_positives / len(reference_set) if reference_set else 0

	if precision + recall == 0:
		return 0.0

	f1 = 2 * (precision * recall) / (precision + recall)
	return f1

def preprocess_table_llava(eval_files_dir):
	demeter_test = {task: load_dataset(demeter_utils.DATASET_NAME, "test", task) for task in demeter_utils.FILE_NAMES["test"].keys()}
	mmtab_test_ques = reindex_by(load_jsonl("data/MMTab/MMTab-eval_test_data_49K_llava_jsonl_format.jsonl"), "category", append_duplicates=True)
	mmtab_test_pred = reindex_by(load_jsonl("predictions/table_llava/raw/MMTab-eval_test_data_49K_llava_jsonl_format_demeter_pred.jsonl"), "question_id", append_duplicates=False)

	for task, mmtab_task in demeter_utils.MMTAB_OVERLAP["test"].items():
		out_path = os.path.join(eval_files_dir, f"{task}.jsonl")
		if os.path.isfile(out_path):
			continue
		processed_mmtab_pred = []
		idx_mmtab = reindex_by(mmtab_test_ques[mmtab_task[0]], "question_id", key_process_fn=lambda a: a.split("_")[-1], append_duplicates=False)
		if task == "totto":
			# In MMTab ToTTo works with index
			key_process_fn = lambda a: a[demeter_utils.SEED_DATASET_NAMES[task]].split(":")[-1]
		else:
			key_process_fn = lambda a: str(a[demeter_utils.SEED_DATASET_NAMES[task]])
		idx_demeter = reindex_by(demeter_test[task], "src_example_ids", key_process_fn=key_process_fn, append_duplicates=False)
		for src_key, mmtab_example in idx_mmtab.items():
			if src_key in idx_demeter and mmtab_example["question_id"] in mmtab_test_pred:
				dem_example = idx_demeter[src_key]
				mmtab_pred_example = mmtab_test_pred[mmtab_example["question_id"]]
				new_instance = {
					"task_name": dem_example["task"],
					"dataset_name": dem_example["seed_dataset"],
					"prediction": mmtab_pred_example["text"],
					"reference": dem_example["output"],
				}
				processed_mmtab_pred.append(new_instance)
		save_jsonl(out_path, processed_mmtab_pred)

	demeter_text_idx = {}
	for task in demeter_utils.FILE_NAMES["test"].keys():
		split = "test" if task != "totto" else "dev"
		demeter_text_idx |=  load_dataset(demeter_utils.DATASET_NAME, split, task, indexed=True, append_duplicates=False)
	other_preds = {}
	for question_id, mmtab_pred_example in mmtab_test_pred.items():
		if question_id in demeter_text_idx:
			dem_example = demeter_text_idx[question_id]
			new_instance = {
				"task_name": dem_example["task"],
				"dataset_name": dem_example["seed_dataset"],
				"prediction": mmtab_pred_example["text"],
				"reference": dem_example["output"],
			}
			if str(dem_example["task"]).lower() not in other_preds:
				other_preds[dem_example["task"].lower()] = []
			other_preds[dem_example["task"].lower()].append(new_instance)
	for task, processed_mmtab_pred in other_preds.items():
		out_path = os.path.join(eval_files_dir, f"{task}.jsonl")
		if not os.path.isfile(out_path):
			save_jsonl(out_path, processed_mmtab_pred)

def extract_json_answer_old(text: str):
	"""
	Finds and parses a JSON object like {"answer": VALUE} within a larger string.

	Args:
		text: The input string that may contain the JSON.

	Returns:
		The value from the "answer" key (can be a string or list),
		or "" if no valid JSON with that key is found.
	"""
	# Use a regular expression to find all substrings enclosed in curly braces.
	# This non-greedy match finds the shortest possible valid string.
	potential_json_strings = re.findall(r'{.*?}', text)

	for potential_json in potential_json_strings:
		try:
			# Attempt to parse the substring as a JSON object
			data = json.loads(potential_json)

			# Check if the parsed object is a dictionary and has the 'answer' key
			if isinstance(data, dict) and 'answer' in data:
				return data['answer']  # Return the value immediately on first match

		except json.JSONDecodeError:
			# If the substring is not valid JSON, ignore it and continue
			continue

	# If the loop completes without finding a valid object, return ""
	return ""

def extract_json_answer(text: str):
	stack = []
	candidates = []

	start = None
	for i, ch in enumerate(text):
		if ch == '{':
			if not stack:
				start = i
			stack.append(ch)
		elif ch == '}':
			if stack:
				stack.pop()
				if not stack and start is not None:
					candidates.append(text[start:i+1])
					start = None

	for candidate in candidates:
		try:
			# normalize single quotes just in case
			#normalized = candidate.replace("'", '"')
			data = json.loads(candidate)
		except json.JSONDecodeError:
			try:
				# Try parsing it with ' instead of "
				data = ast.literal_eval(candidate)
			except Exception:
				continue
		answer = ""
		if isinstance(data, dict) and "answer" in data:
			answer = data["answer"]
		if isinstance(data, dict) and "scale" in data:  # for TAT-QA
			return (answer, data["scale"])
		return answer

	return ""

def calc_score(task:str, references:list, predictions:list):
	score = None
	binary_predictions = None
	nonbinary_scores = None
	match task.lower():
		case "totto" | "rotowire" | "wikibio" | "fetaqa":
			# BLEU
			nonbinary_scores = []
			predictions = [str(pred) for pred in predictions]
			for pred, ref in zip(predictions, [[ref] for ref in references]):
				# sentence_bleu expects a list of references (list of list of strings)
				score = sacrebleu.sentence_bleu(str(pred), ref)
				nonbinary_scores.append(score.score)
			corpus_ref = [[str(ref) for ref in references]]  # sacrebleu expects references as a list of lists
			corpus_pred = [str(pred) for pred in predictions]  # sacrebleu expects references as a list of lists
			score = sacrebleu.corpus_bleu(corpus_pred, corpus_ref).score
		case "hitab":
			# F1
			# hitab expects to generate 1 to multiple answers formated as <ANSWER 1>, <ANSWER 2> etc... It would benefit from float rounding
			predictions = [p if isinstance(p, list) else [p.strip("[]").strip("'\"")] for p in predictions]
			nonbinary_scores = [f1_score(pred_list if isinstance(pred_list, list) else [pred_list], ref_list) for pred_list, ref_list in zip(predictions, references)]
			score = np.mean(nonbinary_scores)*100
		case "hybridqa" | "tabmcq":
			# acc_contains I think this should now be exact match
			#return np.mean([1 if str(ref) in str(pred) or str(ref).lower() in str(pred).lower()  else 0 for pred, ref in zip(predictions, references)])*100
			binary_predictions = [1 if str(pred).strip() in str(ref).strip() or str(pred).strip().lower() in str(ref).strip().lower()  else 0 for pred, ref in zip(predictions, references)]
			score = np.mean(binary_predictions)*100
			#return np.mean([1 if str(pred).strip() in str(ref).strip() or str(pred).strip().lower() in str(ref).strip().lower()  else 0 for pred, ref in zip(predictions, references)])*100
		case "tat-qa":
			# TAT-QA needs to produce {"answer": [], "scale":"if applies"}
			predictions = [tatqa_utils.clean_ref(p) if isinstance(p, tuple) else tatqa_utils.clean_ref((p,'')) for p in predictions]
			# tat-qa references need some cleanup as well
			references = [tatqa_utils.clean_ref(r) for r in references]
			binary_predictions = [1 if pred == ref or str(pred[0]).strip().lower() == str(ref[0]).strip().lower() and str(pred[1]).strip().lower() == str(ref[1]).strip().lower() else 0 for pred, ref in zip(predictions, references)]
			score = np.mean(binary_predictions)*100
		case "table_recognition":
			teds = TEDS()
			binary_predictions = [teds.evaluate(pred, ref) for pred, ref in tqdm(zip(predictions, references), total=len(references), desc="Calculating TEDS...")]
			score = np.mean(binary_predictions)*100
		case _:
			# Exact str match
			# WTQ, TABMWP, HiTab, TabFact, TAT-QA, PubHealthTab, AIT-QA
			binary_predictions = [1 if pred == ref or str(pred).strip().lower() == str(ref).strip().lower() else 0 for pred, ref in zip(predictions, references)]
			score = np.mean(binary_predictions)*100
	if binary_predictions is not None:
		return {"score":score, "binary_predictions":binary_predictions}
	else:
		return {"score": score, "nonbinary_scores": nonbinary_scores}

def merge_nested_dicts(a: dict, b: dict) -> dict:
	result = {}

	# First, copy everything from a
	for k, v in a.items():
		result[k] = v.copy()

	# Now merge in b
	for k, v in b.items():
		if k not in result:
			# No conflict, insert as is
			result[k] = v.copy()
		else:
			# Key exists in both → merge second level
			for inner_k, inner_v in v.items():
				if inner_k in result[k]:
					raise ValueError(
						f"Key collision at ({k!r}, {inner_k!r})"
					)
				result[k][inner_k] = inner_v

	return result

def run(pred_dir:str="out/predictions/dev", exclude_img_sources:list=None, column_order:list=None, table_img_id_whitelist:set=None, example_id_whitelist:set=None, table_img_id_task_whitelist:Dict=None, print_table:bool=True):
	directory_path = Path(pred_dir)
	report = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
	result_dfs = []
	for pred_path in tqdm(list(directory_path.glob('*.jsonl'))):
		pred_file_name = os.path.basename(pred_path)
		split = "test" if "_test_" in pred_file_name else "dev"
		dataset_flavour = pred_file_name.split(f"_{split}_")[0]
		pred_dataset = load_jsonl(str(pred_path))
		task = pred_dataset[0]["task"]
		model = pred_dataset[0]["model"]
		references = []
		predictions = []
		evaluated_examples = []
		if split == "test" and task in {"totto", "hybridqa"}:
			continue # We don't have totto's ground truth.
		for example in pred_dataset:
			if exclude_img_sources is not None and example['img_source'] in exclude_img_sources:
				continue
			if table_img_id_whitelist is not None and example["table_id"] not in table_img_id_whitelist:
				continue
			if example_id_whitelist is not None and example["example_id"] not in example_id_whitelist:
				continue
			if table_img_id_task_whitelist is not None and (task not in table_img_id_task_whitelist or example["table_id"] not in table_img_id_task_whitelist[task]):
				continue
			if task in ["Rotowire", "table_recognition"] or ("MMTab" in dataset_flavour and task in {totto_utils.DATASET_NAME.lower(), "Rotowire", wikibio_utils.DATASET_NAME.lower(), fetaqa_utils.DATASET_NAME.lower()}):
				# MMTab does not ask the model to output in JSON the answers that are evaluated with BLEU
				references.append(example["output"])
				predictions.append(example["prediction"])
			else:
				references.append(extract_json_answer(example["output"]))
				pred = extract_json_answer(example["prediction"])
				pred = pred if pred != '' else example["prediction"]
				predictions.append(pred)
				evaluated_examples.append(example)
		if len(references) > 5 and len(predictions) > 5:
			report[dataset_flavour][task][model] = calc_score(task, references, predictions)
			#print(model)
			#print_columns([e["example_id"] for e in evaluated_examples], references, predictions)
	# Merge Balanced. Over time, having two codebases to perform inference and evaluation has lead to a mess on naming
	merged_report = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
	for key, value in report.items():
		if "Balanced" in key:
			merged_report["Balanced"] = merge_nested_dicts(merged_report["Balanced"], value)
		else:
			merged_report[key] = value
	report = merged_report
	for key, value in report.items():
		df = create_model_dataframe(report[key])
		if column_order is not None:
			valid_order = [col for col in column_order if col in df.columns]
			df = df[valid_order + [col for col in df.columns if col not in valid_order]]
		if print_table:
			print(key)
			print(df.to_markdown())
		result_dfs.append(df)
		#print(df.to_latex())
	#print(report)
	return result_dfs

def old_create_model_dataframe(data: dict) -> pd.DataFrame:
	"""
	Converts a nested dictionary of model performance into a Pandas DataFrame.

	The function takes a dictionary where keys are task names (e.g., 'tabmwp')
	and values are dictionaries mapping model names to their scores. It then
	pivots this data into a DataFrame.

	Args:
		data: A dictionary with the specified nested structure.
			  Example:
			  {
				  'task1': {'model_A': 0.9, 'model_B': 0.8},
				  'task2': {'model_A': 0.85, 'model_C': 0.92}
			  }

	Returns:
		A Pandas DataFrame with 'model' as the first column, and subsequent
		columns for each task, populated with the corresponding scores.
	"""
	# pandas.DataFrame constructor can directly handle a dictionary of
	# dictionaries or Series. It automatically aligns the data based on the
	# inner dictionary keys (which are the model names in this case).
	df = pd.DataFrame(data)

	# The model names are currently the index of the DataFrame.
	# We use reset_index() to convert the index into a regular column.
	df = df.reset_index()

	# Rename the newly created 'index' column to 'model' as requested.
	df = df.rename(columns={'index': 'model'})

	# Lists defining the desired order
	row_order = [
		"Qwen/Qwen2.5-VL-7B-Instruct",
		"Qwen/Qwen2.5-VL-7B-Instruct_MMTab_wiki-aligned",
		"Qwen/Qwen2.5-VL-7B-Instruct_MMTab_wiki",
		"Qwen/Qwen2.5-VL-7B-Instruct_MMTab_mixed-aligned",
		"Qwen/Qwen2.5-VL-7B-Instruct_MMTab_mixed",
		"Qwen/Qwen2.5-VL-7B-Instruct_Balanced-mix-lite",
		"Qwen/Qwen2.5-VL-7B-Instruct_Balanced-mix",
		"Qwen/Qwen2.5-VL-7B-Instruct_Unbalanced-mix",
		"/hf/models/OpenGVLab/InternVL3-8B",
		"/hf/models/OpenGVLab/InternVL3-14B",
		"/hf/models/mPLUG/DocOwl2",
		"/hf/models/google/gemma-3-12b-it",
		"table-llava-v1.5-7b"]
	# Include 1shot variants
	row_order = [m for x in row_order for m in (x, f"{x}-1shot")]
	col_order = ["wikibio", "totto", "wikitq", "tabmwp", "hitab", "tabfact", "fetaqa", "tat-qa", "infotabs", "Rotowire", "TabMCQ", "AIT-QA", "PubHealthTab", "hybridqa", "table_recognition"]

	# Reorder
	df = df.set_index('model')

	# Keep order from your lists (and ignore missing labels)
	rows = pd.Index(row_order).intersection(df.index)  # preserves row_order order
	cols = pd.Index(col_order).intersection(df.columns)  # preserves col_order order

	df_reordered = df.loc[rows, cols]

	# Make it show only one decimal point
	df_reordered = df_reordered.map(lambda x: f"{x:.1f}" if isinstance(x, (int, float)) else x)

	return df_reordered



def paired_bootstrap_accuracy_difference(y_true: np.ndarray, y_pred1: np.ndarray, y_pred2: np.ndarray, n_bootstrap: int = 10000, seed: int = 42) -> Tuple[float, Tuple[float, float], float]:
	"""Paired bootstrap for difference in accuracy between two binary prediction vectors.

	Returns (mean_diff, (ci_low, ci_high), p_value) where p_value = P(diff <= 0)
	"""
	rng = np.random.default_rng(seed)
	n = len(y_true)
	if not (len(y_pred1) == len(y_pred2) == n):
		raise ValueError("All input arrays must have the same length")

	diffs = np.empty(n_bootstrap)
	# convert to boolean arrays for speed
	y_true_bool = np.asarray(y_true, dtype=bool)
	p1_bool = np.asarray(y_pred1, dtype=bool)
	p2_bool = np.asarray(y_pred2, dtype=bool)

	for i in range(n_bootstrap):
		idx = rng.integers(0, n, size=n)
		acc1 = np.mean(p1_bool[idx] == y_true_bool[idx])
		acc2 = np.mean(p2_bool[idx] == y_true_bool[idx])
		diffs[i] = acc1 - acc2

	mean_diff = float(diffs.mean())
	ci_low, ci_high = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
	p_value = float(np.mean(diffs <= 0.0))
	return mean_diff, (ci_low, ci_high), p_value


def old_2_create_model_dataframe(data: Dict[str, Dict[str, Dict[str, Any]]],
						   n_bootstrap: int = 10000,
						   alpha: float = 0.05,
						   seed: int = 42) -> pd.DataFrame:
	"""Converts nested dict of model performance into a DataFrame and marks
	whether the top-scoring model per task is significantly better than the
	runner-up using paired bootstrap on binary_predictions.

	Args:
		data: nested dict of the form:
			  { 'task1': {'model_A': {'score':0.9, 'binary_predictions':[... ]}, ...}, ... }
		n_bootstrap: number of bootstrap samples for the paired test
		alpha: significance level (e.g. 0.05)
		seed: rng seed for reproducibility

	Returns:
		pd.DataFrame indexed by model with columns per task. Scores are formatted
		with one decimal point. If top model for a task is significantly better
		than the second, its score string is prefixed with '*'.
	"""
	# Build a simple task->model->score mapping for the DataFrame construction
	score_table: Dict[str, Dict[str, float]] = {}

	# Also keep track of which (task, model) pairs should be starred
	stars: Dict[Tuple[str, str], bool] = {}

	rng_seed = int(seed)

	for task, models in data.items():
		score_table[task] = {}
		# models: dict mapping model_name -> {'score':..., 'binary_predictions':[...]}
		# collect entries that have a numeric score
		for model_name, info in models.items():
			# allow info to be either a number or the expected dict
			if isinstance(info, dict) and 'score' in info:
				score = info['score']
			elif isinstance(info, (int, float)):
				score = float(info)
			else:
				# skip malformed entries
				continue
			score_table[task][model_name] = float(score)

		g_others = {k:v for k,v in score_table[task].items() if k not in ["Qwen/Qwen2.5-VL-7B-Instruct_Unbalanced-mix", "Qwen/Qwen2.5-VL-7B-Instruct_Balanced-mix", "Qwen/Qwen2.5-VL-7B-Instruct_Balanced-mix-lite"]}
		g_demeter = {k:v for k,v in score_table[task].items() if k in ["Qwen/Qwen2.5-VL-7B-Instruct_Unbalanced-mix", "Qwen/Qwen2.5-VL-7B-Instruct_Balanced-mix", "Qwen/Qwen2.5-VL-7B-Instruct_Balanced-mix-lite"]}
		# identify top two models by score
		sorted_others = sorted(g_others.items(), key=lambda x: x[1], reverse=True)
		sorted_demeter = sorted(g_demeter.items(), key=lambda x: x[1], reverse=True)
		#sorted_models = sorted(score_table[task].items(), key=lambda x: x[1], reverse=True)
		if task in ["infotabs", "Rotowire", "PubHealthTab", "TabMCQ"]:
			sorted_others = [pair for pair in sorted_others if pair[0] != 'Qwen/Qwen2.5-VL-7B-Instruct']
		if len(sorted_demeter) >= 1 and len(g_others) >= 1:
			top_model, top_score = sorted_demeter[0]
			runner_model, runner_score = sorted_others[0]

			# attempt to fetch binary_predictions for the paired test
			try:
				top_preds = np.asarray(models[top_model].get('binary_predictions'))
				runner_preds = np.asarray(models[runner_model].get('binary_predictions'))
				# we need a ground-truth vector; infer it from entries if present
				# prefer an explicit 'ground_truth' field in the task (not per-model)
				# otherwise infer from top model's 'ground_truth' or reconstruct from correctness if present
				ground_truth = None
				# If the task-level ground truth is provided
				if isinstance(models.get('__ground_truth__'), (list, np.ndarray)):
					ground_truth = np.asarray(models['__ground_truth__'])
				else:
					# check for a ground_truth field inside model info
					for name in (top_model, runner_model):
						info = models.get(name, {})
						if isinstance(info, dict) and 'ground_truth' in info:
							ground_truth = np.asarray(info['ground_truth'])
							break

				# If ground truth is not available, try to infer it from the predictions
				# by assuming 'binary_predictions' indicate correctness (i.e., 1=correct)
				# In that case, we can't perform paired accuracy test because we need
				# the true labels. However user's earlier suggestion was to convert
				# truth to ones and preds to correctness; here we expect real ground truth.
				if ground_truth is None:
					# Try to detect if models stored correctness already (i.e., 0/1 correctness)
					# If both model arrays are 0/1 and appear to be correctness arrays, we can
					# treat one model's correctness as computed against true labels — but
					# that's risky. We'll only proceed if both arrays are the same length
					# and appear binary. In this fallback we consider the arrays themselves
					# to be "correctness vectors" and compute differences directly.
					if top_preds.shape == runner_preds.shape and np.isin(top_preds, [0, 1]).all() and np.isin(runner_preds, [0, 1]).all():
						# treat these as correctness (1=correct), so we can compute difference
						# We'll set a dummy ground truth equal to top_preds (only to satisfy
						# function signature) but the paired_bootstrap function below compares
						# equality with ground_truth; to re-use it we will compute accuracies
						# directly here using the bootstrap loop. Simpler: call paired_bootstrap
						# with ground_truth = top_preds (works because accuracy(p1 vs gt) == mean(p1==gt))
						#ground_truth = top_preds
						ground_truth = [1]*len(top_preds)
					else:
						# Cannot perform significance test
						ground_truth = None

				do_star = False
				if ground_truth is not None:
					# ensure lengths match
					if len(ground_truth) == len(top_preds) == len(runner_preds):
						mean_diff, (ci_low, ci_high), p_value = paired_bootstrap_accuracy_difference(
							ground_truth, top_preds, runner_preds, n_bootstrap=n_bootstrap, seed=rng_seed
						)
						# top_model is considered significantly better if mean_diff > 0 and p_value < alpha
						if (mean_diff > 0) and (p_value < alpha):
							do_star = True
				# store star flag
				stars[(task, top_model)] = do_star
			except Exception:
				# on any error, skip starring for this task
				stars[(task, top_model)] = False

	# Build DataFrame
	df = pd.DataFrame(score_table)
	df = df.reset_index().rename(columns={'index': 'model'}).set_index('model')

	# Optional ordering (preserve original code's intent) -- keep as-is if lists not provided
	# The original lists from the user's function can be re-used if you want to enforce
	# an external ordering. For now we keep the DataFrame's natural ordering.

	# Apply formatting and apply stars
	def format_cell(model: str, task: str, val: Any) -> Any:
		if pd.isna(val):
			return val
		try:
			num = float(val)
			formatted = f"{num:.1f}"
		except Exception:
			return val
		if stars.get((task, model), False):
			return f"*{formatted}"
		return formatted

	# create a copy where we format cells individually
	df_formatted = df.copy().astype(object)
	for task in df.columns:
		for model in df.index:
			val = df.loc[model, task]
			df_formatted.loc[model, task] = format_cell(model, task, val)

	return df_formatted

def grouping_fn(ex, img_groups, key):
	for g, rang in img_groups.items():
		if rang[0] <= ex['visual_data'][key] <= rang[1]:
			return g
	raise ValueError("Value out of group ranges")

def new_grouping_fn(ex, min_score, bin_width, num_bins, key):
	val = ex['visual_data'][key]
	bin_idx = int((val - min_score) / bin_width)
	if bin_idx >= num_bins:  # Handle edge case for max value
		bin_idx = num_bins - 1
	return bin_idx

def easy_bins(all_scores, bins=20):
	n = len(all_scores)
	min_score = min(all_scores)
	max_score = max(all_scores)
	num_bins = min(bins, n)  # 20 looks promising
	return (max_score - min_score) / num_bins

def print_visual_feature_analysis_global(num_bins:int=20):
	cache_path = "./out/cache/grouped_dfs.pkl"
	scores_cache_path = "./out/cache/scores.pkl"
	if os.path.isfile(cache_path) and os.path.isfile(scores_cache_path) and False:
		grouped_dfs = load_pkl(cache_path)
		all_scores = load_pkl(scores_cache_path)
		#plot_model_performance(grouped_dfs, distribution_values=all_scores, num_bins=num_bins, log_scale_dist=False)
		plot_model_performance(grouped_dfs, distribution_values=None, num_bins=num_bins, log_scale_dist=False, only_for_tasks=["totto", "fetaqa", "hitab", "tabmwp"])
		return
	man_features = generate_vc_manifest()
	man_features = [man for man in man_features if man["visual_data"] is not None]
	idx_man_features = reindex_by(man_features, new_index_key="demeter_table_id", append_duplicates=False)
	# img grouping was made analysing the log scale bins of the histogram
	# idx_img_man_f = reindex_by(man_features, key_factory_fn=lambda a: a['visual_data']['image_count'])
	# hist_imgs_in_tables = {k:len(v) for k,v in idx_img_man_f.items()}
	# hist_imgs_in_tables_no_zero = {k:v for k,v in hist_imgs_in_tables.items() if k != 0}
	#bin_by_equal_mass_log(hist_imgs_in_tables_no_zero)
	#key = "image_count"
	#range_groups = {1: (0,0), 2: (1,2), 3: (3,5), 4: (6,12), 5: (13,29), 6: (30,69), 7: (70, np.inf)}

	# bg_colur
	#key = "complexity_score"
	#idx_img_man_f = reindex_by(man_features, key_factory_fn=lambda a: a['visual_data'][key])
	#hist_colors_in_tables = {k: len(v) for k, v in idx_img_man_f.items()}
	#bins = bin_by_equal_mass_log(hist_colors_in_tables)
	#range_groups = {i + 1: a[0] for i, a in enumerate(bins)}
	#grouped_man_f = reindex_by(man_features, key_factory_fn=lambda a: grouping_fn(a, range_groups, key))
	#grouped_whitelist = {g: {man['demeter_table_id'] for man in l} for g, l in grouped_man_f.items()}

	# Apply patch
	#for man in tqdm(man_features, desc="Applying score patch"):
	#	man["visual_data"] = update_image_presence_score(man["visual_data"])

	pred_dir = "out/predictions/table_3_visual_analysis/"
	"""
	pred_dir_table_ids = []
	for pred_path in tqdm(list(Path(pred_dir).glob('*.jsonl')), desc="Building scores"):
		pred_dataset = load_jsonl(str(pred_path), indexed=True, id_key_name="table_id")
		pred_dir_table_ids.extend(list(pred_dataset.keys()))
	pred_dir_table_ids = list(set(pred_dir_table_ids))
	"""

	key = "complexity_score"
	all_scores = [man["visual_data"][key] for man in man_features if man['seed_dataset'] != turl_utils.DATASET_NAME]
	#all_scores = [idx_man_features[table_id]["visual_data"][key] for table_id in pred_dir_table_ids if table_id in idx_man_features]
	#save_pkl(scores_cache_path, all_scores)
	n = len(all_scores)
	min_score = min(all_scores)
	max_score = max(all_scores)
	num_bins = min(20, n)
	bin_width = (max_score - min_score) / num_bins
	grouped_man_f = reindex_by(man_features, key_factory_fn=lambda ex: new_grouping_fn(ex, min_score, bin_width, num_bins, key))
	grouped_whitelist = {g: {man['demeter_table_id'] for man in l} for g, l in grouped_man_f.items()}

	# Export sample
	"""
	grouped_man = {g: l for g, l in grouped_man_f.items()}
	with get_db() as db:
		for g, mans in grouped_man.items():
			# remove infoboxes
			mans = [man for man in mans if man["seed_dataset"] not in [infotabs_utils.DATASET_NAME, wikibio_utils.DATASET_NAME] and man["visual_data"] is not None]
			sample = random.sample(mans, min(50, len(mans)))
			for man in sample:
				img_path = os.path.join(db['db_path'], get_key(demeter_table_id=man['demeter_table_id'], seed_dataset=man['seed_dataset'], db=db))
				os.makedirs(f"out/vc_legend/{g}", exist_ok=True)
				shutil.copy(img_path, f"out/vc_legend/{g}/{os.path.basename(img_path)}")
	"""
	grouped_dfs = {}
	for g, whitelist in grouped_whitelist.items():
		df_list = run(pred_dir=pred_dir, table_img_id_whitelist= whitelist)
		if len(df_list) > 0:
			df_combined = df_list[0]
			for i in range(1,len(df_list)):
				df_combined = df_combined.join(df_list[i])
			grouped_dfs[g] = df_combined.reset_index().rename(columns={'index': 'model'})
	#save_pkl("./out/cache/grouped_dfs.pkl", grouped_dfs)
	plot_model_performance(grouped_dfs, distribution_values=all_scores, num_bins=num_bins, log_scale_dist=False)

def print_visual_feature_analysis_per_task():
	man_features = generate_vc_manifest()
	man_features = [man for man in man_features if man["visual_data"] is not None]

	pred_dir = "out/predictions/table_3_visual_analysis/"
	key = "complexity_score"
	img_score_pairs = {man["demeter_table_id"]: man["visual_data"][key] for man in man_features}
	bins = 10

	directory_path = Path(pred_dir)
	groups_per_task = {g: {} for g in range(bins)}
	processed_tasks = []
	for pred_path in tqdm(list(directory_path.glob('*.jsonl'))):
		task = str(pred_path).split("_QwenQwen")[0].split("_")[-1]
		if task in processed_tasks:
			continue
		dataset = load_jsonl(str(pred_path), indexed=True, id_key_name="table_id")
		if None in dataset:
			continue
		all_task_scores = [img_score_pairs[table_id] for table_id in dataset.keys() if table_id in img_score_pairs]
		min_score = min(all_task_scores)
		bin_width = easy_bins(all_task_scores, bins)
		groups = {g: [] for g in range(bins)}
		for img_id in dataset.keys():
			if img_id not in img_score_pairs:
				continue
			g = int((img_score_pairs[img_id] - min_score) / bin_width)
			if g >= bins:  # Handle edge case for max value
				g = bins - 1
			groups[g].append(img_id)
		for g, ids in groups.items():
			if len(ids) == 0:
				groups.pop(g)
			else:
				task = task if task != "tatqa" else "tat-qa"
				groups_per_task[g][task] = set(ids)
		processed_tasks.append(task)

	grouped_dfs = {}
	for g, task_whitelist in groups_per_task.items():
		df_list = run(pred_dir=pred_dir, table_img_id_task_whitelist= task_whitelist)
		if len(df_list) > 0:
			df_combined = df_list[0]
			for i in range(1,len(df_list)):
				df_combined = df_combined.join(df_list[i])
			grouped_dfs[g] = df_combined.reset_index().rename(columns={'index': 'model'})
	plot_model_performance(grouped_dfs)

def print_table_2():
	# TABLE 2
	print("Table 2 - org")
	run(pred_dir="out/predictions/table_2/org", exclude_img_sources=['MMTab', 'seed_render'], column_order=["wikibio", "totto", "wikitq", "tabmwp", "hitab", "tabfact", "fetaqa", "tat-qa"])
	run(pred_dir="out/predictions/table_2/org/tat-qa", column_order=["wikibio", "totto", "wikitq", "tabmwp", "hitab", "tabfact", "fetaqa", "tat-qa"])
	print("Table 2 - synth")
	run(pred_dir="out/predictions/table_2/synth", exclude_img_sources=['TABMWP', 'wikipedia'], column_order=["wikibio", "totto", "wikitq", "tabmwp", "hitab", "tabfact", "fetaqa", "tat-qa"])

def print_table_3():
	run(pred_dir="out/predictions/table_3/", column_order=["wikibio", "totto", "wikitq", "tabmwp", "hitab", "tabfact", "fetaqa", "tat-qa"])  # img_sources=['TABMWP', 'wikipedia']) # All: ['MMTab', 'seed_render', 'TABMWP', 'wikipedia'] Original = ['TABMWP', 'wikipedia']

def print_table_gemma():
	run(pred_dir="out/predictions/gemma3/", column_order=["wikibio", "totto", "wikitq", "tabmwp", "hitab", "tabfact", "fetaqa", "tat-qa", "infotabs", "tabmcq", "ait-qa", "pubhealthtab", "hybridqa", "table_recognition"])  # img_sources=['TABMWP', 'wikipedia']) # All: ['MMTab', 'seed_render', 'TABMWP', 'wikipedia'] Original = ['TABMWP', 'wikipedia']

def print_table_others():
	run(pred_dir="out/predictions/table_others/", column_order=["wikibio", "totto", "wikitq", "tabmwp", "hitab", "tabfact", "fetaqa", "tat-qa", "infotabs", "tabmcq", "ait-qa", "pubhealthtab", "hybridqa", "table_recognition"])

def print_table_tabletbench():
	run(pred_dir="out/predictions/tabletbench/")  # img_sources=['TABMWP', 'wikipedia']) # All: ['MMTab', 'seed_render', 'TABMWP', 'wikipedia'] Original = ['TABMWP', 'wikipedia']
	# Analysis
	#tabletbench_analysis(pred_dir="out/predictions/tabletbench_wikitq/", metadata_key="categories")
	#tabletbench_analysis(pred_dir="out/predictions/tabletbench_wikitq/", metadata_key="img_size")
	#tabletbench_analysis(pred_dir="out/predictions/tabletbench_wikitq/", metadata_key="old_category")
	#tabletbench_analysis(pred_dir="out/predictions/tabletbench_wikitq/", metadata_key="lvl")

def print_table_tabletbench_no_visual():
	run(pred_dir="out/predictions/tabletbench_wikitq/tabletbench_no_visual/")  # img_sources=['TABMWP', 'wikipedia']) # All: ['MMTab', 'seed_render', 'TABMWP', 'wikipedia'] Original = ['TABMWP', 'wikipedia']
	# Analysis
	#tabletbench_analysis(pred_dir="out/predictions/tabletbench_wikitq/tabletbench_no_visual/", metadata_key="categories")
	#tabletbench_analysis(pred_dir="out/predictions/tabletbench_wikitq/", metadata_key="img_size")
	#tabletbench_analysis(pred_dir="out/predictions/tabletbench_wikitq/", metadata_key="old_category")
	#tabletbench_analysis(pred_dir="out/predictions/tabletbench_wikitq/", metadata_key="lvl")

if __name__ == '__main__':
	#run(eval_files_dir="predictions/stage1.dem2_v1")
	#run(eval_files_dir="predictions/dem1.dem2_v1")
	#run(eval_files_dir="predictions/blind/dem1.dem2_v1_BLIND")
	#run(eval_files_dir="predictions/DocOwl1.5")
	#run(eval_files_dir="predictions/table_llama")
	#run(eval_files_dir="predictions/table_llava")
	#run(pred_dir="out/predictions/dev", img_sources=['TABMWP', 'wikipedia'])#img_sources=['TABMWP', 'wikipedia']) # All: ['MMTab', 'seed_render', 'TABMWP', 'wikipedia'] Original = ['TABMWP', 'wikipedia']
	#run(pred_dir="out/predictions/totto_dev/", exclude_img_sources=['wikipedia'])#img_sources=['TABMWP', 'wikipedia']) # All: ['MMTab', 'seed_render', 'TABMWP', 'wikipedia'] Original = ['TABMWP', 'wikipedia']


	#run(pred_dir="out/predictions/table_3/")#img_sources=['TABMWP', 'wikipedia']) # All: ['MMTab', 'seed_render', 'TABMWP', 'wikipedia'] Original = ['TABMWP', 'wikipedia']
	# TABLE 2
	#print_table_2()
	#print_table_3()
	#run(pred_dir="out/predictions/table_2_visual_analysis/")#img_sources=['TABMWP', 'wikipedia']) # All: ['MMTab', 'seed_render', 'TABMWP', 'wikipedia'] Original = ['TABMWP', 'wikipedia']
	#print_visual_feature_analysis_global()
	#print_table_gemma()
	print_table_tabletbench()
	#print_table_tabletbench_no_visual()
	#reduce("out/predictions/tabletbench_wikitq/")
	#print_table_others()