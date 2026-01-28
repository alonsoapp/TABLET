import io
import json
import os
import os.path

import statistics

import math
from bs4 import BeautifulSoup
from jsonlines import jsonlines
from pandas import DataFrame
from tqdm import tqdm
from PIL import Image
import matplotlib.ticker as mticker
from math import ceil
import seaborn as sns

from datasource.demeter import utils as demeter_utils
from datasource.table_instruct import utils as tabins_utils
from datasource.turl import utils as turl_utils
from datasource.hitab import utils as hitab_utils
from datasource.fetaqa import utils as fetaqa_utils
from datasource.tabfact import utils as tabfact_utils
from datasource.totto import utils as totto_utils
from datasource.docstruct4m import utils as docstruct4m_utils
from datasource.wikitq import utils as wikitq_utils
from datasource.pubtabnet import utils as pubtabnet_utils
from datasource.hybridqa import utils as hybridqa_utils
from datasource.mmtab import utils as mmtab_utils
from datasource.tabmwp import utils as tabmwp_utils
from datasource.tatqa import utils as tatqa_utils
from datasource.infotabs import utils as infotabs_utils
from datasource.wikibio import utils as wikibio_utils
from datasource.nsf import utils as nsf_utils
from datasource.statcan import utils as statcan_utils

from datasource.demeter.image_generation import *
from transformers import AutoTokenizer

from datasource.demeter.utils import MMTAB_SEED_DATASETS, EXPORTS_DIR
from datasource.utils import load_json, save_jsonl, save_json

from collections import Counter

from tools.visual_complexity_analysis import compute_table_complexity_score


def calc_demeter_tok_len(dem_flavour:str=None, base_model:str = "Qwen/Qwen2.5-VL-7B-Instruct", split:str = "train", stage:str = "all", force_run:bool = False):
	cache_file_path = os.path.join(CACHE_PATH, f"dem_tok_len_{dem_flavour}_{split}.jsonl")
	results = json.load(open(cache_file_path)) if not force_run and os.path.isfile(cache_file_path) else {}
	# Load the tokenizer
	tokenizer = AutoTokenizer.from_pretrained(base_model)
	for task in demeter_utils.FILE_NAMES[split].keys():
		if task in results:# and not task in {"ent_link", "rel_extraction"}:
			continue
		results[task] = []
		dataset = load_dataset(demeter_utils.DATASET_NAME, split, task, flavour=dem_flavour)
		for example in tqdm(dataset):
			results[task].append(len(tokenizer(example["input"], padding=False)["input_ids"]))
		save_json(cache_file_path, results)
	return results


def example_input_length_dist(dem_flavour:str=None, max_length:int = 3600, split:str = "train", log_scale:bool=False):
	dem_lens = calc_demeter_tok_len(dem_flavour, split=split)
	for task, lens in dem_lens.items():
		mean = statistics.mean(lens)
		std_dev = statistics.stdev(lens)
		print(f"{task}: |{min(lens)} - {max(int(mean-std_dev), min(lens))} |{math.ceil(mean)}| {min(int(mean+std_dev), max(lens))} - {max(lens)}| Examples lost {len([l for l in lens if l >= max_length])}/{len(lens)} ({len([l for l in lens if l >= max_length])/len(lens)*100:.1}%)")
	plot_token_length_distribution(dem_lens, log_scale=log_scale)


"""
def plot_token_length_distribution(token_lengths_by_task):
	""
	Calculates the mean and standard deviation for each task and plots them
	as a bar chart with error bars.

	Args:
		token_lengths_by_task (dict): A dictionary where keys are task names (str)
									  and values are lists of token lengths (int).
	""
	# --- 1. Data Preparation ---
	# Extract task names for the x-axis labels
	tasks = list(token_lengths_by_task.keys())

	# Calculate the mean for each task for the bar heights
	means = [statistics.mean(lengths) for lengths in token_lengths_by_task.values()]

	# Calculate the standard deviation for the error bars
	# Handle cases with less than 2 data points where stdev is not defined
	std_devs = []
	for lengths in token_lengths_by_task.values():
		if len(lengths) > 1:
			std_devs.append(statistics.stdev(lengths))
		else:
			std_devs.append(0)  # No deviation if there's only one point

	# --- 2. Plotting ---
	# Create a figure and an axes object for the plot
	fig, ax = plt.subplots(figsize=(12, 7))

	# Create the bar plot
	# - tasks: x-axis categories
	# - means: height of the bars
	# - yerr: size of the error bars (our standard deviation)
	# - capsize: adds the horizontal caps to the error bars for clarity
	ax.bar(tasks, means, yerr=std_devs, align='center', alpha=0.7, ecolor='black', capsize=10, color='skyblue')

	# --- 3. Aesthetics and Labels ---
	# Set the title and labels
	ax.set_title('Mean Token Length by Task with Standard Deviation', fontsize=16)
	ax.set_ylabel('Mean Token Length', fontsize=12)
	ax.set_xlabel('Task', fontsize=12)

	# Improve the layout
	ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=.25)
	plt.xticks(rotation=45, ha='right')  # Rotate x-axis labels to prevent overlap
	plt.tight_layout()  # Adjust plot to ensure everything fits without overlapping

	# --- 4. Display the Plot ---
	print("\n--- Displaying Plot ---")
	plt.show()
"""

import matplotlib.pyplot as plt
import statistics

def plot_token_length_distribution(token_lengths_by_task, log_scale: bool = False):
	"""
	Calculates the mean and standard deviation for each task and plots them
	as a bar chart with error bars.

	Args:
		token_lengths_by_task (dict): A dictionary where keys are task names (str)
									  and values are lists of token lengths (int).
		log_scale (bool): If True, plots the y-axis in log scale.
	"""
	# --- 1. Data Preparation ---
	tasks = list(token_lengths_by_task.keys())

	means = [statistics.mean(lengths) for lengths in token_lengths_by_task.values()]

	std_devs = []
	for lengths in token_lengths_by_task.values():
		if len(lengths) > 1:
			std_devs.append(statistics.stdev(lengths))
		else:
			std_devs.append(0)

	# --- 2. Plotting ---
	fig, ax = plt.subplots(figsize=(12, 7))

	ax.bar(
		tasks, means, yerr=std_devs,
		align='center', alpha=0.7,
		ecolor='black', capsize=10, color='skyblue'
	)

	# --- 3. Aesthetics and Labels ---
	ax.set_title('Mean Token Length by Task with Standard Deviation', fontsize=16)
	ax.set_ylabel('Mean Token Length', fontsize=12)
	ax.set_xlabel('Task', fontsize=12)

	# Optional log scale
	if log_scale:
		ax.set_yscale("log")
		ax.set_ylabel('Mean Token Length (log scale)', fontsize=12)

	ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=.25)
	plt.xticks(rotation=45, ha='right')
	plt.tight_layout()

	# --- 4. Display the Plot ---
	print("\n--- Displaying Plot ---")
	plt.show()


def analyze_crawling_errors(manifest_path:str):
	"""
	Error type total and error type per dataset
	:return:
	"""
	manifest = load_jsonl(manifest_path)
	report = load_jsonl(CRAWLING_REPORT_PATH)
	errors = [rep for rep in report if not rep["success"]]
	all_datasets = list(set([example["seed_dataset"] for example in manifest if example["img_source"] == "wikipedia"]))
	datasets_to_report = [all_datasets] + [[dataset] for dataset in all_datasets]

	# Build demeter_id to seed dataset name index
	id_to_dataset_seed = {example["demeter_table_id"]: example["seed_dataset"] for example in manifest}

	shutil.rmtree(ERROR_ANALYSIS_FOLDER, ignore_errors=True)
	os.makedirs(ERROR_ANALYSIS_FOLDER, exist_ok=True)
	for dataset_names in datasets_to_report:
		current_path = os.path.join(ERROR_ANALYSIS_FOLDER, "all" if len(dataset_names) == len(all_datasets) else "_".join(dataset_names))
		os.makedirs(current_path, exist_ok=True)
		total_tables = len([1 for table in manifest if table['seed_dataset'] in dataset_names])
		dataset_errors = [error for error in errors if id_to_dataset_seed[error["demeter_table_id"]] in dataset_names]
		total_errors = len(dataset_errors)
		# NoOldid
		no_old_id_errors = [error for error in dataset_errors if error["desc"] == NoOldid.DEFAULT_DESC]
		dataset_errors = [error for error in dataset_errors if error["desc"] != NoOldid.DEFAULT_DESC]
		save_jsonl(os.path.join(current_path, "no_oldid.jsonl"), no_old_id_errors)

		# Similarity score
		table_sim_threshold_errors = [error for error in dataset_errors if "Similarity score " in error["desc"]]
		dataset_errors = [error for error in dataset_errors if "Similarity score " not in error["desc"]]
		table_sim_threshold = [float(error["desc"].replace("Similarity score ",'').split(' ')[0]) for error in table_sim_threshold_errors]
		avg_sim = np.average(table_sim_threshold) if len(table_sim_threshold) > 0 else 0
		save_jsonl(os.path.join(current_path, "similarity.jsonl"), table_sim_threshold_errors)

		# No tables found
		no_table_errors = [error for error in dataset_errors if "Wikipedia webpage contains 0 tables: " in error["desc"]]
		dataset_errors = [error for error in dataset_errors if "Wikipedia webpage contains 0 tables: " not in error["desc"]]
		no_table_urls = [error["desc"].replace("Wikipedia webpage contains 0 tables: ",'') for error in no_table_errors]
		save_jsonl(os.path.join(current_path, "no_table_found.jsonl"), no_table_errors)

		# Selenium
		selenium_errors = [error for error in dataset_errors if "Message: [Exception" in error["desc"]]
		dataset_errors = [error for error in dataset_errors if "Message: [Exception" not in error["desc"]]
		save_jsonl(os.path.join(current_path, "selenium_errors.jsonl"), selenium_errors)

		# Argmax
		argmax_empty_sec_errors = [error for error in dataset_errors if 'attempt to get argmax of an empty sequence' in error["desc"]]
		dataset_errors = [error for error in dataset_errors if 'attempt to get argmax of an empty sequence' not in error["desc"]]
		save_jsonl(os.path.join(current_path, "argmax_empty_sec.jsonl"), argmax_empty_sec_errors)

		# Other
		save_jsonl(os.path.join(current_path, "other.jsonl"), dataset_errors)

		print(f"{'All' if len(dataset_names) == 4 else ', '.join(dataset_names)}")
		print(f"- Total errors: {total_errors} ({total_errors/total_tables*100:.2f}%)")
		print(f"- No oldid: {len(no_old_id_errors)} ({len(no_old_id_errors)/total_tables*100:.2f}%)")
		print(f"- Below sim threshold: {len(table_sim_threshold)} ({len(table_sim_threshold)/total_tables*100:.2f}%)")
		print(f"  - Avg sim (bellow): {avg_sim:.2}")
		print(f"- No tables found: {len(no_table_urls)} ({len(no_table_urls) / total_tables*100:.2f}%)")
		print(f"- Selenium errors: {len(selenium_errors)} ({len(selenium_errors) / total_tables*100:.2f}%)")
		print(f"- Argmax errors: {len(argmax_empty_sec_errors)} ({len(argmax_empty_sec_errors) / total_tables*100:.2f}%)")
		print(f"- Other: {len(dataset_errors)} ({len(dataset_errors) / total_tables*100:.2f}%)")
		print(f"----------------------------")

def build_dataset_trace_dict(manifest, src_datasets:set, force_build=False):
	num_path = f'out/dataset_status_report/'
	pickle_file_name = os.path.join(num_path, f'trace_dict.pickle')
	if not force_build and os.path.isfile(pickle_file_name):
		# Remove this file if either the manifest or the Demeter dataset changed (remember to read table_ids_to_demeter)
		with open(pickle_file_name, 'rb') as handle:
			return pickle.load(handle)
	else:
		os.makedirs(num_path, exist_ok=True)

		# result = {"TURL": {'ok': {"219hn_dem_table_id_712ei":{"train": {"col_type": ["af72ni_dem_id_h712ei"]}}}}}
		# seed_dataset | status | demeter_table_id | task | demeter_id
		# Initialize dictionary with all unique tables
		result = {}
		for man_example in tqdm(manifest, "Initializing result dict"):
			demeter_table_id = man_example["demeter_table_id"]
			dataset_name = man_example["seed_dataset"]
			status = "ok" if table_exists(demeter_table_id) else "err"
			if dataset_name not in result:
				result[dataset_name] = {}
			if status not in result[dataset_name]:
				result[dataset_name][status] = {}
			result[dataset_name][status][demeter_table_id] = {}

		for split in demeter_utils.FILE_NAMES.keys():
			for task_name in demeter_utils.FILE_NAMES[split].keys():
				file_name = demeter_utils.get_path(split, task_name)
				with open(file_name, 'r') as in_file:
					for line in tqdm(in_file, f"Loading stats for {task_name}"):
						line = six.ensure_text(line, "utf-8")
						example = json.loads(line)
						status = 'ok' if table_exists(demeter_table_id=example["demeter_table_id"]) else "err"
						table_id_dict = result[example["seed_dataset"]][status][example["demeter_table_id"]]
						if split not in table_id_dict:
							table_id_dict[split] = {}
						if task_name not in table_id_dict[split]:
							table_id_dict[split][task_name] = []
						table_id_dict[split][task_name].append(example["demeter_id"])

		# out/dataset_status_report
		with open(pickle_file_name, 'wb') as handle:
			pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
		return result

def load_trace_df(manifest=None, force_reindex=False):
	manifest = manifest if manifest is not None else load_jsonl(MANIFEST_PATH)
	stats_df_filename = f'out/dataset_status_report/df.csv'
	if not force_reindex and os.path.isfile(stats_df_filename):
		df = pd.read_csv(stats_df_filename, header=0)
	else:
		seed_datasets = set([example["seed_dataset"] for example in manifest])
		# trace_dict = {"TURL": {'ok': {"219hn_dem_table_id_712ei":{"train": {"col_type": ["af72ni_dem_id_h712ei"]}}}}}
		trace_dict = build_dataset_trace_dict(manifest, seed_datasets, force_build=force_reindex)
		print("Building dataframe...")
		stats_list = []
		indexed_manifest = reindex_by(manifest, "demeter_table_id", append_duplicates=False)
		for dataset_name, dataset_dict in trace_dict.items():
			for status, status_dict in dataset_dict.items():
				for demeter_table_id, table_dict in status_dict.items():
					img_source = "err" if status == "err" else indexed_manifest[demeter_table_id]["img_source"]
					if len(table_dict) == 0:
						stats_list.append([dataset_name, status, demeter_table_id, "unknown", "unused", "no_instruct_example", img_source])
					for split, split_tasks in table_dict.items():
						for task, demeter_ids in split_tasks.items():
							for demeter_id in demeter_ids:
								stats_list.append([dataset_name, status, demeter_table_id, split, task, demeter_id, img_source])

		df = pd.DataFrame(stats_list, columns=['seed_dataset', 'status', 'demeter_table_id', 'split', 'task', 'demeter_id', 'img_source'])
		df.to_csv(stats_df_filename)
	return df

def analyze_demeter(manifest_path, plot_figures:bool=True, force_reindex=False):
	# IMPORTANT: if manifest or datasets changed, set force_reindex = True
	manifest = load_jsonl(manifest_path)
	seed_datasets = set([example["seed_dataset"] for example in manifest])
	df_all = load_trace_df(manifest, force_reindex)

	# Color map for img_sources
	color_map = {'wikipedia': '#54D72C', 'err': '#B3B3B3', 'PubTabNet': '#2D91E5', 'DocStruct4M': '#FF9900',
				 'render': '#9467BD', 'TABMWP': '#E47ACA', 'MMTab': '#FFCB00'}

	# Unused tables (We don't know the split of the unused table so this analysis must be done before split)
	print("ALL: Unused table seed_dataset distribution")
	unused_examples = df_all[(df_all['task'] == 'unused') & (df_all['status'] == 'ok')]
	print(unused_examples["seed_dataset"].value_counts())
	print()
	# Example-wise distribution all -> {train, dev, test} -> {stage1, stage2}
	if plot_figures:
		df = df_all
		# Add stage column
		#df = df[0:200]
		df['dataset'] = demeter_utils.DATASET_NAME
		df['stage'] = df['task'].apply(lambda x: 'Stage 1' if x in demeter_utils.TASKS['stage1'] else ('Stage 2' if x in demeter_utils.TASKS['stage2'] else 'unknown'))
		df = df[df['task']!='unused']
		img_sources = df['img_source'].unique()
		#dataset_dim = go.parcats.Dimension(values=df.dataset, label="All")
		dataset_dim = go.parcats.Dimension(values=df.img_source, label="All")
		#src_dim = go.parcats.Dimension(values=df.img_source, label="src", categoryarray=list(img_sources))
		split_dim = go.parcats.Dimension(values=df.split, label="Split")
		stage_dim = go.parcats.Dimension(values=df.stage, label="Stage")

		# Create color array based on the mapping
		color = df.img_source.map(color_map)

		fig = go.Figure(data=[go.Parcats(dimensions=[dataset_dim, split_dim, stage_dim],
										 line={"shape": "hspline", "color": color},
										 #labelfont={'size': 18},
										 labelfont={'size': 42, 'family': 'Times'},
										 tickfont={'size': 28, 'family': 'Times'},
										 arrangement='freeform')])

		#fig.write_html(f"out/dataset_status_report/example_img_source.html")
		fig.write_image(f"out/dataset_status_report/example_img_source.png", height=1000, width=1600)

		# Example-wise table source distribution
		value_counts = df["img_source"].value_counts()
		img_sources = value_counts.index.tolist()
		counts = value_counts.values.tolist()
		plt.pie(counts, labels=img_sources, colors=[color_map[label] for label in color_map], autopct='%.0f%%')
		plt.title(f"Example-wise table source distribution for all")
		plt.show()


	for split in demeter_utils.FILE_NAMES.keys():
		for stage, tasks in demeter_utils.TASKS.items():
			df = df_all[(df_all["split"]==split)]
			df = df[(df["task"].isin(tasks))]

			total_examples = len(df["demeter_id"].unique())
			total_examples_ok = len(df[df['status']=='ok']["demeter_id"].unique())
			total_tables = len(df["demeter_table_id"].unique())
			total_tables_ok = len(df[df['status']=='ok']["demeter_table_id"].unique())
			total_tables_used = len(df[(df['task']!='unused') & (df['status']=='ok')]["demeter_table_id"].unique())
			print(f"------------------ {stage.upper()}:{split.upper()} ------------------")
			print(f"Total crawled tables: {total_tables_ok} ({total_tables_ok / total_tables * 100:.1f}% of all registered tables)")
			print(f"Used crawled tables: {total_tables_used} ({total_tables_used/total_tables_ok*100:.1f}% of crawled tables and {total_tables_used/total_tables*100:.1f}% of all registered tables)")
			print(f"Total examples ready {total_examples_ok} ({total_examples_ok/total_examples*100:.1f}% of all examples)")
			print("Source of all tables:")
			source_dist = {}
			for img_src in df["img_source"].unique().tolist():
				src_seed_total = len(df[(df["img_source"] == img_src)]["demeter_table_id"].unique())
				print(f'- {img_src}: {src_seed_total} ({src_seed_total / total_tables * 100:.1f}%)')
				source_dist[img_src] = src_seed_total

			assert all(elem in color_map.keys() for elem in df["img_source"].unique().tolist())

			if plot_figures:
				# Unique table source distribution
				plt.pie(list(source_dist.values()), labels=list(source_dist.keys()), colors=[color_map[label] for label in color_map], autopct='%.0f%%')
				plt.title(f'Table source distribution {stage.upper()}:{split.upper()}')
				plt.show()

				# Example-wise table source distribution
				value_counts = df["img_source"].value_counts()
				img_sources = value_counts.index.tolist()
				counts = value_counts.values.tolist()
				plt.pie(counts, labels=img_sources, colors=[color_map[label] for label in color_map], autopct='%.0f%%')
				plt.title(f"Example-wise table source distribution {stage.upper()}:{split.upper()}")
				plt.show()


			print()
			print("Example stats. Instruct examples per task")
			print("% of the examples (ok / all) for this task in the original seed dataset)")
			for task_name in demeter_utils.FILE_NAMES[split].keys():
				successful_examples_count =  len(df[(df['task']==task_name) & (df['status']=='ok')])
				examples_count = len(df[(df['task'] == task_name)])
				original_count = demeter_utils.ORIGINAL_EXAMPLE_COUNT[split][task_name]
				print(f"{task_name}: {successful_examples_count} ({successful_examples_count / original_count * 100 if original_count>0 else 100:.1f}% / {examples_count / original_count * 100 if original_count>0 else 100:.1f}%)")# {len(df[(df['task']==task_name)])}/{original_sizes[task_name]}")
			for seed_dataset in df["seed_dataset"].unique().tolist():
				print(f"-----{seed_dataset}-----")
				seed_total_tables = len(df[(df["seed_dataset"] == seed_dataset)]["demeter_table_id"].unique())
				seed_ok_tables = len(df[(df["seed_dataset"] == seed_dataset) & (df['status']=='ok')]["demeter_table_id"].unique())
				print(f'Tables acquired / Total listed tables: {seed_ok_tables}/{seed_total_tables} ({seed_ok_tables/seed_total_tables*100:.1f}%)')
				for img_src in df[(df["seed_dataset"]==seed_dataset)]["img_source"].unique().tolist():
					src_seed_total = len(df[(df["seed_dataset"]==seed_dataset) & (df["img_source"] == img_src)]["demeter_table_id"].unique())
					print(f'- {img_src}: {src_seed_total} ({src_seed_total/seed_total_tables*100:.1f}%)')
			print("\n")

			print("Instruct example sources (with available table/all instructions)")
			# Read all examples in demeter and get the dem_id and src_instruct_dataset
			src_instruct_dist:dict = {}
			src_instruct_dist_ok:dict = {}
			ok_demeter_table_ids = set(df[df['status']=='ok']['demeter_table_id'])
			for task_name in demeter_utils.FILE_NAMES[split].keys():
				file_name = demeter_utils.get_path(split, task_name)
				with open(file_name, 'r') as in_file:
					for line in tqdm(in_file, f"Loading stats for {task_name}"):
						line = six.ensure_text(line, "utf-8")
						example = json.loads(line)
						if example["src_instruct_dataset"] not in src_instruct_dist:
							src_instruct_dist[example["src_instruct_dataset"]] = 0
							src_instruct_dist_ok[example["src_instruct_dataset"]] = 0
						src_instruct_dist[example["src_instruct_dataset"]] += 1
						src_instruct_dist_ok[example["src_instruct_dataset"]] += 1 if example["demeter_table_id"] in ok_demeter_table_ids else 0
			sorted_src_instruct_dist = sorted(src_instruct_dist.items(), key=lambda item: item[1], reverse=True)
			total_instruct_examples = sum([val for val in src_instruct_dist.values()])
			total_instruct_examples_ok = sum([val for val in src_instruct_dist_ok.values()])
			for key, value in sorted_src_instruct_dist:
				value_ok = src_instruct_dist_ok[key]
				print(f"- {key}: {value_ok}/{value} ({value_ok/total_instruct_examples_ok*100:.1f}%/{value/total_instruct_examples*100:.1f}% of all {demeter_utils.DATASET_NAME} dataset)")
			print("\n")

			# Task distribution
			tasks = df["task"].unique()
			task_dist = {task:len(df[(df["task"] == task) & (df["status"] == 'ok')]) for task in tasks}
			print("Task distribution (with available table only)")
			for task, task_count in task_dist.items():
				print(f"- {task}: {task_count} ({task_count / sum(task_dist.values()) * 100:.1f}%)")
			print()

			if plot_figures:
				# Task distribution (pie chart)
				plt.figure(figsize=(10, 7))
				plt.pie(list(task_dist.values()), labels=list(task_dist.keys()), autopct='%1.1f%%', startangle=140,
						pctdistance=0.85, labeldistance=1.1,
						textprops={'fontsize': 14})
				plt.title(f"Task distribution for functional examples of {stage.upper()}:{split.upper()}")
				plt.show()

			if plot_figures and False:
				# Create dimensions
				# df = df[df["task"].isin(["col_type", "ent_link", "rel_extraction", "multi_grained_text_localization", "struct_aware_parse"])]
				# seed_datasets = [dat for dat in seed_datasets if dat in [turl_utils.DATASET_NAME, wikitq_utils.DATASET_NAME, pubtabnet_utils.DATASET_NAME]]

				ticktext = ["WikiTabQ" if name == wikitq_utils.DATASET_NAME else name for name in list(seed_datasets)]
				dataset_dim = go.parcats.Dimension(values=df.seed_dataset, label="Dataset", categoryarray=list(seed_datasets),
												   ticktext=ticktext)
				task_dim = go.parcats.Dimension(values=df.task, label="Task")

				# Create color array based on the mapping
				color = df.img_source.map(color_map)

				fig = go.Figure(data=[go.Parcats(dimensions=[dataset_dim, task_dim],
												 line={'color': color},
												 hoveron='color', hoverinfo='count',
												 labelfont={'size': 18, 'family': 'Times'},
												 tickfont={'size': 16, 'family': 'Times'},
												 arrangement='freeform')])

				fig.write_html(f"out/dataset_status_report/{split}.html")


	if plot_figures:
		# IMG size distribution
		img_size_df = pd.DataFrame(img_utils.IMG_SIZE_DF_BLUEPRINT.copy())
		for seed_dataset in seed_datasets:
			img_size_df = pd.concat([img_size_df, img_utils.img_sizes_in_dir(seed_dataset)], ignore_index=True)
		multiple_dist(img_size_df, "total_resolution", "folder_name", "Dataset", "Percentage", "Pixels")

# --------------------------------------------------------------------------------

def table_image_source():
	manifest = load_jsonl(MANIFEST_PATH)
	img_source = reindex_by(manifest, "img_source")
	for source, examples in img_source.items():
		print(f"{source}: {len(examples)} ({len(examples)/len(manifest)*100:.1f}%)")

def manifest_tables_not_found_in_resources():
	manifest = load_jsonl(MANIFEST_PATH)
	with get_db() as db:
		img_not_found_manifest = [ex for ex in manifest if not table_exists(demeter_table_id=ex["demeter_table_id"], seed_dataset=ex["seed_dataset"], db=db)]
		html_not_found_manifest = [ex for ex in manifest if not table_exists(demeter_table_id=ex["demeter_table_id"],
																			seed_dataset=ex["seed_dataset"], db=db, table_type="html")]

	dataset_img_not_found_manifest = reindex_by(img_not_found_manifest, "seed_dataset")
	dataset_html_not_found_manifest = reindex_by(html_not_found_manifest, "seed_dataset")
	if len(dataset_img_not_found_manifest) > 0:
		print("IMG not found")
		for k, v in dataset_img_not_found_manifest.items():
			print(f"{k}: {len(v)}")
	if len(dataset_html_not_found_manifest) > 0:
		print("HTML not found")
		for k, v in dataset_html_not_found_manifest.items():
			print(f"{k}: {len(v)}")

	all_html_keys = []
	for seed_dataset in reindex_by(manifest, "seed_dataset").keys():
		all_html_keys.extend(get_key(seed_dataset=seed_dataset, table_type="html", demeter_table_id="*"))

	all_img_keys = []
	for seed_dataset in reindex_by(manifest, "seed_dataset").keys():
		all_img_keys.extend(get_key(seed_dataset=seed_dataset, table_type="img", demeter_table_id="*"))

	all_html_ids = [os.path.basename(k).split(".")[0] for k in all_html_keys]
	all_img_ids = [os.path.basename(k).split(".")[0] for k in all_img_keys]

	html_ids_not_in_manifest = [k for k in all_html_ids if k not in manifest]
	img_ids_not_in_manifest = [k for k in all_img_ids if k not in manifest]
	print(f"HTMLs not in manifest: {len(html_ids_not_in_manifest)}")
	print(f"IMGs not in manifest: {len(img_ids_not_in_manifest)}")

def get_source_sample():
	manifest = load_jsonl(MANIFEST_PATH)
	ids_resources = [f.split(".")[0] for f in
					 os.listdir('/home/alonsoapp/Developer/PhD/Projects/Demeter/resources/tables/img/raw/TURL') if
					 os.path.isfile(
						 os.path.join('/home/alonsoapp/Developer/PhD/Projects/Demeter/resources/tables/img/raw/TURL',
									  f))]
	ids_manifest = reindex_by(manifest, "demeter_table_id", append_duplicates=False)
	turl_resources_maninfest = [ids_manifest[d] for d in ids_resources]
	len(reindex_by(turl_resources_maninfest, "seed_dataset").keys())
	source_resources_man = reindex_by(turl_resources_maninfest, "img_source")
	import random
	with get_db() as db:
		with get_db(db_path="out/sample/wikipedia") as out_db:
			sel_man = random.sample(source_resources_man["wikipedia"], k=50)
			for man in sel_man:
				add_table(get_table(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], db=db),
						  demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], db=out_db)

	with get_db() as db:
		with get_db(db_path="out/sample/seed_render") as out_db:
			sel_man = random.sample(source_resources_man["seed_render"], k=50)
			for man in sel_man:
				add_table(get_table(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], db=db),
						  demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], db=out_db)


def demeter_df_for_stats():
	"""
	Loads Demeter dataset into a df with only the information required to get stats
	["demeter_id", "demeter_table_id", "img_source", "seed_dataset", "src_instruct_dataset", "table_variant",  "task"]
	:return:
	"""
	cache_path = os.path.join(CACHE_PATH, "demeter_for_stats.parquet")
	if os.path.exists(cache_path):
		# Load from disk
		df = pd.read_parquet(cache_path)
		print("Loaded cached Demeter-for-stats DataFrame")
		return df
	columns_from_example = ["demeter_id", "demeter_table_id", "img_source", "seed_dataset",
			   "src_instruct_dataset", "table_variant", "split", "task"]
	columns_extra = ["status"]
	rows = []
	with get_db() as db:
		for split, tasks in demeter_utils.FILE_NAMES.items():
			for task, file_name in tasks.items():
				file_path = os.path.join(demeter_utils.ROOT_PATH, file_name)
				with open(file_path, "r", encoding="utf-8") as f:
					for line in tqdm(f, desc=f"Loading {task}"):
						example = json.loads(line)
						record = {k:example.get(k) for k in columns_from_example}
						record["status"] = "ok" if table_exists(example=example, split=split, db=db, variant=example["table_variant"]) else "err"
						rows.append(record)
	df = pd.DataFrame(rows, columns=columns_from_example+columns_extra)
	# Save to disk
	df.to_parquet(cache_path, index=False)
	return df

def add_split_to_demeter():
	for split, tasks in demeter_utils.FILE_NAMES.items():
		for task, file_name in tasks.items():
			file_path = os.path.join(demeter_utils.ROOT_PATH, file_name)
			updated_file_path = f"{file_path}.tmp"
			with jsonlines.open(updated_file_path, mode='w') as writer:
				with open(file_path, "r", encoding="utf-8") as f:
					for line in tqdm(f, desc=f"Updating {task}"):
						example = json.loads(line)
						example["split"] = split
						writer.write(example)
			os.remove(file_path)
			os.rename(updated_file_path, file_path)

def count_all_src_datasets(flavour=None):
	src_datasets = []
	for split, tasks in demeter_utils.FILE_NAMES.items():
		for task, file_name in tasks.items():
			file_path = demeter_utils.get_path(split, task, flavour)
			with open(file_path, "r", encoding="utf-8") as f:
				for line in tqdm(f, desc=f"Reading {task}"):
					example = json.loads(line)
					src_datasets.extend(list(example["src_example_ids"].keys()))
			src_datasets = list(set(src_datasets))
	src_datasets = list(set(src_datasets))
	print(f"Total: {len(src_datasets)}")
	print(", ".join(src_datasets))

def examplewise_img_source(flavour):
	"""
	This functionality is duplicated. Turns out count_demeter_examples already does an example-wise count
	:param flavour:
	:return:
	"""
	pubtabnet_tasks = []
	structure_aware_sources = defaultdict(int)
	img_source = defaultdict(int)
	for split, tasks in demeter_utils.FILE_NAMES.items():
		for task, file_name in tasks.items():
			file_path = demeter_utils.get_path(split, task, flavour)
			with open(file_path, "r", encoding="utf-8") as f:
				for line in tqdm(f, desc=f"Reading {task}"):
					example = json.loads(line)
					img_source[example["img_source"]]+=1
					if example["img_source"] == pubtabnet_utils.DATASET_NAME:
						pubtabnet_tasks.append(task)
					if task == "struct_aware_parse":
						structure_aware_sources[example["img_source"]] += 1
	total = sum([v for k,v in img_source.items()])
	for k, v in img_source.items():
		print(f"{k}: {v} ({v/total*100:5.1f}%)")
	print(f"PubTabNet tasks: {', '.join(list(set(pubtabnet_tasks)))}")
	print(f"Structure aware sources:")
	total = sum([v for k, v in structure_aware_sources.items()])
	for k, v in structure_aware_sources.items():
		print(f"{k}: {v} ({v/total*100:5.1f}%)")

def imgwise_img_source():
	manifest = load_jsonl(MANIFEST_PATH)
	idx_man = reindex_by(manifest, "img_source")
	total = sum([len(v) for k,v in idx_man.items()])
	for k, v in idx_man.items():
		print(f"{k}: {len(v)} ({len(v)/total*100:5.1f}%)")


# --- 1) Tasks in order of frequency (as given) ---
TASK_ORDER = [
	"col_type",
	"ent_link",
	"wikibio",
	"table_instruction",
	"struct_aware_parse",
	"totto",
	"tabfact",
	"hybridqa",
	"rel_extraction",
	"tabmwp",
	"infotabs",
	"wikitq",
	"table_size_detection",
	"table_cell_extraction",
	"row_column_extraction",
	"table_cell_location",
	"merged_cell_detection",
	"hitab",
	"table_recognition",
	"fetaqa",
	"tat-qa",
]

# --- 2) Elegant, ICLR-friendly palette (21 distinct colors) ---
# Muted/modern tones, balanced for print and color-blind friendliness.
# (Manually curated from Tableau/D3-inspired hues + slight tweaks)
TASK_COLORS_21 = [
	"#4E79A7",  # 1  col_type          (medium blue)
	"#F28E2B",  # 2  ent_link          (orange)
	"#E15759",  # 3  wikibio           (coral red)
	"#76B7B2",  # 4  table_instruction (teal)
	"#59A14F",  # 5  struct_aware_parse (green)
	"#EDC948",  # 6  totto             (golden yellow)
	"#B07AA1",  # 7  tabfact           (purple)
	"#FF9D9A",  # 8  hybridqa          (soft salmon)
	"#9C755F",  # 9  rel_extraction    (brown)
	"#86BCB6",  # 10 tabmwp            (turquoise grey)
	"#8A84A3",  # 11 infotabs          (lavender grey)
	"#73A857",  # 12 wikitq            (fresh green)
	"#F1CE63",  # 13 table_size_detection (amber)
	"#C4A6C9",  # 14 table_cell_extraction (dusty lilac)
	"#A0CBE8",  # 15 row_column_extraction (sky blue)
	"#F5B97F",  # 16 table_cell_location (peach)
	"#B6D7B9",  # 17 merged_cell_detection (mint green)
	"#D37295",  # 18 hitab             (rose magenta)
	"#CFC0A9",  # 19 table_recognition (taupe grey)
	"#8CCFC1",  # 20 fetaqa            (seafoam)
	"#A9A7D0",  # 21 tat-qa            (soft periwinkle)
]

OTHER_COLOR = "#A7A7A7"  # grey for "Other"

def get_task_color_map():
	"""
	Returns a stable {task: color} mapping for all known tasks,
	plus the 'Other' bucket in grey.
	"""
	return {t: c for t, c in zip(TASK_ORDER, TASK_COLORS_21)} | {"Other": OTHER_COLOR}

def plot_pie_by_column(
	df,
	column,
	filters=None,
	exclude_filters=None,
	title=None,
	figsize=(7.5, 7.5),
	startangle=140,
	group_below_pct=0.0,     # e.g., 1.0 groups <1% into "Other"
	min_pct_for_label=0.4,   # hide labels for ultra-tiny slices
	font_size=10,
	line_width=1.0,
	line_alpha=0.9,
	label_radius_factor=1.20,
	min_vsep=0.06,
	task_color_map=None,     # <-- NEW: pass get_task_color_map()
):
	data = df.copy()

	# Include filters
	if filters:
		for k, v in filters.items():
			if isinstance(v, (list, tuple, set)):
				data = data[data[k].isin(v)]
			else:
				data = data[data[k] == v]

	# Exclude filters
	if exclude_filters:
		for k, v in exclude_filters.items():
			if not isinstance(v, (list, tuple, set)):
				v = [v]
			data = data[~data[k].isin(v)]

	counts = data[column].value_counts()
	if counts.empty:
		raise ValueError("No data left after applying filters.")

	# Group tiny slices into "Other"
	total = counts.sum()
	pct = counts / total * 100.0
	if group_below_pct and group_below_pct > 0:
		small = pct < group_below_pct
		if small.any():
			other = counts[small].sum()
			counts = counts[~small]
			counts.loc["Other"] = other

	labels = counts.index.tolist()
	sizes  = counts.values.astype(float)

	# Colors from mapping (with deterministic fallback)
	if task_color_map is None:
		task_color_map = get_task_color_map()

	fallback_palette = TASK_COLORS_21  # reuse the curated set
	def color_for(label, idx):
		if label in task_color_map:
			return task_color_map[label]
		# fallback: deterministic pick based on label hash
		return fallback_palette[hash(label) % len(fallback_palette)]

	slice_colors = [color_for(lbl, i) for i, lbl in enumerate(labels)]

	fig, ax = plt.subplots(figsize=figsize)
	wedges, _ = ax.pie(
		sizes,
		startangle=startangle,
		colors=slice_colors,
		labels=None,
		wedgeprops=dict(linewidth=0.6, edgecolor="white"),
	)
	ax.set_aspect('equal')

	# Collect wedge info
	infos = []
	S = sizes.sum()
	for i, w in enumerate(wedges):
		mid_deg = 0.5 * (w.theta1 + w.theta2)
		mid_rad = np.deg2rad(mid_deg)
		frac = sizes[i] / S
		infos.append({
			"i": i,
			"label": labels[i],
			"percent": 100 * frac,
			"mid_deg": mid_deg,
			"mid_rad": mid_rad,
			"color": slice_colors[i],
		})

	# Filter tiny labels
	infos = [d for d in infos if d["percent"] >= min_pct_for_label]

	# Split sides
	right = [d for d in infos if np.cos(d["mid_rad"]) >= 0]
	left  = [d for d in infos if np.cos(d["mid_rad"]) <  0]
	right.sort(key=lambda d: -np.sin(d["mid_rad"]))
	left.sort(key=lambda d: -np.sin(d["mid_rad"]))

	def assign_y_positions(items, ax, min_vsep):
		ys_nat = [np.sin(it["mid_rad"]) for it in items]
		y_axes = []
		for y in ys_nat:
			disp = ax.transData.transform((0, y))
			_, yA = ax.transAxes.inverted().transform(disp)
			y_axes.append(yA)
		placed = []
		for y in y_axes:
			if not placed:
				placed.append(y)
			else:
				yp = y
				if yp > placed[-1] - min_vsep:
					yp = placed[-1] - min_vsep
				placed.append(yp)
		placed = [min(0.98, max(0.02, y)) for y in placed]
		for it, ya in zip(items, placed):
			it["y_axes"] = ya

	assign_y_positions(right, ax, min_vsep)
	assign_y_positions(left, ax, min_vsep)

	r = 1.0
	label_r = r * label_radius_factor

	def axes_to_data_y(y_axes):
		xD, yD = ax.transData.inverted().transform(
			ax.transAxes.transform((0.5, y_axes))
		)
		return yD

	# Right side
	for it in right:
		ang = it["mid_rad"]
		y_data = axes_to_data_y(it["y_axes"])
		x_text = label_r
		x_w = np.cos(ang) * r
		y_w = np.sin(ang) * r
		x_mid = (x_w + x_text) / 2.0
		y_mid = (y_w + y_data) / 2.0
		txt = f'{it["label"]} ({it["percent"]:.1f}%)'
		# text box
		ax.annotate(
			txt, xy=(x_w, y_w), xytext=(x_text, y_data),
			ha="left", va="center", fontsize=font_size,
			bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.9),
		)
		# leader line with slice color
		ax.plot([x_w, x_mid, x_text], [y_w, y_mid, y_data],
				lw=line_width, alpha=line_alpha, solid_capstyle="round",
				color=it["color"])

	# Left side
	for it in left:
		ang = it["mid_rad"]
		y_data = axes_to_data_y(it["y_axes"])
		x_text = -label_r
		x_w = np.cos(ang) * r
		y_w = np.sin(ang) * r
		x_mid = (x_w + x_text) / 2.0
		y_mid = (y_w + y_data) / 2.0
		txt = f'{it["label"]} ({it["percent"]:.1f}%)'
		ax.annotate(
			txt, xy=(x_w, y_w), xytext=(x_text, y_data),
			ha="right", va="center", fontsize=font_size,
			bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.9),
		)
		ax.plot([x_w, x_mid, x_text], [y_w, y_mid, y_data],
				lw=line_width, alpha=line_alpha, solid_capstyle="round",
				color=it["color"])

	if title:
		ax.set_title(title, fontsize=13, pad=10)

	plt.margins(0.05)
	plt.tight_layout()
	plt.show()
	return fig, ax

def plot_pie_by_column_old(
	df,
	column,
	filters=None,
	exclude_filters=None,
	title=None,
	figsize=(6, 6),
	colors=None
):
	"""
	Plots a pie chart counting the values in a column, with optional inclusion and exclusion filters.

	Args:
		df (pd.DataFrame): The input DataFrame.
		column (str): Column to count.
		filters (dict, optional): Filters to apply (e.g. {"split": "train"}).
		exclude_filters (dict, optional): Filters to exclude values (e.g. {"task": ["ent_link"]}).
		title (str, optional): Title of the plot.
		figsize (tuple): Size of the figure.
		colors (list, optional): Colors for pie chart.
	"""
	data = df.copy()

	# Apply inclusion filters
	if filters:
		for key, value in filters.items():
			data = data[data[key] == value]

	# Apply exclusion filters
	if exclude_filters:
		for key, values in exclude_filters.items():
			data = data[~data[key].isin(values)]

	counts = data[column].value_counts()

	plt.figure(figsize=figsize)
	plt.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=140, colors=colors)
	plt.title(title or f"Distribution of {column}", fontsize=14)
	plt.axis('equal')
	plt.tight_layout()
	plt.show()

def count_demeter_examples(flavour:str=None, drop_tasks=None):
	df = demeter_df_for_stats()
	if flavour is not None:
		dem_flavours = build_flavour_recipes(df_for_stats=df)
		df = df[df["demeter_id"].isin(dem_flavours[flavour])]

	# Total examples
	total = len(df["demeter_id"])
	print(f'Total examples (all): {total}')
	df_ok = df[df["status"]=="ok"]
	total_ok = len(df_ok["demeter_id"])
	print(f'Total examples (ok): {total_ok} ({total_ok/total*100:.1f})')
	# Distr. of img_source ALL
	value_counts = df_ok["img_source"].value_counts(dropna=False)
	print("Distr. of img_source")
	for value, count in value_counts.items():
		percent = (count / total_ok) * 100
		print(f"{str(value):>30}: {count:>5} ({percent:5.1f}%)")
	#plot_pie_by_column(df, column="img_source", filters={"status": "ok"}, title="Img source Distribution (All, OK, Excluding Specific Tasks)")
	#plot_pie_by_column(df, column="img_source", filters={"split": "train", "status": "ok"}, title="Img source Distribution (Train, OK, Excluding Specific Tasks)")
	#plot_pie_by_column(df, column="img_source", filters={"split": "test", "status": "ok"}, title="Img source Distribution (Test, OK, Excluding Specific Tasks)")

	# Dist. of img_source PER TASK
	# Total number of records per task (used for percentages)
	# Drop unwanted tasks
	if drop_tasks is not None:
		df_ok = df_ok[~df_ok["task"].isin(drop_tasks)]
	task_counts = df_ok["task"].value_counts()
	count_df = make_task_split_counts(df_ok)
	print(count_df.to_latex(index=False, na_rep="0", escape=False))
	#plot_counts_with_percent_labels_per_split(df_ok)
	# Group by task and img_source (including NaNs)
	grouped = df_ok.groupby("task")["img_source"].value_counts(dropna=False)

	# Go through each task
	task_img_source = {}
	for task in sorted(df_ok["task"].dropna().unique()):
		print(f"\n{task}")

		# Total records for this task
		total = task_counts[task]

		# Get value counts for this task
		task_img_counts = grouped[task]
		latex_task = task.replace("_", "\\_")
		task_img_source[latex_task] = {}
		for img_source, count in task_img_counts.items():
			label = "None" if pd.isna(img_source) else str(img_source)
			percent = (count / total) * 100
			print(f"    {label:>25}: {count:>5} ({percent:5.2f}%)")
			latex_label = label.replace("_", "\\_")
			latex_label = f"{latex_label} (\\%)"
			task_img_source[latex_task][latex_label] = f"{percent:5.1f}"
	df_latex = pd.DataFrame.from_dict(task_img_source, orient="index")
	df_latex = df_latex.reset_index().rename(columns={"index": "Task"})
	#print(df_latex.to_latex(index=False, na_rep="0", escape=False))

	"""
	plot_pie_by_column(
		df,
		column="task",
		filters={"split": "train", "status": "ok"},
		title="Task Distribution (Train, OK, Excluding Specific Tasks)"
	)
	"""
	fig, ax = plot_pie_by_column(
		df,
		column="task",
		filters={"split": "train", "status": "ok"},
		title="",
		group_below_pct=1.0,
		min_pct_for_label=0.4,
		task_color_map=get_task_color_map(),
		font_size=12
	)

	# Save as vector PDF (best for papers)
	fig.savefig(f"./out/plots/{flavour.lower()}task_pie.pdf", format="pdf", bbox_inches="tight")

	# Optional: also export a high-DPI PNG if you want raster (for slides, etc.)
	#fig.savefig("task_distribution.png", dpi=600, bbox_inches="tight")

	"""
	plot_pie_by_column(
		df,
		column="task",
		filters={"split": "train", "status": "ok"},
		exclude_filters={"task": ["ent_link", "col_type", "wikibio", "struct_aware_parse"]},
		title="Task Distribution (Train, OK, Excluding Specific Tasks)"
	)
	"""
def make_task_split_counts(df, split_col="split", task_col="task", seed_col="seed_dataset"):
	"""
	Returns a DataFrame with one row per task and one column per split (train/dev/test/etc.)
	showing counts with percentages relative to the total of that split.
	Adds a column with the unique seed_datasets for each task.
	"""
	# Counts by (task, split)
	counts = (
		df.groupby([task_col, split_col])
		  .size()
		  .reset_index(name="count")
	)

	# Pivot into wide format
	counts_pivot = counts.pivot(index=task_col, columns=split_col, values="count")
	counts_pivot = counts_pivot.fillna(0).astype(int)

	# Totals per split
	totals = counts_pivot.sum(axis=0)

	# Format count + percentage
	def fmt(val, split):
		if totals[split] == 0:
			return f"{val} (0.0\\%)"
		pct = 100 * val / totals[split]
		return f"{val:,} ({pct:.1f}\\%)"

	counts_fmt = counts_pivot.copy().astype(str)
	for split in counts_pivot.columns:
		counts_fmt[split] = counts_pivot[split].apply(lambda v: fmt(v, split))

	# Ensure columns ordered train, dev, test if present
	desired_order = [c for c in ["train", "dev", "test"] if c in counts_fmt.columns]
	other_cols = [c for c in counts_fmt.columns if c not in desired_order]
	counts_fmt = counts_fmt[desired_order + other_cols]

	# Collect seed datasets per task
	seed_map = (
		df.groupby(task_col)[seed_col]
		  .apply(lambda x: ", ".join(sorted(set(x))))
	)

	# Add as new column
	counts_fmt.insert(0, "seed_datasets", counts_fmt.index.map(seed_map))
	counts_fmt = counts_fmt.reset_index().rename(columns={"index": task_col})
	counts_fmt[task_col] = counts_fmt[task_col].str.replace("_", "\\_", regex=False)
	#counts_fmt = counts_fmt.drop(columns=["seed_datasets"])
	return counts_fmt

def plot_counts_with_percent_labels_per_split(
	df, split_col="split", task_col="task",
	title_prefix="Task distribution", sort_by="percentage",
	palette="viridis"
):
	"""
	Makes one horizontal bar chart per split:
	  - X axis: counts (no scientific notation, with thousands separators).
	  - Bar labels: "count (xx.x%)".
	  - Sorted descending by 'percentage' (default) or 'count').
	  - Bars colored using a seaborn palette.
	"""
	# Count (split, task)
	counts = (
		df.groupby([split_col, task_col])
		  .size()
		  .reset_index(name="count")
	)

	# Percentage within each split
	counts["percentage"] = counts.groupby(split_col)["count"].transform(
		lambda x: 100 * x / x.sum()
	)

	# One figure per split
	for split_val, sub in counts.groupby(split_col):
		# Sort
		key = "percentage" if sort_by == "percentage" else "count"
		sub_sorted = sub.sort_values(key, ascending=False).reset_index(drop=True)

		tasks = sub_sorted[task_col].astype(str).tolist()
		cnts  = sub_sorted["count"].tolist()
		pct   = sub_sorted["percentage"].tolist()

		# Colors from seaborn
		colors = sns.color_palette(palette, n_colors=len(tasks))

		# Figure height scales with number of tasks
		h = max(4, 0.42 * len(tasks))
		fig, ax = plt.subplots(figsize=(10, h))

		# Horizontal bars with seaborn colors
		y_pos = range(len(tasks))
		ax.barh(y_pos, cnts, color=colors)

		# Task labels on y-axis
		ax.set_yticks(y_pos)
		ax.set_yticklabels(tasks)

		# Largest bar on top
		ax.invert_yaxis()

		# Axis labels & title
		ax.set_xlabel("Count")
		ax.set_title(f"{title_prefix} for {split_val} split")

		# Format X axis
		ax.ticklabel_format(style="plain", axis="x")
		ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

		# Add "count (xx.x%)" labels
		max_cnt = max(cnts) if cnts else 0
		offset = max(1, 0.01 * max_cnt)

		for i, (c, p) in enumerate(zip(cnts, pct)):
			label = f"{c:,.0f} ({p:.1f}%)"
			ax.text(
				c + offset,
				i,
				label,
				va="center"
			)

		# Extend x-limit
		ax.set_xlim(0, max_cnt + 4 * offset)

		plt.tight_layout()
		plt.show()

def selenium_info():
	driver = load_selenium_driver()
	# Get Firefox version
	print("Browser version:", driver.capabilities["browserVersion"])
	# Get GeckoDriver version
	print("GeckoDriver version:", driver.capabilities["moz:geckodriverVersion"])
	ratio = driver.execute_script("return window.devicePixelRatio;")
	print("Device pixel ratio:", ratio)
	driver.quit()

def build_flavour_recipes(split_caps:dict = None, mix_cap_extra:int=20_000, df_for_stats:DataFrame=None) -> Dict[str, set]:
	"""
	Gets four sets of demeter_ids that will comprise the examples included in: Balanced-original, Unbalanced-original,
	Balanced-mix, Unbalanced-mix for the given split (typically train cos we only cap train  examples)
	A: Balanced-original
	- All examples from wiki/original with a cap of 120k
	B: Unbalanced-original
	- All examples from wiki/original
	C: Balanced-mix
	- All examples with a cap of 140k (20k extra are render\_seed)
	D: Unbalanced-mix
	- All examples
	:return:
	"""
	df_all = demeter_df_for_stats() if df_for_stats is None else df_for_stats
	"""
	rows = []
	columns_from_example = ["demeter_id", "demeter_table_id", "img_source", "seed_dataset",
							"src_instruct_dataset", "table_variant", "split", "task"]
	columns_extra = ["status"]
	with get_db() as db:
		split = "train"
		tasks = {"table_recognition": "table_recognition_train.jsonl"}
		for task, file_name in tasks.items():
			file_path = os.path.join(demeter_utils.ROOT_PATH, file_name)
			with open(file_path, "r", encoding="utf-8") as f:
				for line in tqdm(f, desc=f"Loading {task}"):
					example = json.loads(line)
					record = {k:example.get(k) for k in columns_from_example}
					record["status"] = "ok" if table_exists(example=example, split=split, db=db, variant=example["table_variant"]) else "err"
					rows.append(record)
	df = pd.DataFrame(rows, columns=columns_from_example + columns_extra)
	df_all = pd.concat([df_all, df], ignore_index=True)
	cache_path = os.path.join(CACHE_PATH, "demeter_for_stats.parquet")
	df_all.to_parquet(cache_path, index=False)
	"""
	df_all = df_all[df_all["status"] == "ok"]

	split_caps = split_caps if split_caps is not None else {"train": 120_000, "dev":len(df_all), "test":len(df_all)}

	rng = np.random.default_rng(seed=117)

	result = defaultdict(list)
	for split in ["train", "dev", "test"]:
		org_cap = split_caps[split]
		mix_cap = org_cap + mix_cap_extra

		df = df_all[df_all["split"] == split]
		# Store demeter_ids for each list
		list_A = []
		list_B = []
		list_C = []
		list_D = df["demeter_id"].tolist()

		# Get all unique tasks
		tasks = df["task"].dropna().unique()

		for task in tasks:
			# Records for this task
			df_task = df[df["task"] == task]

			# A: non-seed_render, max 120k randomly
			non_seed = df_task[df_task["img_source"] != "seed_render"]
			non_seed_ids = non_seed["demeter_id"].tolist()

			if len(non_seed_ids) > org_cap:
				sampled_A = rng.choice(non_seed_ids, size=org_cap, replace=False).tolist()
			else:
				sampled_A = non_seed_ids

			list_A.extend(sampled_A)

			# B: non-seed_render, all of them
			list_B.extend(non_seed_ids)

			# C: A (non-seed_render, capped) + up to 20k seed_render
			seed_render = df_task[df_task["img_source"] == "seed_render"]
			remaining_needed = max(0, mix_cap - len(sampled_A))

			seed_render_ids = seed_render["demeter_id"].tolist()
			if remaining_needed > 0:
				if len(seed_render_ids) > remaining_needed:
					sampled_seed = rng.choice(seed_render_ids, size=remaining_needed, replace=False).tolist()
				else:
					sampled_seed = seed_render_ids
			else:
				sampled_seed = []

			list_C.extend(sampled_A + sampled_seed)
		result["Balanced-original"].extend(list_A)
		result["Unbalanced-original"].extend(list_B)
		result["Balanced-mix"].extend(list_C)
		result["Unbalanced-mix"].extend(list_D)
	return {str(k):set(v) for k, v in result.items()}


def find_small_png_images(root_path):
	small_images = []

	for dirpath, _, filenames in os.walk(root_path):
		for filename in filenames:
			if filename.lower().endswith('.png'):
				image_path = os.path.join(dirpath, filename)
				try:
					with Image.open(image_path) as img:
						width, height = img.size
						if width < 28 or height < 28:
							small_images.append(image_path)
				except Exception as e:
					print(f"Could not open {image_path}: {e}")

	return small_images

def find_all_small_images():
	for path in [os.path.join(EXPORTS_DIR, flavour, "tables") for flavour in ["MMTab_mixed", "MMTab_wiki", "MMTab_wiki-aligned", "MMTab_mixed-aligned"]]:
		small_imgs = find_small_png_images(path)
		if len(small_imgs) > 0:
			print(path)
			for mini_path in small_imgs:
				print(f"- {mini_path}\n")

def mmtab_stats():
	idx_mmtab = reindex_by(load_dataset(mmtab_utils.DATASET_NAME, split="train"), "id", key_process_fn=lambda a: a.split("_")[0])
	print("Train")
	for k, v in idx_mmtab.items():
		print(f"{k}: {len(v)}")

	idx_mmtab = reindex_by(load_dataset(mmtab_utils.DATASET_NAME, split="test"), "item_id", key_process_fn=lambda a: a.split("_")[0])
	print("Test")
	for k, v in idx_mmtab.items():
		print(f"{k}: {len(v)}")

def mmtab_vs_demeter():
	tasks = []
	tasks.extend(["rotowire", "tabmcq", "ait-qa", "pubhealthtab"])
	results = {"train": {"MMTab": {}, "Demeter": {}, "Original": {}}, "dev":{}, "test":{}}
	splits = ["train", "dev", "test"]
	for split in splits:
		dataset_names = [mmtab_utils.DATASET_NAME, demeter_utils.DATASET_NAME, "Original"]
		for dataset_name in dataset_names:
			pass
	pass

def mmatab_stats(flavour):
	result = {}
	for file_name in glob.glob(os.path.join(demeter_utils.EXPORTS_DIR, flavour, "*.jsonl")):
		dataset = load_jsonl(file_name)
		task = dataset[0]["task"]
		idx_dataset = reindex_by(dataset, "img_source")
		if mmtab_utils.DATASET_NAME in idx_dataset:
			idx_dataset = idx_dataset | {f"{k}:{mmtab_utils.DATASET_NAME}": v for k, v in reindex_by(idx_dataset.pop(mmtab_utils.DATASET_NAME), "table_seed_dataset").items()}
		count_dataset = {k: len(v) for k, v in idx_dataset.items()}
		if task in result:
			result[task] = Counter(result[task]) + Counter(count_dataset)
		else:
			result[task] = count_dataset

	# collect sums per dataset
	dataset_totals = defaultdict(int)

	for task, datasets in result.items():
		for ds, count in datasets.items():
			dataset_totals[ds] += count

	# compute grand total
	grand_total = sum(dataset_totals.values())

	# print results
	print(f"{'Dataset':<20} {'Total':>10} {'Percentage':>10}")
	print("-" * 42)
	for ds, total in sorted(dataset_totals.items(), key=lambda x: -x[1]):
		pct = total / grand_total * 100
		print(f"{ds:<20} {total:>10,} {pct:9.1f}%")

	print("-" * 42)
	print(f"{'TOTAL':<20} {grand_total:>10,} {100.0:9.1f}%")

def mix_org_degradation():
	# We hardcode the results from previous functions, we will work on making it dynamic from the results
	data = {
		#"wikibio_mix": [2.5, 5.3, 12.2, 5.4, 13.0],  # already present
		"wikibio_org": [2.5, 4.8, 11.5, 12.0],  # already present
		#"wikibio_synth": [2.0, 11.5, 9.8, 5.4, 11.2],  # from latex (0-shot, synth-B, org-B_synth, mmtabma, mix)
		"wikibio_synth": [2.0, 11.3, 9.6, 10.3],  # from latex (0-shot, synth-B, org-B_synth, mmtabma, mix)

		#"totto_mix": [None, None, None, None, None],  # no values
		"totto_org": [8.9, 14.4, 15.9, 14.1],
		#"totto_synth": [None, None, None, None, None],  # all “-” in latex
		"totto_synth": [10.8, 12.4, 13.7, 12.5],  # all “-” in latex

		#"wikitq_mix": [50.9, 56.2, 55.7, 55.3, 56.1],
		"wikitq_org": [50.8, 56.5, 56.2, 56.5],
		#"wikitq_synth": [57.2, 58.1, 58.3, 55.3, 58.6],
		"wikitq_synth": [57.7, 58.4, 58.5, 58.9],

		# "tabmwp_mix":   [52.0, 84.3, 84.1, 84.5, 84.4],
		# "tabmwp_org":   [52.0, 84.3, 84.1, 84.5, 84.3],
		#"tabmwp_org": [52.1, 84.3, 84.1, 84.5, 84.4],  # from latex (no mix/synth cols)

		#"hitab_mix": [18.1, 27.5, 29.1, 31.9, 33.2],
		"hitab_org": [2.5, 16.0, 24.7, 26.9],
		#"hitab_synth": [19.5, 28.7, 30.1, 31.9, 33.9],
		"hitab_synth": [11.1, 33.5, 35.1, 38.5],

		#"tabfact_mix": [65.3, 63.3, 62.5, 69.7, 68.2],
		"tabfact_org": [59.4, 65.5, 63.7, 70.0],
		#"tabfact_synth": [69.9, 63.2, 62.6, 69.7, 68.4],
		"tabfact_synth": [70.4, 63.1, 62.1, 68.2],

		#"fetaqa_mix": [9.7, 27.6, 27.8, 28.1, 28.1],
		"fetaqa_org": [9.8, 27.9, 28.4, 28.5],
		#"fetaqa_synth": [9.9, 28.1, 28.0, 28.1, 28.4],
		"fetaqa_synth": [9.9, 28.6, 28.4, 28.6],

		# "tatqa_mix":    [48.7, 33.4, 33.0, 53.1, 52.5],
		# "tatqa_org":    [None, None, None, None, None],
		#"tatqa_org": [48.7, 33.4, 33.0, 53.1, 52.5],  # latex only has org col

		"infotabs_org": [66.4, 51.8, 48.7, 55.5],
		"infotabs_synth": [71.0, 52.4, 51.4, 60.3],
	}

	index = [
		"0-Shot",
		"\datasetname-\\textsf{B}$_{\\text{synth}}$",
		"\datasetname-\\textsf{B}$_{\\text{org}}$",
		"\datasetname-\\textsf{B}$_{\\text{mix}}$",
	]

	df = pd.DataFrame(data, index=index)

	# --- Example usage (with your df from earlier) ---
	latex_str, diffs_numeric, score = diffs_latex(df)
	print(latex_str)

import pandas as pd
import numpy as np

def diffs_latex(
	df: pd.DataFrame,
	tasks_order=("wikibio", "totto", "wikitq", "hitab", "tabfact", "fetaqa", "infotabs"),
	bleu_tasks=("wikibio", "totto", "fetaqa"),
	acc_tasks=("wikitq", "tabfact", "infotabs"),
	f1_tasks=("hitab",),
	method="percent",  # "percent" | "rank" | "zscore" (for Degradation Score)
	eps=1e-9,
	caption=("Score difference (org $-$ synth) for MMTab models on lossless "
			 "vs synthetic visualizations. Totals are summed separately for "
			 "BLEU, accuracy (acc), and F1; the Degradation Score is a unit-less "
			 "normalized aggregate (more negative = worse)."),
	label="tab:org_minus_synth"
):
	"""
	Build a LaTeX table of (org - synth) per task, with metric-specific totals plus a
	unit-less Degradation Score aggregated across metric families.

	Returns:
	  latex_str, diffs_numeric, score_series
	"""

	# ---------- per-task diffs (org - synth) ----------
	diff_cols = {}
	for t in tasks_order:
		oc, sc = f"{t}_org", f"{t}_synth"
		if oc in df.columns and sc in df.columns:
			diff_cols[t] = df[oc].astype(float) - df[sc].astype(float)
		else:
			diff_cols[t] = pd.Series(np.nan, index=df.index)
	diffs = pd.DataFrame(diff_cols, index=df.index)

	# ---------- metric family totals (plain diffs summed) ----------
	def present(tasks): return [t for t in tasks if t in diffs.columns]
	bleu_present = present(bleu_tasks)
	acc_present  = present(acc_tasks)
	f1_present   = present(f1_tasks)

	diffs["Total (acc)"]  = diffs[acc_present].sum(axis=1, skipna=True)   if acc_present  else np.nan
	diffs["Total (BLEU)"] = diffs[bleu_present].sum(axis=1, skipna=True) if bleu_present else np.nan
	diffs["Total (F1)"]   = diffs[f1_present].sum(axis=1, skipna=True)   if f1_present   else np.nan

	# ---------- Degradation Score (unit-less) ----------
	families = {"BLEU": list(bleu_tasks), "acc": list(acc_tasks), "F1": list(f1_tasks)}
	all_family_tasks = sorted({t for ts in families.values() for t in ts})

	# Collect diffs and synth values for normalization
	diffs_all = {}
	synth_vals = {}
	for t in all_family_tasks:
		oc, sc = f"{t}_org", f"{t}_synth"
		if oc in df.columns and sc in df.columns:
			diffs_all[t] = df[oc].astype(float) - df[sc].astype(float)
			synth_vals[t] = df[sc].astype(float)
		else:
			diffs_all[t] = pd.Series(np.nan, index=df.index)
			synth_vals[t] = pd.Series(np.nan, index=df.index)
	diffs_all = pd.DataFrame(diffs_all, index=df.index)
	synth_vals = pd.DataFrame(synth_vals, index=df.index)

	# Per-task normalization
	if method == "percent":
		per_task_norm = (diffs_all / synth_vals.abs().clip(lower=eps)) * 100.0  # more negative = worse
	elif method == "rank":
		per_task_norm = diffs_all.rank(axis=0, method="average", ascending=True)  # larger = worse
	elif method == "zscore":
		mu = diffs_all.mean(axis=0, skipna=True)
		sd = diffs_all.std(axis=0, ddof=0, skipna=True).replace(0, np.nan)
		per_task_norm = (diffs_all - mu) / sd  # more negative = worse
	else:
		raise ValueError("method must be one of {'percent','rank','zscore'}")

	# Family means, then equal-weight mean across families
	family_means = {}
	for fam, tasks in families.items():
		present_tasks = [t for t in tasks if t in per_task_norm.columns]
		family_means[fam] = (
			per_task_norm[present_tasks].mean(axis=1, skipna=True) if present_tasks else pd.Series(np.nan, index=df.index)
		)
	family_means_df = pd.DataFrame(family_means)
	degradation_score = family_means_df.mean(axis=1, skipna=True)
	degradation_score.name = "Degradation Score"

	# Attach to diffs (for LaTeX output)
	diffs["Degradation Score"] = degradation_score

	# ---------- formatting helpers ----------
	def fmt_diff(x):
		if pd.isna(x):
			return r"--"
		s = f"{x:+.1f}"
		if x > 0:
			return r"\textcolor{ForestGreen}{" + s + "}"
		elif x < 0:
			return r"\textcolor{BrickRed}{" + s + "}"
		else:
			return s

	# For the score, color by direction (negative worse)
	def fmt_score(x):
		if pd.isna(x):
			return r"--"
		s = f"{x:+.2f}"
		if method == "rank":
			# larger rank is worse → use red for larger-than-median
			# We can compare to the column median for sign; simpler: invert sign for coloring
			val = -x
		else:
			val = x  # negative = worse
		if val > 0:
			return r"\textcolor{ForestGreen}{" + s + "}"
		elif val < 0:
			return r"\textcolor{BrickRed}{" + s + "}"
		else:
			return s

	diffs_fmt = diffs.copy()
	# format task diffs + totals
	for c in list(tasks_order) + ["Total (acc)", "Total (BLEU)", "Total (F1)"]:
		if c in diffs_fmt.columns:
			diffs_fmt[c] = diffs_fmt[c].map(fmt_diff)
	# format score
	diffs_fmt["Degradation Score"] = diffs["Degradation Score"].map(fmt_score)

	# ---------- LaTeX assembly ----------
	cols = list(tasks_order) + ["Total (BLEU)", "Total (acc)", "Total (F1)", "Degradation Score"]
	col_spec = "l|" + "r" * len(cols)

	lines = []
	lines.append(r"\begin{table}[ht]")
	lines.append(r"\centering")
	lines.append(r"\setlength{\tabcolsep}{5pt}")
	lines.append(r"\renewcommand{\arraystretch}{1.2}")
	lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
	lines.append(r"\hline")
	lines.append(" & " + " & ".join(cols) + r" \\")
	lines.append(r"\hline")

	for idx, row in diffs_fmt.iterrows():
		row_str = " & ".join(str(row[c]) for c in cols)
		lines.append(f"{idx} & {row_str} \\\\")
	lines.append(r"\hline")
	lines.append(r"\end{tabular}")
	lines.append(rf"\caption{{{caption}}}")
	lines.append(rf"\label{{{label}}}")
	lines.append(r"\end{table}")

	latex_str = "\n".join(lines)
	return latex_str, diffs, degradation_score

# diffs_numeric contains the raw numbers (org - mix) plus Total

from html.parser import HTMLParser
import re

# CSS url(...) or image-set(...) references (handles quoted/unquoted URLs)
CSS_URL_RE = re.compile(r'''(?:url|image-set)\(\s*(['"]?)([^'")]+)\1''', re.IGNORECASE)

# Common image file extensions
_IMG_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".bmp", ".svg", ".ico"}

def _looks_like_image_url(u: str) -> bool:
	u = u.strip()
	if not u:
		return False
	# data URIs
	if u.lower().startswith("data:image/"):
		return True
	# file extensions
	lower = u.lower().split("?", 1)[0].split("#", 1)[0]
	return any(lower.endswith(ext) for ext in _IMG_EXTS)

class _FoundImage(Exception):
	"""Internal exception to abort parsing early when an image is found."""

class ImageRefDetector(HTMLParser):
	def __init__(self):
		super().__init__(convert_charrefs=True)
		self._in_style = False

	def handle_starttag(self, tag, attrs):
		self._check_tag(tag, attrs)

	def handle_startendtag(self, tag, attrs):
		self._check_tag(tag, attrs)

	def handle_endtag(self, tag):
		if tag.lower() == "style":
			self._in_style = False

	def handle_data(self, data):
		# Check CSS inside <style>...</style>
		if self._in_style and CSS_URL_RE.search(data):
			for _, url in CSS_URL_RE.findall(data):
				if _looks_like_image_url(url):
					raise _FoundImage

	def _check_tag(self, tag, attrs):
		tag_lower = tag.lower()
		attrs_dict = {k.lower(): v for k, v in attrs}

		# Track entering a <style> block
		if tag_lower == "style":
			self._in_style = True

		# <img> obviously
		if tag_lower == "img":
			raise _FoundImage

		# <input type="image">
		if tag_lower == "input" and attrs_dict.get("type", "").lower() == "image":
			raise _FoundImage

		# <source> with image type or image-like srcset
		if tag_lower == "source":
			if attrs_dict.get("type", "").lower().startswith("image/"):
				raise _FoundImage

		# Inline SVG: <image href=...> or xlink:href
		if tag_lower == "image" and (attrs_dict.get("href") or attrs_dict.get("xlink:href")):
			raise _FoundImage

		# <meta property="og:image" content="..."> or twitter:image
		if tag_lower == "meta":
			prop = (attrs_dict.get("property") or attrs_dict.get("name") or "").lower()
			if prop in {"og:image", "twitter:image", "twitter:image:src"}:
				if _looks_like_image_url(attrs_dict.get("content", "")):
					raise _FoundImage

		# <link rel=preload as=image href=...> or rel="icon" etc.
		if tag_lower == "link":
			rel = (attrs_dict.get("rel") or "").lower()
			as_ = (attrs_dict.get("as") or "").lower()
			href = attrs_dict.get("href", "")
			if "icon" in rel or as_ == "image" or "image" in rel:
				if _looks_like_image_url(href):
					raise _FoundImage

		# Attributes on any tag that commonly carry image URLs
		for attr in ("src", "srcset", "data-src", "data-original", "poster"):
			val = attrs_dict.get(attr)
			if val:
				# srcset can have multiple comma-separated candidates
				candidates = [x.strip().split()[0] for x in val.split(",")]
				if any(_looks_like_image_url(c) for c in candidates):
					raise _FoundImage

		# Inline CSS styles: background, background-image: url(...)
		style = attrs_dict.get("style", "")
		if style:
			for _, url in CSS_URL_RE.findall(style):
				if _looks_like_image_url(url):
					raise _FoundImage

def html_has_image_reference(html: str) -> bool:
	"""Return True if the HTML string contains any reference to an image."""
	parser = ImageRefDetector()
	try:
		parser.feed(html)
		parser.close()
	except _FoundImage:
		return True
	return False

def any_html_has_image(html_strings) -> bool:
	"""Return True if ANY of the provided HTML strings references an image."""
	for s in html_strings:
		if html_has_image_reference(s):
			return True
	return False

# --- Example usage ---
# html_list = [html1, html2, ...]
# if any_html_has_image(html_list):
#     print("At least one table references an image.")


def wiki_htmls_with_at_least_one_img():
	manifest = load_jsonl(MANIFEST_PATH, indexed=True, id_key_name="img_source")
	wiki_man = manifest["wikipedia"]
	detected = 0
	errors = []
	with get_db() as db:
		for man in tqdm(wiki_man, total=len(wiki_man)):
			try:
				if table_exists(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="html", db=db):
					html = get_table(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="html", db=db, out_format="html")
					detected += 1 if html_has_image_reference(html) else 0
			except Exception:
				errors.append(man["demeter_table_id"])
	print(f"{detected}/{len(wiki_man)}")
	print(f"Errors: {len(errors)}")
	save_json("./out/count_img_errors.json", errors)

def wiki_htmls_with_forumlas():
	manifest = load_jsonl(MANIFEST_PATH, indexed=True, id_key_name="img_source")
	wiki_man = manifest["wikipedia"]
	total = 0
	tables_with_forumlas = 0
	errors = []
	with get_db() as db:
		for man in tqdm(wiki_man, total=len(wiki_man)):
			try:
				if table_exists(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="html", db=db):
					html = get_table(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="html", db=db, out_format="html")
					formulas  = count_formulas(html)
					total += formulas
					tables_with_forumlas += 1 if formulas > 0 else 0
			except Exception:
				errors.append(man["demeter_table_id"])
	print(f"Total: {total}/{len(wiki_man)}")
	print(f"Tables with: {tables_with_forumlas}/{len(wiki_man)}")
	print(f"Errors: {len(errors)}")
	save_json("./out/count_img_errors.json", errors)

class FormulaCounter(HTMLParser):
	"""HTML parser that counts <math> tags and other formula indicators."""

	def __init__(self):
		super().__init__()
		self.math_tags = 0
		self.in_math_tag = False

	def handle_starttag(self, tag, attrs):
		if tag == 'math':
			self.math_tags += 1
			self.in_math_tag = True

	def handle_endtag(self, tag):
		if tag == 'math':
			self.in_math_tag = False


def count_formulas(html_string):
	"""
	Count the number of formulas in an HTML string.

	Args:
		html_string (str): HTML content as a string

	Returns:
		int: Number of formulas found (counts <math> tags)
	"""
	parser = FormulaCounter()
	parser.feed(html_string)
	return parser.math_tags

def experiments_dataset_stats(include_splits=("train",)):
	datasets = {
		"\\datasetsmall":{ "path": "data/Demeter/exports/Balanced-mix/", "keep-out":["hybridqa", "infotabs", "table_recognition", "col_type", "ent_link", "rel_extraction"]},
		"\\datasetmedium":{ "path": "data/Demeter/exports/Balanced-mix/", "keep-out":["hybridqa", "infotabs", "table_recognition"]},
		"\\datasetlarge":{ "path": "data/Demeter/exports/Unbalanced-mix/", "keep-out":["hybridqa", "infotabs", "table_recognition"]},
	}
	latex_lines = []
	for variant, dataset_info in datasets.items():
		all_examples = defaultdict(list)
		path = dataset_info["path"]
		keep_out = dataset_info["keep-out"]
		for file_name in [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]:
			split = file_name.split("_")[-1].split(".")[0]
			if split in include_splits and not any(t in file_name for t in keep_out):
				with open(os.path.join(path, file_name), "r", encoding="utf-8") as f:
					for line in tqdm(f, desc=f"Loading {variant}:{file_name}"):
						line = six.ensure_text(line, "utf-8")
						example = json.loads(line)
						example.pop("output")
						example.pop("input")
						all_examples[split].append(example)
		line = f"{variant}"
		for split, examples in all_examples.items():
			idx_tasks = reindex_by(examples, "task")
			all_tasks = list(idx_tasks.keys())
			if "table_instruction" in all_tasks:
				all_tasks.remove("table_instruction")
			idx_img_sources = reindex_by(examples, "img_source")
			org_ims = len(examples)-len(idx_img_sources['seed_render'])
			line += f" & {len(examples)} & {len(all_tasks)} & {org_ims} \\pct{{{org_ims/len(examples)*100:.1f}}}\\\\"
		latex_lines.append(line)
	print('\n'.join(latex_lines))

def total_diff_mmtab_demeter():
	# Hard-coded data from your LaTeX table
	data = [
		("wikibio", 4994, 582659, 0, 72831, 1000, 72831),
		("wikitq", 17689, 14152, 0, 3537, 4344, 4344),
		("totto", 15000, 110934, 0, 7077, 7700, 7084),
		("tabmwp", 30745, 23059, 0, 7686, 7686, 7686),
		("tabfact", 31321, 87717, 0, 12389, 6845, 12326),
		("hitab", 11941, 7417, 0, 1670, 3160, 1584),
		("infotabs", 18338, 16538, 0, 1800, 5400, 5400),
		("fetaqa", 8327, 3006, 0, 577, 2003, 1079),
		("tat-qa", 5920, 2201, 0, 278, 772, 277),
		("table_instruction", 37204, 136944, 0, 0, 0, 0),
		("table_cell_extraction", 8000, 7727, 0, 0, 1000, 966),
		("table_cell_location", 8000, 7708, 0, 0, 1000, 956),
		("table_size_detection", 8000, 7800, 0, 0, 1000, 950),
		("merged_cell_detection", 8000, 7500, 0, 0, 1000, 950),
		("row_column_extraction", 8000, 7721, 0, 0, 1000, 957),
		("table_recognition", 8000, 6927, 0, 0, 1000, 912),
		("rotowire", 3400, 0, 0, 0, 334, 0),
		("col_type", 0, 602406, 0, 13188, 0, 12802),
		("ent_link", 0, 1236128, 0, 74282, 0, 213494),
		("rel_extraction", 0, 60615, 0, 2145, 0, 2030),
		("hybridqa", 0, 62670, 0, 3466, 0, 3463),
		("struct_aware_parse", 0, 513482, 0, 9115, 0, 1102),
		("OOD", 0, 0, 0, 0, 1250, 0),
		("TabMCQ", 0, 0, 0, 0, 1029, 0),
		("AIT-QA", 0, 0, 0, 0, 511, 0),
		("PubHealthTab", 0, 0, 0, 0, 1942, 0),
	]

	df = pd.DataFrame(data, columns=[
		"Task",
		"MMTab_Train", "TABLET_Train",
		"MMTab_Dev", "TABLET_Dev",
		"MMTab_Test", "TABLET_Test"
	])

	# Compute totals
	totals = df.drop(columns=["Task"]).sum()

	print("Totals per column:\n", totals)

def latex_escape(s: str) -> str:
	"""
	Escape a Python string so it can be safely inserted in LaTeX verbatim-like environments.
	"""
	conv = {
		'\\': r'\textbackslash{}',
		'{': r'\{',
		'}': r'\}',
		'$': r'\$',
		'&': r'\&',
		'#': r'\#',
		'_': r'\_',
		'%': r'\%',
		'~': r'\textasciitilde{}',
		'^': r'\^{}'
	}
	regex = re.compile('|'.join(re.escape(k) for k in conv.keys()))
	return regex.sub(lambda m: conv[m.group()], s)

def task_examples_paper():
	done_tasks = []
	examples = []
	skip_to = {
		"col_type": 18,
		"ent_link": 2329,
		"wikibio": 21,
		"hybridqa": 29,
		"table_instruction": 28,
		"table_size_detection": 10,
		"merged_cell_detection": 41
	}
	task_names = {
		"col_type": "Colum Type Annotation",
		"ent_link": "Entity Linking",
		"rel_extraction": "Relation Extraction",
		"fetaqa": "Free-form Table Question Answering (FeTaQA)",
		"hitab": "Hierarchical Table QA (HiTabQA)",
		"tabfact": "Table Fact Verification (TabFact)",
		"struct_aware_parse": "Structure Aware Parsing",
		"tat-qa": "Table Numerical Reasoning (TAT-QA)",
		"tabmwp": "Table Numerical Reasoning (TABMWP)",
		"infotabs": "Table Fact Verification (Infotabs)",
		"totto": "Table-to-Text (ToTTo)",
		"hybridqa": "Hybrid QA (HybridQA)",
		"wikitq": "Table QA (WikiTableQuestions)",
		"wikibio": "Wikipedia Biography Generation (WikiBio)",
		"table_size_detection": "Table Size Detection",
		"table_cell_location": "Table Cell Location",
		"row_column_extraction": "Row Column Extraction",
		"merged_cell_detection": "Merged Cell Detection",
		"table_cell_extraction": "Table Cell Extraction",
		"table_recognition": "Table Recognition",
		"table_instruction": "Table Instruction",
	}
	with get_db() as db:
		for split, task_files in demeter_utils.FILE_NAMES.items():
			for task, file_name in task_files.items():
				if task not in done_tasks:
					with open(demeter_utils.get_path(split, task), "r", encoding="utf-8") as f:
						counter = 0
						for line in tqdm(f, desc=f"Finding {task} example."):
							if task in skip_to and counter < skip_to[task]:
								counter +=1
								continue
							line = six.ensure_text(line, "utf-8")
							example = json.loads(line)
							html = None
							if table_exists(example=example, table_type="img", variant=example["table_variant"], split=example["split"], db=db):
								html = get_table(demeter_table_id=example["demeter_table_id"], seed_dataset=example["seed_dataset"], table_type="html", db=db, out_format="html")
							if html is None or (not html_has_image_reference(html) and task not in ["struct_aware_parse", "tat-qa", "tabmwp"]) or os.path.getsize(os.path.join(db['db_path'], get_key(demeter_table_id=example["demeter_table_id"], seed_dataset=example["seed_dataset"], table_type="img", db=db)))>100000:
								continue
							examples.append(example)
							break
					done_tasks.append(task)

		for example in examples:
			#table_img = get_table(demeter_table_id=example["demeter_table_id"], seed_dataset=example["seed_dataset"], table_type="img", db=db, out_format="img")
			table_img = get_table(example=example, table_type="img", variant=example["table_variant"], split=example["split"], db=db, out_format="img")
			img_path = os.path.join("examples", f'{example["demeter_table_id"]}.png')
			table_img.save(os.path.join("out", img_path))
			latex_template = f"""
\\begin{{figure}}[h]
	\\centering
	\\begin{{minipage}}[t]{{0.2\\textwidth}}
		\\vspace{{0pt}}
		\\textbf{{Table:}}\\\\[0.3em]
		\\vspace{{2.2em}}
		\\includegraphics[width=\\linewidth]{{{os.path.join('iclr2026/figures/', img_path)}}}
	\\end{{minipage}}\\hfill
	\\begin{{minipage}}[t]{{0.76\\textwidth}}
		\\vspace{{0pt}}
		\\textbf{{Instruction:}} \\\\
		\\begin{{minipage}}{{\\linewidth}}
        \\begin{{verbatim}}
{example['input'].encode("utf-8").decode("unicode_escape")}
		
		\\end{{verbatim}}
        \\end{{minipage}}
		\\vspace{{0.5em}}
		\\textbf{{Expected output:}} \\\\
		\\begin{{minipage}}{{\\linewidth}}
        \\begin{{verbatim}}
{example['output'].encode("utf-8").decode("unicode_escape")}
		
        \\end{{verbatim}}
        \\end{{minipage}}
	\\end{{minipage}}
	\\caption{{Example for {task_names[example['task']]}.}}
	\\label{{fig:example_{example['task']}}}
\\end{{figure}}
				"""
			print(latex_template)


if __name__ == '__main__':
	#example_input_length_dist("Balanced-mix", split="train", log_scale=True)
	#analyze_demeter(MANIFEST_PATH, plot_figures=False, force_reindex=True)
	#count_demeter_examples()
	#count_demeter_examples("Balanced-original")
	#count_demeter_examples("Unbalanced-original")
	#count_demeter_examples("Balanced-mix")
	#count_demeter_examples("Balanced-mix", ["col_type", "ent_link", "rel_extraction"])
	#count_demeter_examples("Unbalanced-mix")
	#add_split_to_demeter()
	#find_all_small_images()
	#count_all_src_datasets("Unbalanced-mix")
	#examplewise_img_source("Unbalanced-mix")
	#imgwise_img_source()
	#selenium_info()
	mix_org_degradation()
	#wiki_htmls_with_at_least_one_img()
	#wiki_htmls_with_forumlas()
	#experiments_dataset_stats()
	#total_diff_mmtab_demeter()
	#task_examples_paper()
	pass