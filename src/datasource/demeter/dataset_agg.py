import ast
import copy
import csv
import glob
import hashlib
import json
import os.path
import pickle
import random
import shutil
from collections import defaultdict
from typing import List
from datasets import Dataset, Features, Value, Image, ClassLabel, get_dataset_split_names
from huggingface_hub import create_repo

from datasource.demeter.analytics import build_flavour_recipes
from datasource.demeter.image_generation import add_table_ids_to_demeter_dataset
from datasource.demeter.resource_dao import table_path, table_exists, get_db, get_table, add_table, _add_resource, \
	DEMETER_IMG_FORMAT, get_key
from datasource.demeter.utils import EXPORTS_DIR
from datasource.utils import save_jsonl, NpEncoder, reindex_by, load_jsonl, load_json, get_num_lines
from datasource.dataset_loader import load_dataset, datasets_utils_factory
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
from datasource.hitab.utils import HITAB_TOTTO_MANUAL_EQUIVALENCES
from tools.image_engine import enrich_html_table, detect_img_format
from tools.paths import MANIFEST_PATH, CRAWLING_REPORT_PATH, CACHE_PATH
import re
import Levenshtein
import numpy as np
from tqdm import tqdm
import ijson
import jsonlines
import nltk

from tools.utils import add_suffix_to_last_dir, find_index


def gen_path(split:str, variant:str, prefix:str = None, subfolders:list=None):
	if subfolders is None:
		subfolders = []
	if prefix == "err" and "error" not in subfolders:
		subfolders.append("error")
	prefix = f"{prefix}_" if prefix else ""
	file_name = f"{prefix}{demeter_utils.FILE_NAMES[split][variant.lower()]}"
	return str(os.path.join(demeter_utils.ROOT_PATH, *subfolders, file_name))

def simplify_table(table, cell_value_key = "text"):
	"""
	This is not a linearization, this is a pseudo linearization to calculate edit distance with linearized table.
	Only for selection purposes
	:param table:
	:param cell_value_key:
	:return:
	"""
	texts = []
	for i, col in enumerate(table):
		col_text = []
		for cell in col:
			col_text.append(cell if cell_value_key is None else cell[cell_value_key])
		texts.append(f'[SEP] row {i+1}:')
		texts.append(' | '.join(col_text))
	return ' '.join(texts)

def find_turl_table(indexed_tables, example):
	title, section = extract_title_section(example["input_seg"])
	if title not in indexed_tables:
		raise Exception(f"Title '{title}' not in tables")
	tables = indexed_tables[title]
	if len(tables) == 1:
		return tables[0]
	else:
		matches = []
		for table in tables:
			if table['sectionTitle'] == section:
				matches.append(table)
		if len(matches) == 0:
			raise Exception(f"No tables with section '{section}' for tables with title '{title}'")
		elif len(matches) == 1:
			return matches[0]
		else:
			similarities = []
			exp_table = example['input_seg'].split('[TAB]')[-1]
			for table in tables:
				reference = simplify_table(table['tableData'])
				similarity_score = 1 - (Levenshtein.distance(reference, exp_table) / max(len(reference), len(exp_table)))
				similarities.append(similarity_score)
			return tables[np.argmax(similarities)]

def find_hitab_table(indexed_tables, example):
	primary_index = example["question"]
	secondary_index = example["output"]
	if primary_index not in indexed_tables:
		raise Exception(f"Primary index '{primary_index}' not in tables")
	tables = indexed_tables[primary_index]
	if len(tables) == 1:
		return tables[0]
	else:
		matches = []
		for table in tables:
			if isinstance(table['answer'], str) and table['answer'] == secondary_index:
				matches.append(table)
			elif len(table['answer']) == 1:
				if str(table['answer'][0]) == secondary_index:
					matches.append(table)
			elif f"<{'>, <'.join(table['answer'])}>" == secondary_index:
				matches.append(table)
		if len(matches) == 0:
			raise Exception(f"No tables with secondary index '{secondary_index}' for tables with primary '{primary_index}'")
		elif len(matches) == 1:
			return matches[0]
		elif len(set([table["table_id"] for table in matches]))==1:
			# All hitab examples point at the same table, and (for now) it's the table what we care about
			return matches[0]
		else:
			raise Exception(f"We still have to narrow down the search, there are {len(matches)} examples with question '{primary_index}' and answer '{secondary_index}'")

def find_totto_example_for_hitab(title_totto_examples, hitab_example, hitab_table):
	table_title = hitab_table["title"]
	sub_sentence = hitab_example["sub_sentence"]
	table_title = HITAB_TOTTO_MANUAL_EQUIVALENCES[table_title] if table_title in HITAB_TOTTO_MANUAL_EQUIVALENCES else table_title
	totto_examples = title_totto_examples[table_title]
	if len(totto_examples) == 1:
		return totto_examples[0]
	# Find same sub-sentence
	matches = []
	for totto_example in totto_examples:
		if sub_sentence in [sub_sent["final_sentence"].lower() for sub_sent in totto_example["sentence_annotations"]]:
			matches.append(totto_example)
	if len(matches) == 1:
		return matches[0]
	elif len(matches) == 0:
		# no sub_sentence matched, we calculate similarity between all tables with same title
		matches = totto_examples
	#instruct_table = instruct_example['input_seg'].split('[TAB]')[-1]
	instruct_table = simplify_table(hitab_table["texts"], None)
	similarities = []
	for totto_example in matches:
		reference = simplify_table(totto_example['table'], "value")
		similarity_score = 1 - (Levenshtein.distance(reference, instruct_table) / max(len(reference), len(instruct_table)))
		similarities.append(similarity_score)
	# If similarities are equal we compute edit distances between sub-sentences
	max_sim = similarities[np.argmax(similarities)]
	if len([sim for sim in similarities if sim == max_sim]) == 1:
		return matches[np.argmax(similarities)]
	else:
		same_table_totto_examples = [matches[i] for i, x in enumerate(similarities) if x == max_sim]
		return select_similar_bleu(same_table_totto_examples, sub_sentence)

def select_similar_bleu(totto_examples, reference_sentence:str):
	sub_sent_similarities = []
	for example in totto_examples:
		max_sent_sim = 0
		for sent in example["sentence_annotations"]:
			#split_sub_sentence = reference_sentence.split(' ')
			totto_sent = sent['final_sentence'].lower()
			if reference_sentence.lower() in totto_sent:
				# The sentence is a litteral substring of this sentence. We stop the search cos BLEU can be penalizing on length
				return example
			#split_reference = sent['final_sentence'].lower().split(' ')
			similarity_score = nltk.translate.bleu_score.sentence_bleu([totto_sent], reference_sentence)
			if similarity_score > max_sent_sim:
				max_sent_sim = similarity_score
		sub_sent_similarities.append(max_sent_sim)
	return totto_examples[np.argmax(sub_sent_similarities)]

def select_similar_bleu_index(linearized_tables, reference_table:str):
	similarities = []
	for table in linearized_tables:
		similarity_score = nltk.translate.bleu_score.sentence_bleu([table], reference_table)
		similarities.append(similarity_score)
	return np.argmax(similarities)

def find_totto_example_for_fetaqa(title_totto_examples, fetaqa_example):
	table_title = fetaqa_example["table_page_title"]
	table_section = fetaqa_example["table_section_title"]
	totto_examples = title_totto_examples[table_title]
	if len(totto_examples) == 1:
		return totto_examples[0]
	# Find same sub-sentence
	matches = []
	for totto_example in totto_examples:
		if totto_example["table_section_title"] == table_section:
			matches.append(totto_example)
	if len(matches) == 0:
		raise Exception(f"No ToTTo examples with table_section index '{table_section}' for tables with table_title '{table_title}'")
	elif len(matches) == 1:
		return matches[0]
	else:
		# More than one example with the same title and section, lets calculate bleu for answer vs sentence_annotations
		return select_similar_bleu(matches, fetaqa_example["answer"])

def find_fetaqa_table(indexed_fetaqa_examples, example):
	title, section = extract_title_section(example["input_seg"], instruct_for=fetaqa_utils.DATASET_NAME)
	if title not in indexed_fetaqa_examples:
		raise Exception(f"Title '{title}' not in tables")
	fetaqa_examples = indexed_fetaqa_examples[title]
	if len(fetaqa_examples) == 1:
		return fetaqa_examples[0]
	else:
		matches = []
		for fetaqa_example in fetaqa_examples:
			if fetaqa_example['table_section_title'] == section:
				matches.append(fetaqa_example)
		if len(matches) == 0:
			raise Exception(f"No tables with section '{section}' for tables with title '{title}'")
		elif len(matches) == 1:
			return matches[0]
		else:
			answer = example["output"]
			ans_matches = []
			for fetaqa_example in matches:
				if answer == fetaqa_example["answer"]:
					ans_matches.append(fetaqa_example)
			if len(ans_matches) == 1:
				return ans_matches[0]
			else:
				tables = ans_matches if len(ans_matches) > 1 else matches
				similarities = []
				exp_table = example['input_seg'].split('[TAB]')[-1]
				for table in tables:
					reference =' [SEP] '.join([' | '.join([cell for cell in row]) for row in table['table_array']])
					similarity_score = 1 - (Levenshtein.distance(reference, exp_table) / max(len(reference), len(exp_table)))
					similarities.append(similarity_score)
				return tables[np.argmax(similarities)]

def find_tabfact_table(indexed_tabfact_table_refs, indexed_tabfact_tables, indexed_id_tabfact_table_refs, example):
	title, _ = extract_title_section(example["input_seg"], instruct_for=tabfact_utils.DATASET_NAME)

	# Desperate times require desperate measures.
	title = re.sub(f'\?.*', '', title)
	title = re.sub(f'f\.c$', 'f.c.', title)

	if title in tabins_utils.TABFACT_TITLE_EQUIVALENCES:
		title = tabins_utils.TABFACT_TITLE_EQUIVALENCES[title]

	title = title.replace('–', '-') # – dash -> - hyphen everywhere (I curse the one who did this)
	indexed_tabfact_table_refs = {k.lower().replace('–', '-'): v for k, v in indexed_tabfact_table_refs.items()}
	single_letter_dash =  r'(?<=[a-zA-Z0-9]){2,}-(?=[a-zA-Z0-9]{2,})'

	if title not in indexed_tabfact_table_refs:
		title = title.replace(" '", "'")
		if title not in indexed_tabfact_table_refs:
			title = title.replace(' , ', ', ')
			if title not in indexed_tabfact_table_refs:
				title = title.replace(' - ', '-')
				if title not in indexed_tabfact_table_refs:
					title = title.replace(" : ", ": ")
					if title not in indexed_tabfact_table_refs:
						title = re.sub(single_letter_dash, ' - ', title)
						if title not in indexed_tabfact_table_refs:
							# Last chance, compute BLEU over all tables and get the best one (we should cache the result
							# so we don't have to run this costly ranking again)
							idx = select_similar_bleu_index(list(indexed_tabfact_tables.values()),
															example['input_seg'].split('[TAB]')[-1])
							table_ids = list(indexed_tabfact_tables.keys())
							if table_ids[idx] not in indexed_id_tabfact_table_refs:
								# The official table_to_page file doesn't contain a registry for that table. At least we found the table and we can use the title from Table Instruct
								return {"table_id": table_ids[idx], "table_title": title, "page_wikipedia_url": None}
							return indexed_id_tabfact_table_refs[table_ids[idx]][0]
							#raise Exception(f"Title '{title}' not in tables")

	tabfact_table_refs = indexed_tabfact_table_refs[title]
	if len(tabfact_table_refs) == 1:
		return tabfact_table_refs[0]
	else:
		# Discard non-existent tables (some files referenced in the table_to_page index are absent in public TabFact)
		tabfact_table_refs = [tabfact_table_ref for tabfact_table_ref in tabfact_table_refs if tabfact_table_ref["table_id"] in indexed_tabfact_tables]
		tabfact_tables = [indexed_tabfact_tables[tabfact_table_ref['table_id']] for tabfact_table_ref in tabfact_table_refs]
		idx = select_similar_bleu_index(tabfact_tables, example['input_seg'].split('[TAB]')[-1])
		return tabfact_table_refs[idx]

def extract_title_section(text, instruct_for:str=turl_utils.DATASET_NAME):
	if instruct_for == fetaqa_utils.DATASET_NAME:
		pattern = r"\[TLE\] The Wikipedia page title of this table is (.*?)\. The Wikipedia section title of this table is (.*?)\. "
	elif instruct_for == tabfact_utils.DATASET_NAME:
		pattern = r"\[TLE\] The table caption is about (.*?)\. (\[TAB\])"
	else:
		# TURL
		pattern = r"\[TLE\] The Wikipedia page is about (.*?)\. The Wikipedia section is about (.*?)\. (\[TAB\]|The table caption is about)"
	result = re.search(pattern, text)
	if result is None:
		raise Exception(f"Example doesn't match the pattern: '{text}'")
	return result.group(1), result.group(2)

def build_tableinstruct_demeter_example(idx, task_variant:str, split:str, example, seed_dataset:str, src_example_ids=None,
					seed_table_id:str=None, table_page_title=None, table_section_title=None):
	instruction = example["instruction"]
	input_seg:str = example["input_seg"]
	question = example["question"]
	output_raw = example["output"]

	# Remove linearized tables from input
	if "[TAB]" in input_seg:
		input_seg = input_seg[:input_seg.find("[TAB]")].strip()
	input_seg = input_seg.replace("[TLE]", "").strip()
	input_str = f"{instruction} {input_seg} {question}"
	output = output_raw
	return build_demeter_example(idx=idx, task_variant=task_variant, split=split, input_str=input_str, output=output,
								 seed_dataset=seed_dataset, src_example_ids=src_example_ids, seed_table_id=seed_table_id,
								 table_page_title=table_page_title, table_section_title=table_section_title,
								 src_instruct_dataset=tabins_utils.DATASET_NAME)

def build_docstruct4m_demeter_example(idx, task_variant:str, split:str, example, seed_dataset:str, seed_table_id:str,
								src_example_ids=None, table_page_title=None, table_section_title=None):
	input_str, output = extract_from_dialog(example["messages"], "role", "user", "assistant", "content")
	input_str = input_str.replace("<|image|>", "")
	output = output.replace("<doc> ", "").replace(" </doc>", "")
	metadata = {
		'markdown_table': {'idx': find_index(output, output), 'in': 'output'},
	}
	return build_demeter_example(idx=idx, task_variant=task_variant, split=split, input_str=input_str, output=output,
								 seed_dataset=seed_dataset, src_example_ids=src_example_ids, seed_table_id=seed_table_id,
								 table_page_title=table_page_title, table_section_title=table_section_title,
								 src_instruct_dataset=docstruct4m_utils.DATASET_NAME, metadata=metadata)

def build_mmtab_demeter_example(idx, task_variant:str, split:str, example, seed_dataset:str, seed_table_id:str=None,
								src_example_ids=None, table_page_title=None, table_section_title=None, table_variant=None,
								demeter_table_id:str=None, demeter_id:str=None, img_source:str=None):
	if split == "train":
		input_str, output = extract_from_dialog(example["conversations"], role = "from", user = "human", assistant = "gpt", content = "value")
	elif split == "test":
		input_str = example["input"]
		output = example["output"]
	else:
		raise Exception(f"Split '{split}' not supported")
	input_str = input_str.replace("<image>\n", "")
	input_str = input_str.replace("\n<image>", "")
	input_str = input_str.replace("<image>", "")
	id_key = "id" if "id" in example else "item_id"
	if table_variant is None:
		table_variant = "highlighted" if example[id_key].split("_")[0] in {totto_utils.DATASET_NAME, fetaqa_utils.DATASET_NAME} else "raw"
	return build_demeter_example(idx=idx, task_variant=task_variant, split=split, input_str=input_str, output=output,
								 seed_dataset=seed_dataset, src_example_ids=src_example_ids, seed_table_id=seed_table_id,
								 table_page_title=table_page_title, table_section_title=table_section_title,
								 src_instruct_dataset=mmtab_utils.DATASET_NAME, table_variant=table_variant,
								 demeter_table_id=demeter_table_id, demeter_id=demeter_id, img_source=img_source)

def build_demeter_example(idx, task_variant:str, split:str, input_str:str, output:str, seed_dataset:str, src_instruct_dataset:str,
						  src_example_ids=None, seed_table_id:str=None, table_page_title=None, table_section_title=None,
						  demeter_table_id:str=None, table_variant:str = "raw", demeter_id:str=None, img_source:str=None,
						  metadata:dict=None):
	# ['instruction', 'input_seg', 'question', 'output', 'demeter_id', 'seed_table_id', 'seed_dataset', 'src_example_ids', 'table_page_title', 'table_section_title', 'demeter_table_id']
	if demeter_id is None:
		demeter_id = hashlib.md5(f"{idx}:{task_variant}:{split}".encode('utf-8')).hexdigest()
	if metadata is None:
		print("Watch out! metadata is None")
	example = {
		"demeter_id": demeter_id,
		"demeter_table_id": demeter_table_id,
		"task": task_variant,
		"input": str(input_str),
		"output": str(output) if str(output) != str(None) else None,
		"table_variant": table_variant,
		"seed_table_id": str(seed_table_id),
		"seed_dataset": seed_dataset,
		"src_example_ids": src_example_ids,
		"table_page_title": table_page_title,
		"table_section_title": table_section_title,
		"src_instruct_dataset": src_instruct_dataset,
		"img_source": img_source,
		"split": split,
		"metadata": metadata
	}
	return example

def demeter_to_docstruct4m(dem_example, table_variant):
	image_path = table_path(example=dem_example, variant=table_variant)
	user_content = f"<|image|>{dem_example['input']}"
	example = {
		"demeter_id": dem_example["demeter_id"],
		"dataset_name": dem_example["seed_dataset"],
		"image":[image_path],
		"messages" : [{"content": user_content, "role":"user"}, {"content": dem_example["output"], "role":"assistant"}],
		"task_name": dem_example["task"],
		"table_variant": table_variant
	}
	return example

def extract_from_dialog(messages:list, role:str="role", user="user", assistant="assistant", content="content"):
	assert len(messages) == 2
	assert messages[0][role] == user
	assert messages[-1][role] == assistant
	input_str = messages[0][content]
	output_str = messages[-1][content]
	return input_str, output_str

def run_turl_tabins(splits:list):
	# DEPRECATED: we don't get TURL instruction from Tale Instruct anymore, we generate them in run_turl
	# Reindex with title
	for split in splits:
		turl_tables = load_dataset(turl_utils.DATASET_NAME, split, "tables")
		id_turl_tables = reindex_by(turl_tables, '_id', append_duplicates=False)
		title_turl_tables = reindex_by(turl_tables, 'pgTitle')
		errors = []
		for inst_variant in ["col_type", "ent_link", "rel_extraction"]:
			if split == "test" and inst_variant == "ent_link":
				# We skip ent_link:test because TableInstruct arbitrarily capped TURL:ent_link:test examples to 2000
				# We'll generate all these examples later
				continue
			print(f"Tracing TURL: {inst_variant} ({split})___________________")
			total = tabins_utils.FILE_SIZES[split][inst_variant.lower()]
			with jsonlines.open(gen_path(split, inst_variant), mode='w') as writer:
				with open(tabins_utils.get_path(split, inst_variant), "rb") as f_in:
					i = 0
					for inst_example in tqdm(ijson.items(f_in, "item"), total=total):
						try:
							if split == "test":
								# They provide the table id only for the test set
								table_id = inst_example['table_id'] if inst_variant in ["col_type", "rel_extraction"] else inst_example['id']
								table = id_turl_tables[table_id]
							else:
								table = find_turl_table(title_turl_tables, inst_example)
								table_id = table["_id"]
							inst_example = build_tableinstruct_demeter_example(i,
														   inst_variant,
														   split,
														   inst_example,
														   src_example_ids={tabins_utils.DATASET_NAME: i},
														   seed_table_id=table_id,
														   seed_dataset=turl_utils.DATASET_NAME,
														   #table_page_id=table["pgId"],
														   table_page_title=table["pgTitle"],
														   table_section_title=table["sectionTitle"])
							writer.write(inst_example)
						except Exception as e:
							errors.append({"idx":i, "error":str(e)})
						i += 1
			print(f"Finished with {len(errors)}/{total} ({len(errors)/total*100:.2f}%) errors.")
		save_jsonl(gen_path(split, inst_variant, "err"), errors)

def run_turl(splits:list):
	for split in splits:
		for turl_variant in turl_utils.VARIANTS:
			task = [k for k, v in demeter_utils.TASK_TO_SEED_VARIANT.items() if v == turl_variant][0]
			org_total = demeter_utils.ORIGINAL_EXAMPLE_COUNT[split][task]
			with jsonlines.open(gen_path(split, task), mode='w') as writer:
				# load_dataset has this but we are skipping this func all together
				if not os.path.isfile(turl_utils.get_path(split, turl_variant)):
					turl_utils.fix_dataset(split, turl_variant)
				with open(turl_utils.get_path(split, turl_variant), "r") as f_in:
					errors = []
					for line in tqdm(f_in, desc=f"Processing TURL {task} {split}...", total=org_total):
						try:
							turl_example = json.loads(line)
							mock_seed_dataset = {turl_example["example_id"]: [turl_example]}
							inst_examples, _ = demeter_utils.generate_examples({"seed_table_id": turl_example["example_id"]}, seed_dataset=mock_seed_dataset, task=task, split=split)
							for inst_example in inst_examples:
								inst_example = build_demeter_example(idx=inst_example["example_id"],
																	 task_variant=task,
																	 split=split,
																	 input_str=inst_example["input"],
																	 output=inst_example["output"],
																	 seed_dataset=turl_utils.DATASET_NAME,
																	 src_example_ids={
																		 turl_utils.DATASET_NAME: turl_example["example_id"]},
																	 seed_table_id=turl_example["table_id"],
																	 table_page_title=turl_example["page_title"],
																	 table_section_title=turl_example["section_title"],
																	 table_variant=inst_example["table_variant"],
																	 src_instruct_dataset=demeter_utils.DATASET_NAME,
																	 metadata=inst_example["metadata"])
								writer.write(inst_example)
						except Exception as e:
							errors.append({"idx": turl_example["example_id"], "error": str(e)})
					print(f"Finished with {len(errors)}/{org_total} ({len(errors)/org_total*100:.2f}%) errors.")
					save_jsonl(gen_path(split, task, "err"), errors)

def run_wikibio(splits:list):
	for split in splits:
		task = "wikibio"
		org_total = demeter_utils.ORIGINAL_EXAMPLE_COUNT[split][task]
		with jsonlines.open(gen_path(split, task), mode='w') as writer:
			wikibio_dataset = load_dataset(wikibio_utils.DATASET_NAME, split=split)
			errors = []
			for wikibio_example in tqdm(wikibio_dataset, desc=f"Processing {wikibio_utils.DATASET_NAME} {task} {split}...", total=org_total):
				try:
					mock_seed_dataset = {wikibio_example["example_id"]: [wikibio_example]}
					inst_examples, _ = demeter_utils.generate_examples({"seed_table_id": wikibio_example["example_id"]}, seed_dataset=mock_seed_dataset, task=task, split=split)
					for inst_example in inst_examples:
						inst_example = build_demeter_example(idx=inst_example["example_id"],
															 task_variant=task,
															 split=split,
															 input_str=inst_example["input"],
															 output=inst_example["output"],
															 seed_dataset=wikibio_utils.DATASET_NAME,
															 src_example_ids={
																 wikibio_utils.DATASET_NAME: wikibio_example["example_id"]},
															 seed_table_id=wikibio_example["id"],
															 table_page_title=wikibio_example["title"],
															 table_variant=inst_example["table_variant"],
															 src_instruct_dataset=demeter_utils.DATASET_NAME,
															 metadata=inst_example["metadata"])
						writer.write(inst_example)
				except Exception as e:
					errors.append({"idx": wikibio_example["example_id"], "error": str(e)})
			print(f"Finished with {len(errors)}/{org_total} ({len(errors)/org_total*100:.2f}%) errors.")
			save_jsonl(gen_path(split, task, "err"), errors)

def run_hitap_tabins(splits:list):
	# DEPRECATED: We now generate these instructions directly from HiTab
	# Here the question might be a good identifier
	# Table caption as well
	for split in splits:
		totto_dataset = load_dataset(totto_utils.DATASET_NAME, "train", "totto_data")
		if split == "test":
			totto_dataset.extend(load_dataset(totto_utils.DATASET_NAME, "dev", "totto_data"))
		hitap_tables = load_dataset(hitab_utils.DATASET_NAME, split, "data")
		question_hitap_tables = reindex_by(hitap_tables, 'question')
		tittle_totto_examples = reindex_by(totto_dataset, 'table_section_title', lambda a : a.lower())
		for inst_variant in [hitab_utils.DATASET_NAME]:
			print(f"Tracing {inst_variant} ({split})_______________________")
			errors = []
			total = tabins_utils.FILE_SIZES[split][inst_variant.lower()]
			file_name = tabins_utils.get_path(split, inst_variant).split("/")[-1]
			with jsonlines.open(gen_path(split, inst_variant), mode='w') as writer:
				with open(tabins_utils.get_path(split, inst_variant), "rb") as f_in:
					i = 0
					for inst_example in tqdm(ijson.items(f_in, "item", use_float=True), total=total):
						try:
							hitab_example = find_hitab_table(question_hitap_tables, inst_example)
							hitab_table = hitab_utils.load_table(hitab_example["table_id"])
							if hitab_utils.SEED_DATASET_NAMES[hitab_example["table_source"]] == totto_utils.DATASET_NAME:
								totto_example = find_totto_example_for_hitab(tittle_totto_examples, hitab_example, hitab_table)#, inst_example)
								inst_example = build_tableinstruct_demeter_example(i,
															   inst_variant,
															   split,
															   inst_example,
															   seed_dataset=totto_utils.DATASET_NAME,
															   seed_table_id=totto_example["example_id"],
															   src_example_ids={tabins_utils.DATASET_NAME: i, hitab_utils.DATASET_NAME: hitab_example["id"], totto_utils.DATASET_NAME: totto_example["example_id"]},
															   table_page_title=totto_example["table_page_title"],
															   table_section_title=totto_example["table_section_title"],
															   #page_wikipedia_url=totto_example["table_webpage_url"]
																)
							else:
								# For convenience (there's no extra info we can draw from the original example), we are
								# not tracing these examples to the original StatCan or NSF.
								# We use HiTab's tables of these dataset disguised as the original tables to maintain
								# the seed_dataset <-> dataset relationship throughout the entire project
								inst_example = build_tableinstruct_demeter_example(i,
															   inst_variant,
															   split,
															   inst_example,
															   seed_dataset=hitab_utils.SEED_DATASET_NAMES[hitab_example["table_source"]],
															   seed_table_id=hitab_example["table_id"],
															   src_example_ids={tabins_utils.DATASET_NAME: i, hitab_utils.DATASET_NAME: hitab_example["id"]},
															   table_page_title=hitab_table["title"],)
							writer.write(inst_example)
						except Exception as e:
							errors.append({"idx":i, "error":str(e)})
						i += 1
			print(f"Finished with {len(errors)}/{total} ({len(errors)/total*100:.2f}%) errors.")
		save_jsonl(gen_path(split, inst_variant, "err"), errors)

def run_hitap(splits:list):
	# Here the question might be a good identifier
	# Table caption as well
	task = hitab_utils.DATASET_NAME.lower()
	totto_dataset = load_dataset(totto_utils.DATASET_NAME, "train", "totto_data")
	totto_dataset.extend(load_dataset(totto_utils.DATASET_NAME, "dev", "totto_data"))
	for split in splits:
		hitap_dataset = load_dataset(hitab_utils.DATASET_NAME, split, "data")
		idx_hitab_dataset = reindex_by(hitap_dataset, "id")
		tittle_totto_examples = reindex_by(totto_dataset, 'table_section_title', lambda a : a.lower())
		print(f"Generating {hitab_utils.DATASET_NAME} ({split})_______________________")
		errors = []
		with jsonlines.open(gen_path(split, task), mode='w') as writer:
			for hitab_example in tqdm(hitap_dataset):
				try:
					hitab_table = hitab_utils.load_table(hitab_example["table_id"])
					table_title = hitab_table['title']
					is_seed_totto = hitab_utils.SEED_DATASET_NAMES[hitab_example["table_source"]] == totto_utils.DATASET_NAME
					if is_seed_totto:
						totto_example = find_totto_example_for_hitab(tittle_totto_examples, hitab_example, hitab_table)
						our_totto_idx = int(totto_example["example_id"].split(":")[-1])
						hitab_totto_idx = int(hitab_example["table_id"].split("totto")[-1].split("-")[0])
						if our_totto_idx - 10 > hitab_totto_idx > our_totto_idx + 10:
							print(f"ToTTo ids are suspiciously off: ours {our_totto_idx}, theirs {hitab_totto_idx}")
					inst_examples, _ = demeter_utils.generate_examples({"seed_table_id": hitab_example["id"], "table_title": table_title}, task=task, seed_dataset=idx_hitab_dataset, split=split)
					for inst_example in inst_examples:
						inst_example = build_demeter_example(idx=hitab_example["id"],
															 task_variant=task,
															 split=split,
															 input_str=inst_example["input"],
															 output=inst_example["output"],
															 seed_dataset=hitab_utils.SEED_DATASET_NAMES[hitab_example["table_source"]],
															 src_example_ids={hitab_utils.DATASET_NAME: hitab_example["id"], totto_utils.DATASET_NAME: totto_example["example_id"]},
															 seed_table_id=totto_example["example_id"] if is_seed_totto else hitab_example["table_id"],
															 table_page_title=totto_example["table_page_title"] if is_seed_totto else table_title,
															 table_section_title=totto_example["table_section_title"] if is_seed_totto else None,
															 table_variant=inst_example["table_variant"],
															 src_instruct_dataset=demeter_utils.DATASET_NAME,
															 metadata=inst_example["metadata"])
					writer.write(inst_example)
				except Exception as e:
					errors.append({"idx":hitab_example["id"], "error":str(e)})
			print(f"Finished with {len(errors)}/{len(hitap_dataset)} ({len(errors)/len(hitap_dataset)*100:.2f}%) errors.")
		save_jsonl(gen_path(split, task, "err"), errors)

def run_fetaqa_from_tabinst(splits:list):
	# DEPRECATED: We now generate these instructions directly from FeTaQA
	# Table caption as well
	for split in splits:
		totto_dataset = load_dataset(totto_utils.DATASET_NAME, "train", "totto_data")
		totto_dataset.extend(load_dataset(totto_utils.DATASET_NAME, "dev", "totto_data"))
		fetaqa_tables = load_dataset(fetaqa_utils.DATASET_NAME, split, "data")
		indexed_fetaqa_tables = reindex_by(fetaqa_tables, 'table_page_title')
		indexed_totto_examples = reindex_by(totto_dataset, 'table_page_title')
		for inst_variant in [fetaqa_utils.DATASET_NAME]:
			print(f"Tracing {inst_variant} ({split})______________________")
			errors = []
			total = tabins_utils.FILE_SIZES[split][inst_variant.lower()]
			file_name = tabins_utils.get_path(split, inst_variant).split("/")[-1]
			with jsonlines.open(gen_path(split, inst_variant), mode='w') as writer:
				with open(tabins_utils.get_path(split, inst_variant), "rb") as f_in:
					i = 0
					for inst_example in tqdm(ijson.items(f_in, "item", use_float=True), total=total):
						try:
							fetaqa_example = find_fetaqa_table(indexed_fetaqa_tables, inst_example)
							totto_example = find_totto_example_for_fetaqa(indexed_totto_examples, fetaqa_example)
							inst_example = build_tableinstruct_demeter_example(i,
														   inst_variant.lower(),
														   split,
														   inst_example,
														   seed_dataset=totto_utils.DATASET_NAME,
														   seed_table_id=totto_example["example_id"],
														   src_example_ids={tabins_utils.DATASET_NAME: i, fetaqa_utils.DATASET_NAME:fetaqa_example["feta_id"], totto_utils.DATASET_NAME: totto_example["example_id"]},
														   table_page_title=fetaqa_example["table_page_title"],
														   table_section_title=fetaqa_example["table_section_title"],
														   #page_wikipedia_url=fetaqa_example["page_wikipedia_url"]
															)
							writer.write(inst_example)
						except Exception as e:
							errors.append({"idx":i, "error":str(e)})
						i += 1
			print(f"Finished with {len(errors)}/{total} ({len(errors)/total*100:.2f}%) errors.")
		save_jsonl(gen_path(split, inst_variant, "err"), errors)

def run_fetaqa(splits:list):
	totto_dataset = load_dataset(totto_utils.DATASET_NAME, "train", "totto_data")
	totto_dataset.extend(load_dataset(totto_utils.DATASET_NAME, "dev", "totto_data"))
	for split in splits:
		fetaqa_dataset = load_dataset(fetaqa_utils.DATASET_NAME, split, "data")
		indexed_fetaqa_dataset = reindex_by(fetaqa_dataset, 'feta_id')
		indexed_totto_examples = reindex_by(totto_dataset, 'table_page_title')
		task = fetaqa_utils.DATASET_NAME.lower()
		print(f"Generating {task} ({split})______________________")
		errors = []
		with jsonlines.open(gen_path(split, task), mode='w') as writer:
			for fetaqa_example in tqdm(fetaqa_dataset):
				try:
					totto_example = find_totto_example_for_fetaqa(indexed_totto_examples, fetaqa_example)
					# Let's reuse the instruction example generator
					inst_examples, indexed_fetaqa_dataset = demeter_utils.generate_examples({"seed_table_id": fetaqa_example["feta_id"]}, seed_dataset=indexed_fetaqa_dataset, task=task, split=split)
					for inst_example in inst_examples:
						inst_example = build_demeter_example(idx=inst_example["example_id"],
															 task_variant=task,
															 split=split,
															 input_str=inst_example["input"],
															 output=inst_example["output"],
															 seed_dataset=totto_utils.DATASET_NAME,
															 src_example_ids={fetaqa_utils.DATASET_NAME:fetaqa_example["feta_id"], totto_utils.DATASET_NAME: totto_example["example_id"]},
															 seed_table_id=totto_example["example_id"],
															 table_page_title=fetaqa_example["table_page_title"],
															 table_section_title=fetaqa_example["table_section_title"],
															 table_variant=inst_example["table_variant"],
															 src_instruct_dataset=demeter_utils.DATASET_NAME,
															 metadata=inst_example["metadata"])
					writer.write(inst_example)
				except Exception as e:
					errors.append({"idx":fetaqa_example['feta_id'], "error":str(e)})
		print(f"Finished with {len(errors)}/{len(fetaqa_dataset)} ({len(errors)/len(fetaqa_dataset)*100:.2f}%) errors.")
		save_jsonl(gen_path(split, task, "err"), errors)

def run_tabfact_tabinst(splits):
	"""
	Deprecated. We now generate our own examples in run_tabfact so we don't rely on TableInstruct instructions
	This example tracing function uses a cached version of a previously tracing execution that took 27h for train and
	2h44m for test. If out/table_instruct_tabfact_index_{split}.jsonl is removed this function will default into this
	lengthy process
	:param splits:
	:return:
	"""
	# Table caption as well
	tabfact_table_to_page = tabfact_utils.load_table_to_page()
	indexed_tabfact_table_refs = reindex_by(tabfact_table_to_page, 'table_title')
	indexed_id_tabfact_table_refs = reindex_by(tabfact_table_to_page, 'table_id')
	indexed_tabfact_tables = tabfact_utils.load_all_tables(indexed=True, linearized=True)
	for split in splits:
		for inst_variant in [tabfact_utils.DATASET_NAME]:
			index_cache = None
			cache_path = f"out/table_instruct_{inst_variant.lower()}_index_{split}.jsonl"
			if os.path.isfile(cache_path):
				index_cache = load_jsonl(cache_path, indexed=True, append_duplicates=False, id_key_name="idx")
			print(f"Tracing {inst_variant} ({split})______________________")
			errors = []
			total = tabins_utils.FILE_SIZES[split][inst_variant.lower()]
			file_name = tabins_utils.get_path(split, inst_variant).split("/")[-1]
			with open(os.path.join(cache_path), 'a', encoding='utf8') as cache_writer:
				with jsonlines.open(gen_path(split, inst_variant), mode='w') as writer:
					with open(tabins_utils.get_path(split, inst_variant), "rb") as f_in:
						i = 0
						for inst_example in tqdm(ijson.items(f_in, "item", use_float=True), total=total):
							try:
								if index_cache and i in index_cache:
									tabfact_table_ref = index_cache[i]
								else:
									tabfact_table_ref = find_tabfact_table(indexed_tabfact_table_refs, indexed_tabfact_tables, indexed_id_tabfact_table_refs, inst_example)
									tabfact_table_ref["idx"] = i
									json.dump(tabfact_table_ref, cache_writer, ensure_ascii=False, cls=NpEncoder)
									cache_writer.write('\n')
								inst_example = build_tableinstruct_demeter_example(i,
															   inst_variant,
															   split,
															   inst_example,
															   src_example_ids={tabins_utils.DATASET_NAME: i},
															   seed_dataset=tabfact_utils.DATASET_NAME,
															   seed_table_id=tabfact_table_ref["table_id"],
															   table_page_title=tabfact_table_ref["table_title"],
															   #page_wikipedia_url=tabfact_table_ref["page_wikipedia_url"]
																)
								writer.write(inst_example)
							except Exception as e:
								errors.append({"idx":i, "error":str(e)})
							i+=1
			print(f"Finished with {len(errors)}/{total} ({len(errors)/total*100:.2f}%) errors.")
		save_jsonl(gen_path(split, inst_variant, "err"), errors)

def run_tabfact(splits):
	"""
	This example tracing function uses a cached version of a previously tracing execution that took 27h for train and
	2h44m for test. If out/table_instruct_tabfact_index_{split}.jsonl is removed this function will default into this
	lengthy process
	:param splits:
	:return:
	"""
	# Table caption as well
	tabfact_table_to_page = tabfact_utils.load_table_to_page()
	#indexed_tabfact_table_refs = reindex_by(tabfact_table_to_page, 'table_title')
	indexed_id_tabfact_table_refs = reindex_by(tabfact_table_to_page, 'table_id', append_duplicates=False)
	#indexed_tabfact_tables = tabfact_utils.load_all_tables(indexed=True, linearized=True)
	task = tabfact_utils.DATASET_NAME.lower()
	for split in splits:
		tabfact_dataset = load_dataset(tabfact_utils.DATASET_NAME, split=split)
		errors = []
		with jsonlines.open(gen_path(split, tabfact_utils.DATASET_NAME.lower()), mode='w') as writer:
			i = 0
			for tabfact_example in tqdm(tabfact_dataset, desc=f"Processing {task} {split}...", total=len(tabfact_dataset)):
				try:
					mock_seed_dataset = {tabfact_example[0]: [tabfact_example]}
					inst_examples, _ = demeter_utils.generate_examples({"seed_table_id": tabfact_example[0]},
																	   seed_dataset=mock_seed_dataset, task=task,
																	   split=split)
					for inst_example in inst_examples:
						inst_example = build_demeter_example(idx=inst_example["example_id"],
															 task_variant=task,
															 split=split,
															 input_str=inst_example["input"],
															 output=inst_example["output"],
															 seed_dataset=tabfact_utils.DATASET_NAME,
															 src_example_ids={
																 tabfact_utils.DATASET_NAME: tabfact_example[0]},
															 seed_table_id=tabfact_example[0],
															 table_page_title=indexed_id_tabfact_table_refs[tabfact_example[0]]["table_title"],
															 table_variant=inst_example["table_variant"],
															 src_instruct_dataset=demeter_utils.DATASET_NAME,
															 metadata=inst_example["metadata"])
						writer.write(inst_example)
				except Exception as e:
					errors.append({"idx":i, "error":str(e)})
				i+=1
			print(f"Finished with {len(errors)}/{len(tabfact_dataset)} ({len(errors)/len(tabfact_dataset)*100:.2f}%) errors.")
		save_jsonl(gen_path(split, task, "err"), errors)


def run_hybridqa_tabisnt(splits):
	# Table caption as well
	hybridqa_tables = hybridqa_utils.load_all_tables(True, False, table_format="tok")
	for split in splits:
		if split != "test":
			# TableInstruct doesn't have a train set for HybridQA, they use it as out-of-domain eval
			continue
		hybridqa_dataset = load_dataset(hybridqa_utils.DATASET_NAME, split)
		print(f"Tracing HybridQA ({split})______________________")
		errors = []
		inst_variant = hybridqa_utils.DATASET_NAME.lower()
		total = tabins_utils.FILE_SIZES[split][inst_variant]
		with jsonlines.open(gen_path(split, inst_variant), mode='w') as writer:
			with open(tabins_utils.get_path(split, inst_variant), "rb") as f_in:
				i = 0
				for inst_example in tqdm(ijson.items(f_in, "item", use_float=True), total=total):
					try:
						# We assume that TableInstruct and HybridQA follow the same order (we checked the first ones)
						hybridqa_example = hybridqa_dataset[i]
						hybridqa_id = hybridqa_example["question_id"]
						table_id = hybridqa_example["table_id"]
						hybridqa_table = hybridqa_tables[table_id]
						table_url = hybridqa_table["url"]
						inst_example = build_tableinstruct_demeter_example(i,
													   inst_variant,
													   split,
													   inst_example,
													   src_example_ids={tabins_utils.DATASET_NAME: i,
																		hybridqa_utils.DATASET_NAME: hybridqa_id},
													   seed_table_id=table_id,
													   seed_dataset=hybridqa_utils.DATASET_NAME,
													   table_page_title=hybridqa_table["title"],
													   table_section_title=hybridqa_table["section_title"],
													   #page_wikipedia_url=table_url)
														)
						writer.write(inst_example)
					except Exception as e:
						errors.append({"idx": i, "error": str(e)})
					i += 1
		print(f"Finished with {len(errors)}/{total} ({len(errors) / total * 100:.2f}%) errors.")
		save_jsonl(gen_path(split, inst_variant, "err"), errors)

def run_hybridqa(splits):
	# Table caption as well
	hybridqa_tables = hybridqa_utils.load_all_tables(True, False, table_format="tok")
	task = hybridqa_utils.DATASET_NAME.lower()
	for split in splits:
		hybridqa_dataset = load_dataset(hybridqa_utils.DATASET_NAME, split)
		errors = []
		with jsonlines.open(gen_path(split, task), mode='w') as writer:
			i = 0
			for hybridqa_example in tqdm(hybridqa_dataset, desc=f"Processing {task} {split}..."):
				try:
					hybridqa_table = hybridqa_tables[hybridqa_example["table_id"]]
					mock_seed_dataset = {hybridqa_example["question_id"]: [hybridqa_example]}
					inst_examples, _ = demeter_utils.generate_examples({"seed_table_id": hybridqa_example["question_id"]}, seed_dataset=mock_seed_dataset, task=task, split=split)
					for inst_example in inst_examples:
						inst_example = build_demeter_example(idx=inst_example["example_id"],
															 task_variant=task,
															 split=split,
															 input_str=inst_example["input"],
															 output=inst_example["output"],
															 seed_dataset=hybridqa_utils.DATASET_NAME,
															 src_example_ids={
																 hybridqa_utils.DATASET_NAME: hybridqa_example["question_id"]},
															 seed_table_id=hybridqa_example["table_id"],
															 table_page_title=hybridqa_table["title"],
															 table_section_title=hybridqa_table["section_title"],
															 table_variant=inst_example["table_variant"],
															 src_instruct_dataset=demeter_utils.DATASET_NAME,
															 metadata=inst_example["metadata"])
					writer.write(inst_example)
				except Exception as e:
					errors.append({"idx": i, "error": str(e)})
				i += 1
		print(f"Finished with {len(errors)}/{len(hybridqa_dataset)} ({len(errors) / len(hybridqa_dataset) * 100:.2f}%) errors.")
		save_jsonl(gen_path(split, task, "err"), errors)

def run_wikitq_tabinst(splits):
	for split in splits:
		if split != "test":
			# TableInstruct doesn't have a train set for WikiTableQuestions, they use it as out-of-domain eval
			continue
		wikitq_dataset = load_dataset(wikitq_utils.DATASET_NAME, split)
		print(f"Tracing {wikitq_utils.DATASET_NAME} ({split})______________________")
		errors = []
		inst_variant = "wikitq"
		total = tabins_utils.FILE_SIZES[split][inst_variant]
		with jsonlines.open(gen_path(split, inst_variant), mode='w') as writer:
			with open(tabins_utils.get_path(split, inst_variant), "rb") as f_in:
				i = 0
				for inst_example in tqdm(ijson.items(f_in, "item", use_float=True), total=total):
					try:
						# We assume that TableInstruct and HybridQA follow the same order (we checked the first ones)
						wikitq_example = wikitq_dataset[i]
						wikitq_id = wikitq_example["id"]
						wikitq_table = wikitq_utils.get_table(wikitq_example["context"], add_url=False)
						inst_example = build_tableinstruct_demeter_example(i,
																		   inst_variant,
																		   split,
																		   inst_example,
																		   src_example_ids={tabins_utils.DATASET_NAME: i,
																							wikitq_utils.DATASET_NAME: wikitq_id},
																		   seed_table_id=wikitq_table["contextId"],
																		   seed_dataset=wikitq_utils.DATASET_NAME,
																		   table_page_title=wikitq_table["title"],
																		   table_section_title=wikitq_table["headers"].split("|")[-1],
																		   #page_wikipedia_url=table_url)
																		   )
						writer.write(inst_example)
					except Exception as e:
						errors.append({"idx": i, "error": str(e)})
					i += 1
		print(f"Finished with {len(errors)}/{total} ({len(errors) / total * 100:.2f}%) errors.")
		save_jsonl(gen_path(split, inst_variant, "err"), errors)

def run_wikitq(splits):
	for split in splits:
		wikitq_dataset = load_dataset(wikitq_utils.DATASET_NAME, split)
		errors = []
		task = "wikitq"
		with jsonlines.open(gen_path(split, task), mode='w') as writer:
			i = 0
			for wikitq_example in tqdm(wikitq_dataset, desc=f"Processing {task} {split}..."):
				try:
					wikitq_table = wikitq_utils.get_table(wikitq_example["context"], add_url=False)

					mock_seed_dataset = {wikitq_example["id"]: [wikitq_example]}
					inst_examples, _ = demeter_utils.generate_examples({"seed_table_id": wikitq_example["id"]}, seed_dataset=mock_seed_dataset, task=task, split=split)
					for inst_example in inst_examples:
						inst_example = build_demeter_example(idx=inst_example["example_id"],
															 task_variant=task,
															 split=split,
															 input_str=inst_example["input"],
															 output=inst_example["output"],
															 seed_dataset=wikitq_utils.DATASET_NAME,
															 src_example_ids={
																 wikitq_utils.DATASET_NAME: wikitq_example["id"]},
															 seed_table_id=wikitq_table["contextId"],
															 table_page_title=wikitq_table["title"],
															 table_section_title=wikitq_table["headers"].split("|")[-1],
															 table_variant=inst_example["table_variant"],
															 src_instruct_dataset=demeter_utils.DATASET_NAME,
															 metadata=inst_example["metadata"])
					writer.write(inst_example)
				except Exception as e:
					errors.append({"idx": i, "error": str(e)})
				i += 1
		print(f"Finished with {len(errors)}/{len(wikitq_dataset)} ({len(errors) / len(wikitq_dataset) * 100:.2f}%) errors.")
		save_jsonl(gen_path(split, task, "err"), errors)

def run_tatqa(splits):
	for split in splits:
		dataset = load_dataset(tatqa_utils.DATASET_NAME, split)
		errors = []
		task = tatqa_utils.DATASET_NAME.lower()
		with jsonlines.open(gen_path(split, task), mode='w') as writer:
			i = 0
			for tatqa_example in tqdm(dataset, desc=f"Processing {task} {split}..."):
				try:
					mock_seed_dataset = {tatqa_example["table"]["uid"]: [tatqa_example]}
					inst_examples, _ = demeter_utils.generate_examples({"seed_table_id": tatqa_example["table"]["uid"]}, seed_dataset=mock_seed_dataset, task=task, split=split)
					for inst_example in inst_examples:
						inst_example = build_demeter_example(idx=inst_example["example_id"],
															 task_variant=task,
															 split=split,
															 input_str=inst_example["input"],
															 output=inst_example["output"],
															 seed_dataset=tatqa_utils.DATASET_NAME,
															 src_example_ids={
																 tatqa_utils.DATASET_NAME: inst_example["example_id"]}, # The id is the question id
															 seed_table_id=tatqa_example["table"]["uid"],
															 table_variant=inst_example["table_variant"],
															 src_instruct_dataset=demeter_utils.DATASET_NAME,
															 metadata=inst_example["metadata"])
					writer.write(inst_example)
				except Exception as e:
					errors.append({"idx": i, "error": str(e)})
				i += 1
		print(f"Finished with {len(errors)}/{len(dataset)} ({len(errors) / len(dataset) * 100:.2f}%) errors.")
		save_jsonl(gen_path(split, task, "err"), errors)

def run_tabmwp(splits):
	for split in splits:
		dataset = load_dataset(tabmwp_utils.DATASET_NAME, split)
		errors = []
		task = tabmwp_utils.DATASET_NAME.lower()
		with jsonlines.open(gen_path(split, task), mode='w') as writer:
			i = 0
			for tabmwp_example in tqdm(dataset, desc=f"Processing {task} {split}..."):
				try:
					mock_seed_dataset = {tabmwp_example["id"]: [tabmwp_example]}
					inst_examples, _ = demeter_utils.generate_examples({"seed_table_id": tabmwp_example["id"]}, seed_dataset=mock_seed_dataset, task=task, split=split)
					for inst_example in inst_examples:
						inst_example = build_demeter_example(idx=inst_example["example_id"],
															 task_variant=task,
															 split=split,
															 input_str=inst_example["input"],
															 output=inst_example["output"],
															 seed_dataset=tabmwp_utils.DATASET_NAME,
															 src_example_ids={
																 tabmwp_utils.DATASET_NAME: tabmwp_example["id"]},
															 seed_table_id=tabmwp_example["id"],
															 table_page_title=tabmwp_example["table_title"],
															 table_variant=inst_example["table_variant"],
															 src_instruct_dataset=demeter_utils.DATASET_NAME,
															 metadata=inst_example["metadata"])
					writer.write(inst_example)
				except Exception as e:
					errors.append({"idx": i, "error": str(e)})
				i += 1
		print(f"Finished with {len(errors)}/{len(dataset)} ({len(errors) / len(dataset) * 100:.2f}%) errors.")
		save_jsonl(gen_path(split, task, "err"), errors)

def run_infotabs(splits):
	for split in splits:
		dataset = load_dataset(infotabs_utils.DATASET_NAME, split)
		errors = []
		task = infotabs_utils.DATASET_NAME.lower()
		with jsonlines.open(gen_path(split, task), mode='w') as writer:
			for i, infotabs_example in tqdm(enumerate(dataset), desc=f"Processing {task} {split}..."):
				try:
					infotabs_table = infotabs_utils.get_table(infotabs_example['table_id'])

					mock_seed_dataset = {str(i): [infotabs_example]}
					inst_examples, _ = demeter_utils.generate_examples({"seed_table_id": str(i)}, seed_dataset=mock_seed_dataset, task=task, split=split)
					for inst_example in inst_examples:
						inst_example = build_demeter_example(idx=inst_example["example_id"],
															 task_variant=task,
															 split=split,
															 input_str=inst_example["input"],
															 output=inst_example["output"],
															 seed_dataset=infotabs_utils.DATASET_NAME,
															 src_example_ids={
																 infotabs_utils.DATASET_NAME: str(i)},
															 seed_table_id=infotabs_example["table_id"],
															 table_page_title= infotabs_table["title"][0],  # We have verified that examples only contain 1 title
															 table_variant=inst_example["table_variant"],
															 src_instruct_dataset=demeter_utils.DATASET_NAME,
															 metadata=inst_example["metadata"])
					writer.write(inst_example)
				except Exception as e:
					errors.append({"idx": i, "error": str(e)})
		print(f"Finished with {len(errors)}/{len(dataset)} ({len(errors) / len(dataset) * 100:.2f}%) errors.")
		save_jsonl(gen_path(split, task, "err"), errors)


def run_totto(splits):
	for split in splits:
		dataset = load_dataset(totto_utils.DATASET_NAME, split)
		errors = []
		task = totto_utils.DATASET_NAME.lower()
		with jsonlines.open(gen_path(split, task), mode='w') as writer:
			for i, totto_example in tqdm(enumerate(dataset), desc=f"Processing {task} {split}..."):
				try:
					mock_seed_dataset = {totto_example["example_id"]: [totto_example]}
					inst_examples, _ = demeter_utils.generate_examples({"seed_table_id": totto_example["example_id"]}, seed_dataset=mock_seed_dataset, task=task, split=split)
					for inst_example in inst_examples:
						dem_example = build_demeter_example(idx=inst_example["example_id"],
															 task_variant=task,
															 split=split,
															 input_str=inst_example["input"],
															 output=inst_example["output"],
															 seed_dataset=totto_utils.DATASET_NAME,
															 src_example_ids={
																 totto_utils.DATASET_NAME: totto_example["example_id"]},
															 seed_table_id=totto_example["example_id"],
															 table_page_title= totto_example["table_page_title"],  # We have verified that examples only contain 1 title
															 table_section_title= totto_example["table_section_title"],
															 table_variant=inst_example["table_variant"],
															 src_instruct_dataset=demeter_utils.DATASET_NAME,
															 metadata=inst_example["metadata"])
						writer.write(dem_example)
				except Exception as e:
					errors.append({"idx": inst_example["example_id"], "error": str(e)})
		print(f"Finished with {len(errors)}/{len(dataset)} ({len(errors) / len(dataset) * 100:.2f}%) errors.")
		save_jsonl(gen_path(split, task, "err"), errors)

def run_docstruct(splits):
	docstruct4m_tabfact_tables = list(docstruct4m_utils.load_image_paths(tabfact_utils.DATASET_NAME).keys())
	# multi_grained_text_localization relies on bounding boxes with coordinates we no longer match due to different images
	for variant in ["struct_aware_parse"]: # docstruct4m_utils.SUB_DATASETS.keys():
		for split in splits:
			file_name = docstruct4m_utils.FILE_NAMES[split][variant]["simplified"]
			docst_dataset = load_dataset(docstruct4m_utils.DATASET_NAME, split=split, variant=variant)
			# TabFact
			tabfact_table_to_page = tabfact_utils.load_table_to_page()
			indexed_id_tabfact_table_refs = reindex_by(tabfact_table_to_page, 'table_id')
			# PubNet
			# We already verified that PubTabNet contains all the ids in DocStruct4M. There is no need to load PubTabNet
			indexed_pubtabnet_dataset = None
			pubtabnet_img_paths = None
			if pubtabnet_utils.DATASET_NAME in docstruct4m_utils.SUB_DATASETS[variant]:
				pubtabnet_dataset = load_dataset(pubtabnet_utils.DATASET_NAME, split=split)
				indexed_pubtabnet_dataset = reindex_by(pubtabnet_dataset, 'filename')
				pubtabnet_img_paths = pubtabnet_utils.load_image_paths(split)
			# Reindex WikiTableQuestions by table id
			#ref_datasets[wikitq_utils.DATASET_NAME] = reindex_by(ref_datasets[wikitq_utils.DATASET_NAME], "context")
			with open(gen_path(split, variant), 'w') as outfile:
				print(f"Tracing {variant} ({split})______________________")
				errors = []
				total = 0
				for i, docst_example in tqdm(enumerate(docst_dataset), total=len(docst_dataset)):
					# Extract subsamples if any
					subsamples = docstruct4m_utils.divide_into_subsamples(docst_example)
					for j, subsample in enumerate(subsamples):
						dem_example = None
						src_id = f"{subsample['orig_idx']}_{j}" if len(subsamples) > 1 else subsample['orig_idx']
						if subsample["dataset_name"] == turl_utils.DATASET_NAME:
							# Docstruct4M's TURL examples are untraceable
							pass
						elif subsample["dataset_name"] == tabfact_utils.DATASET_NAME:
							tabfact_table_id = f'{subsample["image"][0].split("/")[-1].split("_page")[0]}.html.csv'
							if tabfact_table_id in indexed_id_tabfact_table_refs:
								table_page_title = indexed_id_tabfact_table_refs[tabfact_table_id][0]["table_title"]
								page_wikipedia_url = indexed_id_tabfact_table_refs[tabfact_table_id][0]["page_wikipedia_url"]
							elif tabfact_table_id in docstruct4m_tabfact_tables:
								# Some tables from Docstruct4M are not in the TabFact's official table_to_page file (we will reuse the rendered version of Docstruct4M instead of crawling)
								table_page_title = None
								page_wikipedia_url = None
							else:
								errors.append({"dataset": tabfact_utils.DATASET_NAME, "idx": f"{i}-{j}", "error": f"Table id {tabfact_table_id} not in tabfact_table_refs"})
								total += 1
								continue
							dem_example = build_docstruct4m_demeter_example(f"{i}-{j}",
																		 variant,
																		 split,
																		 subsample,
																		 seed_dataset=tabfact_utils.DATASET_NAME,
																		 seed_table_id=tabfact_table_id,
																		 src_example_ids={
																			 docstruct4m_utils.DATASET_NAME: src_id},
																		 table_page_title=table_page_title,
																		 #page_wikipedia_url=page_wikipedia_url)
																			)
						elif subsample["dataset_name"] == wikitq_utils.DATASET_NAME:
							# Find WikiTableQuestions equivalence
							wikitq_table = wikitq_utils.get_table(subsample["image"][0], docstruct4m_utils.DATASET_NAME, add_url=False)
							dem_example = build_docstruct4m_demeter_example(f"{i}-{j}",
																		 variant,
																		 split,
																		 subsample,
																		 seed_dataset=wikitq_utils.DATASET_NAME,
																		 seed_table_id=wikitq_table["contextId"],
																		 src_example_ids={docstruct4m_utils.DATASET_NAME: src_id},
																		 #table_page_id=wikitq_table["pageId"],
																		 table_page_title=wikitq_table["title"],
																		 table_section_title=wikitq_table["headers"].split("|")[-1],
																		 #page_wikipedia_url=wikitq_table["page_wikipedia_url"],
																		 #oldid=wikitq_table["oldid"],
																			)
						elif subsample["dataset_name"] == pubtabnet_utils.DATASET_NAME:
							puptabnet_file_id = subsample["image"][0].split("/")[-1]
							imgid = indexed_pubtabnet_dataset[puptabnet_file_id][0]["imgid"]
							"""
							# We already verified this, no errors
							if puptabnet_file_id not in indexed_pubtabnet_dataset:
								errors.append({"dataset": pubtabnet_utils.DATASET_NAME, "idx": f"{i}-{j}",
											   "error": f"Table id {tabfact_table_id} not in pubtabnet_dataset"})
								continue
							"""
							if imgid in pubtabnet_img_paths:
								dem_example = build_docstruct4m_demeter_example(f"{i}-{j}",
																			 variant,
																			 split,
																			 subsample,
																			 seed_dataset=pubtabnet_utils.DATASET_NAME,
																			 seed_table_id=imgid,
																			 src_example_ids={
																				 docstruct4m_utils.DATASET_NAME: src_id})
							else:
								errors.append({"dataset": pubtabnet_utils.DATASET_NAME, "idx": f"{i}-{j}",
											   "error": f"Img id {imgid} not in pubtabnet_img_paths"})
						if dem_example is not None:
							json.dump(dem_example, outfile, ensure_ascii=False, cls=NpEncoder)
							outfile.write('\n')
						total += 1
				print(f"Finished with {len(errors)}/{total} ({len(errors) / total * 100:.2f}%) errors.")
				save_jsonl(gen_path(split, variant, "err"), errors)
			"""
			if cache_writer is not None:
				cache_writer.close()
			"""

def run_mmtab(splits):
	for split in splits:
		if split == "dev":
			# MMTab has not dev split
			continue
		# Authors changed the keys for test but not for train
		if split == "test":
			item_id, image_id = "item_id", "image_id"
		else:
			item_id, image_id = "id", "image"
		errors = {"tat-qa":[], "tabmwp":[], "infotabs":[]}
		mmtab_dataset = load_dataset(mmtab_utils.DATASET_NAME, split)
		tatqa_dataset = load_dataset(tatqa_utils.DATASET_NAME, split)
		if split == "test":
			tatqa_dataset.extend(load_dataset(tatqa_utils.DATASET_NAME, "dev"))
		tatqa_dataset = reindex_by(tatqa_dataset, "table", lambda table:table["uid"])
		successful_examples = 0
		with open(gen_path(split, "tat-qa"), 'w') as tatqa_outfile:
			with open(gen_path(split, "tabmwp"), 'w') as tabmwp_outfile:
				with open(gen_path(split, "infotabs"), 'w') as info_outfile:
					for i, mmtab_example in tqdm(enumerate(mmtab_dataset), total=mmtab_utils.FILE_SIZES[split]["original"]):
						source_dataset_name = mmtab_example[item_id].split("_")[0]
						# MMTab contains multi round conversation for table_instructV_multi_round_37201 kind of ids but we will focus on
						# Use "image" id to get source_dataset_name if we ever support dialog and decide to incorporate table_instructV_multi_round_37201
						table_id, table_page_title = None, None
						outfile = None
						if source_dataset_name == tabmwp_utils.DATASET_NAME:
							table_id = mmtab_example[image_id].split("/")[-1].split("_")[-1].split(".")[0]
							if tabmwp_utils.table_exists(table_id):
								outfile = tabmwp_outfile
							else:
								errors["tabmwp"].append({"dataset": mmtab_utils.DATASET_NAME, "idx": i,
											   "error": f"Table {table_id} not in {source_dataset_name}"})

								table_id = None
						elif source_dataset_name == tatqa_utils.DATASET_NAME:
							table_id = mmtab_example[image_id].split("_")[-1].split(".")[0]
							if table_id in tatqa_dataset:
								outfile = tatqa_outfile
							else:
								errors["tat-qa"].append({"dataset": mmtab_utils.DATASET_NAME, "idx": i,
											   "error": f"Table {table_id} not in {source_dataset_name}"})
								table_id = None
						elif source_dataset_name == infotabs_utils.DATASET_NAME:
							table_id = mmtab_example[image_id].split("_")[-1].split(".")[0]
							infotabs_table = infotabs_utils.get_table(table_id)
							if infotabs_table is not None:
								outfile= info_outfile
								table_page_title = infotabs_table["title"][0]  # We have verified that examples only contain 1 title
							else:
								errors["infotabs"].append({"dataset": mmtab_utils.DATASET_NAME, "idx": i,
											   "error": f"Table {table_id} not in {source_dataset_name}"})
								table_id = None
						if table_id is not None:
							dem_example = build_mmtab_demeter_example(idx=mmtab_example[item_id],
																	  task_variant=source_dataset_name.lower(),
																	  split=split,
																	  example=mmtab_example,
																	  table_page_title=table_page_title,
																	  seed_dataset=source_dataset_name,
																	  seed_table_id=table_id,
																	  src_example_ids={
																		  source_dataset_name: mmtab_example[item_id].split("_")[-1],
																		  mmtab_utils.DATASET_NAME: mmtab_example[item_id]})
							json.dump(dem_example, outfile, ensure_ascii=False, cls=NpEncoder)
							outfile.write('\n')
							successful_examples += 1
		total_errors = sum([len(err) for err in errors.values()])
		total = successful_examples + total_errors
		print(f"Finished with {total_errors}/{total} ({total_errors / total * 100:.2f}%) errors.")
		for key, task_errors in errors.items():
			save_jsonl(gen_path(split, key, "err"), task_errors)

def convert_to_docstruct4m(splits, skip_no_img:dict = None, table_variant:str = "highlighted"):
	# Load table_ids from existing tables
	skip_no_img = skip_no_img if skip_no_img is not None else {'train':False, 'dev':False, 'test':False}

	for split in splits:
		for variant, file_name in demeter_utils.FILE_NAMES[split].items():
			stage = 'stage1' if variant in demeter_utils.TASKS['stage1'] else ('stage2' if variant in demeter_utils.TASKS['stage2'] else 'unknown')
			out_path = gen_path(split, variant, subfolders=["alternative_formats", "docstruct4m", stage])
			os.makedirs(os.path.dirname(out_path), exist_ok=True)
			with jsonlines.open(out_path, mode='w') as writer:
				with open(gen_path(split, variant), "rb") as f_in:
					for line in tqdm(f_in):
						example = json.loads(line)
						if not skip_no_img[split] or table_exists(example=example, variant=table_variant):
							docstruct4m_example = demeter_to_docstruct4m(example, table_variant=table_variant)
							writer.write(docstruct4m_example)

def generate_examples_from_unused_tables():
	# Check if f'out/dataset_status_report/{split}.csv' exists if not generate
	# Load manifest
	# get manifest examples for all unused tables
	# if seed dataset == TURl go to instruct utils, give the TURL example and generate example for task X
	# append examples to task X
	splits_to_run = ["train", "dev", "test"]
	manifest = load_jsonl(MANIFEST_PATH)
	for split in splits_to_run:
		idx_unused_man_examples = reindex_by(manifest, "seed_dataset")
		del idx_unused_man_examples["TURL"] # TURL is no longer a problem since we generate the examples ourselves (and it takes too much RAM)
		for seed_dataset_name, man_examples in idx_unused_man_examples.items():
			for instruct_dataset_name, tasks in demeter_utils.INSTRUCT_DATASETS_TO_GEN[seed_dataset_name].items():
				instruct_dataset_utils = datasets_utils_factory(instruct_dataset_name)
				for task in tasks:
					seed_variant = demeter_utils.TASK_TO_SEED_VARIANT[task]
					seed_dataset = load_dataset(seed_dataset_name, split, variant=seed_variant)
					# If RAM is a limitation, we can do jsonlines for each example in seed_dataset check if it's in man_examples
					with jsonlines.open(gen_path(split, task), mode='a') as writer:
						existing_tables = load_dataset(demeter_utils.DATASET_NAME, split=split, variant=task)
						existing_tables = set([ex["demeter_table_id"] for ex in existing_tables])
						# WARNING: this doesn't guarantee that we generate all instructions for the original examples.
						# it does guarantee that every table mentioned in the seed_dataset has at least one instruction
						# it works well for generating full datasets and generating instruct examples for unused tables
						inst_man_examples = [man for man in man_examples if man["demeter_table_id"] not in existing_tables]
						for man_example in tqdm(inst_man_examples, desc=f"Generating {seed_dataset_name} examples for {task} task in {instruct_dataset_name} style."):
							instruct_examples, seed_dataset = instruct_dataset_utils.generate_examples(man_example, seed_dataset=seed_dataset, task=task, split=split)
							for instruct_example in instruct_examples:
								inst_example = build_demeter_example(instruct_example["example_id"],
																	 task,
																	 split,
																	 instruct_example["input"],
																	 instruct_example["output"],
																	 seed_dataset_name,
																	 src_example_ids={
																		 seed_dataset_name: instruct_example["example_id"]},
																	 seed_table_id=man_example["seed_table_id"],
																	 table_page_title=man_example['table_page_title'],
																	 table_section_title=man_example['table_section_title'],
																	 demeter_table_id=man_example["demeter_table_id"],
																	 table_variant=instruct_example["table_variant"],
																	 src_instruct_dataset=demeter_utils.DATASET_NAME,
																	 img_source=man_example["img_source"],
																	 metadata=instruct_example["metadata"])
								writer.write(inst_example)

def create_demeter_files():
	# After tracing, splits that were not created because the instruct datasets do not have them. We need at least a
	# placeholder file for these datasets to be created because these are referred in Demeter dataset utils, if the file
	# doesn't exist it will break all the processes that rely on iteration over all Demeter datasets
	for split, tasks in demeter_utils.FILE_NAMES.items():
		for task, file in tasks.items():
			with open(gen_path(split, task), 'a'):
				pass

"""
def export_demeter(splits, subset_len:int=np.inf, skip_no_img:dict = None):
	# Load table_ids from existing tables
	skip_no_img = skip_no_img if skip_no_img is not None else {'train': False, 'dev': False, 'test': False}

	with get_db() as db:
		export_name = demeter_utils.DATASET_NAME if subset_len == np.inf else f"subset_{subset_len}"
		out_dir = os.path.join(demeter_utils.ROOT_PATH, "exports", export_name)
		with get_db(db_dir=out_dir, mode="file") as out_db:
			for split in splits:
				for variant, file_name in demeter_utils.FILE_NAMES[split].items():
					out_path_jsonl = os.path.join(out_dir, file_name)
					with jsonlines.open(out_path_jsonl, mode='w') as writer:
						with open(gen_path(split, variant), "rb") as f_in:
							exported_count = 0
							for line in tqdm(f_in):
								if exported_count >= subset_len:
									break
								example = json.loads(line)
								# We need at least the raw to consider including this example in the export if skip_no_img = True
								if not skip_no_img[split] or table_exists(example=example, variant=example["table_variant"], split=split, db=db):
									# Export html (if exists) and img files and get their paths
									try:
										table_html = get_table(example=example, variant=example["table_variant"], split=split, db=db, table_type="html", out_format="html")
										table_html = enrich_html_table(table_html)
										table_html_path = add_table(table_html, example=example, variant=example["table_variant"], split=split, db=out_db, table_type="html")
									except:
										table_html_path = None
									table_img = get_table(example=example, variant=example["table_variant"], split=split, db=db, table_type="img")
									table_img_path = add_table(table_img, example=example, variant=example["table_variant"], split=split, db=out_db, table_type="img")
									example = export_demeter_example(example, table_html_path=table_html_path, table_img_path=table_img_path)
									writer.write(example)
									exported_count += 1
"""

def export_demeter(only_for_tasks:list=None, skip_examples_in=None, only_for_flavours:list=None, export_imgs:bool = False, examples_per_task:int=999_999_999, export_dir:str=None):
	demeter_flavour_ids = build_flavour_recipes()
	skip_ids = {}
	if only_for_flavours is not None:
		skip_ids = {} if skip_examples_in is None else demeter_flavour_ids[skip_examples_in]
		demeter_flavour_ids = {k:v for k, v in demeter_flavour_ids.items() if k in only_for_flavours}
	idx_manifest = load_jsonl(MANIFEST_PATH, indexed=True, id_key_name="demeter_table_id", append_duplicates=False)
	with get_db() as db:
		for flavour_name, id_set in demeter_flavour_ids.items():
			id_set = id_set - skip_ids
			for split, tasks in demeter_utils.FILE_NAMES.items():
				tasks = tasks if only_for_tasks is None else {t:tasks[t] for t in only_for_tasks if t in tasks}
				for task, file_name in tasks.items():
					export_file_path = demeter_utils.get_path(split, task, flavour_name, export_dir=export_dir)
					if examples_per_task != 999_999_999:
						export_file_path = add_suffix_to_last_dir(export_file_path, f"_{examples_per_task}")
					table_export_file_path = os.path.join(os.path.dirname(export_file_path), "tables")
					file_path = demeter_utils.get_path(split, task)
					total_examples = get_num_lines(file_path)
					os.makedirs(os.path.dirname(export_file_path), exist_ok=True)
					counter = 0
					with jsonlines.open(export_file_path, mode='w') as writer:
						with open(file_path, "r", encoding="utf-8") as f:
							for line in tqdm(f, desc=f"Exporting {flavour_name}: {task}: {split}", total=total_examples):
								if counter >= examples_per_task:
									break
								example = json.loads(line)
								if example["demeter_id"] in id_set:
									table_img_path = get_key(example, table_type="img", variant=example["table_variant"], split=split, db=db)
									table_html_path = get_key(example, table_type="html", variant=example["table_variant"], split=split, db=db)
									if example["table_variant"] != "raw":
										table_raw_img_path = get_key(example, table_type="img", variant="raw", split=split, db=db)
										table_raw_html_path = get_key(example, table_type="html", variant="raw", split=split, db=db)
									else:
										table_raw_img_path = table_img_path
										table_raw_html_path = table_html_path
									if export_imgs:
										full_table_raw_img_path = os.path.join(table_export_file_path, os.path.dirname(table_raw_img_path))
										full_table_raw_html_path = os.path.join(table_export_file_path, os.path.dirname(table_raw_html_path))
										os.makedirs(full_table_raw_img_path, exist_ok=True)
										os.makedirs(full_table_raw_html_path, exist_ok=True)
										if not os.path.isfile(full_table_raw_img_path):
											shutil.copy(os.path.join(db["db_path"], table_raw_img_path), full_table_raw_img_path)
										if not os.path.isfile(full_table_raw_html_path):
											shutil.copy(os.path.join(db["db_path"], table_raw_html_path), full_table_raw_html_path)
										if example["table_variant"] != "raw":
											full_table_img_path = os.path.join(table_export_file_path, os.path.dirname(table_img_path))
											full_table_html_path = os.path.join(table_export_file_path, os.path.dirname( table_html_path))
											os.makedirs(full_table_img_path, exist_ok=True)
											os.makedirs(full_table_html_path, exist_ok=True)
											if not os.path.isfile(full_table_img_path):
												shutil.copy(os.path.join(db["db_path"], table_img_path), full_table_img_path)
											if not os.path.isfile(full_table_html_path):
												shutil.copy(os.path.join(db["db_path"], table_html_path), full_table_html_path)
									writer.write(export_demeter_example(example, table_img_path=table_img_path, table_html_path=table_html_path, table_raw_img_path=table_raw_img_path, table_raw_html_path=table_raw_html_path, man=idx_manifest[example["demeter_table_id"]]))
									counter += 1
	# Create lite test sets (for evaluation convenience)
	return
	lite_tasks = {wikibio_utils.DATASET_NAME.lower():5000}
	random.seed(117)
	split = "test"
	for flavour_name, id_set in demeter_flavour_ids.items():
		for task, max_examples in lite_tasks.items():
			if only_for_tasks is None or task in only_for_tasks:
				dataset = load_dataset(demeter_utils.DATASET_NAME, split=split, variant=task, flavour=flavour_name)
				dataset_lite = random.sample(dataset, max_examples)
				save_jsonl(demeter_utils.get_path(split, task, flavour_name).replace(split, f"{split}_lite"), dataset_lite)

def export_demeter_example(example, table_html_path=None, table_img_path=None, table_raw_img_path=None, table_raw_html_path=None, man=None):
	return {
		"example_id": example["demeter_id"],
		"task": example["task"],
		"src_example_ids": example["src_example_ids"],
		"table_id": example["demeter_table_id"],
		"table_seed_id": None if example["seed_table_id"] == str(None) else example["seed_table_id"],
		"table_seed_dataset": example["seed_dataset"],
		"table_page_title": example["table_page_title"],
		"table_section_title": example["table_section_title"],
		"table_variant": example["table_variant"],
		"table_html_path": table_html_path,
		"table_img_path": table_img_path,
		"table_raw_html_path": table_raw_html_path,
		"table_raw_img_path": table_raw_img_path,
		"img_source": example["img_source"],
		"input": example["input"],
		"output": example["output"],
		"split": example["split"],
		"metadata": example["metadata"],
		"table_wiki_page_id": None if man is None else man['table_page_id'],
		"table_wiki_old_id": None if man is None else man['oldid']
	}

def upload_to_hf(only_for_datasets:list=None, only_for_tasks:list=None, override_existing:bool = False, private_repo:bool = True):
	if only_for_datasets is None:
		only_for_datasets = [d for d in os.listdir(EXPORTS_DIR) if os.path.isdir(os.path.join(EXPORTS_DIR, d)) and d.startswith("TABLET")]
	features = Features({
		"example_id": Value("string"),
		"img_source": ClassLabel(names=sorted(['wikipedia', 'PubTabNet', 'seed_render', 'TABMWP'])),
		"input": Value("large_string"),
		"metadata": Value("string"),
		"output": Value("string"),
		"split": ClassLabel(names=sorted(['train', 'dev', 'test'])),
		"src_example_ids": Value("string"),
		"table_id": Value("string"),
		"table_html": Value("large_string"),
		"table_img": Image(),
		#"table_raw_html": Value("large_string"),
		#"table_raw_img": Image(),
		"table_page_title": Value("string"),
		"table_section_title": Value("string"),
		"table_seed_dataset": Value("string"),
		"table_seed_id": Value("string"),
		"table_variant": Value("string"),
		"table_wiki_old_id": Value("string"),
		"table_wiki_page_id": Value("string"),
		"task": ClassLabel(names=sorted(list(demeter_utils.TASKS["all"]))),
	})
	for export_name in only_for_datasets:
		hf_repo_id = f"{os.environ.get('HF_ID')}/{export_name}"  # target HF dataset repo
		export_path = os.path.join(EXPORTS_DIR, export_name)
		all_dataset_paths = [f for f in glob.glob(os.path.join(export_path, "*.jsonl"))]
		if only_for_tasks is not None:
			all_dataset_paths = [p for p in all_dataset_paths if any(kw in os.path.basename(p) for kw in only_for_tasks)]
		try:
			hf_existing_splits = get_dataset_split_names(hf_repo_id)
		except Exception:
			hf_existing_splits = []
		#split_dataset_paths = {k: [f for f in all_dataset_paths if f.endswith(f"_{k}.jsonl")] for k in ["train", "dev", "test"]}
		with get_db() as db:
			for dataset_path in all_dataset_paths:
				try:
					hf_split_name = os.path.basename(dataset_path).split('.')[0]
					cache_dir = os.path.join(CACHE_PATH, "hf_pre_pkl", export_name)
					os.makedirs(cache_dir, exist_ok=True)
					cache_file_path = os.path.join(cache_dir, f"{hf_split_name}.pkl")
					if hf_split_name in hf_existing_splits and not override_existing:
						continue
					#dataset:List[dict] = load_jsonl(dataset_path)
					#for example in tqdm(dataset, desc=f"Preparing {export_name}: {hf_split_name}"):
					jsonl_path = cache_file_path.replace(".pkl", ".jsonl")
					if os.path.exists(jsonl_path):
						pass
					elif os.path.exists(cache_file_path):
						with open(cache_file_path, "rb") as f:
							dataset = pickle.load(f)
						save_jsonl(jsonl_path, dataset)
					else:
						total_examples = get_num_lines(dataset_path)
						with open(dataset_path, "r", encoding="utf-8") as fin, open(jsonl_path, "w", encoding="utf-8") as fout:
							for i, line in tqdm(enumerate(fin), desc=f"Preparing {export_name}: {hf_split_name}", total=total_examples):
								example = json.loads(line)
								# convert metadata to str
								example["metadata"] = json.dumps(example["metadata"], ensure_ascii=False)
								# transforms paths to full paths (for imgs) and text for htmls
								for k in list(example.keys()):
									if "raw" in k:
										example.pop(k)
										continue
									if k.endswith("_path"):
										new_key = k.replace("_path", "")
										table_relative_path = example.pop(k)
										example[new_key] = os.path.join(db["db_path"], table_relative_path)
										if "html" in new_key:
											example[new_key] = get_table(key=table_relative_path, out_format="html")
								json.dump(example, fout, ensure_ascii=False, cls=NpEncoder)
								fout.write('\n')
							fout.flush()

					# replace this with streaming from disk / db / S3 / whatever
					def gen():
						problematic_ids = {'ent_link_test':{'3b317d0fadde48aee13772be341100be', '8e31b4187b7472ef6fea65bc454bfc3a', 'f2a22a9a9ce314f38c583c9e0afbeb17', '5bd82b278c47fcd423bce35bc5c7606f', '0d00b68fa8f65f9f627f73d0b96b3390', '8779e8e7bad3631c355665b9659bd135', '979d424358e350183a0bc307320ff254', 'fe67cb11dca52cf980c9692b13ab6fcc', '6ff5a1ba8759248658c649b69a4c3395', '4082823c524e70db3f971fb85ab121f9', 'dbd36b1f4f6a116252e71bf461bf8277', '72b3c04488f58c41ad33b05567d7c0bc', 'b7baf6c0e101aa8ff0d24984811631d8', 'f27e1dc6d2257f0bb5eb7a64b6ef296b', '999d9c48940d5b543797b2b692c6f1fe', 'd8a62a61782f82240f490aa4650c7c4d', '71cd4ede6128e7bf0a257f3701152304', '56a367827c50a24b37b835940d26ce56', '652db638a168f4675bdec17d44114b69', '543df7897647f9820a6d9e47e11bc56f', 'c8138ef6d3eecc99506485235d35983e', '08eb60171f1470681dd3505e7ecf0ede', '21e6372f2e09f14b198fe38a79085424', 'd87c60c69fbec417f50b1dd5f320cc51', '8cbb4eb5abf36a20780d133be9afe81e', '42bba3729988b4e77848e33478732615', '89c20a6a2d74289604fcf630e7093e0b', '03a6e358efc514b07fe1e7a3d882b568', 'fd6040f4e34e0d00eaf32df4260b399e', '2767e04c62a4f60ab1ef664955204306', '38d1501077bcf840819ff16731cb8fe2', 'fd0797d67ac8419d2baa435e2c179257', '2d636c1a98c4a6ebe57e086cec09c435', '76c9b63b65d0d4fd7be9793284cfad84', '904becaec64a3a82478e26f109ac14b0', 'debbb25c14903d65fc92304156ca7b40', 'd7a00c48e9e3e457e2fed3ad205858dc', 'a902e0effe4097cce4e76443e760cf94', '669912f6ba8c98079b8f6f98b5f80e73', '49b1df9c252ae9867eaeaaa891a0f60f', '4760903b79f308fa871a669101a4891c', '662f0e7717ed7a164f35c1d15563dbca', '29530b3f10b5e1f546615e55c2c099cb', 'a3c07fc9ddd30d04715e9bb1fc319734', '89f12306b3d8bc0da4b377c3cf81326d', 'd8a5cdafc504adf9e1a3a8ae7e2fcc65', '5492c978f84fec2f70c5d0b8e5094ed0', '18c2673104e0119509b065d2b5ac4452', 'fd4f907e0d6a70381183617f6ad2a31b', 'f4661361452f00b9c0fcae3af1b4d8e2', '9bd212609e3a6836a67d9d47b432daaf', '8240cc32eb7d1346649b64172e3bf5ea', '74f15920dc55d99570b868b0f9cf2804', 'f1529a1535b35d53a82b8206b2b2644f', '747ad4933eada5ff949d302615b35ec5', 'd23d3e5de7cd63fc4ccaf8b9a1eae2cf', 'db6d5210582e90fbf5ac9f92549103ad', 'a322cf6a4ad1cd9790e21b5c3eaf96cd', '21b47e1d3a3deda863aa65f0e33b1af4', 'e74d26560805dcd90d21712151051a10', 'a90c69e951da95adce96f7bbce7d2e13', 'd30b85037268a54ae17b153a37d175a8', '52e1052d5344833492e2baaa379942da', '68cfeaecd99c7ee0efbb619c3bcbcf2e', '41a1a6ecdc368315a158c1b2a89f728d', 'f1d4f7ed695d0d5d7732b33937d9d738', 'f9c35c28236557b95407017da3b00819', 'ac6e79559336601af0da84d56cf38c41', 'd46b72b0bd2336c7e97114cdc9990bf4', '93af8f6e30e5794fc9cd9f7914f966c8', 'd0528b3b6e294c94c2f883969f06f967', '6c076b0a35f822e911f5303d76f045f3', '22ea2e919218beaffd2b396f6de3618b', 'db8e08c423896abae06cdb92a3c9117c', '2f56f80f1c844f39c5bdf1c8030340d4', 'dde3658eaf97ace3e7a7c8e8608d0405', 'a689967c9cd61278389eb0fb0d4490da', 'ec3b49285a0480c8fe68096258f00e33', '0cf4ded73fa68f13e56958b42b596780', 'ca0dee14d49ea714b498294bb4c874ee', 'c4ae0a709cdb6f7f961e32be2e68cddd', 'cc427e3283c19bb931a2b6b8f003928c', 'ef43aa6dc9daad0bc02485a2041086b9', '06f3df71d08449d3e2025285b850146b', '80a9e694e37fff23e54621ee34cbd080', '0c803c9cc27eb5535903a38c6e671996', '540a309d061047473754ab9651ed3c1e', '09e150b9347a164efbbfe9aa34ede801', '3fdb29b0f365af07436ff905f1288c7d', 'e94c9fc75b8144a84d76d196ddb37b07', '8c153fc984f020dc99faed3568ec9653', '3aae9480ef9fffe8fa40709d0dc6b742', '2bba51e0c912f93567effd169b6bf15b', '2611c4f2f05ee36be7bec2b3cf57568c', 'ab129b975bceab832d45ea39f128d2ca', '47b97e4d659cf138ae93e9cf0fc2f522', '2179bbefc683e27295dfed39e6e80587', 'd7b52652619d0bdd1c48b90eddbbda34', '9d3095a3be5303d03866a4d8b4e76fab', '521fddf74290a25f1943dcf462c635de', 'b703d964a42c48f3df40869d4428702b', '4f01b520ee4e307e71d3f26cd3f6dcde', 'bb0b8bc617867da75e0ef25edc8de6fb', 'f07c7b0b12b546b625828df91fb285ca', '0cb411074e2881bcead3367fd46bb002', '0239d755a1ed6d28085188e9f97a9d20', 'c4c7873d9e8bfe9c5ad2bc68386001b1', 'b963c8c8451fa8fbeec91dcaa5cdfff5', '15ad34c000e954eb387d54393f431e63', 'b76455041c572286c814d3099c8e3f36', 'de6c9620820c2307dc9f9ada14b8a967', 'dfc959ae247ec43a9514124b82424ec0', '53bdc8f2e48e39d9a670415e5e3973fb', '4c214f9f900647d5b15adb42b61524f9', '16e118e75a8bbfbe6c86ebfb4f000457', 'b21baabf393b6fb96f162a370f742790', '17a610753ea7b1f398efcf4051471e99', '43e98ac68def101530da7fe52b97c12a', '2a623b7b5b7053fa2d4b0b4234fbc1a9', 'c3e226d8b008c56ff47775e362d10fb1', 'de61a514c2a82ca4661903da19d24387', '8b5f60984c6798e70b5708685b06496f', '1f8b5a59b3e10002cbccc46eb7379331', '83afc7faf674386d746e1e64fe6d6bbd', '2e5613e5b592301f397b60d75bb8e694', '30fd13363d65f3781e6d05ef95f65af1', '4316185169e278184b3f8292f903b05f', '9b2fd0d1e88e4711f87129df26be2990', 'c830ee8b90166ee24cb43c9f09d97c5e', '8c1798e9e69fbea18a89e9209ca43c5d', 'e596b271f57f416c75d780c184d737f4', 'fd46d459f086e66e2ef88fa3b914d52c', '04f283c3135fde6dbcdb657ce7274392', '1c82853d57b93c5472533bb644c5f256', '35a79acf84f86ba218972b18b9ec52a8', '2aa80365332b52cc59e21dca5b53ec8d', 'f050913bf4c789ef3f0d5096ce26ab88', 'a1d7b9225692c0dc45a255d42486a738', '67c7c9e81e4c829063ebc3538f42745e', 'fe8b3606171aee36a76e9ce99525de5a', '5fecb743ddf535bed35aa6c904548c8c', 'cae1b56b5439cc1a05571070d21a4df8', '32f8e04daa39f7fb27e34aad3bf928d2', '5799486649c56419a726c61dfd0f2dbf', '9cd9a8b4fab0d2b81e63b7638ed75e2b', '54c28a0d7c8e735c434fa623441960ad', '38cbc706a0b5ee4ee24072eaf70f319f', '370806d339ba7edc715b8431277f3ec9', '0734f906f921ece78a4bb235ebdfd3f3', 'ce8dc2b2b888462af200c12bb695d2b9', '672f442c279243a535481bd2c0a4808d', '7c82742cec78809d4d23dc7ab50aadef', '1f366e27cdee01798421c2bfda275454', '26a43f9fe94ddc0f60ecd3ef3f44f965', 'ae84ab04a8fa4d04a38fd7a7bab04716', '67487d4b1425e51c3d81eb25498f999e', 'f929c9bfa78c4d365a67aa023081a3f2', '345ed395e6778834fce804fee5ed2f2f', 'a54d8534c045b58e592c9f7bb003f540', '605ed9c5a9acf1107a862aa89e503d26', 'ab66b192d49c138c55817acf1a0111cf', '5e4752851741dea5ec1d5c3d6ea11858', '1dfedb18ae261dc466d63ddac464c2ef', '696ed9933f09d6ed2fd473e261b1d224', 'e075a1e2fad31b29ae48967cf06112c3', 'def48381872eb004dd1fa9c9040c7bf7', '1b600786012d91e3ec41392cb9605eeb', 'f272106d00cfbf5e61a9b590a12ad06c', 'b5d0fc3633bb46ae1d8bbb39ddb060a4', '2185ad24d6c445c14360e21e0b786577', '96b92e177c743bd88362eda2913e3132', '7880a7b368f9bffd2439daf350ca3cdf'}}
						# example: read a jsonl file line-by-line (don't build a list)
						with open(jsonl_path, "r", encoding="utf-8") as f:
							for i, line in enumerate(f):
								example = json.loads(line)
								if example["example_id"] in problematic_ids.get(hf_split_name, {}):
									continue
								yield example
					"""
					def gen():
						with open(jsonl_path, "r", encoding="utf-8") as f:
							for line_num, line in enumerate(f, 1):
								try:
									example = json.loads(line)
	
									# Validate image exists and is readable
									if "table_img" in example and example["table_img"]:
										if not os.path.exists(example["table_img"]):
											print(f"Skipping example at line {line_num} - {example['example_id']}: Image not found at {example['table_img']}")
											continue
	
										try:
											# Verify it's a valid/readable image file
											with open(example["table_img"], 'rb') as img_f:
												img_f.read(10)  # Just check if readable
										except Exception as e:
											print(f"Skipping example at line {line_num} - {example['example_id']}: Cannot read image - {e}")
											continue
	
									yield example
	
								except Exception as e:
									print(f"Skipping example at line {line_num}: Error parsing - {e}")
									continue
					"""
					#ds = Dataset.from_list(dataset, features=features)
					ds = Dataset.from_generator(gen, features=features, split=hf_split_name)

					"""
					for i in range(2000):
						print(124720+i)
						example = ds[124720+i]
					"""
					create_repo(hf_repo_id, repo_type="dataset", private=True, token=True, exist_ok=True)
					ds.push_to_hub(hf_repo_id, token=os.environ.get("HF_TOKEN"), private=private_repo, split=hf_split_name, max_shard_size="5GB")
					print(f"Uploaded! {hf_repo_id}:{hf_split_name}")
				except Exception as e:
					print("Could not upload")



def trace_mmtab_totto(split, id_key, img_key):
	mmtab_totto_index = {}
	totto_demeter = load_dataset(demeter_utils.DATASET_NAME, split=split, variant="totto")
	#totto_demeter.extend(load_dataset(demeter_utils.DATASET_NAME, split="dev", variant=demeter_utils.SEED_TO_VARIANT[totto_utils.DATASET_NAME]))
	if split == "train" or split == "dev":
		idx_totto_demeter = reindex_by(totto_demeter, key_factory_fn=lambda a:json.loads(a["output"])["answer"])
	else:
		idx_totto_demeter = reindex_by(totto_demeter, "src_example_ids", key_process_fn=lambda a:a[totto_utils.DATASET_NAME].split(":")[-1], append_duplicates=False)
	totto_mmtab = reindex_by(load_dataset(mmtab_utils.DATASET_NAME, split=split), id_key, key_process_fn=lambda a:a.split("_")[0])[totto_utils.DATASET_NAME]
	for mmtab_ex in totto_mmtab:
		if split == "test":
			example_idx = mmtab_ex[img_key].split("/")[-1].split("_")[-1].split(".")[0]
			totto_demeter = idx_totto_demeter[example_idx]
		else:
			input_str, output_str = extract_from_dialog(mmtab_ex["conversations"], role="from", user="human", assistant="gpt", content="value")
			totto_demeter = None
			if len(idx_totto_demeter[output_str]) == 1:
				totto_demeter = idx_totto_demeter[output_str][0]
			else:
				candidates = []
				for candidate in idx_totto_demeter[output_str]:
					table_page_title = candidate['table_page_title']
					if table_page_title in input_str:
						candidates.append(candidate)
				if len(candidates) == 1:
					totto_demeter = candidates[0]
				else:
					candidates = idx_totto_demeter[output_str] if len(candidates) == 0 else candidates
					for candidate in candidates:
						table_section_title = candidate['table_section_title']
						if table_section_title in input_str:
							totto_demeter = candidate
					if totto_demeter is None and len(candidates) >0:
						totto_demeter = candidates[0]
		if totto_demeter is not None:
			mmtab_totto_index[mmtab_ex[img_key].split("/")[-1].split("_")[-1].split(".")[0]] = {"demeter_table_id": totto_demeter["demeter_table_id"], "demeter_id": totto_demeter["demeter_id"], "seed_table_id": totto_demeter["seed_table_id"]}

	return mmtab_totto_index

def export_mmtab(splits, export_img_sources:List[str], alignment_img_sources:List[str]=None,  subset_len:int=np.inf, skip_no_img:dict = None):
	# skip_no_img only controls if MMTab aligns to non-existent Demeter tables. As off 28 Jun, we now align even the former 'full' of MMTab to the existing tables in Demeter. We control source alignment with alignment_img_sources (can still be false to export a real full MMTab)
	# We have all raw tables, but we don't have some highlighted ones due to highlight cell matching accuracy
	# In Demeter, the difference between wikipedia-only and mixed is now controlled by the sources included in export_img_sources for Demeter.
	# - MMTab (wiki-aligned): export_img_sources = ["MMTab"], alignment_img_sources = ["wikipedia", "TABMWP"]
	# - MMTab (mixed-aligned): export_img_sources = ["MMTab"], alignment_img_sources = ["wikipedia", "TABMWP", "seed_render"]
	# - Demeter (wiki): export_img_sources = ["wikipedia", "TABMWP"], alignment_img_sources = None
	# - Demeter (mixed): export_img_sources = ["wikipedia", "TABMWP", "seed_render"], alignment_img_sources = None
	skip_no_img = skip_no_img or {'train': True, 'dev': True, 'test': True}
	alignment_img_sources = alignment_img_sources or copy.deepcopy(export_img_sources)
	export_name = mmtab_utils.DATASET_NAME
	if "seed_render" in alignment_img_sources:
		export_name += "_mixed"
	else:
		export_name += "_wiki"
	export_name += '-aligned' if mmtab_utils.DATASET_NAME in export_img_sources else ''

	export_name = f"{export_name}{'' if subset_len == np.inf else f'_{subset_len}'}"
	out_dir = os.path.join(demeter_utils.ROOT_PATH, "exports", export_name)
	with get_db() as db:
		with get_db(db_dir=out_dir, mode="file") as out_db:
			for split in splits:
				# Authors changed the keys for test but not for train
				if split == "test":
					id_key, image_key = "item_id", "image_id"
				else:
					id_key, image_key = "id", "image"
				mmtab_updated = []
				mmtab = load_dataset(mmtab_utils.DATASET_NAME, split=split)
				# We will naively split it by table type but have in mind that TCE, TCR, TSR, MCR, table, and RCE might not be aligned (an evaluation would be nice)
				mmtab_tables = reindex_by(mmtab, image_key, key_process_fn=lambda a: a.split("/")[-1].split("_")[0])
				manifest = load_jsonl(MANIFEST_PATH)
				idx_seed_manifest = reindex_by(manifest, "seed_dataset")
				idx_manifest = reindex_by(manifest, "demeter_table_id", append_duplicates=False)
				idx_seed_manifest = {k: reindex_by(v, "seed_table_id", append_duplicates=False) for k, v in idx_seed_manifest.items()}
				for mmtab_seed_dataset, mmtab_examples in mmtab_tables.items():
					seed_dataset = demeter_utils.MMTAB_SEED_DATASETS[mmtab_seed_dataset]
					#if seed_dataset != hitab_utils.DATASET_NAME: #in [fetaqa_utils.DATASET_NAME]:#[wikibio_utils.DATASET_NAME, totto_utils.DATASET_NAME, wikitq_utils.DATASET_NAME, None, tabmwp_utils.DATASET_NAME, hitab_utils.DATASET_NAME, tabfact_utils.DATASET_NAME, tatqa_utils.DATASET_NAME]:
					#	continue
					match seed_dataset:
						case totto_utils.DATASET_NAME:
							#totto_dem = load_dataset(demeter_utils.DATASET_NAME, split=split, variant=demeter_utils.SEED_TO_VARIANT[totto_utils.DATASET_NAME])
							#idx_totto_dem = reindex_by(totto_dem, "src_example_ids", key_process_fn=lambda a: a[seed_dataset].split(":")[-1], append_duplicates=False)
							mmtab_totto_index = trace_mmtab_totto(split, id_key, image_key)
							table_id_func = lambda a:a[image_key].split("/")[-1].split("_")[-1].split(".")[0]
						case wikitq_utils.DATASET_NAME:
							table_id_func = lambda a:f"csv/{'/'.join(a[image_key].split('/')[-1].split('.')[0].split('_')[1:])}.csv"
						case hitab_utils.DATASET_NAME:
							hitab_dem = load_dataset(demeter_utils.DATASET_NAME, split=split, variant="hitab")
							idx_hitab_dem = reindex_by(hitab_dem, "src_example_ids", key_process_fn=lambda a: a[seed_dataset], append_duplicates=False)
							hitab = load_dataset(hitab_utils.DATASET_NAME, split=split)

							idx_hitab = reindex_by(hitab, "table_id", append_duplicates=False)
							table_id_func = lambda a: a[image_key].split("/")[-1].replace(".jpg", "").replace("HiTab_", "").split("_t2t")[0]
							idx_totto_index_manifest = reindex_by(list(idx_seed_manifest[totto_utils.DATASET_NAME].values()), "seed_table_id", key_process_fn=lambda a:a.split(f"{split}:")[-1], append_duplicates=False)
						case fetaqa_utils.DATASET_NAME:
							fetaqa_dem = load_dataset(demeter_utils.DATASET_NAME, split=split, variant="fetaqa")
							fetaqa_dem.extend(load_dataset(demeter_utils.DATASET_NAME, split="dev", variant="fetaqa"))
							idx_fetaqa_dem = reindex_by(fetaqa_dem, "src_example_ids", key_process_fn=lambda a: str(a[fetaqa_utils.DATASET_NAME]), append_duplicates=False)
							table_id_func = lambda a: a[image_key].split("/")[-1].split("_")[-1].split("-")[-1].replace(".jpg", "")
						case _:
							# Rotowire, WikiBIO, TABMWP, TabFact, TAT-QA, InfoTabs
							table_id_func = lambda a: a[image_key].split("/")[-1].split("_")[-1].replace(".jpg", "")

					mmtab_examples = reindex_by(mmtab_examples, key_factory_fn=table_id_func)
					successfully_updated = 0
					errors = defaultdict(int)
					for table_id, mmtab_table_examples in tqdm(mmtab_examples.items(), desc=f"Replacing {seed_dataset} images..."):
						for mmtab_example in mmtab_table_examples:
							mmtab_task = mmtab_example[id_key].split("_")[0]
							table_img_path = None
							demeter_id = None
							task= None
							true_seed_dataset = seed_dataset
							if seed_dataset == totto_utils.DATASET_NAME:
								variant = "highlighted" if mmtab_task == totto_utils.DATASET_NAME else "raw"
								demeter_table_id = mmtab_totto_index[table_id]["demeter_table_id"]
								demeter_id = mmtab_totto_index[table_id]["demeter_id"]
								seed_table_id = mmtab_totto_index[table_id]["seed_table_id"]
								task = "totto"
							elif seed_dataset == hitab_utils.DATASET_NAME:
								variant = "raw"
								if table_id in idx_seed_manifest[nsf_utils.DATASET_NAME]:
									demeter_table_id = idx_seed_manifest[nsf_utils.DATASET_NAME][table_id]["demeter_table_id"]
									true_seed_dataset = nsf_utils.DATASET_NAME
									seed_table_id = idx_seed_manifest[nsf_utils.DATASET_NAME][table_id]["seed_table_id"]
								elif table_id in idx_seed_manifest[statcan_utils.DATASET_NAME]:
									demeter_table_id = idx_seed_manifest[statcan_utils.DATASET_NAME][table_id]["demeter_table_id"]
									true_seed_dataset = statcan_utils.DATASET_NAME
									seed_table_id = idx_seed_manifest[statcan_utils.DATASET_NAME][table_id]["seed_table_id"]
								else:
									if table_id in idx_hitab:
										demeter_table_id = idx_hitab_dem[idx_hitab[table_id]["id"]]["demeter_table_id"]
										true_seed_dataset = idx_hitab_dem[idx_hitab[table_id]["id"]]["seed_dataset"]
										seed_table_id = idx_hitab_dem[idx_hitab[table_id]["id"]]["seed_table_id"]
									else:
										#man_ex = next(v for k, v in idx_seed_manifest[totto_utils.DATASET_NAME].items() if k.split(f"{split}:")[-1] == table_id.split("_totto")[-1].split("-")[0])
										man_ex = idx_totto_index_manifest[table_id.split("_totto")[-1].split("-")[0]]
										demeter_table_id = man_ex["demeter_table_id"]
										true_seed_dataset = man_ex["seed_dataset"]
										seed_table_id = man_ex["seed_table_id"]
							elif seed_dataset == fetaqa_utils.DATASET_NAME:
								variant = "raw"
								true_seed_dataset = totto_utils.DATASET_NAME
								# Their table_id is internal, but we find the FeTaQA example in this batch and extract the FeTaQA id that we use to index
								if mmtab_task == "table":
									# table_recognition requires extra verification
									table_id = next(x[image_key].split('-')[-1].split('.')[0] for x in mmtab_table_examples if x[id_key].split('_')[0] == fetaqa_utils.DATASET_NAME or x[id_key].split(f'_{split}')[0] == "table_recognition")
									if table_id not in idx_fetaqa_dem:
										continue
								else:
									table_id = next(x[id_key].split('_')[-1] for x in mmtab_table_examples if x[id_key].split('_')[0] == fetaqa_utils.DATASET_NAME)
								demeter_table_id = idx_fetaqa_dem[table_id]["demeter_table_id"]# if table_id in idx_fetaqa_dem else None
								seed_table_id = idx_fetaqa_dem[table_id]["seed_table_id"]
								if mmtab_task == fetaqa_utils.DATASET_NAME:
									task = "fetaqa"
									demeter_id = idx_fetaqa_dem[table_id]["demeter_id"]
									variant = "highlighted"
							elif seed_dataset in idx_seed_manifest:
								variant = "raw"
								if table_id in idx_seed_manifest[seed_dataset]:
									demeter_table_id = idx_seed_manifest[seed_dataset][table_id]["demeter_table_id"]
									true_seed_dataset = idx_seed_manifest[seed_dataset][table_id]["seed_dataset"]
									seed_table_id = idx_seed_manifest[seed_dataset][table_id]["seed_table_id"]

							if mmtab_utils.DATASET_NAME in export_img_sources or seed_dataset is None:
								if seed_dataset is not None and skip_no_img[split] and not table_exists(seed_dataset=true_seed_dataset, demeter_id=demeter_id, task=task, demeter_table_id=demeter_table_id, variant=variant, split=split, db=db, table_type="img"):
									# This an example in Demeter but we don't have the table (expected in some highlighted tables
									continue
								# However, if we have the table, but its img_src is not in alignment_img_sources we skip it as well
								if seed_dataset is not None and idx_manifest[demeter_table_id]["img_source"] not in alignment_img_sources:
									continue
								# Rotowire or the rest if the img we are using in this export is the one form MMTab
								img_file_name = mmtab_example[image_key].split('/')[-1]
								img_file_name = img_file_name if split == "train" else f"{img_file_name}.jpg"
								mmtab_img_path = os.path.join(mmtab_utils.IMG_PATHS[split], img_file_name)
								true_seed_dataset = mmtab_seed_dataset if seed_dataset is None else seed_dataset
								with open(mmtab_img_path, 'rb') as f:
									raw_resource = f.read()
									img_file_name = f"{os.path.splitext(img_file_name)[0]}.{DEMETER_IMG_FORMAT}"
									table_img_path = os.path.join("img", "raw", true_seed_dataset, img_file_name)
									#table_img_path = "DEBUG"
									table_img_path = _add_resource(db=out_db, key=table_img_path, table=raw_resource, table_type="img", override_existing=False, png_compress_level=1)
									mmtab_example["image_export_path"] = table_img_path
									mmtab_example["seed_dataset"] = true_seed_dataset
									mmtab_example["seed_table_id"] = None
									mmtab_example["demeter_table_id"] = None
									mmtab_example["variant"] = "raw"
									mmtab_example["img_source"] = mmtab_utils.DATASET_NAME # seed_dataset is None (we don't have it) or we are exporting for MMTab, in both cases the img comes from MMTab
									mmtab_updated.append(mmtab_example)
									successfully_updated += 1
							elif table_exists(seed_dataset=true_seed_dataset, demeter_id=demeter_id, task=task, demeter_table_id=demeter_table_id, variant=variant, split=split, db=db)\
									and idx_manifest[demeter_table_id]["img_source"] in export_img_sources:
								table_img = get_table(seed_dataset=true_seed_dataset, demeter_id=demeter_id, task=task, demeter_table_id=demeter_table_id, variant=variant, split=split, db=db, table_type="img")
								table_img_path = add_table(table_img, seed_dataset=true_seed_dataset, demeter_id=demeter_id, task=task, demeter_table_id=demeter_table_id, variant=variant, split=split, db=out_db, table_type="img")
								#table_img_path = "DEBUG"
								mmtab_example["image_export_path"] = table_img_path
								mmtab_example["seed_dataset"] = true_seed_dataset
								mmtab_example["seed_table_id"] = seed_table_id
								mmtab_example["demeter_table_id"] = demeter_table_id
								mmtab_example["variant"] = variant
								mmtab_example["img_source"] = idx_manifest[demeter_table_id]["img_source"]
								mmtab_updated.append(mmtab_example)
								successfully_updated += 1
							else:
								errors[true_seed_dataset] +=1

							#if table_img_path is not None or not skip_no_img[split]:
							#	mmtab_updated.append(mmtab_example)
							#	successfully_updated += 1
					total_examples = sum([len(x) for x in mmtab_examples.values()])
					print(f"Done. Skipped {total_examples-successfully_updated} ({(1-(successfully_updated/total_examples))*100:.1f}%) images")
					#for key, val in errors.items():
					#	print(f"- {key}: {val} ({(val/(total_examples-successfully_updated))*100:.1f}%)")
				mmtab_updated_tasks = reindex_by(mmtab_updated, id_key, key_process_fn=lambda a: a.split("/")[-1].split("_")[0])
				for task, mmtab_examples in tqdm(mmtab_updated_tasks.items(), desc="Exporting task based datasets..."):
					formatted_mmtab = []
					mmtab_for_demeter = []
					for mmtab_example in mmtab_examples:
						if task == "table":
							task = "_".join(mmtab_example[id_key].split("_")[0:2])
						# We don't support multi-round so we unwrap multi round conversations (it only happens for task "table_instructVmulti_round" in train, but we assume it could happen everywhere)
						sub_examples = []
						if "conversations" in mmtab_example and len(mmtab_example["conversations"]) > 2:
							for subexample_idx, conversation_round in enumerate([mmtab_example["conversations"][i:i + 2] for i in range(0, len(mmtab_example["conversations"]), 2)]):
								mmtab_subexample = copy.deepcopy(mmtab_example)
								mmtab_subexample[id_key] = f"{mmtab_subexample[id_key]}_{subexample_idx}"
								mmtab_subexample["conversations"] = conversation_round
								sub_examples.append(mmtab_subexample)
						else:
							sub_examples = [mmtab_example]
						for mmtab_subexample in sub_examples:
							task_in_export = demeter_utils.MMTAB_TASK_EQUIVALENCES[task] # We use our task naming convention
							mmtab_dem_example = build_mmtab_demeter_example(idx = mmtab_subexample[id_key],
																			task_variant = task if task_in_export is None else task_in_export, # If we don't support the task we use their task name
																			split = split,
																			example = mmtab_subexample,
																			table_page_title = None,
																			seed_dataset = mmtab_subexample["seed_dataset"],
																			seed_table_id = mmtab_subexample["seed_table_id"],
																			demeter_table_id = mmtab_subexample["demeter_table_id"],
																			src_example_ids = {mmtab_utils.DATASET_NAME: mmtab_subexample[id_key]},
																			table_variant = mmtab_subexample["variant"] if "variant" in mmtab_subexample else "raw",
																			img_source = mmtab_subexample["img_source"] if "img_source" in mmtab_subexample else mmtab_utils.DATASET_NAME)
							mmtab_for_demeter.append(mmtab_dem_example)
							formatted_mmtab.append(export_demeter_example(mmtab_dem_example, table_img_path=mmtab_subexample["image_export_path"] if "image_export_path" in mmtab_subexample else None))
					save_jsonl(os.path.join(out_dir, f"{task.lower()}_{split}.jsonl"), formatted_mmtab)
					# Also export it to include it in Demeter
					mmtab_task_dem = demeter_utils.MMTAB_TASK_EQUIVALENCES[task]
					if mmtab_task_dem in demeter_utils.TASKS["mmtab"] and export_img_sources == ["wikipedia", "TABMWP", "seed_render"]: # We only export for mixed (because it contains the maximum amount of examples, still not all because we skip the ones linked to tables we don't have in any source)
						# Filter out the examples that rely on tables that we don't support in Demeter
						mmtab_for_demeter = [ex for ex in mmtab_for_demeter if ex["seed_dataset"] in demeter_utils.ALL_SEED_DATASETS]
						save_jsonl(gen_path(split, mmtab_task_dem), mmtab_for_demeter)

def add_metadata_to_mmtab_tasks():
	for task in demeter_utils.TASKS["mmtab"]:
		#if task in {'row_column_extraction', 'table_recognition', 'table_size_detection', 'merged_cell_detection', 'table_cell_location', 'table_cell_extraction'}:
		#	continue
		for split, split_dem_tasks in demeter_utils.FILE_NAMES.items():
			if task in split_dem_tasks:
				mmtab_demeter = load_dataset(demeter_utils.DATASET_NAME, split=split, variant=task)
				for example in tqdm(mmtab_demeter, desc=f"Adding metadata for {task}:{split}"):
					# Cascade mode seems crazy but it's the only way to do it on table_instruction
					try:
						# "table_cell_location"
						cells = mmtab_utils.parse_cell_locations(example["output"])
						if cells == {}:
							raise Exception
						metadata = {
							"cells": {k: {'value': {'idx': find_index(example["output"], v['value']), 'in': 'output'},
										  'location': {'idx': find_index(example["output"], str(v['location'])),
													   'in': 'output'}} for k, v in cells.items()},
						}
					except Exception:
						# "row_column_extraction" | "table_cell_extraction" | "table_size_detection" | "merged_cell_detection":
						try:
							result_str = f"{{{example['output'].split('{')[-1]}".strip(".")
							result = ast.literal_eval(result_str)
							metadata = {
								k: {'idx': find_index(example["output"], str(v)), 'in': 'output'} for k, v in result.items()
							}
						except Exception:
							# "table_recognition"
							metadata = {
								"answer": {'idx': [0, len(example['output'])], 'in': 'output'},
							}
					example["metadata"] = metadata
				save_jsonl(gen_path(split, task), mmtab_demeter)

if __name__ == '__main__':
	splits_to_run = ["train", "dev", "test"]
	# Docstruct4M (mPLUG-DocOwl 1.5)
	#run_docstruct(["train", "test"])
	# Demeter
	#run_hitap(splits_to_run)
	#run_fetaqa(splits_to_run)
	#run_turl(splits_to_run)
	#run_wikibio(splits_to_run)
	#run_tabfact(splits_to_run)
	#run_hybridqa(splits_to_run)
	#run_wikitq(splits_to_run)
	#run_tatqa(splits_to_run)
	#run_tabmwp(splits_to_run)
	#run_infotabs(splits_to_run)
	#run_totto(splits_to_run)
	#create_demeter_files()
	# Add demeter_table_ids to the dataset
	# TODO: if no manifest, first generate manifest
	#add_table_ids_to_demeter_dataset(MANIFEST_PATH, for_tasks=['fetaqa'])
	#generate_examples_from_unused_tables() # Still useful to generate struct_aware_parse on PubTabNet (train|dev)
	# - MMTab (wiki-aligned)
	#export_mmtab(splits=["train", "test"], export_img_sources = [mmtab_utils.DATASET_NAME], alignment_img_sources = ["wikipedia", "TABMWP"])
	# - MMTab (mixed-aligned)
	#export_mmtab(splits=["train", "test"], export_img_sources = [mmtab_utils.DATASET_NAME], alignment_img_sources = ["wikipedia", "TABMWP", "seed_render"])
	# - MMTab (wiki)
	#export_mmtab(splits=["train", "test"], export_img_sources = ["wikipedia", "TABMWP"])
	# - MMTab (mixed) WE NEED TO EXECUTE THIS ONE TO ADD THE TASKS WE GET FROM MMTAB TO DEMETER (see demeter_utils.TASKS["mmtab"]
	#export_mmtab(splits=["train", "test"], export_img_sources = ["wikipedia", "TABMWP", "seed_render"])
	#add_metadata_to_mmtab_tasks()

	#convert_to_docstruct4m(["train", "dev", "test"], skip_no_img={'train':True, 'dev':True, 'test':True})
	#export_demeter(only_for_flavours=["Unbalanced-mix"], skip_examples_in="Balanced-mix", export_imgs=True, export_dir="/home/alonsoapp/Downloads/")
	#upload_to_hf(only_for_datasets=["TABLET-test"], only_for_tasks=["ent_link_test"], override_existing=False)
	upload_to_hf(only_for_datasets=["TABLET-Large"], override_existing=True, private_repo=False)
