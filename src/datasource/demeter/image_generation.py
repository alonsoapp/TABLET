import hashlib
import json
import shutil
from collections import defaultdict
from typing import Optional, List, Tuple, Dict

import numpy as np

import pandas as pd
import six
from bs4 import BeautifulSoup
from selenium.webdriver.remote.webelement import WebElement
from tqdm import tqdm
import urllib.parse
import os
import datetime
import requests
from joblib import Parallel, delayed
import glob
import collections

import matplotlib.pyplot as plt

from selenium.webdriver import Firefox
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service

import plotly.graph_objects as go

from datasource.demeter.resource_dao import add_table, get_db, merge_databases, get_key, get_table, table_exists, table_path, get_id_from_key
from datasource.demeter.utils import ALL_SEED_DATASETS, TASK_TO_SRC, TABLE_VARIANTS, MMTAB_SEED_DATASETS
from datasource.utils import save_jsonl, load_jsonl, reindex_by
from datasource.dataset_loader import load_dataset, load_and_linearize_datasets, datasets_utils_factory
from datasource.turl import utils as turl_utils
from datasource.tabfact import utils as tabfact_utils
from datasource.totto import utils as totto_utils
from datasource.fetaqa import utils as fetaqa_utils
from datasource.wikitq import utils as wikitq_utils
from datasource.demeter import utils as demeter_utils
from datasource.hybridqa import utils as hybridqa_utils
from datasource.table_instruct import utils as tabinst_utils
from datasource.docstruct4m import utils as docstruct4m_utils
from datasource.hitab import utils as hitab_utils
from datasource.nsf import utils as nsf_utils
from datasource.statcan import utils as statcan_utils
from datasource.pubtabnet import utils as pubtabnet_utils
from datasource.mmtab import utils as mmtab_utils
from datasource.tabmwp import utils as tabmwp_utils
from datasource.tatqa import utils as tatqa_utils
from datasource.infotabs import utils as infotabs_utils
from datasource.wikibio import utils as wikibio_utils
from tools import img_utils
from tools.image_engine import ImageRenderer, SIZE_A3, SIZE_A4, render_html_selenium
from tools.utils import html_table_to_markdown, chunks, get_most_similar_str, multiple_dist, markdown_table_to_html
from tools.paths import *

import pickle
import gc

def extract_from_url(url:str) -> (Optional[str], Optional[str], Optional[str]):
	"""
	:param url:
	:return: page_id, oldid
	table_page_title.replace(' ', '_')
	"""
	#decoded_url = urllib.parse.unquote(url)
	parsed_url = urllib.parse.urlparse(url)
	query_params = urllib.parse.parse_qs(parsed_url.query)
	path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
	page_title = path.split('/wiki/')[1] if '/wiki/' in path else None
	page_title = None if page_title == '' else page_title
	page_id = query_params['curid'][0] if 'curid' in query_params else None
	oldid = query_params['oldid'][0] if 'oldid' in query_params else None
	return page_id, page_title, oldid

def create_manifest_item(dataset_name:str, table_id:str, example_ids:list = None, page_id:Optional[str]=None, page_title:Optional[str]=None,
						 section_title:Optional[str]=None, wikipedia_url:Optional[str]=None, oldid:Optional[str]=None,
						 img_source:str="wikipedia"):
	# Assert the information in the url matches the information we have
	url_page_id, url_page_title, url_oldid = None, None, None
	if wikipedia_url:
		url_page_id, url_page_title, url_oldid = extract_from_url(wikipedia_url)
		if url_page_id is not None and page_id is not None:
			assert url_page_id == str(page_id)
		if url_page_title is not None and page_title is not None:
			if url_page_title.lower() != page_title.replace(' ', '_').lower():
				page_title = url_page_title
		if url_oldid is not None and oldid is not None:
			assert url_oldid == oldid
	return {
		"demeter_table_id": gen_demeter_table_id(dataset_name, table_id),
		"seed_table_id": str(table_id),
		"seed_example_ids": [] if example_ids is None else [str(item) for item in example_ids],
		"table_page_id": str(url_page_id) if page_id is None else str(page_id),
		"table_page_title": str(url_page_title) if page_title is None else str(page_title),
		"table_section_title": str(section_title),
		"oldid": url_oldid if oldid is None else oldid,
		'seed_dataset': dataset_name,
		"img_source": img_source
	}

def merge_duplicates(manifest:list=None, level:str="table_level"):
	print("Merging duplicates...")
	df = pd.DataFrame(manifest)
	if level == "table_level":
		df = df.groupby(['demeter_table_id', 'seed_table_id', 'table_page_id', 'table_page_title', 'table_section_title', 'oldid', 'seed_dataset', 'img_source'], dropna=False).agg({'seed_example_ids': 'sum'}).reset_index()
	elif level == "page_level":
		df = df.groupby(['table_page_id', 'table_page_title', 'oldid', 'seed_dataset'],
						dropna=False).agg({'seed_example_ids': list, 'table_section_title': list,
										   'demeter_table_id': list, 'seed_table_id': list}).reset_index()
	return df.replace({np.nan: None}).to_dict('records')

def get_page_oldid(page_id:int, article_title:str=None, target_date:str=None, lang:str='en'):
	target_date = datetime.datetime.strptime(target_date, "%Y-%m-%d").strftime("%Y%m%d%H%M%S")
	# lang = example["table_webpage_url"].split("://").split(".")[0]
	endpoint = f"https://{lang}.wikipedia.org/w/api.php?redirects=1"

	# article_title = example['table_page_title']

	# Parameters for the API request
	params = {
		"action": "query",
		"format": "json",
		"prop": "revisions",
		"rvprop": "ids|timestamp",
		"rvlimit": 1,  # Limiting to one revision
		"rvdir": "older",  # Get revisions older than the target date
		"rvstart": target_date
	}
	if page_id is not None:
		params["pageids"] = page_id
	else:
		params["titles"] = article_title

	response = requests.get(endpoint, params=params)
	data = response.json()

	page_id = list(data["query"]["pages"].keys())[0]

	# Extracting the revision ID and timestamp of the latest revision before the target date
	if "revisions" in data["query"]["pages"][page_id]:
		revisions = data["query"]["pages"][page_id]["revisions"]
		latest_revision = revisions[0]
		oldid = latest_revision["revid"]
		return page_id, oldid
	else:
		return page_id, None

CRAWLING_DATES = {
	turl_utils.DATASET_NAME: "2013-11-04", # TURL comes from TabEl and TabEl was crawled form the Nov 2013 wikipedia dump
	totto_utils.DATASET_NAME: "2019-03-01",# "2019-06-30", # "2020-02-01", # Based on email with Ankur Parikh, alte corrected to 2019-03-01 based on table "-2712314483382537931"
	tabfact_utils.DATASET_NAME: "2019-06-30", # Based in the email and the first date of publication of arXiv version
	hybridqa_utils.DATASET_NAME: "2020-01-31", # Based on date search across dataset
	infotabs_utils.DATASET_NAME: "2019-10-10", # We know the year from the bottom of the GitHub page. The day is speculation
	wikibio_utils.DATASET_NAME: "2015-09-01" # In their GitHub they say that it's based on enwiki-20150901
}

def crawl_ids(jobid, examples):
	with open(f"{TMP_WIKI_IDS_PATH}/table_manifest_ids_{jobid}.jsonl", 'a') as outfile:
		for i, example_page in enumerate(examples):
			page_id, oldid = None, None
			try:
				page_id, oldid = get_page_oldid(page_id=example_page["table_page_id"], article_title=example_page["table_page_title"], target_date=CRAWLING_DATES[example_page['seed_dataset']])
			except Exception:
				pass
			for dem_id in example_page["demeter_table_id"]:
				json.dump({"demeter_table_id": dem_id, "table_page_id": page_id, "oldid": oldid}, outfile, ensure_ascii=False)
				outfile.write('\n')

def generate_manifest(manifest_path, seed_dataset_names:list, extend_existing=False):
	if os.path.isfile(manifest_path) and not extend_existing:
		# The manifest already exist, and we are not extending an existing one with seed_dataset_names
		return

	manifest = load_jsonl(manifest_path) if extend_existing else []
	for split in ["train", "dev", "test"]:
		for dataset_name in seed_dataset_names:
			if dataset_name == turl_utils.DATASET_NAME:
				turl_tables = load_dataset(dataset_name, split, "tables")
				for turl_table in tqdm(turl_tables):
					manifest.append(create_manifest_item(dataset_name,
														 table_id=turl_table["_id"],
														 page_id=turl_table["pgId"],
														 page_title=turl_table["pgTitle"],
														 section_title=turl_table["sectionTitle"]))
				del turl_tables
			elif dataset_name == totto_utils.DATASET_NAME:
				totto_dataset = load_dataset(dataset_name, split)
				for totto_example in tqdm(totto_dataset):
					manifest.append(create_manifest_item(dataset_name,
														 table_id=totto_example["example_id"],
														 example_ids=[totto_example["example_id"]],
														 page_title=totto_example["table_page_title"],
														 section_title=totto_example["table_section_title"],
														 wikipedia_url=totto_example["table_webpage_url"]))
				del totto_dataset
			elif dataset_name == tabfact_utils.DATASET_NAME:
				if split != "train":
					# TabFact contains a unified index, we only have to do it once
					continue
				tabfact_table_to_page_refs = tabfact_utils.load_table_to_page()
				for tabfact_ref in tqdm(tabfact_table_to_page_refs):
					manifest.append(create_manifest_item(dataset_name,
														 table_id=tabfact_ref["table_id"],
														 page_title=tabfact_ref["table_title"],
														 wikipedia_url=tabfact_ref["page_wikipedia_url"]))
				# Also add any tables rendered in Docstruct4M that are not in table_to_page file
				table_to_page_ids = list(reindex_by(tabfact_table_to_page_refs, "table_id").keys())
				# Also add the tables in the files of TabFact (not present in table_to_page or Docstruct4M)
				other_tables = list(docstruct4m_utils.load_image_paths(dataset_name).keys())
				other_tables.extend(list(tabfact_utils.load_all_tables(indexed=True).keys()))
				other_tables = list(set(other_tables))
				ids_to_add = [item for item in other_tables if item not in table_to_page_ids]
				for table_id in ids_to_add:
					# This is the minimum info to register a table in the manifest, we will get the table from Docstruct4M
					manifest.append(create_manifest_item(dataset_name,
														 table_id=table_id,
														 img_source=docstruct4m_utils.DATASET_NAME))
				del tabfact_table_to_page_refs
			elif dataset_name == wikitq_utils.DATASET_NAME:
				wikitq_dataset = load_dataset(dataset_name, split)
				for wikitq_example in tqdm(wikitq_dataset):
					wikitq_table = wikitq_utils.get_table(wikitq_example["context"], add_url=True)
					manifest.append(create_manifest_item(dataset_name,
														 table_id=wikitq_table["contextId"],
														 example_ids=[wikitq_example["id"]],
														 page_id=wikitq_table["pageId"],
														 page_title=wikitq_table["title"],
														 section_title=wikitq_table["headers"].split("|")[-1],
														 wikipedia_url=wikitq_table["page_wikipedia_url"],
														 oldid=wikitq_table["oldid"]))
				del wikitq_dataset
			elif dataset_name == hybridqa_utils.DATASET_NAME:
				hybridqa_dataset = load_dataset(dataset_name, split, variant="released_data")
				for hybridqa_example in tqdm(hybridqa_dataset):
					hybridqa_table = hybridqa_utils.load_table_tok(hybridqa_example["table_id"])
					manifest.append(create_manifest_item(dataset_name,
														 table_id=hybridqa_example["table_id"],
														 example_ids=[hybridqa_example["question_id"]],
														 page_title=hybridqa_table["title"],
														 section_title=hybridqa_table["section_title"].split(' -- ')[-1],
														 wikipedia_url=hybridqa_table["url"]))
				del hybridqa_dataset
			elif dataset_name == nsf_utils.DATASET_NAME or dataset_name == statcan_utils.DATASET_NAME:
				hitab_dataset = load_dataset(hitab_utils.DATASET_NAME, split)
				for hitab_example in tqdm(hitab_dataset):
					if hitab_utils.SEED_DATASET_NAMES[hitab_example["table_source"]] != dataset_name:
						continue
					hitab_table = hitab_utils.load_table(hitab_example["table_id"])
					manifest.append(create_manifest_item(dataset_name,
														 table_id=hitab_example["table_id"],
														 example_ids=[hitab_example["id"]],
														 page_title=hitab_table["title"],
														 img_source="render"))
				del hitab_dataset
			elif dataset_name == pubtabnet_utils.DATASET_NAME:
				if split == "dev":
					# Pubtabnet's test set is private (the targets) so we use their dev as test and skip dev
					continue
				img_ids = list(pubtabnet_utils.load_image_paths(split).keys())
				for i, img_id in enumerate(tqdm(img_ids)):
					manifest.append(create_manifest_item(dataset_name,
														 table_id=img_id,
														 example_ids=[f"{split}-{i}"],
														 img_source=pubtabnet_utils.DATASET_NAME))
			elif dataset_name == tabmwp_utils.DATASET_NAME:
				tabmwp_tables = tabmwp_utils.load_image_paths(split)
				for table_id in tabmwp_tables.keys():
					manifest.append(create_manifest_item(dataset_name,
														 table_id=table_id,
														 img_source=tabmwp_utils.DATASET_NAME))
				del tabmwp_tables
			elif dataset_name == tatqa_utils.DATASET_NAME:
				tatqa_dataset = load_dataset(tatqa_utils.DATASET_NAME, split)
				for i, example in enumerate(tatqa_dataset):
					manifest.append(create_manifest_item(dataset_name,
														 table_id=example["table"]["uid"],
														 example_ids=[str(q["uid"]) for q in example["questions"]],
														 img_source=mmtab_utils.DATASET_NAME))
				del tatqa_dataset
			elif dataset_name == infotabs_utils.DATASET_NAME:
				if split != "train":
					# InfoTabs contains a unified index, we only have to do it once
					continue
				infotabs_tables = infotabs_utils.load_all_tables(indexed=True)
				for table_id, table in infotabs_tables.items():
					manifest.append(create_manifest_item(dataset_name,
														 table_id=table_id,
														 page_title=table["title"][0]))
				del infotabs_tables
			elif dataset_name == wikibio_utils.DATASET_NAME:
				wikibio_dataset = load_dataset(wikibio_utils.DATASET_NAME, split=split)
				idx_wikibio_dataset = reindex_by(wikibio_dataset, "id")
				for wiki_id, examples in idx_wikibio_dataset.items():
					manifest.append(create_manifest_item(dataset_name,
														 table_id=wiki_id,
														 example_ids=[ex['example_id'] for ex in examples],
														 page_id=wiki_id,
														 page_title=examples[0]["title"]))
	manifest = merge_duplicates(manifest)
	save_jsonl(manifest_path, manifest)
	return manifest

def add_wiki_ids_to_manifest(manifest_path:str, run_id_crawling=False, only_for_datasets:list=None, recrawl_existing:bool = False):
	"""
	To add a new dataset to an existing manifest include only the name of the new dataset in dataset_names and set
	extend_existing=False
	:param manifest_path:
	:param run_id_crawling: if True queries the Wikipedia for the samples that don't have oldids
	:param only_for_datasets:
	:param recrawl_existing:
	:return:
	"""
	manifest = load_jsonl(manifest_path)

	all_wiki_ids = load_jsonl(ALL_WIKI_IDS_PATH, indexed=True, append_duplicates=False, id_key_name="demeter_table_id") if os.path.isfile(ALL_WIKI_IDS_PATH) else {}
	idx_manifest = reindex_by(manifest, "demeter_table_id", append_duplicates=False)
	for dem_id, wiki_id in all_wiki_ids.items():
		idx_manifest[dem_id]["table_page_id"] = wiki_id["table_page_id"]
		idx_manifest[dem_id]["oldid"] = wiki_id["oldid"]

	if run_id_crawling:
		num_processes = 7
		# Filter out examples that already have oldids and the ones whose source is not from wikipedia
		merge_same_page = [example for example in manifest if (recrawl_existing or example["oldid"] is None) and example["img_source"]=="wikipedia"]
		if only_for_datasets is not None:
			merge_same_page = [example for example in merge_same_page if example["seed_dataset"] in only_for_datasets]
		merge_same_page = merge_duplicates(merge_same_page, 'page_level')
		manifest_splits = list(chunks(merge_same_page, num_processes))
		print(f"Getting ids from {len(merge_same_page)} wikipedia pages...")
		os.makedirs(TMP_WIKI_IDS_PATH, exist_ok=True)
		Parallel(n_jobs=num_processes)(delayed(crawl_ids)(i, split) for i, split in tqdm(enumerate(manifest_splits)))

	# First we add the recently acquired ids to the all_ids file
	id_files_to_merge = glob.glob(rf'{TMP_WIKI_IDS_PATH}/table_manifest_ids*') if os.path.exists(os.path.dirname(TMP_WIKI_IDS_PATH)) else []
	if len(id_files_to_merge) > 0:
		# Get the ids crawled in table_manifest_ids_N.jsonl files and add them back to manifest_path
		crawled_ids = []
		for file_name in id_files_to_merge:
			crawled_ids.extend(load_jsonl(file_name))
		crawled_ids = reindex_by(crawled_ids, "demeter_table_id", append_duplicates=False)
		# Merge ids with previous ids and cleanup files (new overrides old)
		all_wiki_ids = all_wiki_ids | crawled_ids
		save_jsonl(ALL_WIKI_IDS_PATH, list(all_wiki_ids.values()))
		# Update the manifest with all the wiki ids
		for dem_id, wiki_id in all_wiki_ids.items():
			idx_manifest[dem_id]["table_page_id"] = wiki_id["table_page_id"]
			idx_manifest[dem_id]["oldid"] = wiki_id["oldid"]
	if os.path.exists(TMP_WIKI_IDS_PATH):
		shutil.rmtree(TMP_WIKI_IDS_PATH, ignore_errors=True)

	# Save manifest with wiki ids
	save_jsonl(manifest_path, manifest)

def _add_wiki_ids_to_manifest(manifest:list, all_wiki_ids:dict):
	for man_example in tqdm(manifest, desc="Adding wiki ids to manifest"):
		key = f"{man_example['table_page_title']}::demeter::{man_example['seed_dataset']}"
		if key in all_wiki_ids:
			man_example["table_page_id"] = all_wiki_ids[key]["table_page_id"]
			man_example["oldid"] = all_wiki_ids[key]["oldid"]
	return manifest

def gen_demeter_table_id(seed_dataset:str, seed_table_id:str):
	return hashlib.md5(f"{seed_dataset}:{seed_table_id}".encode('utf-8')).hexdigest()

def calculate_percentages(counts):
	"""Calculates percentages for a given count distribution."""
	total = sum(counts.values())
	return {key: (count / total) * 100 for key, count in counts.items()}

def get_section_title(table_element):
	"""Attempts to find the section title associated with a table element."""
	preceding_headers = table_element.find_elements(By.XPATH, ".//preceding-sibling::*[self::h1 or self::h2 or self::h3]")
	if preceding_headers:
		return preceding_headers[-1].text  # Get the text of the closest header
	else:
		return ''  # No heading found

def trim_table(table_element, max_rows:int):
	"""
	Trims an HTML table element to a maximum of max_rows rows to fit HybridQA requirements
	"""

	rows = table_element.find_elements(By.TAG_NAME, "tr")

	if len(rows) > max_rows:
		rows_to_delete = rows[max_rows:]
		for row in rows_to_delete:
			table_element.parent.execute_script(
				"arguments[0].parentNode.removeChild(arguments[0]);", row
			)
			rows.remove(row)
	return table_element

class CrawlingException(Exception):
	def __init__(self, demeter_table_id:str, desc:str=None):
		self.demeter_table_id = demeter_table_id
		self.desc = f"Unknown crawling exception for example {demeter_table_id}" if desc is None else desc
		super().__init__(self.desc)

	def to_log(self, demeter_table_id:str = None, desc:str= None):
		demeter_table_id = self.demeter_table_id if demeter_table_id is None else demeter_table_id
		desc = self.desc if desc is None else desc
		return {"demeter_table_id": demeter_table_id, "success": False, "desc": str(desc)}

	def write_log(self, log_file):
		json.dump(self.to_log(), log_file, ensure_ascii=False)
		log_file.write('\n')

class CrawlingExceptionGroup(CrawlingException):
	def __init__(self, from_except_group:List[CrawlingException]=None, from_id_group:List[str]=None, except_class_for_id_group=CrawlingException, desc:str=None):
		if from_except_group is not None:
			self.exceptions = from_except_group
		elif from_id_group is not None:
			self.exceptions = [except_class_for_id_group(dem_id, desc) for dem_id in from_id_group]
		else:
			self.exceptions = []
		super().__init__("group")

	def add(self, exception:CrawlingException):
		self.exceptions.append(exception)

	def write_log(self, log_file):
		for ex in self.exceptions:
			json.dump(ex.to_log(), log_file, ensure_ascii=False)
			log_file.write('\n')

	def is_empty(self):
		return len(self.exceptions) == 0

class NoOldid(CrawlingException):
	DEFAULT_DESC = "No oldid"
	def __init__(self, demeter_table_id, desc:str=None):
		self.desc = desc if desc is not None else self.DEFAULT_DESC
		self.demeter_table_id = demeter_table_id
		super().__init__(self.demeter_table_id, self.desc)

class SimilarityThresholdNotMet(CrawlingException):
	def __init__(self, similarity_score, threshold, example_str:str, target_str:str, demeter_table_id=None):
		self.demeter_table_id = demeter_table_id
		self.similarity_score = similarity_score
		self.threshold = threshold
		super().__init__(demeter_table_id, f"Similarity score {similarity_score} is below the threshold of {threshold}. From dataset: '{example_str}' vs From wikipedia: {target_str}")

class NoTablesFound(CrawlingException):
	def __init__(self, url, demeter_table_id=None):
		self.demeter_table_id = demeter_table_id
		self.url = url
		super().__init__(demeter_table_id, f"Wikipedia webpage contains 0 tables: {url}")

def select_table(seed_dataset:str, seed_table_markdown, tables:List[WebElement]):
	threshold_title = 0.95
	threshold_table = 0.70
	"""
	# REMOVED because some different tables share the same section title. We need a granular table comparison
	if example["table_section_title"] is not None:
		table_dict = {}
		for table in tables:
			section_title = get_section_title(table)
			if section_title in table_dict:
				table_dict[section_title].append(table)
			else:
				table_dict[section_title] = [table]
		_, most_similar_section_title, score = get_most_similar_str(example["table_section_title"], list(table_dict.keys()))
		if len(table_dict[most_similar_section_title]) == 1 and score > threshold_title:
			result_table = table_dict[most_similar_section_title][0]
			# HybridQA tables are trimmed to max 20 rows and 6 cols
			if example['seed_dataset'] == hybridqa_utils.DATASET_NAME:
				result_table = trim_table(result_table, hybridqa_utils.MAX_ROWS)
			return result_table
		elif score > threshold_title:
			tables = table_dict[most_similar_section_title]
	"""
	# Perform a costly comparison between tables and example tables
	if seed_dataset == hybridqa_utils.DATASET_NAME:
		# HybridQA tables are trimmed to max 20 rows and 6 cols
		tables = [trim_table(table, hybridqa_utils.MAX_ROWS) for table in tables]
	markdown_table_candidates = [html_table_to_markdown(table) for table in tables]
	i, most_similar, score = get_most_similar_str(seed_table_markdown, markdown_table_candidates)
	if score < threshold_table:
		raise SimilarityThresholdNotMet(score, threshold_table, seed_table_markdown, most_similar)
	return tables[i]



def download_image(example, driver, markdown_datasets, log_file, save_files:bool = True, db=None):
	"""

	:param example:
	:param driver:
	:param markdown_datasets:
	:param save_files: So debugging doesn't mess with the logging of successful and unsuccessful downloads
	:return:
	"""
	if example["table_page_id"] != 'None' and example["table_page_id"] is not None:
		url = f"https://en.wikipedia.org/wiki?curid={example['table_page_id']}&oldid={int(example['oldid'])}"
	else:
		url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(example['table_page_title'].replace(' ', '_'))}?oldid={int(example['oldid'])}"

	driver.get(url)
	# Remove fundraising window
	driver.execute_script("""
		var element = document.getElementsByClassName('cn-fundraising')[0];
		if (element) {
			element.parentNode.removeChild(element);
		}
	""")
	exception_group = CrawlingExceptionGroup()
	for demeter_table_id, seed_table_id in zip(example["demeter_table_id"], example["seed_table_id"]):
		try:
			# We consider all HTML tables, datasets like InfoTabs are comprised of Infoboxes. We assume all Infoboxes are tables
			# If we want to focus only on wikitables use .find_elements(By.CLASS_NAME, 'wikitable')
			# If we want to focus only on infoboxes use .find_elements(By.CLASS_NAME, 'infobox')
			seed_dataset = example['seed_dataset']
			tables:List[WebElement] = []
			if seed_dataset == infotabs_utils.DATASET_NAME or seed_dataset == wikibio_utils.DATASET_NAME:
				tables.extend(driver.find_elements(By.CLASS_NAME, 'infobox'))
			else:
				tables.extend(driver.find_elements(By.CLASS_NAME, 'table'))
				tables.extend(driver.find_elements(By.TAG_NAME, 'table'))
			tables = list(reindex_by(tables, key_factory_fn=lambda a:a.id, append_duplicates=False).values())
			if len(tables) == 0:
				raise NoTablesFound(url)
			seed_table_markdown = markdown_datasets[seed_dataset][seed_table_id]
			if len(tables) == 1 and len(example["seed_table_id"]) == 1:
				# Only one table on the wikipedia page and we expect only one table
				if example["table_section_title"][0] != 'None' and example["table_section_title"][0] != '':
					wiki_section_title = get_section_title(tables[0])
					_, most_similar, score = get_most_similar_str(example["table_section_title"][0], list(wiki_section_title))
					if score > 0.95:
						table_element = tables[0]
					else:
						raise SimilarityThresholdNotMet(score, 0.95, example["table_section_title"], most_similar)
				else:
					table_element = tables[0]
			else:
				table_element = select_table(seed_dataset, seed_table_markdown, tables)
			if save_files:
				with get_db(db) as db:
					html_table = table_element.get_attribute('outerHTML')
					png_table = table_element.screenshot_as_png
					# Check if table is collapsed
					if is_collapsible_table(html_table):
						html_table = uncollapse_table(html_table)
						png_table = render_html_selenium(html_table=html_table, driver=driver, safe=False)
					# Save HTML
					add_table(table=html_table, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset, table_type="html", db=db)
					# Save image
					add_table(table=png_table, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset, table_type="img", db=db)
			# Record success
			json.dump({"demeter_table_id": demeter_table_id, "success": True, "desc": ""}, log_file, ensure_ascii=False)
			log_file.write('\n')
		except CrawlingException as craw_e:
			craw_e.demeter_table_id = demeter_table_id
			exception_group.add(craw_e)
		except Exception as e:
			exception_group.add(CrawlingException(demeter_table_id, str(e)))
	if not exception_group.is_empty():
		raise exception_group


def download_images(jobid:int, examples:list, markdown_datasets, save_files:bool = True):
	driver = load_selenium_driver()
	with get_db(name=f"tmp_crawl_db_{jobid}", db_dir=CACHE_PATH) as db:
		with open(f"{TMP_CRAWLING_REPORT_PATH}/report_{jobid}.jsonl", 'a') as log_file:
			for page_examples in examples:
				try:
					if page_examples["oldid"] is None:
						raise CrawlingExceptionGroup(from_id_group=page_examples["demeter_table_id"], except_class_for_id_group=NoOldid)
					download_image(page_examples, driver, markdown_datasets, log_file=log_file, save_files=save_files, db=db)
				except CrawlingException as craw_e:
					craw_e.write_log(log_file)
					continue
				except Exception as e:
					CrawlingExceptionGroup(from_id_group=page_examples["demeter_table_id"], desc=str(e)).write_log(log_file)
					continue
	driver.quit()

def load_selenium_driver():
	options = Options()
	options.add_argument("--headless")
	service = Service(executable_path=os.environ.get("GECKODRIVER_PATH"))#"/snap/bin/geckodriver")#"/hitz_data/ialonso134/.conda/envs/Demeter/bin/geckodriver") # TODO Change this from hyperion "/snap/bin/geckodriver"
	return Firefox(options=options, service=service)

def run_image_crawling(manifest_path:str, only_for_datasets:list=None, skip_successful:bool = True):
	"""
	:param manifest_path:
	:param only_for_datasets: if not None we won't crawl tables form that aren't from these datasets
	:param skip_successful: avoid crawling tables listed as success = true in the crawling_report.jsonl
	:return:
	"""
	all_utils = [turl_utils, totto_utils, wikitq_utils, hybridqa_utils, wikibio_utils]
	if only_for_datasets:
		all_utils = [util for util in all_utils if util.DATASET_NAME in only_for_datasets]
	markdown_datasets = load_and_linearize_datasets(all_utils, ["train", "dev", "test"])
	# TabFact (at this point we already have much of TabFact's tables covered by pre-rendered images from other datasets, but we attempt to crawl any remaining one)
	markdown_datasets[tabfact_utils.DATASET_NAME] = tabfact_utils.load_all_tables(indexed=True, linearized=True, linearization="markdown")
	# InfoTabs (because there are more tables in folder than train+dev+tests)
	markdown_datasets[infotabs_utils.DATASET_NAME] = infotabs_utils.load_all_tables(indexed=True, linearization="markdown")
	# ToTTo's ids are ints, we need to cast them as str
	if totto_utils.DATASET_NAME in markdown_datasets:
		markdown_datasets[totto_utils.DATASET_NAME] = {str(key): value for key, value in markdown_datasets[totto_utils.DATASET_NAME].items()}
	datasets_to_crawl = only_for_datasets if only_for_datasets else list(markdown_datasets.keys())

	num_processes = 6
	manifest = load_jsonl(manifest_path)
	# Select only wikipedia sourced tables
	manifest_to_crawl = [man for man in manifest if man["img_source"] == "wikipedia"]
	crawling_report = load_jsonl(CRAWLING_REPORT_PATH) if os.path.isfile(CRAWLING_REPORT_PATH) else []
	idx_crawling_report = reindex_by(crawling_report, "demeter_table_id", append_duplicates=False)
	# We give priority to the wikipedia crawled images over the rendered or copied from other sources.
	# So, if the image source is not from wikipedia, but it appears on the crawling report, we try to craw it again
	for man in manifest:
		if man["img_source"] != "wikipedia" and man["demeter_table_id"] in idx_crawling_report:
			# We tried to crawl it, but somehow we replaced the image with another one from another source
			if idx_crawling_report[man["demeter_table_id"]]["success"]:
				# A non wikipedia sourced image in the crawling report should be marked as failure (the crawling failed, and thus we copied the image form another source), if is successful means tha something is wrong
				print(f"WARNING! Manifest example '{man['demeter_table_id']}' is marked as successfully crawled in the report but the source is '{man['img_source']}'. We will attempt to crawl it again.")
			manifest_to_crawl.append(man)
	if skip_successful:
		# Filter out already successfully crawled images
		success_ids = set([report["demeter_table_id"] for report in crawling_report if report["success"]])
		manifest_to_crawl = [example for example in manifest_to_crawl if example["demeter_table_id"] not in success_ids]

	# Filter out other datasets if you want to do crawling for the datasets in only_for_datasets (other dataset may have
	# residual non-crawled images due to errors, we don't want to try to download them again)
	if only_for_datasets:
		manifest_to_crawl = [example for example in manifest_to_crawl if example['seed_dataset'] in only_for_datasets]
	manifest_to_crawl = merge_duplicates(manifest_to_crawl, "page_level")  # Merge all tables within the same wikipedia_page
	manifest_splits = list(chunks(manifest_to_crawl, num_processes))
	os.makedirs(TMP_CRAWLING_REPORT_PATH, exist_ok=True)

	# Debug
	#manifest = [ex for ex in manifest_to_crawl if wikibio_utils.DATASET_NAME in ex["seed_dataset"]]
	#download_images(99, manifest, markdown_datasets, save_files=False)
	#return
	Parallel(n_jobs=num_processes)(delayed(download_images)(i, split, markdown_datasets) for i, split in tqdm(enumerate(manifest_splits)))

	# Now bring all generated files into the main db. If mode was file, there won't be any dbs to merge and this will do nothing
	merge_databases(os.path.join(CACHE_PATH, "tmp_crawl_db_*"), keep_source=True)

	# Update crawling_report.jsonl
	tmp_reports = []
	for file_name in glob.glob(rf'{TMP_CRAWLING_REPORT_PATH}/*'):
		tmp_reports.extend(load_jsonl(file_name))
	# Set img_source = "wikipedia" for all successful crawls in this session
	tmp_report_success = [rep for rep in tmp_reports if rep["success"]]
	manifest = load_jsonl(manifest_path)
	if len(tmp_report_success) > 0:
		# Mark the src of every successful crawl in this run as 'wikipedia' in the manifest
		idx_manifest = reindex_by(manifest, "demeter_table_id", append_duplicates=False)
		for tmp_report in tmp_report_success:
			idx_manifest[tmp_report["demeter_table_id"]]["img_source"] = "wikipedia"
		save_jsonl(manifest_path, manifest)
	if len(tmp_reports)>0:
		idx_crawling_report = load_jsonl(CRAWLING_REPORT_PATH, indexed=True, append_duplicates=False, id_key_name="demeter_table_id") if os.path.isfile(CRAWLING_REPORT_PATH) else {}
		#idx_og_crawling_report = reindex_by(crawling_report, new_index_key="demeter_table_id")
		#idx_tmp_reports = reindex_by(tmp_reports, new_index_key="demeter_table_id")
		for new_report in tmp_reports:
			# Update original report if the id is new, or we had it, but it wasn't successful
			if new_report["demeter_table_id"] not in idx_crawling_report or not idx_crawling_report[new_report["demeter_table_id"]]["success"]:
				idx_crawling_report[new_report["demeter_table_id"]] = new_report
		# If somehow some successful crawls don't show up in the report, we check and manually add them
		wiki_man_ids = set([man["demeter_table_id"] for man in manifest if man["img_source"]=="wikipedia"])
		ids_in_wiki_man_not_in_report = set([rep for rep in wiki_man_ids if rep not in idx_crawling_report])
		if len(ids_in_wiki_man_not_in_report) > 0:
			# Check if we have them as images
			leftout_datasets = set([man["seed_dataset"] for man in manifest if man["demeter_table_id"] in ids_in_wiki_man_not_in_report])
			for dataset_name in leftout_datasets:
				all_imgs = set([file_name.split('/')[-1].replace('.png', '') for file_name in glob.glob(table_path(demeter_table_id=fr"*", seed_dataset=dataset_name))])
				# Add all ids found in folder that
				idx_crawling_report = idx_crawling_report | {dem_id:{"demeter_table_id": dem_id, "success": True, "desc": ""} for dem_id in all_imgs if dem_id in ids_in_wiki_man_not_in_report}
		# Finally, let's mark images in the report that we don't find in the imgs folder as success = False. This record could have been kept as True from another crawl. But if it's not in imgs at this point, it should be False (when we restore it, it will go back to True)
		idx_dataset_manifest = reindex_by(manifest, "seed_dataset")
		for seed_dataset, man_list in idx_dataset_manifest.items():
			idx_dataset_manifest[seed_dataset] = reindex_by(man_list, "demeter_table_id")
		with get_db() as db:
			for dataset_name in datasets_to_crawl:
				#all_imgs = set([file_name.split('/')[-1].replace('.png', '') for file_name in glob.glob(table_path(demeter_table_id=fr"*", seed_dataset=dataset_name))])
				all_imgs = set([get_id_from_key(key) for key in get_key(demeter_table_id=fr"*", seed_dataset=dataset_name, db=db)])
				# Mark all successful ids that are not in folder as success = False
				for dem_id, ex_report in idx_crawling_report.items():
					if ex_report["success"] and dem_id in idx_dataset_manifest[dataset_name] and dem_id not in all_imgs:
						ex_report["success"] = False
						ex_report["desc"] = "Img not found in db after crawling"
			save_jsonl(CRAWLING_REPORT_PATH, list(idx_crawling_report.values()))
	shutil.rmtree(TMP_CRAWLING_REPORT_PATH, ignore_errors=True)

def add_table_ids_to_demeter_dataset(manifest_path:str, for_tasks:list = None):
	table_manifest = load_jsonl(manifest_path)
	manifest_dict = collections.defaultdict(lambda: collections.defaultdict(dict))
	for example in tqdm(table_manifest, "Re-indexing manifest into [DATASET][seed_table_id] = example"):
		manifest_dict[example['seed_dataset']][example["seed_table_id"]] = example#["demeter_table_id"]

	# Load all demeter
	for split in demeter_utils.FILE_NAMES.keys():
		tasks = for_tasks or demeter_utils.FILE_NAMES[split].keys()
		for task_name in tasks:
			file_name = demeter_utils.get_path(split, task_name)
			new_file_name = f"{file_name}.tmp"
			with open(new_file_name, 'w') as out_file:
				with open(file_name, 'r') as in_file:
					for line in tqdm(in_file, f"Adding table_ids to {task_name} - {split}"):
						line = six.ensure_text(line, "utf-8")
						dem_example = json.loads(line)
						if dem_example["seed_dataset"] in manifest_dict:
							manifest_example = manifest_dict[dem_example["seed_dataset"]][str(dem_example["seed_table_id"])]
							dem_example["demeter_table_id"] = manifest_example["demeter_table_id"]
							dem_example["img_source"] = manifest_example["img_source"]
						else:
							# We haven't added this examples source table to the manifest (we don't have it in our pull of tables)
							dem_example["demeter_table_id"] = None
						json.dump(dem_example, out_file, ensure_ascii=False)
						out_file.write('\n')
			os.remove(file_name)
			os.rename(new_file_name, file_name)

def copy_tables_from_other_sources(manifest_path:str, dataset_names:list, override_existing:bool = False):
	"""
	Update manifest with tables that already exist rendered in other datasets
	:return:
	"""
	idx_manifest = load_jsonl(manifest_path, indexed=True, append_duplicates=False, id_key_name="demeter_table_id")
	for dataset_name in dataset_names:
		if dataset_name == tabfact_utils.DATASET_NAME:
			# We don't copy any TabFact renders as we produce our own from seed
			"""
			img_dict = docstruct4m_utils.load_image_paths(dataset_name)
			# Filter out keys that were successfully crawled
			crawling_report = load_jsonl(CRAWLING_REPORT_PATH)
			failed_ids = set([report["demeter_table_id"] for report in crawling_report if not report["success"]])
			# Translate from demeter_table_id to table_id of the seed dataset
			failed_seed_table_ids = set([man["seed_table_id"] for dem_id, man in idx_manifest.items() if man["seed_dataset"] == dataset_name and dem_id in failed_ids])
			# Some ids come straight from DocStruct4M and don't even have enough info to attempt crawling
			all_report_ids = set([report["demeter_table_id"] for report in crawling_report])
			# These ids are originally set as img_source DocStruct4M
			unattempted_ids = set([man["seed_table_id"] for demeter_table_id, man in idx_manifest.items() if man["img_source"] == docstruct4m_utils.DATASET_NAME and demeter_table_id not in all_report_ids])
			ids_to_copy = failed_seed_table_ids | unattempted_ids
			img_dict = {key:value for key, value in img_dict.items() if key in ids_to_copy}
			img_source = docstruct4m_utils.DATASET_NAME
			"""
			"""
			img_dict = docstruct4m_utils.load_image_paths(dataset_name)
			# Filter out keys that were successfully crawled
			crawling_report = load_jsonl(CRAWLING_REPORT_PATH)
			# Some ids come straight from DocStruct4M and don't even have enough info to attempt crawling
			all_report_ids = set([report["demeter_table_id"] for report in crawling_report])
			# These ids are originally set as img_source DocStruct4M
			unattempted_ids = set([man["seed_table_id"] for demeter_table_id, man in idx_manifest.items() if man["img_source"] == docstruct4m_utils.DATASET_NAME and demeter_table_id not in all_report_ids])
			ids_to_copy = unattempted_ids
			img_dict = {key: value for key, value in img_dict.items() if key in ids_to_copy}
			img_source = docstruct4m_utils.DATASET_NAME
			dataset_name = tabfact_utils.DATASET_NAME
			"""
		elif dataset_name == nsf_utils.DATASET_NAME or dataset_name == statcan_utils.DATASET_NAME:
			"""
			# We already render from the HTMLs we create
			table_html_dict = hitab_utils.load_table_htmls(dataset_name)
			img_dir = nsf_utils.IMG_PATH if dataset_name == nsf_utils.DATASET_NAME else statcan_utils.IMG_PATH if dataset_name == statcan_utils.DATASET_NAME else ""
			img_renderer = ImageRenderer(error_report_folder_path=f"out/rendering_errors/{dataset_name}", canvas_size=SIZE_A3, dpi=172)
			img_renderer.render_html_parallel([(key, value) for key, value in table_html_dict.items()], img_dir)
			img_dict = hitab_utils.load_image_paths(dataset_name)
			img_source = "render"
			"""
		elif dataset_name == pubtabnet_utils.DATASET_NAME:
			img_dict = pubtabnet_utils.load_image_paths()
			img_source = pubtabnet_utils.DATASET_NAME
		elif dataset_name == tabmwp_utils.DATASET_NAME:
			img_dict = tabmwp_utils.load_image_paths()
			img_source = tabmwp_utils.DATASET_NAME
		elif dataset_name == tatqa_utils.DATASET_NAME:
			"""
			tatqa = []
			for split in ["train", "dev", "test"]:
				tatqa.extend(load_dataset(dataset_name, split=split))
			tables_tatqa = reindex_by(tatqa, key_factory_fn=lambda a:a["table"]["uid"], append_duplicates=False)
			idx_tables_tatqa = {key:tatqa_utils.load_table(ex["table"]["table"], out_format="html") for key, ex in tables_tatqa.items()}
			img_dir = tatqa_utils.IMG_PATH
			img_renderer = ImageRenderer(error_report_folder_path=f"out/rendering_errors/{dataset_name}", canvas_size=SIZE_A3, dpi=172)
			img_renderer.render_html_parallel([(key, value) for key, value in idx_tables_tatqa.items()], img_dir)
			img_dict = tatqa_utils.load_image_paths()
			img_source = "render"
			"""
		else:
			raise Exception(f"Dataset {dataset_name} not supported.")

		for table_id, img_path in tqdm(img_dict.items(), f"Copying {dataset_name} tables from {img_source}."):
			demeter_table_id = gen_demeter_table_id(dataset_name, table_id)
			if demeter_table_id in idx_manifest:
				with open(img_path, 'rb') as f:
					add_table(f.read(), seed_dataset=dataset_name, demeter_table_id=demeter_table_id, override_existing=override_existing)
				idx_manifest[demeter_table_id]["img_source"] = img_source
	save_jsonl(manifest_path, idx_manifest.values())

def restore_imgs_from_other_crawl(manifest_path:str, avoid_datasets:list = None):
	"""
	DEPRECATED: Since we transitioned to a resource management agnostic system (resource_dao) this func should be
	updated (add db root_path to get_db(), load backup db,
		for raw: load all keys -> demeter_ids, get the ones that exist in the manifest, and add_table(override_existing=False)
		for variant: split id and check demeter_table_id in manifest and if exists, check demeter_id in demeter dataset)
	We have a backup from a previous crawling session. This session retrieved some tables that couldn't be retrieved
	with the current version of the crawler. We keep a backup copy of these tables, and we transfer the ones that were
	originally retrieved that resulted in crawling failures in current execution. THIS IS NOT A BACKUP RESTORATION but
	more of a merge between different crawling methods
	:param manifest_path:
	:param avoid_datasets: datasets not to restore
	:return:
	"""
	"""
	idx_manifest = load_jsonl(manifest_path, indexed=True, append_duplicates=False, id_key_name="demeter_table_id")
	report = load_jsonl(CRAWLING_REPORT_PATH)
	idx_report = reindex_by(report, "demeter_table_id", append_duplicates=False)
	all_wiki_ids = load_jsonl(ALL_WIKI_IDS_PATH, indexed=True, append_duplicates=False, id_key_name="demeter_table_id")
	report_failure_ids = set([man["demeter_table_id"] for man in report if not man["success"]])
	# We remove ToTTo and TabFact (ToTTo changed ids after backup and TabFact didn't only contain wikipedia sourced tables)
	avoid_datasets = set() if avoid_datasets is None else set(avoid_datasets)
	datasets_to_save = set([man["seed_dataset"] for man in idx_manifest.values() if man["demeter_table_id"] in report_failure_ids and man["seed_dataset"] not in avoid_datasets])

	backup_path = "/media/hdd/Developer/Demeter/out/"
	backup_manifest_path = os.path.join(backup_path, "table_manifest.jsonl")
	idx_backup_manifest = load_jsonl(backup_manifest_path, indexed=True, append_duplicates=False, id_key_name="demeter_table_id")
	found_imgs = {}
	for dataset_name in datasets_to_save:
		all_imgs = set([file_name.split('/')[-1].replace('.png', '') for file_name in glob.glob(table_path(demeter_table_id=fr"*", root_path=backup_path, seed_dataset=dataset_name))])
		found_imgs[dataset_name] = [dem_id for dem_id in all_imgs if dem_id in report_failure_ids]

	# First log all the ids we are about to copy so we can roll back and delete all of them in case something goes wrong
	copied_files = []
	restored_records = []
	try:
		for dataset_name in datasets_to_save:
			for dem_id in tqdm(found_imgs[dataset_name], f"Restoring {dataset_name} files..."):
				# Copy image
				src_path = table_path(demeter_table_id=dem_id, seed_dataset=dataset_name, type="img", root_path=backup_path)
				dst_path = table_path(demeter_table_id=dem_id, seed_dataset=dataset_name, type="img")
				shutil.copy(src_path, dst_path)
				copied_files.append(dst_path)

				# Copy html
				src_path = table_path(demeter_table_id=dem_id, seed_dataset=dataset_name, type="html", root_path=backup_path)
				dst_path = table_path(demeter_table_id=dem_id, seed_dataset=dataset_name, type="html")
				shutil.copy(src_path, dst_path)
				copied_files.append(dst_path)

				# Take note of the origin of this example
				restored_records.append({
					"demeter_table_id":dem_id,
					"seed_dataset":dataset_name,
					"og_table_page_id": all_wiki_ids[dem_id]["table_page_id"] if dem_id in all_wiki_ids else None,
					"og_oldid": all_wiki_ids[dem_id]["oldid"] if dem_id in all_wiki_ids else None,
					"error_desc": idx_report[dem_id]["desc"]})

				# Update report
				idx_report[dem_id] = {"demeter_table_id": dem_id, "success": True, "desc": ""}

				# Update wiki ids
				backup_page_id = idx_backup_manifest[dem_id]["table_page_id"]
				backup_old_id = idx_backup_manifest[dem_id]["oldid"]
				all_wiki_ids[dem_id] = {"demeter_table_id": dem_id, "table_page_id": backup_page_id, "oldid": backup_old_id}

				# Update manifest
				idx_manifest[dem_id]["table_page_id"] = backup_page_id
				idx_manifest[dem_id]["oldid"] = backup_old_id

	except Exception as e:
		# Delete all copied files if something goes wrong
		for file_path in copied_files:
			if os.path.exists(file_path):
				os.remove(file_path)
		raise e

	if len(restored_records)>0:
		# Update report, wiki_ids and manifest
		save_jsonl(CRAWLING_REPORT_PATH, list(idx_report.values()))
		save_jsonl(ALL_WIKI_IDS_PATH, list(all_wiki_ids.values()))
		save_jsonl(manifest_path, list(idx_manifest.values()))
		save_jsonl(RESTORED_RECORD_PATH, restored_records)
	"""

def generate_htmls_from_seed(seed_dataset_names:List[str]):
	"""
	Generates the html of tables based on the table in the seed dataset (the serialized table included in the original dataset).
	If the html already exists it doesn't override it (the existing html can be a successfuly crawled html)
	Updates img_source in manifest for the tables  that shpuld come form wikipedia to "seed_render_pending" (we assume that we have all table imgs of other sources and that we only needed to get the html for parity)
	:param seed_dataset_names:
	:return:
	"""
	manifest = load_jsonl(MANIFEST_PATH)
	idx_manifest = reindex_by(manifest, "demeter_table_id", append_duplicates=False)

	all_utils = [datasets_utils_factory(name) for name in seed_dataset_names if name not in [tabfact_utils.DATASET_NAME, infotabs_utils.DATASET_NAME]]
	html_datasets = load_and_linearize_datasets(all_utils, ["train", "dev", "test"], linearization="html")
	if tabfact_utils.DATASET_NAME in seed_dataset_names:
		html_datasets[tabfact_utils.DATASET_NAME] = tabfact_utils.load_all_tables(indexed=True, linearized=True, linearization="html")
	if infotabs_utils.DATASET_NAME in seed_dataset_names:
		html_datasets[infotabs_utils.DATASET_NAME] = infotabs_utils.load_all_tables(indexed=True, linearization="html")

	# Filter out successful tables
	nonexistent_html_datasets = defaultdict(dict)
	for seed_dataset_name, idx_html_tables in html_datasets.items():
		# Translate from demeter_table_id to table_id of the seed dataset
		nonexistent_seed_table_ids = {man["seed_table_id"]:man["demeter_table_id"] for dem_id, man in idx_manifest.items() if man["seed_dataset"] == seed_dataset_name and not table_exists(demeter_table_id=dem_id, seed_dataset=seed_dataset_name, table_type="html")}
		nonexistent_html_datasets[seed_dataset_name] = {nonexistent_seed_table_ids[seed_table_id]: html_table for seed_table_id, html_table in idx_html_tables.items() if seed_table_id in nonexistent_seed_table_ids}

	for seed_dataset_name, idx_html_tables in nonexistent_html_datasets.items():
		with get_db() as db:
			for demeter_table_id, html_table in tqdm(idx_html_tables.items(), desc=f"Saving {seed_dataset_name}..."):
				add_table(table=html_table, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset_name, table_type= "html", override_existing=False, db=db)
				if idx_manifest[demeter_table_id]["img_source"] == "wikipedia":
					idx_manifest[demeter_table_id]["img_source"] = "seed_render_pending"
	# These created HTMLs don't affect crawling report, but it does change img_source in manifest
	save_jsonl(MANIFEST_PATH, manifest)

def restore_imgs_from_html_batch(jobid:int, html_keys_to_render:List[str], seed_dataset_name:str, tmp_db_path:str, variants_included:list):
	driver = load_selenium_driver()
	with get_db(db_path=tmp_db_path) as db:
		with open(f"{TMP_TABLE_RENDER_REPORT_PATH}/report_{jobid}.jsonl", 'a') as log_file:
			for html_key in html_keys_to_render:
				variant = "raw" if len([v for v in variants_included if v in html_key]) == 0 else [v for v in variants_included if v in html_key][0]
				# BEFORE demeter_table_id = str(html_key).split('/')[-1].split('.')[0]
				try:
					png_table = render_html_selenium(html_table=get_table(key=html_key, out_format="html"), driver=driver, safe=False)
					#BEFORE add_table(table=png_table, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset_name, override_existing=False, db=db)
					if variant == "raw":
						demeter_table_id = str(html_key).split('/')[-1].split('.')[0]
						add_table(table=png_table, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset_name, override_existing=False, db=db)
					else:
						demeter_table_id, demeter_id = str(html_key).split('/')[-1].split('.')[0].split('_')
						split = 'train' if 'train' in html_key else 'test' if 'test' in html_key else 'dev'
						task = next(task for task in [k for k, v in TABLE_VARIANTS.items() if variant in v] if task in html_key)
						add_table(table=png_table, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset_name, variant=variant, demeter_id=demeter_id, override_existing=False, split=split, task=task, db=db)
					log_file.write(json.dumps({'demeter_table_id': demeter_table_id, 'seed_dataset':seed_dataset_name, 'success': True}) + "\n")
				except Exception as e:
					log_file.write(json.dumps({'demeter_table_id': demeter_table_id, 'seed_dataset': seed_dataset_name, 'success': False}) + "\n")
	driver.quit()

def restore_imgs_from_html(seed_dataset_names, include_variants=None, num_processes=5):
	"""
	Render all tables thatw e have as htmls bit not as imgs
	As a reference, as of 1 Apr 2025, the images we can recover are: ToTTo: 599 HybridQA: 13 TURL: 478 TabFact: 122 WikiTableQuestions: 11
	:return:
	"""
	os.makedirs(TMP_TABLE_RENDER_REPORT_PATH, exist_ok=True)
	#with get_db(db_dir="/media/hdd/Developer/Demeter/resources/") as db: # <-  change it to default
	with get_db() as db:
		for seed_dataset in seed_dataset_names:
			#BEFORE: html_keys = get_key(seed_dataset=seed_dataset, table_type="html", demeter_table_id="*", db=db)
			html_keys = get_key(seed_dataset=seed_dataset, table_type="html", demeter_table_id="*", db=db)
			# BEFORE html_keys_to_render = [html_key for html_key in html_keys if not table_exists(get_key(demeter_table_id=str(html_key).split('/')[-1].split('.')[0], seed_dataset=seed_dataset, db=db), db=db)]
			html_keys_to_render = [html_key for html_key in html_keys if not table_exists(get_key(demeter_table_id=str(html_key).split('/')[-1].split('.')[0], seed_dataset=seed_dataset, db=db), db=db)]
			for variant in include_variants:
				variant_html_keys= []
				for task in [k for k, v in TABLE_VARIANTS.items() if variant in v]:#["col_type", "rel_extraction"]:
					for split in ["train", "dev", "test"]:
						variant_html_keys.extend(get_key(tab_key=f'html/{variant}/{seed_dataset}/{task}/{split}/*.html', db=db))
				for html_key in variant_html_keys:
					split = 'train' if 'train' in html_key else 'test' if 'test' in html_key else 'dev'
					task = next(task for task in [k for k, v in TABLE_VARIANTS.items() if variant in v] if task in html_key)
					demeter_table_id, demeter_id = str(html_key).split('/')[-1].split('.')[0].split('_')
					if not table_exists(get_key(demeter_table_id=demeter_table_id, seed_dataset=seed_dataset, variant=variant, demeter_id=demeter_id, split=split, task=task, db=db), db=db):
						html_keys_to_render.append(html_key)
			html_keys_to_render_chunks = list(chunks(html_keys_to_render, num_processes))
			print(f"Rendering {len(html_keys_to_render)} HTMLs for {seed_dataset}...")
			tmp_db_path_pattern = os.path.join(RESOURCES_PATH, "tmp_render_db_*")
			Parallel(n_jobs=num_processes)(delayed(restore_imgs_from_html_batch)(i, path_chunk, seed_dataset, tmp_db_path_pattern.replace("*", str(i)), include_variants) for i, path_chunk in tqdm(enumerate(html_keys_to_render_chunks), desc=f"Rendering HTMLs for {seed_dataset}"))
			# Now bring all generated files into the main db
			# This is terribly slow. while I optimize this function, you can comment it and run rsync -zavhP path_to_demeter/out/cache/tmp_render_db_2/img/ .
			#merge_databases(tmp_db_path_pattern, target_db=db, keep_source=False)

	# Update crawling_report and manifest
	tmp_reports = []
	for file_name in glob.glob(rf'{TMP_TABLE_RENDER_REPORT_PATH}/*'):
		tmp_reports.extend(load_jsonl(file_name))
	# Merge and get the latest
	idx_tmp_reports = reindex_by(tmp_reports, "demeter_table_id", append_duplicates=False)
	if len(idx_tmp_reports) > 0:
		report = load_jsonl(CRAWLING_REPORT_PATH)
		idx_report = reindex_by(report, "demeter_table_id", append_duplicates=False)

		manifest = load_jsonl(MANIFEST_PATH)
		idx_manifest = reindex_by(manifest, "demeter_table_id", append_duplicates=False)
		for demeter_table_id, report in idx_tmp_reports.items():
			if report["success"]:
				if idx_manifest[demeter_table_id]["img_source"] == "wikipedia":
					# The image was rendered from an HTML crawled from wikipedia, it's considered a successful crawling, img_source remains wikipedia
					idx_report[demeter_table_id] = {"demeter_table_id": demeter_table_id, "success": True, "desc": "Restored from HTML"}
				elif idx_manifest[demeter_table_id]["img_source"] == "seed_render_pending":
					# The image was rendered from an HTML created form the seed dataset table, it's not considered a successful crawling, img_source remains is seed_render
					idx_manifest[demeter_table_id]["img_source"] = "seed_render"

		save_jsonl(CRAWLING_REPORT_PATH, list(idx_report.values()))
		save_jsonl(MANIFEST_PATH, manifest)

#def table_exists(example:dict=None, demeter_id:str=None, demeter_table_id:str=None, seed_dataset:str=None, task:str=None, variant:str="raw", type:str="img"):
#	return os.path.isfile(table_path(example=example, demeter_id=demeter_id, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset, task=task, variant=variant, type=type))

def create_table_variant(jobid:int, chunk_paths:Tuple, variant:str, split:str, seed_dataset_utils):
	"""
	Creates only the HTML. The IMG will be later created on the restore_imgs_from_html (we do this to consume less resources, for entity_link we still need more than 64GB of RAM)
	:param jobid:
	:param chunk_paths:
	:param variant:
	:param split:
	:param seed_dataset_utils:
	:return:
	"""
	idx_seed_dataset = reindex_by(load_jsonl(chunk_paths[1]), seed_dataset_utils.get_id_key_name(), append_duplicates=False)
	#driver = load_selenium_driver()
	os.makedirs(TMP_TABLE_VARIANT_REPORT_PATH, exist_ok=True)
	with open(f"{TMP_TABLE_VARIANT_REPORT_PATH}/report_{jobid}.jsonl", 'a') as log_file:
		with open(chunk_paths[0], "r") as f_in:
			with get_db() as db:
				for i, line in enumerate(f_in):
					dem_example = json.loads(line)
					try:
						"""
						if i + 1 % 100 == 0:
							driver.quit()
							driver = load_selenium_driver()
							gc.collect()
						"""
						html_table = get_table(example=dem_example, variant="raw", table_type="html", out_format="html")
						acc, html_variant = seed_dataset_utils.build_table_variant(demeter_example=dem_example,
																				   seed_example=idx_seed_dataset[dem_example['src_example_ids'][seed_dataset_utils.DATASET_NAME]],
																				   type="html",
																				   variant=variant, html_table=html_table,
																				   calc_acc=True)
						if acc != 1.0:
							raise Exception(f"Table highlight matching accuracy is: {acc}")
						add_table(html_variant, example=dem_example, variant=variant, table_type="html", split=split, db=db)
						#rendered_table = render_html_selenium(html_table=html_variant, driver=driver)
						#add_table(table=rendered_table, example=dem_example, variant=variant, table_type="img", split=split, db=db)
					except Exception as e:
						CrawlingException(demeter_table_id=f"{dem_example['demeter_table_id']}", desc=str(e)).write_log(log_file)
	#driver.quit()
	for path in chunk_paths:
		os.remove(path)

def create_table_variants(variants:list, num_processes:int = 16):
	with get_db() as db:
		for variant in variants:
			tasks = [task for task, variants in demeter_utils.TABLE_VARIANTS.items() if variant in variants]
			for task in tasks:
				splits = [splt_name for splt_name, splt_tasks in demeter_utils.FILE_NAMES.items() if task in splt_tasks]
				for split in splits:
					src_dataset_name = demeter_utils.TASK_TO_SRC[task]
					seed_dataset_utils = datasets_utils_factory(src_dataset_name)
					#idx_seed_dataset = load_dataset(src_dataset_name, split, variant=demeter_utils.TASK_TO_SEED_VARIANT[task], indexed=True, append_duplicates=False)
					seed_dataset = load_dataset(src_dataset_name, split, variant=demeter_utils.TASK_TO_SEED_VARIANT[task])
					dem_dataset = load_dataset(demeter_utils.DATASET_NAME, split, task)
					# Filter out existing imgs and non-existing htmls
					dem_dataset = [ex for ex in dem_dataset if (not table_exists(example=ex, variant=variant, split=split, table_type="html", db=db)) or not table_exists(example=ex, variant=variant, split=split, table_type="img", db=db) and table_exists(example=ex, variant="raw", table_type="html", db=db)]
					# Remove logged errors so we don't try them again
					logged_errors = {}
					for file_name in glob.glob(f"{TMP_TABLE_VARIANT_REPORT_PATH}/*.jsonl"):
						logged_errors = logged_errors | load_jsonl(file_name, indexed=True, id_key_name="demeter_table_id", append_duplicates=False)
					dem_dataset = [ex for ex in dem_dataset if ex["demeter_table_id"] not in logged_errors]
					if len(dem_dataset) == 0:
						continue
					threads = min(len(dem_dataset), num_processes)
					print(f"Rendering {len(dem_dataset)} examples for {variant} variant for {src_dataset_name} {task} {split}...")
					dem_dataset_chunks = list(chunks(dem_dataset, threads))
					# Save every chunk as file to load line-by-line by the worker to save RAM
					chunk_file_paths = []
					for i, dem_chunk in enumerate(dem_dataset_chunks):
						idx_dem_dataset_chunk = reindex_by(dem_chunk, key_factory_fn=lambda a: a["src_example_ids"][seed_dataset_utils.DATASET_NAME])
						seed_chunk = [ex for ex in seed_dataset if ex[seed_dataset_utils.get_id_key_name()] in idx_dem_dataset_chunk]
						path_dem = os.path.join(CACHE_PATH, f"chunk_dem_{i}.jsonl")
						path_seed = os.path.join(CACHE_PATH, f"chunk_seed_{i}.jsonl")
						save_jsonl(path_dem, dem_chunk)
						save_jsonl(path_seed, seed_chunk)
						chunk_file_paths.append((path_dem, path_seed))
					del seed_dataset
					del dem_dataset
					gc.collect()
					"""
					chunk_file_paths = [("out/cache/chunk_dem_0.jsonl", "out/cache/chunk_seed_0.jsonl")]
					threads = 1
					seed_dataset_utils = turl_utils
					"""
					Parallel(n_jobs=threads)(delayed(create_table_variant)(i, chunk_path, variant, split, seed_dataset_utils) for i, chunk_path in tqdm(enumerate(chunk_file_paths)))
					# Now bring all generated files into the main db (this is super slow, we recommend using rsync -zavhP .../Demeter/resources/tmp_variant_db_*/ ./tables/
					# No need to do anything anymore: Since we change back to files we create the variant HTMLs straight in the main db
					#merge_databases(os.path.join(CACHE_PATH, "tmp_variant_db_*"), target_db=db, keep_source=False)

def is_collapsible_table(html: str) -> bool:
	soup = BeautifulSoup(html, "html.parser")
	table = soup.find("table")
	if not table:
		return False
	class_list = table.get("class", [])
	return "mw-collapsible" in class_list or "mw-collapsed" in class_list

def uncollapse_table(html: str) -> str:
	soup = BeautifulSoup(html, "html.parser")
	table = soup.find("table")
	if not table:
		return html  # No table to modify

	# Remove collapsible-related classes
	for cls in ["mw-collapsible", "mw-collapsed", "mw-made-collapsible"]:
		if cls in table.get("class", []):
			table["class"].remove(cls)

	# Remove 'display: none' from <tr> styles
	for tr in table.find_all("tr"):
		style = tr.get("style", "")
		if "display: none" in style:
			new_style = ";".join(
				part.strip() for part in style.split(";")
				if "display: none" not in part
			)
			if new_style.strip():
				tr["style"] = new_style
			else:
				del tr["style"]

	# Remove the toggle button if it exists
	toggle_button = table.select_one(".mw-collapsible-toggle")
	if toggle_button:
		toggle_button.decompose()

	return str(soup)

def uncollapse_and_save(example, table_html, variant, driver, split, db, backup_db):
	# First save the original as a backup
	add_table(table_html, example=example, table_type="html",  variant=variant, split=split, db=backup_db)
	add_table(get_table(example=example, db=db), example=example, table_type="img", variant=variant, split=split, db=backup_db)

	#table_html = get_table(example=example, out_format="html", table_type="html", variant=variant, split=split, db=db)
	uncollapsed_table_html = uncollapse_table(table_html)
	png_table = render_html_selenium(html_table=uncollapsed_table_html, driver=driver, safe=False)
	add_table(png_table, example=example, table_type="img", variant=variant, split=split, db=db)
	add_table(uncollapsed_table_html, example=example, table_type="html", variant=variant, split=split, db=db)

def uncollapse_tables(tasks_to_check):
	"""
	This takes 24h to check the entire dataset. This check and uncollapsing has now been added to the main crawling function so it shouldn't be used anymore
	Finds the tables whose html was collapsed and resulted in a collapsed table render (that table could not be seen)
	Removes the collapsing code form the HTML and re-renders the table raw and form the variant (if the example contains variant)
	:return:
	"""
	driver = load_selenium_driver()
	with get_db(db_dir="out/collapsed_original_tables") as backup_db:
		with get_db() as db:
			for split in demeter_utils.FILE_NAMES.keys():
				for dataset_name in tasks_to_check:#demeter_utils.FILE_NAMES[split].keys():
					dem_dataset = load_dataset(demeter_utils.DATASET_NAME, split=split, variant=dataset_name)
					for example in tqdm(dem_dataset, desc=f"Finding small images in {dataset_name}"):
						#table_img = get_table(example=example, out_format="img", db=db)
						#width, height = table_img.size
						#if width < 28 or height < 28:
						#	add_table(table_img, example=example, table_type="img", db=out_db)
						#	add_table(get_table(example=example, out_format="html", table_type="html", db=db), example=example, table_type="html", db=out_db)
						table_html = get_table(example=example, out_format="html", table_type="html", db=db)
						if is_collapsible_table(table_html):
							uncollapse_and_save(example, table_html, "raw", driver, split, db, backup_db)
							variant = example["table_variant"]
							if variant != "raw" and table_exists(example=example, table_type="html", variant=variant, split=split, db=db):
								# We also do it for the variant
								table_html = get_table(example=example, out_format="html", table_type="html", variant=variant, split=split, db=db)
								uncollapse_and_save(example, table_html, variant, driver, split, db, backup_db)

def export_infobox(db_name):
	manifest = load_jsonl(MANIFEST_PATH)
	seed_manifest = reindex_by(manifest, "seed_dataset")
	infobox_manifest = seed_manifest[wikibio_utils.DATASET_NAME]
	infobox_manifest.extend(seed_manifest[infotabs_utils.DATASET_NAME])
	crawling_report = load_jsonl(CRAWLING_REPORT_PATH)
	idx_crawling_report = reindex_by(crawling_report, "demeter_table_id", append_duplicates=False)
	#success_infobox_manifest = [ex for ex in infobox_manifest if idx_crawling_report[ex["demeter_table_id"]]["success"]]
	with get_db(db_dir="./out/infobox", mode="file") as file_db:
		with get_db(db_dir="./out/cache", name=db_name) as db:
			for man in tqdm(infobox_manifest, total=len(infobox_manifest)):
				try:
					# HTML
					table_html = get_table(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="html", db=db, out_format="html")
					html_path = add_table(table=table_html, demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="html", db=file_db)
				except Exception as e:
					pass
				try:
					# IMG
					table_img = get_table(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="img", db=db)
					img_path = add_table(table=table_img, demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="img", db=file_db)
					idx_crawling_report[man["demeter_table_id"]]['success'] = True
					idx_crawling_report[man["demeter_table_id"]]['desc'] = ''
				except Exception as e:
					pass
	save_jsonl(CRAWLING_REPORT_PATH, crawling_report)

def finish_infobox():
	manifest = load_jsonl(MANIFEST_PATH)
	seed_manifest = reindex_by(manifest, "seed_dataset")
	infobox_manifest = seed_manifest[wikibio_utils.DATASET_NAME]
	infobox_manifest.extend(seed_manifest[infotabs_utils.DATASET_NAME])
	crawling_report = load_jsonl(CRAWLING_REPORT_PATH)
	idx_crawling_report = reindex_by(crawling_report, "demeter_table_id", append_duplicates=False)
	# success_infobox_manifest = [ex for ex in infobox_manifest if idx_crawling_report[ex["demeter_table_id"]]["success"]]
	with get_db(db_dir="./out/infobox", mode="file") as in_db:
		for man in tqdm(infobox_manifest, total=len(infobox_manifest)):
			if table_exists(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="img", db=in_db):
				idx_crawling_report[man["demeter_table_id"]]['success'] = True
				idx_crawling_report[man["demeter_table_id"]]['desc'] = ''
	save_jsonl(CRAWLING_REPORT_PATH, crawling_report)

if __name__ == '__main__':
	path = MANIFEST_PATH
	all_seed_datasets = ALL_SEED_DATASETS
	#generate_manifest(manifest_path=path, seed_dataset_names=all_seed_datasets, extend_existing=False)
	#add_wiki_ids_to_manifest(path, run_id_crawling=False, recrawl_existing=False)
	#run_image_crawling(path, only_for_datasets=[wikibio_utils.DATASET_NAME], skip_successful=True)
	#generate_htmls_from_seed(seed_dataset_names=ALL_SEED_DATASETS)
	#create_table_variants(variants=["highlighted"], num_processes=4)
	#restore_imgs_from_html(seed_dataset_names=[totto_utils.DATASET_NAME], include_variants=["highlighted"], num_processes=1)#[tatqa_utils.DATASET_NAME, turl_utils.DATASET_NAME, totto_utils.DATASET_NAME, wikitq_utils.DATASET_NAME, hybridqa_utils.DATASET_NAME, wikibio_utils.DATASET_NAME, infotabs_utils.DATASET_NAME, tabfact_utils.DATASET_NAME, nsf_utils.DATASET_NAME, statcan_utils.DATASET_NAME])
	#uncollapse_tables(["totto", "wikitq", "hitab", "tabfact", "fetaqa", "infotabs", "wikibio", "col_type", "ent_link", "rel_extraction", "hybridqa"])
	#copy_tables_from_other_sources(path, [pubtabnet_utils.DATASET_NAME, tabmwp_utils.DATASET_NAME])#[tabfact_utils.DATASET_NAME, nsf_utils.DATASET_NAME, statcan_utils.DATASET_NAME, pubtabnet_utils.DATASET_NAME, tabmwp_utils.DATASET_NAME, tatqa_utils.DATASET_NAME])
	#add_table_ids_to_demeter_dataset(path)