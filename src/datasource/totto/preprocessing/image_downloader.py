from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from PIL import Image
import io
import os
import multiprocessing
from itertools import repeat
from tools.multithreading import starmap_with_kwargs
from sacrebleu import corpus_bleu

from selenium.webdriver.firefox.webdriver import WebDriver

from datasource.totto.utils import load_dataset_raw
import requests
import datetime
import Levenshtein
import numpy as np



def simple_test():
	"""
	options = Options()
	options.binary = FirefoxBinary(r'/usr/bin/firefox')
	options.add_argument('--no-sandbox')
	options.add_argument('--disable-dev-shm-usage')

	geckodriver_path = "/snap/bin/geckodriver"  # specify the path to your geckodriver
	driver_service = Service(executable_path=geckodriver_path)

	driver = webdriver.Firefox(options=options, service=driver_service)
	"""

	options = Options()
	options.add_argument("--headless")
	service = Service(executable_path="/snap/bin/geckodriver")
	driver = webdriver.Firefox(options=options, service=service)

	# browser = webdriver.Firefox()
	driver.get('https://en.wikipedia.org/wiki/List_of_governors_of_South_Carolina?oldid=937767656')
	image_binary = driver.find_element(By.CLASS_NAME, 'wikitable').screenshot_as_png
	# driver.save_screenshot('screenie.png')
	img = Image.open(io.BytesIO(image_binary))
	img.save("image.png")

def get_latest_oldid_before_date(article_title:str, target_date:str="2020-4-1", lang:str='en'):
	target_date = datetime.datetime.strptime(target_date, "%Y-%m-%d").strftime("%Y%m%d%H%M%S")
	#lang = example["table_webpage_url"].split("://").split(".")[0]
	endpoint = f"https://{lang}.wikipedia.org/w/api.php?redirects=1"

	#article_title = example['table_page_title']

	# Parameters for the API request
	params = {
		"action": "query",
		"format": "json",
		"prop": "revisions",
		"titles": article_title,
		"rvprop": "ids|timestamp",
		"rvlimit": 1,  # Limiting to one revision
		"rvdir": "older",  # Get revisions older than the target date
		"rvstart": target_date
	}

	response = requests.get(endpoint, params=params)
	data = response.json()

	page_id = list(data["query"]["pages"].keys())[0]

	# Extracting the revision ID and timestamp of the latest revision before the target date
	if "revisions" in data["query"]["pages"][page_id]:
		revisions = data["query"]["pages"][page_id]["revisions"]
		latest_revision = revisions[0]
		oldid = latest_revision["revid"]
		return oldid
	else:
		return None

def select_table(example:dict, tables:list):
	"""
	Out of many tables ranks and returns the most similar table to the one in the dataset example
	:param example:
	:param tables:
	:return:
	"""
	cells = []
	for row in example["table"]:
		for col in row:
			cells.append(col['value'])
	reference = ' '.join(cells)
	str_tables = [table.text for table in tables]
	similarities = []
	for string in str_tables:
		similarity_score = 1 - (Levenshtein.distance(reference, string) / max(len(reference), len(string)))
		similarities.append(similarity_score)
	#corpus_bleu(str_tables, reference)
	return tables[np.argmax(similarities)]

def download_table(example: dict, img_dir: str, driver: WebDriver):
	oldid = get_latest_oldid_before_date(example['table_page_title'])
	if oldid is None:
		print(f'{{"error":"oldid", "url":"", "example_id":"{example["example_id"]}"}}')
		return
	revision_url = f"{example['table_webpage_url']}?oldid={oldid}"
	try:
		driver.get(revision_url)
	except:
		print(f'{{"error":"wikitable", "url":"{revision_url}", "example_id":"{example["example_id"]}"}}')
		return
	tables = driver.find_elements(By.CLASS_NAME, 'wikitable')
	if len(tables) == 0:
		print(f'{{"error":"no_table", "url":"{revision_url}", "example_id":"{example["example_id"]}"}}')
		return
	elif len(tables) == 1:
		table_element = tables[0]
	else:
		table_element = select_table(example, tables)

	# TODO: Save HTML and CSS

	# Save image
	img = Image.open(io.BytesIO(table_element.screenshot_as_png))
	img.save(os.path.join(img_dir, f"{example['example_id']}.png"))

def load_selenium_driver():
	options = Options()
	options.add_argument("--headless")
	service = Service(executable_path="/snap/bin/geckodriver")
	return webdriver.Firefox(options=options, service=service)

def download_dataset_tables(dataset_dir: str, mode: str, dataset_variant: str = "totto_data", force_run: bool = False):
	dataset_path = os.path.join(dataset_dir, dataset_variant)
	out_img_dir = os.path.join(dataset_dir, "img", "wikipedia", "raw", mode)

	driver = load_selenium_driver()
	os.makedirs(out_img_dir, exist_ok=True)
	failed = []
	examples = load_dataset_raw(dataset_path, mode, indexed=False)

	for example in examples[0:50]:
		download_table(example, out_img_dir, driver)
	"""
	#num_threads = multiprocessing.cpu_count() - 2
	num_threads = 1
	with multiprocessing.Pool(num_threads) as pool:
		args_iter = zip(examples, repeat(out_img_dir), repeat(driver))
		kwargs_iter = repeat(dict())
		starmap_with_kwargs(pool, download_table, args_iter, kwargs_iter, len(examples))
	"""

def run():
	dataset_dir = "./data/ToTTo/"
	for mode in ["dev"]:#["dev", "train", "test"]:
		download_dataset_tables(dataset_dir, mode)

def tmp():
	search_id = 5444102153248079053
	dataset_dir = "./data/ToTTo/"
	mode = "dev"
	dataset_path = os.path.join(dataset_dir, "totto_data")
	examples = load_dataset_raw(dataset_path, mode, indexed=True)
	example = examples[search_id]
	highlighted_cells = [[1,1],[1,3],[5,1],[5,3]]
	from datasource.totto.baseline_preprocessing import preprocess_utils
	table = example["table"]
	subtable = preprocess_utils.get_highlighted_subtable(table=table, cell_indices=highlighted_cells, with_heuristic_headers=True)
	print(preprocess_utils.linearize_subtable(subtable, example["table_page_title"], example["table_section_title"]))
	#print(preprocess_utils.linearize_full_table(subtable, [], None, None))


if __name__ == '__main__':
	#simple_test()
	#get_latest_oldid_before_date("List of Governors of South Carolina")
	run()
	#tmp()
