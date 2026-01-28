import json
import os
from typing import Optional, Tuple, Dict, List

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

from datasource.dataset_loader import load_dataset as _load_dataset
from datasource.demeter.resource_dao import get_db, get_table
from selenium.webdriver.firefox.webdriver import WebDriver
from tools.image_engine import render_html_selenium
from tools.image_engine import load_selenium_driver as _load_selenium_driver
from tools.visual_complexity_analysis import compute_table_complexity_score


def load_dataset(dataset_name: str, split: Optional[str], variant: Optional[str]=None) -> List:
	"""
	:param dataset_name: ToTTo | TableInstruct | TURL | HiTab | StatCan | NSF | FeTaQA | TabFact | DocStruct4M | WikiTableQuestions | PubTabNet | Demeter | HybridQA | MMTab | TAT-QA | TABMWP | InfoTabs | WikiBIO
	:param split: train | dev | test
	:param variant: variant of dataset, for TABLET datasets this is the task and for others see demeter_utils.TASK_TO_SEED_VARIANT for the equivalences
	:return:
	"""
	return _load_dataset(dataset_name=dataset_name, split=split, variant=variant)

def load_selenium_driver() -> WebDriver:
	"""
	Easily loads a Selenium driver that can be reused for multi table rendering. Note that you need to specify the executable_path in an env variable "GECKODRIVER_PATH" (typically '/snap/bin/geckodriver' or '~/.conda/envs/TABLET/bin/geckodriver')
	:return:
	"""
	return _load_selenium_driver()

def render_table(html_table_path:str=None, html_table_str:str=None, save_file_path:str=None, driver:WebDriver = None, wikipedia_style:bool=True) -> bytes:
	"""
	Renders an HTML table by providing a path to the file or the HTML itself as a string.
	:param html_table_path: path to HTML file
	:param html_table_str: HTML in string format
	:param save_file_path: if not None, the image will be saved as a png file in this path
	:param driver: if not None, selenium will use this driver to render the HTML. It also avoids reinstantiating a new Selenium client at each rendering and reuse the one given. If None it will use the Selenium executable (see Service(executable_path=os.environ.get("GECKODRIVER_PATH")) in Selenium documentation) specified at the environment variable "GECKODRIVER_PATH" (typically "/snap/bin/geckodriver" or "~/.conda/envs/TABLET/bin/geckodriver"). You can also use the load_selenium_driver() function to easily get the default driver once the env variable is specified.
	:param wikipedia_style: renders the table with the original wikipedia style and intra-images
	:return:
	"""
	if html_table_path is None and html_table_str is None:
		raise ValueError("You must provide either a path to the html or the html itself encoded as str")
	if driver is None and os.environ.get("GECKODRIVER_PATH") is None:
		raise ValueError("No GECKODRIVER_PATH env variable found. You need to install Selenium and export the installation path (typically '/snap/bin/geckodriver' or '~/.conda/envs/TABLET/bin/geckodriver')")
	#render_html_selenium(html_table: str, enrich: bool = True, driver:WebDriver = None, out_path:str = None, safe:bool = True)
	if html_table_str is None:
		html_table_str = get_table(key=html_table_path, out_format="html")
	return render_html_selenium(html_table_str, enrich=wikipedia_style, driver=driver, out_path=save_file_path, safe=False)

def get_original_example(example, src_dataset_name:str=None, idx_dataset:dict=None) -> Tuple[Dict, Dict]:
	"""
	Given a TABLET example, returns the original associated example from the source dataset.
	WARNING: this is extremely slow if the source dataset is not provided, this function
	will return a full loaded version of this source dataset at each iteration for convenience so it can be reused in a
	for loop
	:param example: TABLET example
	:param src_dataset_name: if a TABLET example has multiple sources, this allows disambiguation
	:param idx_dataset: indexed source dataset (it is returned on the first query (slow) and allows faster queries when
	provided in future executions of the function)
	:return: example from original dataset, idx_dataset for future (and faster) queries
	"""
	src_dataset_name = src_dataset_name or list(example["src_example_ids"].keys())[0]
	example_id = example["src_example_ids"][src_dataset_name]
	if idx_dataset is None:
		dataset = _load_dataset(dataset_name=src_dataset_name, split=example["split"], variant=demeter_utils.TASK_TO_SEED_VARIANT.get(example["task"], None))
		idx_dataset = {}
		for i, org_example in enumerate(dataset):
			match src_dataset_name:
				case docstruct4m_utils.DATASET_NAME:
					subsamples = docstruct4m_utils.divide_into_subsamples(org_example)
					for j, subsample in enumerate(subsamples):
						src_id = f"{subsample['orig_idx']}_{j}" if len(subsamples) > 1 else subsample['orig_idx']
						idx_dataset[src_id] = subsample
				case pubtabnet_utils.DATASET_NAME:
					src_id = f"{org_example['orig_idx']}_{org_example['imgid']}"
					idx_dataset[src_id] = org_example
				case hitab_utils.DATASET_NAME:
					src_id = org_example["id"]
					idx_dataset[src_id] = org_example
				case fetaqa_utils.DATASET_NAME:
					src_id = org_example["feta_id"]
					idx_dataset[src_id] = org_example
				case turl_utils.DATASET_NAME:
					src_id = org_example["example_id"]
					idx_dataset[src_id] = org_example
				case wikibio_utils.DATASET_NAME:
					src_id = org_example["example_id"]
					idx_dataset[src_id] = org_example
				case tabfact_utils.DATASET_NAME:
					src_id = org_example[0]
					idx_dataset[src_id] = org_example
				case hybridqa_utils.DATASET_NAME:
					src_id = org_example["question_id"]
					idx_dataset[src_id] = org_example
				case wikitq_utils.DATASET_NAME:
					src_id = org_example["id"]
					idx_dataset[src_id] = org_example
				case tatqa_utils.DATASET_NAME:
					for question in org_example["questions"]:
						src_id = question["uid"]
						org_example["selected_question"] = question
						idx_dataset[src_id] = org_example
				case tabmwp_utils.DATASET_NAME:
					src_id = org_example["id"]
					idx_dataset[src_id] = org_example
				case infotabs_utils.DATASET_NAME:
					src_id = str(i)
					idx_dataset[src_id] = org_example
				case totto_utils.DATASET_NAME:
					src_id = org_example["example_id"]
					idx_dataset[src_id] = org_example
				case mmtab_utils.DATASET_NAME:
					id_key = "item_id" if example["split"] == "test" else "id"
					src_id = org_example[id_key]
					if "conversations" in org_example and len(org_example["conversations"]) > 2:
						for subexample_idx, conversation_round in enumerate([org_example["conversations"][i:i + 2] for i in range(0, len(org_example["conversations"]), 2)]):
							sub_src_id = f"{src_id}_{subexample_idx}"
							org_example['selected_conversation'] = subexample_idx
							idx_dataset[sub_src_id] = org_example
					else:
						idx_dataset[src_id] = org_example
	return idx_dataset[example_id], idx_dataset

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
	Transform metadata indexes (found in the released examples of TABLET) into values
	:param example: TABLET dataset example
	:return:
	"""
	ex_metadata = example["metadata"]
	if isinstance(ex_metadata, str):
		ex_metadata = json.loads(ex_metadata)
	return _get_metadata(ex_metadata, example)

def table_complexity_score(html_string:str, img_path:str) -> Dict:
	"""
	Compute the table complexity score for the given table (both lossless HTML and image must be provided)

	Intuition behind the 'complexity_score'
	0 = Simple, regular matrix-like table (black/white, minimal styling, grid structure)
	1 = Complex, barely resembles a table (many colors, images, irregular structure)

	Args:
		html_string: HTML string of the table
		img_path: Path to table image

	Returns:
		dict: Full Visual Complexity Score including individual component scores
	"""
	return compute_table_complexity_score(html_string, img_path)

# Tests
def test_get_original_example():
	for split in demeter_utils.FILE_NAMES.keys():
		for task in demeter_utils.FILE_NAMES[split].keys():
			dataset_path = demeter_utils.get_path(split, task, "TABLET-dev")
			with open(dataset_path, "r", encoding="utf-8") as fin:
				org_dataset = None
				for line in fin:
					example = json.loads(line)
					org_ex, org_dataset = get_original_example(example)
					assert org_ex is not None
					break

def _test_metadata_loop(metadata):
	for k, v in metadata.items():
		if isinstance(v, list):
			for item in v:
				if isinstance(item, str):
					assert item != ""
				elif isinstance(item, dict):
					_test_metadata_loop(item)
				else:
					raise Exception()
		elif isinstance(v, dict):
			_test_metadata_loop(v)
		elif isinstance(v, str):
			assert v != ""
		else:
			raise Exception()

def test_get_metadata():
	for split in ["train"]:#demeter_utils.FILE_NAMES.keys():
		for task in demeter_utils.FILE_NAMES[split].keys():
			dataset_path = demeter_utils.get_path(split, task, "TABLET-Medium")
			with open(dataset_path, "r", encoding="utf-8") as fin:
				for line in fin:
					example = json.loads(line)
					example["metadata"] = json.dumps(example["metadata"], ensure_ascii=False)
					metadata = get_metadata(example)
					#_test_metadata_loop(metadata)
					break

def test_render_table():
	driver = load_selenium_driver()
	for split in ["train"]:#demeter_utils.FILE_NAMES.keys():
		for task in demeter_utils.FILE_NAMES[split].keys():
			dataset_path = demeter_utils.get_path(split, task, "TABLET-Medium")
			with open(dataset_path, "r", encoding="utf-8") as fin:
				for line in fin:
					example = json.loads(line)
					render_table(html_table_path=os.path.join("/media/hdd/Developer/Demeter/resources/tables", example["table_html_path"]), save_file_path=f"./out/test_image_render/{os.path.basename(example['table_html_path']).replace('html', 'png')}", driver=driver)
					break

if __name__ == '__main__':
	#test_get_original_example()
	#test_get_metadata()
	test_render_table()