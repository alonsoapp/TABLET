import os
from typing import Optional

from datasource.utils import save_jsonl, load_json, load_jsonl, reindex_by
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
from datasource.tabmwp import utils as tabmwp_utils
from datasource.infotabs import utils as infotabs_utils
from datasource.wikibio import utils as wikibio_utils
from datasource.statcan import utils as statcan_utils
from datasource.tablet_bench import utils as tabletbench_utils
from datasource.nsf import utils as nsf_utils
from tqdm import tqdm

def load_dataset(dataset_name: str, split: Optional[str], variant: Optional[str]=None, flavour: Optional[str]=None, indexed: bool = False, append_duplicates: bool = True):
	"""
	:param dataset_name:
	:param split:
	:param variant:
	:param flavour: Only for Demeter, used for exported flavours like [MMTab_mixed | MMTab_wiki | MMTab_wiki-aligned | MMTab_mixed-aligned | Balanced-original | Unbalanced-original | Balanced-mix | Unbalanced-mix]
	:param indexed:
	:param append_duplicates:
	:return:
	"""
	if dataset_name == totto_utils.DATASET_NAME:
		path = totto_utils.get_path(split, variant="id_fixed")
		id_key_name = totto_utils.get_id_key_name()
		if not os.path.isfile(path):
			dataset = totto_utils.fix_duplicate_ids(split=split)
			save_jsonl(path, dataset)
	elif dataset_name == tabins_utils.DATASET_NAME:
		path = tabins_utils.get_path(split, variant)
		id_key_name = None
	elif dataset_name == turl_utils.DATASET_NAME:
		path = turl_utils.get_path(split, variant, mode="fixed")
		id_key_name = turl_utils.get_id_key_name(variant)
		if not os.path.isfile(path):
			turl_utils.fix_dataset(split, variant)
	elif dataset_name == hitab_utils.DATASET_NAME:
		path = hitab_utils.get_path(split, variant)
		id_key_name = hitab_utils.get_id_key_name()
		if variant == "tables" and not os.path.isfile(path):
			hitab_utils.gen_table_manifest()
	elif dataset_name == statcan_utils.DATASET_NAME:
		path = statcan_utils.get_path(split, variant)
		id_key_name = statcan_utils.get_id_key_name()
		if not os.path.isfile(path):
			statcan_utils.gen_table_manifest()
	elif dataset_name == nsf_utils.DATASET_NAME:
		path = nsf_utils.get_path(split, variant)
		id_key_name = nsf_utils.get_id_key_name()
		if not os.path.isfile(path):
			nsf_utils.gen_table_manifest()
	elif dataset_name == fetaqa_utils.DATASET_NAME:
		path = fetaqa_utils.get_path(split, variant)
		id_key_name = fetaqa_utils.get_id_key_name()
	elif dataset_name == tabfact_utils.DATASET_NAME:
		path = tabfact_utils.get_path(split, variant)
		id_key_name = None
	elif dataset_name == docstruct_utils.DATASET_NAME:
		path = docstruct_utils.get_path(split=split, variant=variant, mode="simplified")
		id_key_name = None
		if not os.path.isfile(path):
			dataset = docstruct_utils.simplify(split=split, variant=variant)
			save_jsonl(path, dataset)
			return dataset
	elif dataset_name == wikitq_utils.DATASET_NAME:
		path = wikitq_utils.get_path(split=split, variant=variant)
		wikitq_dataset = wikitq_utils.load_dataset(path)
		if indexed:
			wikitq_dataset = reindex_by(wikitq_dataset, "context", append_duplicates=append_duplicates)
		return wikitq_dataset
	elif dataset_name == pubtabnet_utils.DATASET_NAME:
		path = pubtabnet_utils.get_path(split=split, variant=variant)
		id_key_name = pubtabnet_utils.get_id_key_name(variant)
		if not os.path.isfile(path):
			dataset = pubtabnet_utils.split_dataset(split=split)
			return dataset
	elif dataset_name == demeter_utils.DATASET_NAME:
		path = demeter_utils.get_path(split=split, variant=variant, flavour=flavour)
		id_key_name = demeter_utils.get_id_key_name()
	elif dataset_name == hybridqa_utils.DATASET_NAME:
		path = hybridqa_utils.get_path(split, variant)
		id_key_name = hybridqa_utils.get_id_key_name(variant)
	elif dataset_name == mmtab_utils.DATASET_NAME:
		path = mmtab_utils.get_path(split)
		id_key_name = mmtab_utils.get_id_key_name()
	elif dataset_name == tatqa_utils.DATASET_NAME:
		path = tatqa_utils.get_path(split, variant)
		id_key_name = tatqa_utils.get_id_key_name() # only for tables. TAT-QA has the table uid deep in two levels [{"table":{"uid"
		if variant == "tables" and not os.path.isfile(path):
			tatqa = load_json(tatqa_utils.get_path(split))
			table_tatqa = reindex_by(tatqa, key_factory_fn=lambda a:a['table']['uid'], append_duplicates=False)
			for k, value in table_tatqa.items():
				value[id_key_name] = k
			save_jsonl(path, list(table_tatqa.values()))
	elif dataset_name == tabmwp_utils.DATASET_NAME:
		path = tabmwp_utils.get_path(split, variant)
		id_key_name = None  # tabmwp comes already indexed
	elif dataset_name == infotabs_utils.DATASET_NAME:
		# Remove this when we have the test set
		path = infotabs_utils.get_path(split=split)
		id_key_name = infotabs_utils.get_id_key_name()
		if not os.path.isfile(path):
			if split == "test":
				# Test is special. It has three test files alpha1, 2, and 3 that we merge into one jsonl
				dataset = []
				for i in range(3):
					dataset.extend(infotabs_utils.tsv_to_json(path.replace("_all", f"_alpha{i+1}")))
			else:
				dataset = infotabs_utils.tsv_to_json(path)
			save_jsonl(path, dataset)
	elif dataset_name == wikibio_utils.DATASET_NAME:
		path = wikibio_utils.get_path(split, variant=variant)
		id_key_name = wikibio_utils.get_id_key_name()
		if not os.path.isfile(path):
			dataset = wikibio_utils.build_merged_dataset(split=split)
			save_jsonl(path, dataset)
	elif dataset_name == tabletbench_utils.DATASET_NAME:
		path = tabletbench_utils.get_path(split, variant)
		id_key_name = tabletbench_utils.get_id_key_name()
	else:
		raise Exception(f"Dataset '{dataset_name}' not supported.")
	file_ext = path.split(".")[-1]
	desc = f"Loading {dataset_name} : {split}{f' : {variant}' if variant is not None else ''}"
	if file_ext == "json":
		return load_json(path, indexed=indexed, id_key_name=id_key_name, append_duplicates=append_duplicates)
	elif file_ext == "jsonl":
		return load_jsonl(path, indexed=indexed, append_duplicates=append_duplicates, id_key_name=id_key_name, desc=desc)
	else:
		raise Exception(f"File extension '{file_ext}' not supported. Only json or jsonl")

def load_and_linearize_datasets(dataset_utils_list, splits, linearization:str="markdown"):
	"""
	Loads and linearizes datasets from multiple sources.
	# Usage Example:
	load_and_linearize_datasets([turl_utils, totto_utils, wikitq_utils], ["train", "dev", "test"])

	Args:
		dataset_utils_list: A list of dataset_utils modules
		splits: A list of dataset splits to process.
		linearization: markdown | html

	Returns:
		 A dictionary of datasets, where keys are dataset names and
		 values are dictionaries of indexed, linearized examples.
	"""

	datasets = {}
	for dataset_utils in dataset_utils_list:
		datasets[dataset_utils.DATASET_NAME] = {}
		variant = "tables" if dataset_utils.DATASET_NAME in [turl_utils.DATASET_NAME, statcan_utils.DATASET_NAME, nsf_utils.DATASET_NAME, hitab_utils.DATASET_NAME, tatqa_utils.DATASET_NAME, pubtabnet_utils.DATASET_NAME] else None
		for split in splits:
			dataset = load_dataset(dataset_utils.DATASET_NAME, split, indexed=True, append_duplicates=False, variant=variant)
			dataset = {str(k):v for k, v in dataset.items()}
			for key, example in tqdm(dataset.items(), desc=f"Linearizing {dataset_utils.DATASET_NAME} tables"):
				dataset[key] = dataset_utils.linearize_table(example, linearization=linearization)
			datasets[dataset_utils.DATASET_NAME] |= dataset

	return datasets

def datasets_utils_factory(dataset_name:str):
	if dataset_name == totto_utils.DATASET_NAME:
		return totto_utils
	elif dataset_name == tabins_utils.DATASET_NAME:
		return tabins_utils
	elif dataset_name == turl_utils.DATASET_NAME:
		return turl_utils
	elif dataset_name == hitab_utils.DATASET_NAME:
		return hitab_utils
	elif dataset_name == fetaqa_utils.DATASET_NAME:
		return fetaqa_utils
	elif dataset_name == docstruct_utils.DATASET_NAME:
		return docstruct_utils
	elif dataset_name == wikitq_utils.DATASET_NAME:
		return wikitq_utils
	elif dataset_name == pubtabnet_utils.DATASET_NAME:
		return pubtabnet_utils
	elif dataset_name == demeter_utils.DATASET_NAME:
		return demeter_utils
	elif dataset_name == hybridqa_utils.DATASET_NAME:
		return hybridqa_utils
	elif dataset_name == mmtab_utils.DATASET_NAME:
		return mmtab_utils
	elif dataset_name == tatqa_utils.DATASET_NAME:
		return tatqa_utils
	elif dataset_name == infotabs_utils.DATASET_NAME:
		return infotabs_utils
	elif dataset_name == wikibio_utils.DATASET_NAME:
		return wikibio_utils
	elif dataset_name == tabmwp_utils.DATASET_NAME:
		return tabmwp_utils
	elif dataset_name == nsf_utils.DATASET_NAME:
		return nsf_utils
	elif dataset_name == statcan_utils.DATASET_NAME:
		return statcan_utils
	else:
		raise Exception(f"Dataset '{dataset_name}' not supported.")