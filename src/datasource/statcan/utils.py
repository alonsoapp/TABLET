from pathlib import Path

from datasource.hitab import utils as hitab_utils

DATASET_NAME = "StatCan"
ROOT_PATH = "data/StatCan"
TABLES_PATH = f"{ROOT_PATH}/tables/raw"
TABLE_MANIFEST_PATH = f"{ROOT_PATH}/tables/manifest.jsonl"
IMG_PATH = f"{ROOT_PATH}/tables/img"


def get_path(split: str, variant:str = None, table_manifest_path=TABLE_MANIFEST_PATH):
	variant = variant or "data"
	if variant == "tables":
		return table_manifest_path
	else:
		raise ValueError(f"Currently we don't support loading {DATASET_NAME} directly form its utils. It needs to be done by {hitab_utils.DATASET_NAME}'s utils.")

def get_id_key_name():
	return hitab_utils.get_id_key_name()

def gen_table_manifest(tables_path=TABLES_PATH, table_manifest_path=TABLE_MANIFEST_PATH):
	hitab_utils.gen_table_manifest(tables_path=tables_path, table_manifest_path=table_manifest_path)

def load_table(table_id:str, seed_dataset:str=DATASET_NAME, tables_path=TABLES_PATH):
	return hitab_utils.load_table(table_id=table_id, seed_dataset=seed_dataset, tables_path=tables_path)


def load_table_paths(tables_path= TABLES_PATH):
	return hitab_utils.load_table_paths(tables_path=tables_path)

def load_image_paths(img_path=IMG_PATH):
	return hitab_utils.load_image_paths(img_path=img_path)

def table_to_html(path: str | Path) -> str:
	return hitab_utils.table_to_html(path=path)

def linearize_table(hitab_table_example, linearization:str="markdown", tables_path=TABLES_PATH):
	return hitab_utils.linearize_table(hitab_table_example=hitab_table_example, linearization=linearization, tables_path=tables_path)