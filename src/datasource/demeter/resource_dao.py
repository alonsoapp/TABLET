import fnmatch
import glob
import itertools
import json
import os
import io
import shutil
import warnings

import plyvel
from PIL import Image
from joblib import Parallel, delayed
from tqdm import tqdm
from contextlib import contextmanager, nullcontext

from datasource.demeter.utils import TABLE_VARIANTS
from datasource.utils import load_jsonl, reindex_by, save_jsonl
from tools.image_engine import MAX_IMAGE_PIXELS, detect_img_format, to_png_or_jpg
from tools.paths import OUT, TABLE_DIR, TMP_CONVERSION_REPORT_PATH, RESOURCES_PATH

from selenium.webdriver.common.by import By

from tools.utils import chunks

#DB_DIR = f"./{RESOURCES}/"
DB_DIR = RESOURCES_PATH
DEFAULT_MODE = "file"
DEMETER_IMG_FORMAT = "png"

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS # Raise the pixel limit set a higher ceiling (we are dealing with very large images)
warnings.simplefilter('ignore', Image.DecompressionBombWarning)

@contextmanager
def get_db(db=None, name: str = None, db_dir:str = DB_DIR, db_path:str=None, mode: str = DEFAULT_MODE):
	"""

	:param name:
	:param db:
	:param mode:
	:return:
	"""
	if name is None:
		name = "plyvel" if mode == "db" else "tables"
	db_path = db_path or os.path.join(db_dir, name)
	if db is not None:
		with nullcontext(db) as existing_db:
			yield existing_db
	elif mode == "file":
		yield {"db_path":db_path}
	else:
		os.makedirs(db_path, exist_ok=True)
		db = plyvel.DB(db_path, create_if_missing=True)
		try:
			yield db
		finally:
			db.close()

def migrate_files_to_db(root_dir: str, db_dir: str = DB_DIR, db=None):
	os.makedirs(os.path.dirname(db_dir), exist_ok=True)
	with get_db(db) as active_db:
		for dirpath, _, filenames in os.walk(root_dir):
			if any(os.path.isdir(os.path.join(dirpath, name)) for name in os.listdir(dirpath)):
				# Skip if this is not the deepest level
				continue
			for filename in tqdm(filenames, desc=f"Migrating {os.path.relpath(dirpath, root_dir)}", total=len(filenames)):
				full_path = os.path.join(dirpath, filename)
				try:
					with open(full_path, 'rb') as f:
						content = f.read()
						rel_path = os.path.relpath(str(full_path), str(root_dir))
						active_db.put(rel_path.encode('utf-8'), content)
				except Exception as e:
					print(f"Failed to load {full_path}: {e}")

def convert_image_batch(jobid:int, paths:list, root_dir:str, out_dir:str):
	with open(f"{TMP_CONVERSION_REPORT_PATH}/report_{jobid}.jsonl", 'a') as log_file:
		for in_path in paths:
			try:
				with open(in_path, 'rb') as f:
					table = f.read()
					old_format = detect_img_format(table)
					out_path = os.path.relpath(str(in_path), str(root_dir)).replace(f".{old_format}",f".{DEMETER_IMG_FORMAT}")
					out_path = os.path.join(out_dir, out_path)
					os.makedirs(os.path.dirname(out_path), exist_ok=True)
					to_png_or_jpg(table, out_path=out_path, target="png", png_compress_level=9)
			except Exception as e:
				log_file.write(json.dumps({'demeter_table_id':os.path.basename(in_path).split(".")[0], 'path':in_path}) + "\n")

def convert_all_images(root_dir: str="/media/hdd/Developer/Demeter/resources/tables/img/"):
	out_dir = "./resources/tables/img/"
	DEMETER_IMG_FORMAT = "png"
	num_processes = 7
	files_to_convert = []
	os.makedirs(TMP_CONVERSION_REPORT_PATH, exist_ok=True)
	for dirpath, _, filenames in os.walk(root_dir):
		if any(os.path.isdir(os.path.join(dirpath, name)) for name in os.listdir(dirpath)):
			# Skip if this is not the deepest level
			continue
		for filename in tqdm(filenames, desc=f"Loading {os.path.relpath(dirpath, root_dir)}", total=len(filenames)):
			full_path = os.path.join(dirpath, filename)
			old_format = os.path.basename(full_path.split(".")[-1])
			out_path = os.path.relpath(str(full_path), str(root_dir)).replace(f".{old_format}",f".{DEMETER_IMG_FORMAT}")
			out_path = os.path.join(out_dir, out_path)
			if not os.path.isfile(out_path):
				files_to_convert.append(full_path)
	files_to_convert_batches = list(chunks(files_to_convert, num_processes))
	print(f"Converting {len(files_to_convert)} files...")
	Parallel(n_jobs=num_processes)(delayed(convert_image_batch)(i, paths, root_dir, out_dir) for i, paths in tqdm(enumerate(files_to_convert_batches)))

	# Update conversion_report.jsonl
	report_path = os.path.join(OUT, "conversion_report.jsonl")
	conversion_report = load_jsonl(report_path) if os.path.isfile(report_path) else []
	og_len = len(conversion_report)
	for file_name in glob.glob(rf'{TMP_CONVERSION_REPORT_PATH}/*'):
		conversion_report.extend(load_jsonl(file_name))
	conversion_report = reindex_by(conversion_report, "demeter_table_id", append_duplicates=False)
	conversion_report = list(conversion_report.values())
	if len(conversion_report) > og_len:
		save_jsonl(report_path, conversion_report)

def merge_databases(source_db_path_pattern:str, keep_source:bool=True, target_db=None):
	"""
	Works for both file and db modes
	:param source_db_path_pattern: path where the multiple dbs are e.g: "out/cache/tmp_db_*"
	:param main_db:
	:return:
	"""
	# If target_db is None we merget into default db
	with get_db(db=target_db) as tgt_db:
		# Find all databases matching the pattern
		source_db_paths = glob.glob(source_db_path_pattern)

		for source_path in source_db_paths:
			with get_db(db_path = source_path) as src_db:
				for key in get_all_keys(src_db):
					_add_resource(db=tgt_db, key=key, table=_load_resource(src_db, key))
			if not keep_source:
				shutil.rmtree(source_path)

def get_db_name(key: str = None, example=None):
	if key is None:
		key = get_key(example)
	return os.path.dirname(key).replace("/", "_")

def export_all_keys(out_path:str, db=None):
	CHUNK = 100_000
	with get_db(db) as db, open(out_path, "wb", buffering=1 << 20) as out:
		it = db.iterator(include_value=False)
		for batch in tqdm(iter(lambda: list(itertools.islice(it, CHUNK)), []), total=10_000_000 // CHUNK):
			out.writelines(k + b'\n' for k in batch)

def get_all_keys(db=None):
	keys = []
	with get_db(db) as active_db:
		mode = get_mode(active_db)
		match mode:
			case "db":
				with active_db.iterator(include_value=False) as it:
					for key in it:
						keys.append(key.decode('utf-8'))
			case "file":
				root_dir = active_db["db_path"]
				for dirpath, _, filenames in os.walk(root_dir):
					if any(os.path.isdir(os.path.join(dirpath, name)) for name in os.listdir(dirpath)):
						continue # Skip if this is not the deepest level
					for filename in filenames:
						full_path = os.path.join(dirpath, filename)
						keys.append(os.path.relpath(str(full_path), str(root_dir)))
	return keys

def export_db(out_dir: str, db=None):
	"""
	Exports all files in the db to files under the out_dir
	:param out_dir:
	:return:
	"""
	with get_db(db) as db:
		for key, value in tqdm(db):
			key = key.decode('utf-8')
			out_path = os.path.join(out_dir, key)
			raw_table = _load_resource(db=db, key=key, out_format="raw")
			os.makedirs(os.path.dirname(out_path), exist_ok=True)
			if "html" in key:
				with open(out_path, "w") as f:
					f.write(raw_table.decode('utf-8'))
			elif "img" in key:
				Image.open(io.BytesIO(raw_table)).save(out_path)
			else:
				raise Exception(f"Unsupported resource format: {key}")

def _load_resource(db, key, out_format="raw"):
	"""
	:param db:
	:param key:
	:param out_format: raw = bytes, img = PIL.Image, html = str
	:return:
	"""
	raw_resource = None
	mode = get_mode(db)
	match mode:
		case "file":
			full_path = os.path.join(db["db_path"], key)
			with open(full_path, 'rb') as f:
				raw_resource = f.read()
		case "db":
			raw_resource = db.get(key.encode('utf-8'))
			if raw_resource is None:
				raise FileNotFoundError(f"Resource '{key}' not found in DB")
	match out_format:
		case "img":
			return Image.open(io.BytesIO(raw_resource))
		case "html":
			return raw_resource.decode('utf-8')
		case _:
			return raw_resource

def _add_resource(db, key, table, table_type: str = None, override_existing:bool=True, png_compress_level=9) -> str:
	mode = get_mode(db)
	table_type = table_type if table_type is not None else get_table_type_from_key(key)
	if table_type == "img" and isinstance(table, (str, bytes)) and detect_img_format(table) != DEMETER_IMG_FORMAT:
		table = to_png_or_jpg(bytes(table), target=DEMETER_IMG_FORMAT, png_compress_level=png_compress_level)
	match mode:
		case "file":
			out_path = os.path.join(db["db_path"], key)
			if not override_existing and os.path.isfile(out_path):
				return key
			os.makedirs(os.path.dirname(out_path), exist_ok=True)
			if table_type == "img":
				if isinstance(table, (str, bytes)):
					table = Image.open(io.BytesIO(table))
				table.save(out_path)
			elif table_type == "html":
				with open(out_path, "w", encoding='utf-8') as f:
					f.write(str(table))
		case "db":
			if not override_existing and db.get(key) is not None:
				return key
			if isinstance(table, str):
				table = table.encode('utf-8')
			db.put(key.encode('utf-8'), table)
	return key

def _delete_resource(db, key):
	mode = get_mode(db)
	match mode:
		case "file":
			full_path = os.path.join(db["db_path"], key)
			if os.path.isfile(full_path):
				os.remove(full_path)
		case "db":
			db.delete(key.encode('utf-8'))

def table_path(example:dict=None, demeter_id:str=None, demeter_table_id:str=None, seed_dataset:str=None, task:str=None, variant:str="raw", table_type:str= "img", split:str=None, root_path:str=TABLE_DIR):
	"""
	Get the path of a given table in a certain format (based on type)
	:param demeter_id: to avoid collisions, variant ids are composed of "{demeter_table_id}_{demeter_id}" required for non-raw variants
	:param demeter_table_id:
	:param seed_dataset:
	:param task: when requesting a table in a variant for a dataset that doesn't contain this variant we need to know when to default to raw
	:param variant: raw | highlighted
	:param table_type: img | html
	:return: default "out/img/raw"
	:param split:
	"""
	match table_type:
		case "html":
			root_path = os.path.join(root_path, "html")
			suffix = "html"
		case _:
			root_path = os.path.join(root_path, "img")
			suffix = DEMETER_IMG_FORMAT

	if example is not None:
		demeter_id = example["demeter_id"]
		demeter_table_id=example["demeter_table_id"]
		task=example["task"]
		seed_dataset=example["seed_dataset"]

	if demeter_table_id is None:
		# We don't want the path from a specific table but a directory
		return os.path.join(root_path, variant) if seed_dataset is None else os.path.join(root_path, variant, seed_dataset)

	if variant != "raw" and demeter_id is None and task is None:
		raise Exception("To retrieve a non-raw variant of a table you need to provide the demeter_id and task of the example")
	elif variant != "raw" and variant in TABLE_VARIANTS[task.lower()]:
		table_id = f"{demeter_table_id}_{demeter_id}"
		variant_dir = variant if variant in TABLE_VARIANTS[task.lower()] else "raw" # inst_variant.lower() is temporary until we regenerate FeTaQA
		return os.path.join(root_path, variant_dir, seed_dataset, task, split, f"{table_id}.{suffix}")
	else:
		table_id = demeter_table_id
		variant_dir = "raw"
		return os.path.join(root_path, variant_dir, seed_dataset, f"{table_id}.{suffix}")

def get_mode(db):
	return "db" if isinstance(db, plyvel.DB) else "file"

def get_id_from_key(key:str, img_format:str=DEMETER_IMG_FORMAT):
	return key.split('/')[-1].replace(f'.{img_format}', '')

def get_table_type_from_key(key:str):
	extension = key.split(".")[-1]
	if extension == "html":
		return "html"
	else:
		return "img"

def get_key(example:dict=None, demeter_id:str=None, demeter_table_id:str=None, seed_dataset:str=None, task:str=None, variant:str="raw", table_type:str= "img", split:str=None, db=None, tab_key:str=None) -> str | list:
	"""
	Can return the key for a given table or, if * was used at some point, all the keys matching that pattern
	:return:
	"""
	tab_key = tab_key or table_path(example=example, demeter_id=demeter_id, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset, task=task, variant=variant, table_type=table_type, split=split, root_path="")
	if "*" in tab_key:
		with get_db(db=db) as active_db:
			mode = get_mode(active_db)
			if mode == "db":
				prefix, suffix = tab_key.split("*")
				prefix = prefix.encode('utf-8')
				suffix = suffix.encode('utf-8')
				matching_keys = []

				# Iterate over all keys with the given prefix
				for key, _ in active_db.iterator(prefix=prefix):
					if key.endswith(suffix):
						matching_keys.append(key.decode('utf-8'))
				return matching_keys
			else:
				return [os.path.relpath(k, active_db["db_path"]) for k in glob.glob(os.path.join(active_db["db_path"], tab_key))]
	else:
		return tab_key

def table_exists(key:str=None, example:dict=None, demeter_id:str=None, demeter_table_id:str=None, seed_dataset:str=None, task:str=None, variant:str="raw", table_type:str= "img", split:str=None, db=None):
	with get_db(db) as active_db:
		mode = get_mode(active_db)
		if mode == "file":
			path = os.path.join(active_db["db_path"], key) if key is not None else table_path(example=example, demeter_id=demeter_id, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset, task=task, variant=variant, table_type=table_type, split=split, root_path=active_db["db_path"])
			return os.path.isfile(path)
		try:
			table = get_table(key=key, example=example, demeter_id=demeter_id, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset, task=task, variant=variant, table_type=table_type, split=split, db=active_db)
			return table is not None
		except:
			return False

def get_table(key:str=None, example:dict=None, demeter_id:str=None, demeter_table_id:str=None, seed_dataset:str=None, task:str=None, variant:str="raw", table_type:str= "img", split:str=None, db=None, out_format="raw"):
	if key is None:
		key = get_key(example=example, demeter_id=demeter_id, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset, task=task, variant=variant, table_type=table_type, split=split)
	with get_db(db=db) as active_db:
		if isinstance(key, list):
			return [_load_resource(active_db, k, out_format=out_format) for k in key]
		else:
			return _load_resource(active_db, key, out_format=out_format)

def add_table(table, example:dict=None, demeter_id:str=None, demeter_table_id:str=None, seed_dataset:str=None, task:str=None, variant:str="raw", table_type:str= "img", split:str=None, db=None, override_existing:bool=True):
	key = get_key(example=example, demeter_id=demeter_id, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset, task=task, variant=variant, table_type=table_type, split=split)
	with get_db(db=db) as active_db:
		return _add_resource(db=active_db, key=key, table=table, table_type=table_type, override_existing=override_existing)

def delete_table(example:dict=None, demeter_id:str=None, demeter_table_id:str=None, seed_dataset:str=None, task:str=None, variant:str="raw", table_type:str= "img", split:str=None, db=None):
	key = get_key(example=example, demeter_id=demeter_id, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset, task=task, variant=variant, table_type=table_type, split=split)
	with get_db(db=db) as active_db:
		_delete_resource(db=active_db, key=key)


# Example usage
if __name__ == "__main__":
	#migrate_files_to_db("./resources/")
	#export_db("resources/test")
	#migrate_files_to_db("./sync_resources/tables/")
	#export_db("resources/test")
	#migrate_files_to_db("./resources/tables/")
	convert_all_images()
	#test()


