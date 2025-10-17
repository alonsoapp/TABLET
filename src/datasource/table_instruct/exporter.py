# Equalize MMtab test to Demeter
#MMTab test for datastes overlapping ours, remove the 30% of examples in our datasets that don't have tables.
#Trace their examples to ours
import json
import os
import glob
import pathlib
import shutil

from datasource.utils import reindex_by
from datasource.dataset_loader import load_dataset
from datasource.demeter import utils as demeter_utils
from datasource.table_instruct import utils as tabins_utils
from datasource.infotabs import utils as infotabs_utils
from datasource.tatqa import utils as tatqa_utils
from datasource.tabmwp import utils as tabmwp_utils
from datasource.tabfact import utils as tabfact_utils
from datasource.totto import utils as totto_utils

def len_analysis(mmtab_test, demeter_test):
	for task, mmtab_task in demeter_utils.MMTAB_OVERLAP["test"].items():
		mmtab_len = sum([len(mmtab_test[a]) for a in mmtab_task])
		if mmtab_len != len(demeter_test[task]):
			print(f'{task} dem: {len(demeter_test[task])} - mmtab: {mmtab_len}')
		else:
			print(f"{task} equal")

def run(analyze_len:bool = False, for_stage:str = "all"):
	img_folder = "out/img/"
	existing_tables = set()
	for dataset_name in os.listdir(img_folder):
		existing_tables.update(set([file_name.split('/')[-1].replace('.png', '') for file_name in
									glob.glob(fr'{img_folder}{dataset_name}/*.png')]))

	demeter_test = {task:load_dataset(demeter_utils.DATASET_NAME, "test", task) for task in demeter_utils.FILE_NAMES["test"].keys()}
	tabins_test = {task:load_dataset(tabins_utils.DATASET_NAME, "test", task) for task in tabins_utils.FILE_NAMES["test"].keys()}
	# TableInstruct doesn't use ToTTo test for eval
	demeter_test["totto"] = load_dataset(demeter_utils.DATASET_NAME, "dev", "totto")

	if analyze_len:
		len_analysis(tabins_test, demeter_test)

	common_tasks_in_stage = set(demeter_test.keys()).intersection(demeter_utils.TASKS[for_stage])
	#left_tasks_in_stage = set(set(demeter_test.keys()) - set(tabins_test.keys())).intersection(demeter_utils.TASKS["stage2"])
	# We know that in this case the datasets left are InfoTabs, TABMWP, and TAT_QA to do it faster we load them by hand to have access to their tables
	left_datasets = {
		infotabs_utils.DATASET_NAME: infotabs_utils.load_all_tables(indexed=True, linearization="tabins"),
		# MMTab test set is actually TAT-QA dev set, it would be beneficial to turn tatqa_dataset_test_gold.json (now that it has been released) into our test set and move MMTab "test" set to dev
		# Commented to avoid old dependenciedss this code is not useful anymore tatqa_utils.DATASET_NAME: {table_id:tatqa_utils.linearize_table(ex[0]["table"]["table"]) for table_id, ex in reindex_by(load_dataset(tatqa_utils.DATASET_NAME, "dev"), key_factory_fn=lambda a : a["table"]["uid"]).items()},
		tabmwp_utils.DATASET_NAME: {key:f"| {str(val['table']).replace(chr(10), ' | [SEP] | ')} |" for key, val in load_dataset(tabmwp_utils.DATASET_NAME, "test", indexed=True, append_duplicates=False).items()},
		tabfact_utils.DATASET_NAME: tabfact_utils.load_all_tables(indexed=True, linearization="simple"),
	}
	filtered_tabins_datasets = {}
	for task in common_tasks_in_stage:
		filtered_tabins_datasets[task] = []
		for dem_example in demeter_test[task]:
			if dem_example["demeter_table_id"] not in existing_tables:
				continue
			if task in tabins_test and 'TableInstruct' in dem_example['src_example_ids']:
				tabins_example = tabins_test[task][dem_example['src_example_ids'][tabins_utils.DATASET_NAME]]
			elif task == "totto":
				# '7591376404217043192:test:4139'
				tabins_example = tabins_test[task][int(dem_example['src_example_ids'][totto_utils.DATASET_NAME].split(":")[-1])]
			else:
				lin_table = left_datasets[dem_example["seed_dataset"]][dem_example['seed_table_id']]
				tabins_example = {
					"instruction": f"{dem_example['input']}",
					"input": f"[TAB] {lin_table}", # Linearized table
					"question": f"{dem_example['input']}",
					"output": dem_example["output"],
					"input_seg": f"[TAB] {lin_table}"
				}
			tabins_example["demeter_id"] = dem_example["demeter_id"]
			tabins_example["demeter_table_id"] = dem_example["demeter_table_id"]
			tabins_example["dataset_name"] = dem_example["seed_dataset"]
			tabins_example["task"] = dem_example["task"]
			filtered_tabins_datasets[task].append(tabins_example)

	out_path = os.path.join(tabins_utils.ROOT_PATH, "eval_filter_dem")
	pathlib.Path(out_path).mkdir(parents=True, exist_ok=True)
	for task, dataset in filtered_tabins_datasets.items():
		file_name = os.path.basename(tabins_utils.FILE_NAMES["test"][task]) if task in tabins_utils.FILE_NAMES["test"] else demeter_utils.FILE_NAMES["test"][task]
		with open(os.path.join(out_path, file_name), 'w') as file:
			json.dump(dataset, file, indent=4)

if __name__ == '__main__':
	run(analyze_len=False, for_stage="stage2")