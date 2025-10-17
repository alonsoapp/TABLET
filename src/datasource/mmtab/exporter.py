# Equalize MMtab test to Demeter
#MMTab test for datastes overlapping ours, remove the 30% of examples in our datasets that don't have tables.
#Trace their examples to ours
import os
import glob
import shutil

from datasource.utils import save_jsonl, load_jsonl, reindex_by
from datasource.dataset_loader import load_dataset
from datasource.demeter import utils as demeter_utils

def len_analysis(mmtab_test, demeter_test):
	for task, mmtab_task in demeter_utils.MMTAB_OVERLAP["test"].items():
		mmtab_len = sum([len(mmtab_test[a]) for a in mmtab_task])
		if mmtab_len != len(demeter_test[task]):
			print(f'{task} dem: {len(demeter_test[task])} - mmtab: {mmtab_len}')
		else:
			print(f"{task} equal")

def run(analyze_len:bool = False, add_all_dem_datasets_in_stage:list = None):
	add_all_dem_datasets_in_stage = [] if add_all_dem_datasets_in_stage is None else add_all_dem_datasets_in_stage
	img_folder = "out/img/"
	existing_tables = set()
	for dataset_name in os.listdir(img_folder):
		existing_tables.update(set([file_name.split('/')[-1].replace('.png', '') for file_name in
									glob.glob(fr'{img_folder}{dataset_name}/*.png')]))

	demeter_test = {task:load_dataset(demeter_utils.DATASET_NAME, "test", task) for task in demeter_utils.FILE_NAMES["test"].keys()}
	mmtab_test = reindex_by(load_jsonl("data/MMTab/MMTab-eval_test_data_49K_llava_jsonl_format.jsonl"), "category", append_duplicates=True)
	# TableInstruct doesn't use ToTTo test for eval
	demeter_test["totto"] = load_dataset(demeter_utils.DATASET_NAME, "dev", "totto")

	if analyze_len:
		len_analysis(mmtab_test, demeter_test)

	filtered_mmtab_test = []
	for task, mmtab_task in demeter_utils.MMTAB_OVERLAP["test"].items():
		idx_mmtab = reindex_by(mmtab_test[mmtab_task[0]], "question_id", key_process_fn=lambda a:a.split("_")[-1], append_duplicates=False)
		if task == "totto":
			# In MMTab ToTTo works with index
			key_process_fn = lambda a:a[demeter_utils.SEED_DATASET_NAMES[task]].split(":")[-1]
		else:
			key_process_fn = lambda a:str(a[demeter_utils.SEED_DATASET_NAMES[task]])
		idx_demeter = reindex_by(demeter_test[task], "src_example_ids", key_process_fn=key_process_fn, append_duplicates=False)
		for src_key, mmtab_example in idx_mmtab.items():
			if src_key in idx_demeter and idx_demeter[src_key]["demeter_table_id"] in existing_tables:
				dem_example = idx_demeter[src_key]
				mmtab_example["demeter_id"] = dem_example["demeter_id"]
				mmtab_example["demeter_table_id"] = dem_example["demeter_table_id"]
				mmtab_example["seed_dataset"] = dem_example["seed_dataset"]
				mmtab_example["task"] = dem_example["task"]
				filtered_mmtab_test.append(mmtab_example)

	# Add datasets in demeter that are not in MMTab
	for stage in add_all_dem_datasets_in_stage:
		tasks_to_include = demeter_utils.TASKS[stage] - set(demeter_utils.MMTAB_OVERLAP["test"].keys())
		for task in tasks_to_include:
			for dem_example in demeter_test[task]:
				if dem_example["demeter_table_id"] in existing_tables:
					mmtab_example = {
						"question_id":dem_example["demeter_id"],
						"image":f"{dem_example['demeter_table_id']}.png",
						"text":dem_example["input"],
						"category":dem_example["task"],
						"demeter_id": dem_example["demeter_id"],
						"demeter_table_id": dem_example["demeter_table_id"],
						"seed_dataset": dem_example["seed_dataset"],
						"task": dem_example["task"]
					}
					# Copy demeter image to MMTab folder
					out_path = f"data/MMTab/all_test_image_dem/{mmtab_example['image']}"
					if not os.path.isfile(out_path):
						in_img_path = f"out/img/{dem_example['seed_dataset']}/"
						in_path = os.path.join(in_img_path, f"{dem_example['demeter_table_id']}.png")
						shutil.copy(in_path, out_path)
					filtered_mmtab_test.append(mmtab_example)

	save_jsonl("data/MMTab/MMTab-eval_test_data_49K_llava_jsonl_format_demeter.jsonl", filtered_mmtab_test)

if __name__ == '__main__':
	run(analyze_len=False, add_all_dem_datasets_in_stage=["stage2"])