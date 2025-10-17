from datasource.qtsumm.utils import load_dataset as load_qtsumm_dataset
from datasource.totto.utils import load_dataset_raw as load_totto_dataset

def find_example(example, totto_datasets, mode):
	non_priority_splits = [split for split in ["dev", "text", "train"] if split != mode]
	splits = [mode] + non_priority_splits
	for split in splits:
		for totto_example in totto_datasets[split]:
			#TODO: this needs to be finished
			#if totto_example['']
			pass


def run():
	dataset_folder = "./data/QTSumm/qtsumm_data"
	# Load datasets
	qtsumm_datasets, totto_datasets = {}, {}
	for mode in ["dev", "text", "train"]:
		qtsumm_datasets[mode] = load_qtsumm_dataset(dataset_folder, mode=mode)
		totto_datasets[mode] = load_totto_dataset(dataset_folder, mode=mode)
	for mode, example in qtsumm_datasets.items():

		print(example)


if __name__ == '__main__':
	run()