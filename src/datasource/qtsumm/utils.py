import json
import os

from datasource.utils import load_jsonl
DATASET_NAME = "QTSumm"
FILE_NAMES = {
	"qtsumm_data":{"train": "qtsumm_train.json", "dev": "qtsumm_dev.json",
				  "test": "qtsumm_test.json"},
}

def load_dataset(dataset_dir, mode, indexed=False):
	dataset_path = os.path.join(dataset_dir, FILE_NAMES["qtsumm_data"][mode])
	with open(dataset_path) as f:
		dataset = json.load(f)
	if not indexed:
		return dataset

	d = {}
	for example in dataset:
		d[example["example_id"]] = example
	return d