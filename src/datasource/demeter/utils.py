import json
import os
import random

from datasource.demeter.templates.template_factory import generate_random_template
from datasource.utils import reindex_by
from datasource.turl import utils as turl_utils
from datasource.tabfact import utils as tabfact_utils
from datasource.totto import utils as totto_utils
from datasource.wikitq import utils as wikitq_utils
from datasource.hybridqa import utils as hybridqa_utils
from datasource.table_instruct import utils as tabinst_utils
from datasource.docstruct4m import utils as docstruct4m_utils
from datasource.hitab import utils as hitab_utils
from datasource.fetaqa import utils as fetaqa_utils
from datasource.nsf import utils as nsf_utils
from datasource.statcan import utils as statcan_utils
from datasource.pubtabnet import utils as pubtabnet_utils
from datasource.mmtab import utils as mmtab_utils
from datasource.tabmwp import utils as tabmwp_utils
from datasource.tatqa import utils as tatqa_utils
from datasource.infotabs import utils as infotabs_utils
from datasource.wikibio import utils as wikibio_utils
from tools.paths import *
from tools.utils import find_index

DATASET_NAME = "Demeter"
ROOT_PATH = "data/Demeter"
EXPORTS_DIR = os.path.join(ROOT_PATH, "exports")

FILE_NAMES = {
	"train": {
		"col_type": "col_type_train.jsonl",
		"ent_link": "ent_link_train.jsonl",
		"rel_extraction": "rel_extraction_train.jsonl",
		"fetaqa": "fetaqa_train.jsonl",
		"hitab": "hitab_train.jsonl",
		"tabfact": "tabfact_train.jsonl",
		"struct_aware_parse": "struct_aware_parse_train.jsonl",
		"tat-qa":"tatqa_train.jsonl",
		"tabmwp":"tabmwp_train.jsonl",
		"infotabs":"infotabs_train.jsonl",
		"totto":"totto_train.jsonl",
		"hybridqa":"hybridqa_train.jsonl",
		"wikitq": "wikitq_train.jsonl",
		"wikibio": "wikibio_train.jsonl",
		"table_size_detection":"table_size_detection_train.jsonl",
		"table_cell_location": "table_cell_location_train.jsonl",
		"row_column_extraction": "row_column_extraction_train.jsonl",
		"merged_cell_detection": "merged_cell_detection_train.jsonl",
		"table_cell_extraction": "table_cell_extraction_train.jsonl",
		"table_recognition": "table_recognition_train.jsonl",
		"table_instruction": "table_instruction_train.jsonl",
	},
	"dev": {
		"col_type": "col_type_dev.jsonl",
		"ent_link": "ent_link_dev.jsonl",
		"rel_extraction": "rel_extraction_dev.jsonl",
		"fetaqa": "fetaqa_dev.jsonl",
		"hitab": "hitab_dev.jsonl",
		"tabfact": "tabfact_dev.jsonl",
		"hybridqa": "hybridqa_dev.jsonl",
		"totto": "totto_dev.jsonl",
		"wikitq": "wikitq_dev.jsonl",
		"struct_aware_parse": "struct_aware_parse_dev.jsonl", # Not DocStruct4M nor PubTabMed have test sets. The test set is dev
		"tat-qa": "tatqa_dev.jsonl",
		"tabmwp": "tabmwp_dev.jsonl",
		"infotabs":"infotabs_dev.jsonl",
		"wikibio": "wikibio_dev.jsonl",
		#"table_size_detection": "table_size_detection_dev.jsonl",
		#"table_cell_location": "table_cell_location_dev.jsonl",
		#"row_column_extraction": "row_column_extraction_dev.jsonl",
		#"merged_cell_detection": "merged_cell_detection_dev.jsonl",
		#"table_cell_extraction": "table_cell_extraction_dev.jsonl",
		#"table_recognition": "table_recognition_dev.jsonl",
		#"table_instruction": "table_instruction_dev.jsonl",
	},
	"test": {
		"col_type": "col_type_test.jsonl",
		"ent_link": "ent_link_test.jsonl",
		"rel_extraction": "rel_extraction_test.jsonl",
		"fetaqa": "fetaqa_test.jsonl",
		"hitab": "hitab_test.jsonl",
		"tabfact": "tabfact_test.jsonl",
		"hybridqa": "hybridqa_test.jsonl",
		"totto": "totto_test.jsonl",
		"wikitq": "wikitq_test.jsonl",
		"struct_aware_parse": "struct_aware_parse_test.jsonl",
		"tat-qa": "tatqa_test.jsonl",
		"tabmwp": "tabmwp_test.jsonl",
		"infotabs":"infotabs_test.jsonl",
		"wikibio": "wikibio_test.jsonl",
		"table_size_detection": "table_size_detection_test.jsonl",
		"table_cell_location": "table_cell_location_test.jsonl",
		"row_column_extraction": "row_column_extraction_test.jsonl",
		"merged_cell_detection": "merged_cell_detection_test.jsonl",
		"table_cell_extraction": "table_cell_extraction_test.jsonl",
		"table_recognition": "table_recognition_test.jsonl",
		#"table_instruction": "table_instruction_test.jsonl",
		# TODO DELETE THESE (uncomment them when launching a process that uses these files in exports. Clunky, I know, but not much time left)
		#"rotowire": "rotowire_test.jsonl",
		#"tabmcq": "tabmcq_test.jsonl",
		#"ait-qa": "ait-qa_test.jsonl",
		#"pubhealthtab": "pubhealthtab_test.jsonl",
	}
}

TASKS = {
	"all": {"col_type", "ent_link", "rel_extraction", "struct_aware_parse", "fetaqa", "hitab", "tabfact", "tat-qa",
			"tabmwp", "infotabs", "totto", "hybridqa", "wikitq", "wikibio", "table_size_detection",
			"table_cell_location", "row_column_extraction", "merged_cell_detection", "table_cell_extraction",
			"table_recognition", "table_instruction",},
	"stage1": {"col_type", "ent_link", "rel_extraction", "struct_aware_parse"},
	"stage2": {"fetaqa", "hitab", "tabfact", "tat-qa", "tabmwp", "infotabs", "totto", "hybridqa", "wikitq", "wikibio"},
	"mmtab": {"table_size_detection", "table_cell_location", "row_column_extraction", "merged_cell_detection",
			  "table_cell_extraction", "table_recognition", "table_instruction"}
}

TABLE_VARIANTS = {
	"col_type": ["highlighted"],
	"rel_extraction": ["highlighted"],
	"ent_link": ["highlighted"],
	"totto": ["highlighted"],
	"fetaqa": ["highlighted"],
	"hitab": [],
	"tabfact": [],
	"struct_aware_parse": [],
	"tat-qa": [],
	"tabmwp": [],
	"infotabs": [],
	"hybridqa": [],
	"wikitq": [],
	"wikibio": [],
}

ALL_SEED_DATASETS = [
	turl_utils.DATASET_NAME,
	totto_utils.DATASET_NAME,
	tabfact_utils.DATASET_NAME,
	wikitq_utils.DATASET_NAME,
	hybridqa_utils.DATASET_NAME,
	nsf_utils.DATASET_NAME,
	statcan_utils.DATASET_NAME,
	pubtabnet_utils.DATASET_NAME,
	tabmwp_utils.DATASET_NAME,
	tatqa_utils.DATASET_NAME,
	infotabs_utils.DATASET_NAME,
	wikibio_utils.DATASET_NAME
]

TASK_TO_SRC = {
	"col_type": turl_utils.DATASET_NAME,
	"ent_link": turl_utils.DATASET_NAME,
	"rel_extraction": turl_utils.DATASET_NAME,
	"totto": totto_utils.DATASET_NAME,
	"fetaqa": fetaqa_utils.DATASET_NAME,
	"hitab": hitab_utils.DATASET_NAME,
	"tabfact": tabfact_utils.DATASET_NAME,
	"struct_aware_parse": None,
	"tat-qa": tatqa_utils.DATASET_NAME,
	"tabmwp": tabmwp_utils.DATASET_NAME,
	"infotabs": infotabs_utils.DATASET_NAME,
	"hybridqa": hybridqa_utils.DATASET_NAME, # Added without testing consequence on create_table_variants
	"wikitq": wikitq_utils.DATASET_NAME,
	"wikibio": wikibio_utils.DATASET_NAME,
}

SRC_TO_TASK = {v:k for k,v in TASK_TO_SRC.items()}

INSTRUCT_DATASETS_TO_GEN = {
	turl_utils.DATASET_NAME: {
		#DATASET_NAME: ["col_type", "ent_link", "rel_extraction"]
	},
	totto_utils.DATASET_NAME: {
		#DATASET_NAME: ["totto", "hitab", "fetaqa"]
	},
	tabfact_utils.DATASET_NAME: {
		#DATASET_NAME: ["tabfact"],
		#docstruct4m_utils.DATASET_NAME: ["struct_aware_parse"] # No time to replicate their literalization process
	},
	wikitq_utils.DATASET_NAME: {
		#DATASET_NAME: ["wikitq"]
		#docstruct4m_utils.DATASET_NAME: ["struct_aware_parse"] # No time to replicate their literalization process
	},
	pubtabnet_utils.DATASET_NAME: {
		docstruct4m_utils.DATASET_NAME: ["struct_aware_parse"]
	},
	hybridqa_utils.DATASET_NAME: {
		#DATASET_NAME: ["hybridqa"]
	},
	tabmwp_utils.DATASET_NAME: {
		#mmtab_utils.DATASET_NAME: ["table_numerical_reasoning"] # We are only focusing wikipedia datasets
		#DATASET_NAME: ["tabmwp"]
	},
	tatqa_utils.DATASET_NAME: {
		#mmtab_utils.DATASET_NAME: ["table_numerical_reasoning"] # We are only focusing wikipedia datasets
		#DATASET_NAME: ["tat-qa"]
	},
	infotabs_utils.DATASET_NAME: {
		#DATASET_NAME: ["infotabs"]
	},
	statcan_utils.DATASET_NAME: {
	},
	nsf_utils.DATASET_NAME: {
	},
	wikibio_utils.DATASET_NAME: {
		#DATASET_NAME: ["wikibio"]
	}
}

TASK_TO_SEED_VARIANT = {
	"totto": "id_fixed",
	"col_type": "table_col_type",
	"ent_link": "table_entity_linking",
	"rel_extraction": "table_rel_extraction",
	"fetaqa": "data",
	"hitab": "data",
	"tabfact": None,
	"hybridqa": "preprocessed_data",
	"wikitq": None,
	"struct_aware_parse": "struct_aware_parse",
	"infotabs": None,
	"wikibio": None,
	"tat-qa": None,
	"tabmwp": None
}

ORIGINAL_EXAMPLE_COUNT = {
	"train": {
		"col_type": 628254, # 397098,
		"ent_link": 1264217, #197607,
		"rel_extraction": 62954,
		"fetaqa": 7326,
		"hitab": 7417,
		"tabfact": 92283,
		"struct_aware_parse": 412705,
		#"table_numerical_reasoning":36665,
		"tabmwp": 30745,
		"tat-qa": 5920,
		"infotabs":16538,
		"totto":120761,
		"hybridqa":48200,
		"wikitq": 14152,
		"wikibio": 582659,
	},
	"dev": {
		"col_type": 13391, # we store the unwrapped number. Originally 4844
		"ent_link": 76720, #3636,
		"rel_extraction": 2175, #1560
		"fetaqa": 1001,
		"hitab": 1671,
		"tabfact": 12792,
		"struct_aware_parse": 0,
		"hybridqa": 2686,
		"totto": 7700,
		"wikitq": 3537,
		"infotabs":1800,
		"wikibio": 72831,
	},
	"test": {
		"col_type": 13025, #4764,
		"ent_link": 225777, #7291,
		"rel_extraction": 2072, #1467
		"fetaqa": 2003,
		"hitab": 1584,
		"tabfact": 12779,
		"hybridqa": 3463,
		"totto": 7700,
		"wikitq": 4344,
		"struct_aware_parse": 1959,
		#"table_numerical_reasoning":8458,
		"tabmwp": 30745,
		"tat-qa": 5920,
		"infotabs":5400,
		"wikibio": 72831,
	}
}

MMTAB_TASK_EQUIVALENCES = {
	'TSR': "table_size_detection", # They call it TSR in train and TSD in test
	'TSD': "table_size_detection",
	'TCR': "table_cell_location", # They call it TCR in train and TSD in test
	'TCL': "table_cell_location",
	'RCE': "row_column_extraction",
	'MCD': "merged_cell_detection",
	'TCE': "table_cell_extraction",
	'table_recognition': "table_recognition",
	'table_instructV': "table_instruction",
	'TABMWP': "tabmwp",
	'WTQ': "wikitq",
	'FeTaQA': "fetaqa",
	'HiTab': "hitab",
	'TAT-QA': "tat-qa",
	'TabFact': "tabfact",
	'InfoTabs': "infotabs",
	'ToTTo': "totto",
	'WikiBIO': "wikibio",
	'Rotowire': None,
	'OOD': None, #"out_of_domain",
	'TabMCQ': None,
	'AIT-QA': None,
	'PubHealthTab': None,
}

MMTAB_OVERLAP = {
	# TODO: this needs to be rethought after the pivot
	"test": {
		"fetaqa": ["FeTaQA_for_TQA"],
		"hitab": ["HiTab_for_TQA"],
		#"tabfact": ["TabFact_for_TFV"], # skipped our examples are untraceable and too much misalignment with MMTab
		#"totto": ["ToTTo_for_T2T"], # MMTab uses test but we use dev so we don't consider their test set on ToTTo and we treat it as if it was a non existen dataset
		"wikitq": ["WTQ_for_TQA"],
		#"table_numerical_reasoning":["TABMWP_for_TR", "TAT-QA_for_TQA"], # Skipped MMTab uses dialog and we don't
		"infotabs":["InfoTabs_for_TFV"]
	}
}

MMTAB_SEED_DATASETS = {
	"WikiBIO":wikibio_utils.DATASET_NAME,
	"ToTTo": totto_utils.DATASET_NAME,
	"WTQ": wikitq_utils.DATASET_NAME,
	"TABMWP": tabmwp_utils.DATASET_NAME,
	"HiTab": hitab_utils.DATASET_NAME,
	"TabFact": tabfact_utils.DATASET_NAME,
	"TAT-QA": tatqa_utils.DATASET_NAME,
	"FeTaQA": fetaqa_utils.DATASET_NAME,
	"InfoTabs": infotabs_utils.DATASET_NAME,
	"Rotowire": None, # We don't add it to demeter because its famous low quality
	'TabMCQ': None, #
	'AIT-QA': None,
	'PubHealthTab': None,
}

TEMPLATES = {
	"totto": {
		#"instruction": "This is a highlighted cell description task. The goal is to generate a descriptive sentence based on the highlighted cells in the table.",
		#"input_seg": "The Wikipedia page is about {table_page_title}. The Wikipedia section title is '{table_section_title}'.",
		#"question": "Please generate a descriptive sentence based on the cells highlighted in the table.",
		"output": "{gold_sentence}",
		"start_phrases" : [
			"In this task, you are given a Wikipedia table about",
			"Using the table regarding",
			"Analyzing the Wikipedia table about",
			"Considering the table titled",
			"Given a Wikipedia table titled",
			"Examine the following Wikipedia table, which is titled",
			"Here's a Wikipedia table under the title",
			"Watch the Wikipedia table image about",
			"This picture shows a Wikipedia table about",
			"Presented is a Wikipedia table named",
			"This image shows a Wikipedia table regarding",
			"Help me finish a table-to-text task. You need to produce a one-sentence description of the highlighted table cells according to the provided table and its related information. Table title:",
		],
		"section_phrases": [
			"with a section titled '{table_section_title}'.",
			"with its section titled '{table_section_title}'.",
			"and its section is titled '{table_section_title}'.",
			"extracted from a section titled '{table_section_title}'.",
			"under a section heading '{table_section_title}'.",
		],
		"action_phrases": [
			"Please write a one-sentence description about these highlighted cells.",
			"Compose a one-sentence description of the data emphasized in the highlighted table cells.",
			"Produce a one-sentence description about highlighted table cells.",
			"Construct a one-sentence summary of the highlighted cells.",
			"Formulate a sentence describing the highlighted cells' content.",
			"Succinctly describe the highlighted cells' contents in one sentence.",
			"Generate a one-sentence summary of these cells.",
			"Distill the information of the highlighted cells into one well-crafted sentence.",
			"Craft a sentence that describes the highlighted cells.",
			"Create a single sentence that summarizes the highlighted table cells.",
			"Offer a one-sentence summary that encapsulates the information in the highlighted cells.",
		]
	},
	"fetaqa": {
		#"instruction": "This is a free-form table question answering task. The goal is to answer the given question with a natural sentence using information from the table.",
		#"input_seg": "The Wikipedia page title of this table is '{table_page_title}'. The Wikipedia section title of this table is '{table_section_title}'.",
		#"question": "Now answer the following question based on the table information: {question}",
		"output": "{gold_answer}",
		"start_phrases": [
			"Considering the information presented in the table on",
			"Look at",
			"Consult the table labeled",
			"Refer to this table image from the",
			"Based on the",
			"The image shows a table titled",
			"Using the",
			"Answer the question based on this wikipedia table.",
			"This picture shows a table about",
			"Please inspect the",
			"Watch this picture of a table named",
			"Analyze the table called",
		],
		"connector_phrases": ["regarding", "relating to", "about", "concerning", "associated with"],
		"section_phrases": ["section of the Wikipedia page", "section titled", "section"],
		"question_intro_phrases_cap": [
			"Answer the following question:",
			"What is your answer to the following question:",
			"What is your answer:",
			"Answer this question:",
			"Question:",
		],
		"question_intro_phrases_low": [
			"and give your answer to:",
			"and respond to:",
			"to answer:",
			"respond to:",
		]
	},
	"hitab": {
		"instruction": "This is a table question answering task. The goal is to answer the given question as concisely as possible using information from the table. The information in the table may follow a hierarchical structure. Format your answer as follows: <ANSWER>. If the answer involves multiple items, separate them with commas, like this: <ITEM 1>, <ITEM 2>.",
		"input_seg": "The table caption is '{table_caption}'.",
		"question": "Now answer the following question based on the table information: {question}",
		"output": "{gold_answer}"
	},
	"col_type": {
		"instruction": "This is a column type annotation task. The goal is to choose the correct types for a highlighted column of the table from the given candidates. The Wikipedia page, section, and table caption (if available) provide important information for selecting the correct column types.",
		"input_seg": "The Wikipedia page title is '{table_page_title}'. The Wikipedia section is about {table_section_title}.",
		"question": "The column type candidates are: {type_candidates}. What are the correct column types for the highlighted column?", # The original prompt (above) was too verbose and exceeded the max_length in our models
		"output": "{output_entities}"
	},
	"ent_link": {
		"instruction": "This is an entity linking task. The goal is to link the selected entity in the table to its corresponding referent entity in a list of candidates. You will be given a list of candidate referent entities, each consisting of an entity name, a description, and a type. Please choose the one that corresponds to the entity in the table. Note that the contextual table information, as well as the Wikipedia page, section, and table caption (if available), provides important clues for selecting the correct referent entity.",
		"input_seg": "The Wikipedia page is about {table_page_title}. The Wikipedia section title is '{table_section_title}'.",
		"question": "The referent entity candidates are: {entity_candidates}. What is the correct referent entity for the highlighted entity in the table?",
		"output": "{gold_entity}"
	},
	"rel_extraction": {
		"instruction": "This is a relation extraction task. The goal is to choose the correct relation between two highlighted columns of the table from the given candidates. The values of these columns, along with the Wikipedia page, section, and table caption (if available), provides important information for selecting the correct relation type.",
		"input_seg": "The Wikipedia page is about {table_page_title}. The Wikipedia section is about {table_section_title}.",
		"question": "The relation type candidates are: {relation_candidates}. What are the correct relation types for the two selected columns?",
		"output": "{gold_relations}"
	},
	"hybridqa": {
		"instruction": "This is a hybrid question answering task. The goal of this task is to answer the question given tables and passages.",
		"input_seg": "",
		"question": "The passage may also provide related context. You can refer to both the passages and the table when you answer the question. passages: {passages} The question: {question}",
		"output": "{answer}"
	},
	"tabfact": {
		"instruction": "This is a table fact verification task. The goal of this task is to distinguish whether the given statement is entailed or refuted by the given table.",
		"input_seg": "The table caption is about {table_title}.",
		"question": "The statement is:  <{statement}>. Is it entailed or refuted by the table above?",
		"output": "{answer}" # entailed | refuted
	},
	"wikitq": {
		"instruction": "This is a table QA task. The goal of this task is to answer the question given the table.",
		"input_seg": "",
		"question": "{question}",
		"output": "{output}"
	},
	"wikibio": {
		"start_phrases": [
			"Based on the Wikipedia infobox table regarding",
			"Using the data in the table on",
			"Utilizing the information from the Wikipedia infobox table about",
			"From the details in the Wikipedia infobox about",
			"Given the fact table in this image, which details information about",
			"Considering the infobox table for",
			"This picture contains basic information of",
			"Provided with a table regarding",
			"Task: write a biograph based on the table information. Table title:",
			"In this task, you are required to generate a biography for",
			"Use the data from the Wikipedia infobox on",
			"Analyze the Wikipedia infobox for",
			"Looking at the fact table in the image, which pertains to",
		],
		"action_phrases": [
			"write a concise biography to introduce this person.",
			"generate a biography for this person.",
			"compose a biography for this individual.",
			"construct a biography for him/her.",
			"produce a biography for this person.",
			"draft a biography that captures the key aspects of this person.",
			"write a short text to introduce this person.",
			"craft a biography that encapsulates this person's information.",
			"synthesize a biography that captures the essence of his/her life.",
			"create a succinct biography for this person.",
			"write an introduction for this person.",
		]
	},
	"tat-qa": {
		"instructions": ["This is a hybrid question answering task. Answer the question using the information provided in the given table and text, and format your answer in the following JSON format: {\"answer\": [ANSWER/S], \"scale\": \"SCALE\"}. The scale represents the unit or context of the answer value(s). If a scale does not apply to the given answer, leave it empty (e.g., \"\"). \nText:\n"],
		"questions": ["Answer this question: {question}\n"],
		"derivations": ["{derivation}, therefore "],
		"outputs": ["{output}"]
	},
	"tabmwp": {
		"instructions": ["Problem:\n{question}"],
		"units": ["(Unit: {unit})\n"],
		"instructions_2": ["Solve the above problem based on the table titled '{table_title}'. "],
		"instructions_3": ["Write down the steps and provide a concluding answer in a JSON structure, using the format {\"answer\": \"<YOUR ANSWER>\"}."],
		"output": ["{cot} Therefore {output}"]
	},
	"infotabs": {
		"instruct": [
			"With the table provided, ascertain whether the {word_claim} is '{word_entailed}' or '{word_contradiction}' by the table, or if inconclusive, categorize it as '{word_neutral}'.",
			"Using the given table, determine if the {word_claim} is '{word_entailed}' or '{word_contradiction}'. If the table does not provide sufficient information, the answer should be '{word_neutral}'.",
			"Use the given table image to evaluate if the {word_claim} is '{word_entailed}' or '{word_contradiction}' by the table, or if the {word_claim} may or may not be true, classify it as '{word_neutral}'.",
			"Refer to the table to decide if the following {word_claim} is '{word_entailed}', '{word_contradiction}' by the given table, or if unclear, regard it as '{word_neutral}'.",
			# There are even more variations but this will do for now
		],
		"question": [
			'Format your final answer as a JSON, using the structure {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
			'Output the final answer as JSON in the format {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
			'Present the final answer in a JSON format {{"answer": "<YOUR ANSWER>"}} like {{"answer": "entailed"}}.\n{hypothesis}',
			'Provide the final answer in the JSON structure, using the format {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
			'Return the result as JSON in the format {{"answer": "<YOUR ANSWER>"}}, e.g., {{"answer": "deputed"}}.\n{hypothesis}',
			'Show your final answer in the JSON format {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
			'The final result should be presented in the JSON format of {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
			'Your final answer should be in the JSON structure, formatted as {{"answer": "<YOUR ANSWER>"}}.\n{hypothesis}',
		],
		"output": {
			"E": [
				'According to the table, the provided {word_claim} is true. Therefore, the final answer is {{"answer": "{word_entailed}"}}.',
				'Based on the table information, the given {word_claim} is true. Thus, the answer is {{"answer": "{word_entailed}"}}.',
				'The provided table confirms the given {word_claim}. Thus, the answer is {{"answer": "{word_entailed}"}}.',
				'Using the table as reference, the table confirms the {word_claim}. So, the final answer is {{"answer": "{word_entailed}"}}.',
			],
			"N": [
				'According to the table, the {word_claim} may or may not be true. So, the answer is {{"answer": "{word_neutral}"}}.',
				'Based on the table information, we can not determine whether the claim is true or false. Thus, the answer is {{"answer": "{word_neutral}"}}.',
			],
			"C": [
				'According to the given table, the {word_claim} is false. So, the final answer: {{"answer": "{word_contradiction}"}}.',
				'According to the table, the provided {word_claim} is opposed by the table. Therefore, the final answer is {{"answer": "{word_contradiction}"}}.',
				'Based on the evidence in the table, the {word_claim} is not true. Thus, the final answer is {{"answer": "{word_contradiction}"}}.',
				'Based on the table information, the given {word_claim} is opposed by the table. Thus, the answer is {{"answer": "{word_contradiction}"}}.',
				'Using the table as reference, the {word_claim} is false. Thus, the final answer is {{"answer": "{word_contradiction}"}}.',
			],
		},
		"word_claim": ['claim', 'hypothesis', 'sentence', 'statement'],
		"word_entailed" : ['affirmed', 'confirmed', 'entailed', 'substantiated', 'supported', 'upheld'],
		"word_neutral" : ['not enough evidence', 'neutral', 'not sure', 'not enough information'],
		"word_contradiction" : ['challenged', 'contradicted', 'disproved', 'refuted', 'disputed', 'opposed'],
	}
}

TAB_TOKEN = "<|image|>"

def get_path(split: str, variant, flavour:str=None, export_dir:str=None):
	if export_dir is None:
		export_dir = EXPORTS_DIR
	if flavour is None:
		return os.path.join(ROOT_PATH, FILE_NAMES[split][variant])
	else:
		return os.path.join(export_dir, flavour, FILE_NAMES[split][variant])


def get_id_key_name():
	return "demeter_id"

def generate_examples(man_example, task:str, seed_dataset, split):
	# Given the table id of the seed dataset, and the task, generates all instruct examples possible from the original dataset
	# This is a generic function implemented in all instruct_dataset_utils that, given a seed_table_id (of a table)
	# - gets all examples in the seed_dataset using that table
	# - for each example generates an instruction (input, output) in the style of the ins_variant
	# - also returns the dataset that was loaded so it doesn't have to load it again
	if isinstance(seed_dataset, list):
		# Select index key of the seed_table_id
		index_key = None
		if task == fetaqa_utils.DATASET_NAME.lower(): #man_example['seed_dataset'] == turl_utils.DATASET_NAME or man_example['seed_dataset'] == tabfact_utils.DATASET_NAME:
			index_key = "feta_id"
		elif task == totto_utils.DATASET_NAME.lower():
			index_key = "example_id"
		elif task == hitab_utils.DATASET_NAME.lower():
			index_key = "id"
		seed_dataset = reindex_by(seed_dataset, index_key)
	instruct_examples = []
	if man_example['seed_table_id'] not in seed_dataset:
		# This table wasn't mentioned in this split or variant
		return instruct_examples, seed_dataset
	for i, seed_example in enumerate(seed_dataset[man_example['seed_table_id']]):
		if task == "totto":
			i_template, o_template = generate_random_template(task=task, include_no_section=seed_example['table_section_title'])
			input_str = i_template.format(table_page_title=seed_example['table_page_title'],
										table_section_title=seed_example['table_section_title'])
			output_str = o_template.format(answer=json.dumps(seed_example['sentence_annotations'][0]['final_sentence'], ensure_ascii=False)) if 'sentence_annotations' in seed_example else None
			metadata = {
				'table_page_title': {'idx':find_index(input_str, seed_example['table_page_title']), 'in':'input'},
				'table_section_title': {'idx':find_index(input_str, seed_example['table_section_title']), 'in':'input'},
				'final_sentence': {'idx':find_index(output_str, json.dumps(seed_example['sentence_annotations'][0]['final_sentence'], ensure_ascii=False)), 'in':'output'} if 'sentence_annotations' in seed_example else None
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": seed_example['example_id'], "table_variant":"highlighted", "metadata": metadata})
		elif task == 'fetaqa':
			i_template, o_template = generate_random_template(task=task, include_no_section=seed_example['table_section_title'])
			input_str = i_template.format(table_page_title=seed_example['table_page_title'],
										table_section_title=seed_example['table_section_title'],
										question=seed_example['question'])

			output_str = o_template.format(answer=json.dumps(seed_example["answer"], ensure_ascii=False))
			metadata = {
				'table_page_title': {'idx': find_index(input_str, seed_example['table_page_title']), 'in': 'input'},
				'table_section_title': {'idx': find_index(input_str, seed_example['table_section_title']), 'in': 'input'},
				'question': {'idx': find_index(input_str, seed_example['question']), 'in': 'input'},
				'answer': {'idx': find_index(output_str, json.dumps(seed_example["answer"], ensure_ascii=False)), 'in': 'output'}
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": seed_example['feta_id'], "table_variant":"highlighted", "metadata": metadata})
		elif task == 'hitab':
			i_template, o_template = generate_random_template(task=task)
			input_str = i_template.format(table_title=man_example["table_title"],
										question=seed_example["question"].capitalize())
			output_str = o_template.format(answer=json.dumps([str(e) for e in seed_example['answer']], ensure_ascii=False))
			metadata = {
				'table_title': {'idx': find_index(input_str, man_example['table_title']), 'in': 'input'},
				'question': {'idx': find_index(input_str, seed_example["question"].capitalize()), 'in': 'input'},
				'answer': {'idx': [find_index(output_str, str(e)) for e in seed_example['answer']], 'in': 'output'},
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": seed_example['id'], "table_variant":"raw", "metadata": metadata})
		elif task == 'col_type':
			from datasource.turl.constants import COL_TYPE_CANDIDATES
			col_type_candidates = COL_TYPE_CANDIDATES
			random.shuffle(col_type_candidates)
			str_col_type_candidates = ", ".join(col_type_candidates)
			# When adding metadata, don't forget to add highlighted cells

			i_template, o_template = generate_random_template(task=task, include_no_section=seed_example["section_title"])
			input_str = i_template.format(table_page_title=seed_example["page_title"],
										table_section_title=seed_example["section_title"],
										type_candidates=str_col_type_candidates)


			output_str = o_template.format(answer=json.dumps(seed_example["col_types"], ensure_ascii=False))
			metadata = {
				'page_title': {'idx': find_index(input_str, seed_example["page_title"]), 'in': 'input'},
				'section_title': {'idx': find_index(input_str, seed_example["section_title"]), 'in': 'input'},
				'col_type_candidates': {'idx': [find_index(input_str, e) for e in col_type_candidates], 'in': 'input'},
				'col_types': {'idx': [find_index(output_str, e) for e in seed_example["col_types"]], 'in': 'output'},
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": seed_example["example_id"], "table_variant":"highlighted", "metadata": metadata})
		elif task == 'ent_link':
			entity_candidates_idx = seed_example["candidates_for_cell_to_query"]
			# Cut down candidates to a maximum of 100, otherwise it can lead to a very large sequence length (mean 5400 tk, sd 7519 max 106703 tk)
			entity_candidates_idx.remove(seed_example["gold_entity"])  # pop selected_entity_idx
			random.shuffle(entity_candidates_idx)
			entity_candidates_idx = entity_candidates_idx[:99]
			entity_candidates_idx.append(seed_example["gold_entity"])
			random.shuffle(entity_candidates_idx)
			entity_candidates = [build_ent_link_kb_entity(seed_example, idx) for idx in entity_candidates_idx]

			i_template, o_template = generate_random_template(task=task, include_no_section=seed_example["section_title"])
			input_str = i_template.format(table_page_title=seed_example["page_title"],
										table_section_title=seed_example["section_title"],
										entity_candidates=", ".join(entity_candidates))

			gold_entity = build_ent_link_kb_entity(seed_example, seed_example["gold_entity"])
			output_str = o_template.format(answer=json.dumps(gold_entity, ensure_ascii=False))
			metadata = {
				'page_title': {'idx': find_index(input_str, seed_example["page_title"]), 'in': 'input'},
				'section_title': {'idx': find_index(input_str, seed_example["section_title"]), 'in': 'input'},
				'entity_candidates': {'idx': [find_index(input_str, e) for e in entity_candidates], 'in': 'input'},
				'gold_entity': {'idx': find_index(output_str, json.dumps(gold_entity, ensure_ascii=False)), 'in': 'output'},
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": seed_example["example_id"], "table_variant":"highlighted", "metadata": metadata})
		elif task == 'rel_extraction':
			from datasource.turl.constants import COL_RELATION_CANDIDATES
			rel_type_candidates = COL_RELATION_CANDIDATES
			random.shuffle(rel_type_candidates)
			relation_candidates = ", ".join(rel_type_candidates)

			i_template, o_template = generate_random_template(task=task, include_no_section=seed_example["section_title"])
			input_str = i_template.format(table_page_title=seed_example["page_title"],
										table_section_title=seed_example["section_title"],
										relation_candidates=relation_candidates)

			output_str = o_template.format(answer=json.dumps(seed_example["relations"], ensure_ascii=False))
			metadata = {
				'page_title': {'idx': find_index(input_str, seed_example["page_title"]), 'in': 'input'},
				'section_title': {'idx': find_index(input_str, seed_example["section_title"]), 'in': 'input'},
				'relation_candidates': {'idx': [find_index(input_str, e) for e in rel_type_candidates], 'in': 'input'},
				'relations': {'idx': [find_index(output_str, json.dumps(e, ensure_ascii=False)) for e in seed_example["relations"]], 'in': 'output'},
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": seed_example["example_id"], "table_variant":"highlighted", "metadata": metadata})
		elif task == "hybridqa":
			#passages = seed_example['context'].replace("Title : ","") if 'context' in seed_example else ''
			context:dict = hybridqa_utils.load_context(seed_example['table_id'])
			linearized_context = "\n".join(list(context.values()))

			i_template, o_template = generate_random_template(task=task, include_passages=len(context)>0)
			input_str = i_template.format(passages=linearized_context, question=seed_example['question'])

			output_str = o_template.format(answer=json.dumps(seed_example["answer-text"], ensure_ascii=False)) if "answer-text" in seed_example else None
			metadata = {
				'passages': {k: {'idx': find_index(input_str, v), 'in': 'input'} for k, v in context.items()},
				'question': {'idx': find_index(input_str, seed_example['question']), 'in': 'input'},
				'answer-text': {'idx': find_index(output_str, json.dumps(seed_example["answer-text"], ensure_ascii=False)), 'in': 'output'} if "answer-text" in seed_example else None,
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": seed_example["question_id"], "table_variant":"raw", "metadata": metadata})
		elif task == 'wikibio':
			i_template, o_template = generate_random_template(task=task)
			input_str = i_template.format(table_title=seed_example['title'])

			output_str = o_template.format(answer=json.dumps(seed_example['sent'], ensure_ascii=False))
			metadata = {
				'title': {'idx': find_index(input_str, seed_example['title']), 'in': 'input'},
				'sent': {'idx': find_index(output_str, json.dumps(seed_example['sent'], ensure_ascii=False)), 'in': 'output'},
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": seed_example['example_id'], "table_variant": "raw", "metadata": metadata})
		elif task == 'tat-qa':
			ordered_text = reindex_by(seed_example["paragraphs"], "order", append_duplicates=False)
			text = "\n".join([ordered_text[i+1]["text"] for i in range(len(ordered_text))])
			for question in seed_example["questions"]:
				i_template, o_template = generate_random_template(task=task, include_derivation=question["derivation"] != "")
				input_str = i_template.format(text=text, question=question["question"])
				output_str = None
				metadata = {
					'paragraphs': {'idx': [find_index(input_str, ordered_text[i+1]["text"]) for i in range(len(ordered_text))], 'in': 'input'},
					'question': {'idx': find_index(input_str, question["question"]), 'in': 'input'},
					'answer': None,
					'scale': None
				}
				if "answer" in question:
					clean_ref = tatqa_utils.clean_ref((question["answer"], question["scale"]))
					output_str = o_template.format(derivation=question["derivation"], answer=json.dumps(clean_ref[0], ensure_ascii=False), scale=json.dumps(clean_ref[1], ensure_ascii=False))
					metadata["answer"] = {'idx': find_index(output_str, json.dumps(clean_ref[0], ensure_ascii=False)), 'in': 'output'}
					metadata["scale"] = {'idx': find_index(output_str, json.dumps(clean_ref[1], ensure_ascii=False)), 'in': 'output'}
				instruct_examples.append({"input": input_str, "output": output_str, "example_id": question['uid'], "table_variant": "raw", "metadata": metadata})
		elif task == 'tabmwp':
			i_template, o_template = generate_random_template(task=task, include_unit=seed_example["unit"])
			input_str = i_template.format(question=seed_example["question"],
										unit=seed_example["unit"],
										table_title=seed_example["table_title"])

			output_str = o_template.format(solution=seed_example["solution"], answer=json.dumps(seed_example["answer"], ensure_ascii=False))
			metadata = {
				'question': {'idx': find_index(input_str, seed_example["question"]), 'in': 'input'},
				'unit': {'idx': find_index(input_str, seed_example["unit"]), 'in': 'input'} if seed_example["unit"] is not None else None,
				'table_title': {'idx': find_index(input_str, seed_example["table_title"]), 'in': 'input'} if seed_example["table_title"] is not None else None,
				'solution': {'idx': find_index(output_str, seed_example["solution"]), 'in': 'output'},
				'answer': {'idx': find_index(output_str, json.dumps(seed_example["answer"], ensure_ascii=False)), 'in': 'output'},
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": seed_example['id'], "table_variant": "raw", "metadata": metadata})
		elif task == 'infotabs':
			i_template, o_template = generate_random_template(task=task)
			input_str = i_template.format(statement=seed_example["hypothesis"])
			answer = infotabs_utils.LABELS[seed_example["label"]]
			output_str = o_template.format(answer=json.dumps(answer, ensure_ascii=False))
			metadata = {
				'hypothesis': {'idx': find_index(input_str, seed_example["hypothesis"]), 'in': 'input'},
				'label': {'idx': find_index(output_str, json.dumps(answer, ensure_ascii=False)), 'in': 'output'},
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": man_example['seed_table_id'], "table_variant": "raw", "metadata": metadata})
		elif task == "wikitq":
			i_template, o_template = generate_random_template(task=task)
			input_str = i_template.format(question=seed_example["utterance"].capitalize())

			output_str = o_template.format(answer=json.dumps(seed_example["targetValue"], ensure_ascii=False))
			metadata = {
				'utterance': {'idx': find_index(input_str, seed_example["utterance"].capitalize()), 'in': 'input'},
				'targetValue': {'idx': find_index(output_str, json.dumps(seed_example["targetValue"], ensure_ascii=False)), 'in': 'output'},
			}
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": seed_example["id"], "table_variant":"raw", "metadata": metadata})
		elif task == "tabfact":
			for j, statement in enumerate(seed_example[1]):
				i_template, o_template = generate_random_template(task=task)
				input_str = i_template.format(table_title=seed_example[3], statement=statement)

				answer = "entailed" if seed_example[2][j] == 1 else "refuted"
				output_str = o_template.format(answer=json.dumps(answer, ensure_ascii=False))
				sub_example_id = f"{seed_example[0]}_{j}"
				metadata = {
					'table_title': {'idx': find_index(input_str, seed_example[3]), 'in': 'input'},
					'statement': {'idx': find_index(input_str, statement), 'in': 'input'},
					'answer': {'idx': find_index(output_str, json.dumps(answer, ensure_ascii=False)), 'in': 'output'},
				}
				instruct_examples.append({"input": input_str, "output": output_str, "example_id": sub_example_id, "table_variant": "raw", "metadata": metadata})

	return instruct_examples, seed_dataset

def build_ent_link_kb_entity(seed_example, idx):
	idx_candidate_ents = seed_example['all_candidate_entities'][idx]
	#return f"<{idx_candidate_ents[0]} [DESCRIPTION] {idx_candidate_ents[1]} [TYPE] {', '.join(idx_candidate_ents[2]) if len(idx_candidate_ents[2]) > 0 else 'None'}>"
	return f"<{idx_candidate_ents[0]} / {idx_candidate_ents[1]} / {', '.join(idx_candidate_ents[2]) if len(idx_candidate_ents[2]) > 0 else 'None'}>"


def build_conversation(example, table_root_dir:str=""):
	return [("user", example["input"], os.path.join(table_root_dir, example["img_path"]))]