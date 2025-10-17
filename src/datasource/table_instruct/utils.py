import os
import random
from datasource.utils import reindex_by
import datasource.turl.utils as turl_utils
import datasource.hybridqa.utils as hybridqa_utils
import datasource.tabfact.utils as tabfact_utils
import datasource.wikitq.utils as wikitq_utils
from random import shuffle

DATASET_NAME = "TableInstruct"
ROOT_PATH = "data/TableInstruct"

FILE_NAMES = {
	"train": {
		"col_pop": "data_v3/col_pop_train_287916.json",
		"col_type": "data_v3/col_type_train_628254.json",
		"ent_link": "data_v3/ent_link_train_1264217.json",
		"fetaqa": "data_v3/fetaqa_train_7325.json",
		"hitab": "data_v3/hitab_train_7417.json",
		"rel_extraction": "data_v3/rel_extraction_train_62954.json",
		"row_pop": "data_v3/row_pop_train_286396.json",
		"tabfact": "data_v3/tabfact_train_92283.json",
	},
	"test": {
		"col_pop": "eval_data/in_domain_test/col_pop_test.json",
		"col_type": "eval_data/in_domain_test/col_type_test.json",
		"ent_link": "eval_data/in_domain_test/ent_link_test.json",
		"fetaqa": "eval_data/in_domain_test/fetaqa_test.json",
		"hitab": "eval_data/in_domain_test/hitab_test.json",
		"rel_extraction": "eval_data/in_domain_test/rel_extraction_test.json",
		"tabfact": "eval_data/in_domain_test/tabfact_test.json",
		"feverous": "eval_data/out_of_domain_test/feverous_eval.json",
		"hybridqa": "eval_data/out_of_domain_test/hybridqa_eval.json",
		"kvret": "eval_data/out_of_domain_test/kvret_test.json",
		"totto": "eval_data/out_of_domain_test/totto_eval.json",
		"wikisql": "eval_data/out_of_domain_test/wikisql_test.json",
		"wikitq": "eval_data/out_of_domain_test/wikitq_test.json",
	}
}

FILE_SIZES = {
	"train": {
		"col_pop": 287916,
		"col_type": 628254,
		"ent_link": 1264217,
		"fetaqa": 7325,
		"hitab": 7417,
		"rel_extraction": 62954,
		"row_pop": 286396,
		"tabfact": 92283,
		"hybridqa": 0,
	},
	"test": {
		"col_pop": 4646,
		"col_type": 2455,
		"ent_link": 2000,
		"fetaqa": 2003,
		"hitab": 1584,
		"rel_extraction": 2072,
		"tabfact": 12779,
		"feverous": 4285,
		"hybridqa": 3466,
		"kvret": 807,
		"totto": 7700,
		"wikisql": 15878,
		"wikitq": 4344,
	}
}

TABFACT_TITLE_EQUIVALENCES = {
	'glimt':'fk bodø/glimt',
	'line n class':'v/line n class',
	'fm - and tv - mast kosztowy':'fm- and tv-mast kosztowy',
	"the king of rock 'n' roll : the complete 50 's masters":"the king of rock 'n' roll: the complete 50's masters",
	'sin phillips':'siân phillips',
	'südtirol':'politics of trentino-alto adige/südtirol',
	"l'amour n'est rien":"l'amour n'est rien...",
	'list of top gear (u.s) episodes':'list of top gear (u.s.) episodes',
	'telmex grand prix of monterrey':'2004 tecate/telmex grand prix of monterrey',
	'afl records':'list of vfl/afl records',
	'indiana high school athletics conferences : mid - eastern - northwestern':'indiana high school athletics conferences: mid-eastern - northwestern',
	'morningstar , inc':'morningstar, inc.',
	'oklahoma city hornets season':'2005-06 new orleans/oklahoma city hornets season',
	'iso 3166 - 2: by':'iso 3166-2:by',
	#'1992':'live at montreux 1991/1992',
	#'tecate':'2004 gran premio telmex/tecate',
	#'scranton pioneers season':'2002 wilkes-barre/scranton pioneers season',
	#'max series season':'2006 arca re/max series season',
	'a new day has come':"let's talk about love / falling into you / a new day has come",
	#'max series season' -> 2008 arca re/max series season
	"from nashville to memphis : the essential '60s masters": "from nashville to memphis: the essential '60s masters",
	"weightlifting at the 2008 summer olympics - women 's + 75 kg":"weightlifting at the 2008 summer olympics – women's +75 kg",
	'bobsleigh at the 1948 winter olympics - four - man': "bobsleigh at the 1948 winter olympics – four-man"
}

# The variant of the seed dataset that is the source of each task examples
# Moved to demeter_utils
"""
TASK_TO_SEED_VARIANT = {
	#"col_pop": "",
	"col_type": "table_col_type",
	"ent_link": "table_entity_linking",
	"fetaqa": "",
	"hitab": "data",
	"rel_extraction": "table_rel_extraction",
	"tabfact": "",
	#"feverous": "",
	"hybridqa": "preprocessed_data",
	#"kvret": "",
	"wikisql": "",
	"wikitq": "",
}
"""

TEMPLATES = {
	"col_type": {
		"instruction": "This is a column type annotation task. The goal is to choose the correct types for a highlighted column of the table from the given candidates. The Wikipedia page, section, and table caption (if available) provide important information for selecting the correct column types.",
		"input_seg": "The Wikipedia page title is '{table_page_title}'. The Wikipedia section is about {table_section_title}.",
		#"question": "The column '{column_name}' contains following entities: {column_entities}. The column type candidates are: {type_candidates}. What are the correct column types for this column (column name: {column_name}; entities: {column_entities})?",
		"question": "The column type candidates are: {type_candidates}. What are the correct column types for the highlighted column?", # The original prompt (above) was too verbose and exceeded the max_length in our models
		#"question": "The column type candidates are: {type_candidates}. What are the correct column types for the '{column_name}' column?",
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
	}
}

def get_path(split: str, variant:str):
	try:
		return os.path.join(ROOT_PATH, FILE_NAMES[split][variant.lower()])
	except Exception:
		return None

def generate_examples(man_example, task:str, seed_dataset, split:str):
	# Given the table id of the seed dataset, and the variant, generates all instruct examples possible from the original dataset
	# This is a generic function implemented in all instruct_dataset_utils that, given a seed_table_id (of a table)
	# - gets all examples in the seed_dataset using that table
	# - for each example generates an instruction (input, output) in the style of the ins_variant
	# - also returns the dataset that was loaded so it doesn't have to load it again
	if isinstance(seed_dataset, list):
		# Select index key of the seed_table_id
		index_key, key_process_fn = None, None
		if man_example['seed_dataset'] == turl_utils.DATASET_NAME:
			index_key = "table_id"
		elif man_example['seed_dataset'] == tabfact_utils.DATASET_NAME:
			index_key = 0
		elif man_example['seed_dataset'] == hybridqa_utils.DATASET_NAME:
			# train/dev and test have different keys for identifiers in HybridQA
			index_key = "title" if "title" in seed_dataset[0] else "question_id"
		elif man_example['seed_dataset'] == wikitq_utils.DATASET_NAME:
			index_key = "context"
			key_process_fn = wikitq_utils.reformat_table_id
		seed_dataset = reindex_by(seed_dataset, index_key, key_process_fn=key_process_fn)
	instruct_examples = []
	if man_example['seed_table_id'] not in seed_dataset:
		# This table wasn't mentioned in this split or variant
		return instruct_examples, seed_dataset
	for i, seed_example in enumerate(seed_dataset[man_example['seed_table_id']]):
		example_id = None
		if man_example['seed_dataset'] == turl_utils.DATASET_NAME:
			#example_id = f"{seed_example[0]}_{i + 1}" if len(seed_dataset[man_example['seed_table_id']]) > 1 else seed_example[0]
			example_id = seed_example[0]
		elif man_example['seed_dataset'] == hybridqa_utils.DATASET_NAME:
			example_id = seed_example["question_id"]
		elif man_example['seed_dataset'] == tabfact_utils.DATASET_NAME:
			example_id = man_example['seed_table_id']
		elif man_example['seed_dataset'] == wikitq_utils.DATASET_NAME:
			example_id = seed_example['id']
		if task == "col_type":
			from datasource.turl.constants import COL_TYPE_CANDIDATES
			col_type_candidates = COL_TYPE_CANDIDATES
			template = TEMPLATES[task]
			instruction = template["instruction"]
			# We use the page title and section title form the manifest example because the come from the table info file (it'd expensive ti load just for this info). Examples contain this information but fully lower cased
			input_seg = template["input_seg"].format(table_page_title=man_example["table_page_title"], table_section_title=man_example["table_section_title"])
			# We generate one example for each column to query in this seed_example
			for j, column_name in enumerate(seed_example[5]):
				entities = [cell[1][1] for cell in seed_example[6][i]]
				# It doesn't look like Table Instruct truncates entity lists (they should, but we are not feeding the entities anymore)
				#column_entities_str = f"<{'>, <'.join(entities)}>, etc"
				shuffle(col_type_candidates)
				str_col_type_candidates = ", ".join(col_type_candidates)
				#question = template["question"].format(column_name=column_name, column_entities=column_entities_str, type_candidates=str_col_type_candidates)
				question = template["question"].format(type_candidates=str_col_type_candidates)
				input_str = f"{instruction} {input_seg} {question}"
				output_str = template["output"].format(output_entities=", ".join([cel for cel in seed_example[7][i]])) # This should be j right? Never mind, we don't call this function anymore
				sub_example_id = f"{example_id}_{j}"
				instruct_examples.append({"input":input_str, "output":output_str, "example_id":sub_example_id})
		elif task == "ent_link":
			# Select the entity with the largest amount of related entities (to avoid single option multiple choice)
			#selected_entity_idx = max(range(len(seed_example[8])), key=lambda i: len(seed_example[8][i]))
			# Random among all with more than one entity related (to avoid single option multiple choice)
			template = TEMPLATES[task]
			instruction = template["instruction"]
			if len(seed_example) == 8:
				# Train or dev
				entity_idx_to_generate = [e for e in range(len(seed_example[5]))]
			else:
				# Test
				#possible_idx = [i for i, vals in enumerate(seed_example[8]) if len(vals)>1]
				#entity_idx_to_generate = random.choice(possible_idx) if len(possible_idx) > 0 else random.choice([i for i, vals in enumerate(seed_example[8])])
				#entity_idx_to_generate = [entity_idx_to_generate]
				# We won't select random like above, we are going to generate all examples. Yes, this leads to a large test set (225777) but it maintains TURL:ent_link comparable with TURL (not TableInstruct)
				entity_idx_to_generate = [e for e in range(len(seed_example[8]))]

			for j, selected_entity_idx in enumerate(entity_idx_to_generate):
				template = TEMPLATES[task]
				input_seg = template["input_seg"].format(table_page_title=seed_example[1],
														 table_section_title=seed_example[2])
				mentioned_entity = seed_example[5][selected_entity_idx][1]
				entity_column = seed_example[4][seed_example[5][selected_entity_idx][0][1]]
				entity_candidates_idx = list(range(len(seed_example[6]))) if len(seed_example) == 8 else seed_example[8][selected_entity_idx]

				# Cut down candidates to a maximum of 100, otherwise it can lead to a very large sequence length (mean 5400 tk, sd 7519 max 106703 tk)
				entity_candidates_idx.remove(seed_example[7][selected_entity_idx]) # pop selected_entity_idx
				random.shuffle(entity_candidates_idx)
				entity_candidates_idx = entity_candidates_idx[:99]
				entity_candidates_idx.append(seed_example[7][selected_entity_idx])
				random.shuffle(entity_candidates_idx)

				entity_candidates = [build_ent_link_kb_entity(seed_example, idx) for idx in entity_candidates_idx]
				#question = template["question"].format(mentioned_entity=mentioned_entity, entity_column=entity_column, entity_candidates=', '.join(entity_candidates))
				question = template["question"].format(entity_candidates=', '.join(entity_candidates))
				gold_entity = build_ent_link_kb_entity(seed_example, seed_example[7][selected_entity_idx])
				output_str = template["output"].format(gold_entity=gold_entity)
				input_str = f"{instruction} {input_seg} {question}"
				sub_example_id = f"{example_id}_{j}"
				instruct_examples.append({"input": input_str, "output": output_str, "example_id": sub_example_id})
		elif task == "rel_extraction":
			# selected_columns = <(name),(party)>
			from datasource.turl.constants import COL_RELATION_CANDIDATES
			rel_type_candidates = COL_RELATION_CANDIDATES
			template = TEMPLATES[task]
			instruction = template["instruction"]
			input_seg = template["input_seg"].format(table_page_title=man_example["table_page_title"], table_section_title=man_example["table_section_title"])
			subject_col = seed_example[5][0]
			for j, object_col_idx in enumerate(range(1,len(seed_example[5]))):
				selected_columns = f"<({subject_col}),({seed_example[5][object_col_idx]})>"
				#entity_pairs = f"<{'>, <'.join([f'({a[1][1]}),({b[1][1]})' for a,b in zip(seed_example[6][0], seed_example[6][object_col_idx])])}>, etc"
				shuffle(rel_type_candidates)
				relation_candidates = ", ".join(rel_type_candidates)

				question = template["question"].format(relation_candidates=relation_candidates)
				input_str = f"{instruction} {input_seg} {question}"
				output_str = template["output"].format(gold_relations=", ".join(seed_example[7][object_col_idx-1]))
				sub_example_id = f"{example_id}_{j}"
				instruct_examples.append({"input": input_str, "output": output_str, "example_id": sub_example_id})
		elif task == "hybridqa":
			template = TEMPLATES[task]
			instruction = template["instruction"]
			passages = seed_example['context'].replace("Title : ","") if 'context' in seed_example else ''
			question = seed_example['question']
			question = template["question"].format(passages=passages, question=question)
			output_str = seed_example["answers"][0]["text"] if "answers" in seed_example else ''
			input_str = f"{instruction} {question}"
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": example_id, "table_variant":"raw"})
		elif task == "tabfact":
			template = TEMPLATES[task]
			instruction = template["instruction"]
			input_seg = template["input_seg"].format(table_title=seed_example[3])
			for j, statement in enumerate(seed_example[1]):
				question = template["question"].format(statement=statement)
				answer = "entailed" if seed_example[2][j] == 1 else "refuted"
				output_str = template["output"].format(answer=answer)
				input_str = f"{instruction} {input_seg} {question}"
				sub_example_id = f"{example_id}_{j}"
				instruct_examples.append({"input": input_str, "output": output_str, "example_id": sub_example_id, "table_variant":"raw"})
		elif task == "wikitq":
			template = TEMPLATES[task]
			instruction = template["instruction"]
			question = template["question"].format(question=seed_example["utterance"])
			output_str = template["output"].format(output=seed_example["targetValue"])
			input_str = f"{instruction} {question}"
			instruct_examples.append({"input": input_str, "output": output_str, "example_id": example_id, "table_variant":"raw"})

	return instruct_examples, seed_dataset

def build_ent_link_kb_entity(seed_example, idx):
	return f"<{seed_example[6][idx][0]} [DESCRIPTION] {seed_example[6][idx][1]} [TYPE] {', '.join(seed_example[6][idx][2]) if len(seed_example[6][idx][2]) > 0 else 'None'}>"