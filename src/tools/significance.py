import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional
import scipy.stats as stats

# Attempt to import sacrebleu, fall back to nltk if necessary
try:
	import sacrebleu
	_BLEU_BACKEND = 'sacrebleu'
except Exception:
	try:
		from nltk.translate.bleu_score import corpus_bleu as nltk_corpus_bleu
		_BLEU_BACKEND = 'nltk'
	except Exception:
		_BLEU_BACKEND = None


def paired_bootstrap_accuracy_difference(y_true: np.ndarray,
										 y_pred1: np.ndarray,
										 y_pred2: np.ndarray,
										 n_bootstrap: int = 10000,
										 seed: int = 42) -> Tuple[float, Tuple[float, float], float]:
	"""Paired bootstrap for difference in accuracy between two binary prediction vectors.

	Returns (mean_diff, (ci_low, ci_high), p_value) where p_value = P(diff <= 0)
	"""
	rng = np.random.default_rng(seed)
	n = len(y_true)
	if not (len(y_pred1) == len(y_pred2) == n):
		raise ValueError("All input arrays must have the same length")

	diffs = np.empty(n_bootstrap)
	y_true_bool = np.asarray(y_true, dtype=bool)
	p1_bool = np.asarray(y_pred1, dtype=bool)
	p2_bool = np.asarray(y_pred2, dtype=bool)

	for i in range(n_bootstrap):
		idx = rng.integers(0, n, size=n)
		acc1 = np.mean(p1_bool[idx] == y_true_bool[idx])
		acc2 = np.mean(p2_bool[idx] == y_true_bool[idx])
		diffs[i] = acc1 - acc2

	mean_diff = float(diffs.mean())
	ci_low, ci_high = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
	p_value = float(np.mean(diffs <= 0.0))
	return mean_diff, (ci_low, ci_high), p_value


def _compute_bleu(predictions: List[str], references: List[List[str]]) -> float:
	"""Compute corpus-level BLEU score using available backend.

	predictions: list of strings (system outputs)
	references: list of list of strings (references per example)

	Returns BLEU as a float (percentage e.g., 23.4 for BLEU-4 23.4)
	"""
	if _BLEU_BACKEND == 'sacrebleu':
		# sacrebleu expects list of sys outputs and list of references per reference index
		# we need to transpose references: list_of_refs[i] -> list of i-th ref for all sentences
		# first ensure every example has at least one reference
		if any(len(r) == 0 for r in references):
			raise ValueError('Each example must have at least one reference for BLEU')
		# Build list_of_refs where each inner list corresponds to all references #k across corpus
		max_refs = max(len(r) for r in references)
		list_of_refs = []
		for k in range(max_refs):
			ref_k = [refs[k] if len(refs) > k else refs[0] for refs in references]
			list_of_refs.append(ref_k)
		bleu = sacrebleu.corpus_bleu(predictions, list_of_refs)
		# sacrebleu returns object with score attribute (0-100)
		return float(bleu.score)
	elif _BLEU_BACKEND == 'nltk':
		# NLTK corpus_bleu expects list of list of references (tokenized) and list of hypotheses (tokenized)
		tokenized_refs = [[ref.split() for ref in refs] for refs in references]
		tokenized_preds = [p.split() for p in predictions]
		# nltk_corpus_bleu takes references as list of list of references per sentence, and hypotheses
		score = nltk_corpus_bleu(tokenized_refs, tokenized_preds)
		# nltk returns between 0-1
		return float(score * 100.0)
	else:
		raise RuntimeError('No BLEU backend available. Install sacrebleu or nltk.')


def paired_bootstrap_bleu_difference(preds1: List[str], refs: List[List[str]],
									preds2: List[str], n_bootstrap: int = 10,#10000,
									seed: int = 42) -> Tuple[float, Tuple[float, float], float]:
	"""Paired bootstrap for corpus BLEU difference between two models.

	preds1, preds2: lists of strings (same length)
	refs: list of list of reference strings per example

	Returns (mean_diff, (ci_low, ci_high), p_value) where differences are in BLEU points
	(e.g., 1.2 means model1 BLEU is 1.2 points higher).
	p_value = P(diff <= 0)
	"""
	rng = np.random.default_rng(seed)
	n = len(refs)
	if not (len(preds1) == len(preds2) == n):
		raise ValueError('All input lists must have the same length')

	diffs = np.empty(n_bootstrap)
	for i in range(n_bootstrap):
		idx = rng.integers(0, n, size=n)
		sample_preds1 = [preds1[j] for j in idx]
		sample_preds2 = [preds2[j] for j in idx]
		sample_refs = [refs[j] for j in idx]
		bleu1 = _compute_bleu(sample_preds1, sample_refs)
		bleu2 = _compute_bleu(sample_preds2, sample_refs)
		diffs[i] = bleu1 - bleu2

	mean_diff = float(diffs.mean())
	ci_low, ci_high = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
	p_value = float(np.mean(diffs <= 0.0))
	return mean_diff, (ci_low, ci_high), p_value

# two-tailed paired t-test
def paired_ttest(a, b):
	result = stats.ttest_rel(a, b)
	return result

# two-tailed independent t-test
def ind_ttest(a, b):
	result = stats.ttest_ind(a, b)
	return result

# two-tailed one sample test
def onesample_ttest(a, popmean):
	result = stats.ttest_1samp(a=a, popmean=popmean)
	return result



def create_model_dataframe(data: Dict[str, Dict[str, Dict[str, Any]]],
						   n_bootstrap: int = 1000,
						   alpha: float = 0.05,
						   seed: int = 42) -> pd.DataFrame:
	"""Converts nested dict of model performance into a DataFrame and marks
	whether the top-scoring model per task is significantly better than the
	runner-up using paired bootstrap. Supports both accuracy-style tasks
	(with 'binary_predictions' and optional 'ground_truth') and BLEU-style
	tasks (with 'predictions' and 'references').

	Args:
		data: nested dict of the form:
			  { 'task1': {'model_A': {'score':0.9, 'binary_predictions':[... ]}, ... },
				'task2': {'model_B': {'score':45.3, 'predictions':[...], 'references':[[...], ...]}, ...} }
		n_bootstrap: number of bootstrap samples for the paired tests (reduced default for speed)
		alpha: significance level (e.g. 0.05)
		seed: rng seed for reproducibility

	Returns:
		pd.DataFrame indexed by model with columns per task. Scores are formatted
		with one decimal point. If top model for a task is significantly better
		than the second, its score string is prefixed with '*'.
	"""
	score_table: Dict[str, Dict[str, float]] = {}
	stars: Dict[Tuple[str, str], bool] = {}
	under: Dict[Tuple[str, str], bool] = {}

	rng_seed = int(seed)

	for task, models in data.items():
		score_table[task] = {}
		# collect scores
		for model_name, info in models.items():
			if model_name.startswith('__'):
				# reserved keys like __ground_truth__ are ignored for score collection
				continue
			if isinstance(info, dict) and 'score' in info:
				score_table[task][model_name] = float(info['score'])
			elif isinstance(info, (int, float)):
				score_table[task][model_name] = float(info)

		"""
		# determine top two by score
		sorted_models = sorted(score_table[task].items(), key=lambda x: x[1], reverse=True)
		if len(sorted_models) < 2:
			continue
		top_model, top_score = sorted_models[0]
		runner_model, runner_score = sorted_models[1]
		"""
		# --------------------
		g_demeter_names = ["Qwen/Qwen2.5-VL-7B-Instruct_Unbalanced-mix", "Qwen/Qwen2.5-VL-7B-Instruct_Balanced-mix", "Qwen/Qwen2.5-VL-7B-Instruct_Balanced-mix-lite", 'google/gemma-3-4b-it-balanced', 'google/gemma-3-4b-it-balanced-12140', 'google/gemma-3-4b-it-balanced-8200']
		g_others = {k: v for k, v in score_table[task].items() if k not in g_demeter_names}
		g_demeter = {k: v for k, v in score_table[task].items() if k in g_demeter_names}
		# identify top two models by score
		sorted_others = sorted(g_others.items(), key=lambda x: x[1], reverse=True)
		sorted_demeter = sorted(g_demeter.items(), key=lambda x: x[1], reverse=True)
		# sorted_models = sorted(score_table[task].items(), key=lambda x: x[1], reverse=True)
		# I honestly don't know why I didn't consider Qwen/Qwen2.5-VL-7B-Instruct when computing significance in held-out. It's out now
		#if task in ["infotabs", "Rotowire", "PubHealthTab", "TabMCQ"]:
		#	sorted_others = [pair for pair in sorted_others if pair[0] != 'Qwen/Qwen2.5-VL-7B-Instruct']
		if len(sorted_others) < 1 or len(sorted_demeter) < 1:
			continue
		top_2 = sorted([sorted_demeter[0], sorted_others[0]], key=lambda x: x[1], reverse=True)
		top_model, top_score = top_2[0]
		runner_model, runner_score = top_2[1]
		# --------------------

		# Decide which test to run based on available data
		top_info = models.get(top_model, {})
		runner_info = models.get(runner_model, {})
		# Significant across groups
		compare(top_info, runner_info, stars, task, top_model, models, rng_seed, n_bootstrap, alpha)
		# Significant within the group
		if len(sorted_demeter) > 1:
			compare(models.get(sorted_demeter[0][0], {}), models.get(sorted_demeter[1][0], {}), under, task, sorted_demeter[0][0], models, rng_seed, n_bootstrap, alpha)



	# Build DataFrame
	df = pd.DataFrame(score_table)
	df = df.reset_index().rename(columns={'index': 'model'}).set_index('model')

	# Format cells and apply stars
	def format_cell(model: str, task: str, val: Any) -> Any:
		if pd.isna(val):
			return val
		try:
			num = float(val)
			formatted = f"{num:.1f}"
		except Exception:
			return val
		if stars.get((task, model), False):
			formatted = f"*{formatted}"
		if under.get((task, model), False):
			formatted = f"[{formatted}]"
		return formatted

	df_formatted = df.copy().astype(object)
	for task in df.columns:
		for model in df.index:
			val = df.loc[model, task]
			df_formatted.loc[model, task] = format_cell(model, task, val)

	return df_formatted

def compare(top_info, runner_info, mark, task, top_model, models, rng_seed, n_bootstrap: int = 1000, alpha: float = 0.05):
	try:
		# BLEU-style if predictions+references present for both models and task-level refs available
		#if 'nonbinary_scores' in top_info:
		scores1 = list(top_info.get('nonbinary_scores', top_info.get('binary_predictions', [])))
		scores2 = list(runner_info.get('nonbinary_scores', runner_info.get('binary_predictions', [])))
		t_stat, p_value = stats.ttest_rel(scores1, scores2)

		if (p_value < alpha):
			mark[(task, top_model)] = True
		else:
			mark[(task, top_model)] = False
		return

		"""
		# Accuracy-style if binary_predictions present for both models
		if 'binary_predictions' in top_info and 'binary_predictions' in runner_info:
			top_preds = np.asarray(top_info['binary_predictions'])
			runner_preds = np.asarray(runner_info['binary_predictions'])
			# Determine ground truth
			if '__ground_truth__' in models:
				ground_truth = np.asarray(models['__ground_truth__'])
			elif 'ground_truth' in top_info:
				ground_truth = np.asarray(top_info['ground_truth'])
			elif 'ground_truth' in runner_info:
				ground_truth = np.asarray(runner_info['ground_truth'])
			else:
				# If no ground truth provided but predictions look like correctness vectors (0/1),
				# we can treat them as correctness and compare directly by using one as 'ground truth'
				# as a fallback. This is conservative and should be used cautiously.
				if top_preds.shape == runner_preds.shape and np.isin(top_preds, [0, 1]).all() and np.isin(runner_preds,
																										  [0, 1]).all():
					# Use top_preds as a stand-in ground_truth (we'll still compute meaningful diffs)
					# ground_truth = top_preds
					ground_truth = [1] * top_preds
				else:
					ground_truth = None

			if ground_truth is not None and len(ground_truth) == len(top_preds) == len(runner_preds):
				mean_diff, (ci_low, ci_high), p_value = paired_bootstrap_accuracy_difference(
					ground_truth, top_preds, runner_preds, n_bootstrap=n_bootstrap, seed=rng_seed
				)
				if (mean_diff > 0) and (p_value < alpha):
					mark[(task, top_model)] = True
				else:
					mark[(task, top_model)] = False
			else:
				mark[(task, top_model)] = False
		# cannot run test if lengths mismatch or no ground truth
		else:
			# No applicable data for paired test
			mark[(task, top_model)] = False
		"""
	except Exception:
		# On any error, skip starring for this task
		mark[(task, top_model)] = False
