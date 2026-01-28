import hashlib
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Optional, List, Tuple

import glob
import os
import random
import shutil

import cv2
import numpy as np
from html.parser import HTMLParser
from collections import defaultdict
import re

from joblib import Parallel, delayed
from scipy.stats import entropy as scipy_entropy
from tqdm import tqdm

from datasource.demeter.resource_dao import get_db, table_exists, get_table, get_key
from datasource.utils import load_jsonl, save_json, save_jsonl, reindex_by
from tools.paths import MANIFEST_PATH, VC_PATH, CACHE_PATH, OUT
from tools.utils import chunks, load_pkl, save_pkl
from datasource.infotabs import utils as infotabs_utils
from datasource.wikibio import utils as wikibio_utils
from datasource.totto import utils as totto_utils
from datasource.pubtabnet import utils as pubtabnet_utils
from datasource.tabmwp import utils as tabmwp_utils

from datasource.turl import utils as turl_utils

# Define model colors and display names
PLOT_MODEL_CONFIG = {
	'Qwen/Qwen2.5-VL-7B-Instruct': {
		'color': "#003049",
		'name': "0-Shot"
	},
	'google/gemma-3-4b-it': {
		'color': "#000000",
		'name': "Baseline - Gemma"
	},
	'Qwen/Qwen2.5-VL-7B-Instruct_MMTab_mixed-aligned': {
		'color': "#41ab5d",
		'name': "MMTab"
	},
	'google/gemma-3-4b-it-mmtab-mix': {
		'color': "#006d2c",
		'name': "MMTab - Gemma"
	},
	'Qwen/Qwen2.5-VL-7B-Instruct_Balanced-mix-lite': {
		'color': "#FCBF49",
		'name': "TABLET-S"
	},
	'Qwen/Qwen2.5-VL-7B-Instruct_Balanced-mix': {
		'color': "#F77F00",
		'name': "TABLET-M"
	},
	'google/gemma-3-4b-it-balanced': {
		'color': "#97583f",
		'name': "TABLET-M - Gemma"
	},
	'Qwen/Qwen2.5-VL-7B-Instruct_Unbalanced-mix': {
		'color': "#D62828",
		'name': "TABLET-L"
	},
	'Qwen/Qwen2.5-VL-7B-Instruct_MMTab_wiki-aligned': {
		'color': "#41ab5d",
		'name': "TABLET-B synth"
	},
	'Qwen/Qwen2.5-VL-7B-Instruct_MMTab_wiki': {
		'color': "#FCBF49",
		'name': "TABLET-B org"
	},
	'Qwen/Qwen2.5-VL-7B-Instruct_MMTab_mixed': {
		'color': "#D62828",
		'name': "TABLET-B mix"
	},
}

def clean_value(val):
	"""Clean string values by removing brackets and asterisks, then convert to float."""
	if pd.isna(val):
		return 0.0
	if isinstance(val, (int, float)):
		return float(val)
	# Remove brackets and asterisks
	cleaned = re.sub(r'[\[\]*]', '', str(val))
	try:
		return float(cleaned)
	except ValueError:
		return 0.0

def clean_plot_data(plot_data, only_for_tasks=None):
	for task, data in plot_data.items():
		match task:
			case "tabfact" | "hybridqa":
				for model, model_data in data.items():
					model_data['x'].pop()
					model_data['y'].pop()
	if only_for_tasks is not None:
		plot_data = {k: v for k, v in plot_data.items() if k in only_for_tasks}
	return plot_data

def task_metric(task):
	match task.lower():
		case "totto" | "rotowire" | "wikibio" | "fetaqa":
			return "BLEU"
		case "hitab":
			return "F1"
		case "table_recognition":
			return "TEDS"
		case _:
			return "Accuracy"


# This function is a temporary modification of plot_distribution to allow multiple distributions in one
def plot_distribution_comparison(ax, value_sets, labels, num_bins: int = 10,
								 title: str = "Distribution Comparison",
								 log_scale: bool = False,
								 bin_range: Optional[Tuple[int, int]] = None,
								 normalize: bool = False):
	"""
	Plot multiple distributions side-by-side as grouped bar charts on a given axis.

	Args:
	   ax: Matplotlib axis to plot on
	   value_sets: List of lists, where each inner list contains float values for one distribution
	   labels: List of labels for each distribution (same length as value_sets)
	   num_bins: Number of bins for histogram
	   title: Title for the plot
	   log_scale: If True, use logarithmic scale for y-axis
	   bin_range: Optional tuple (start, end) to display only specific bins (1-indexed, inclusive)
	   normalize: If True, display percentages instead of absolute counts
	"""
	if not value_sets or all(not vals for vals in value_sets):
		ax.text(0.5, 0.5, 'No data available',
				horizontalalignment='center', verticalalignment='center',
				transform=ax.transAxes, fontsize=12)
		ax.set_title(title, fontsize=16, fontweight='bold')
		return

	# Define colors for different distributions
	colors = ['#003049', '#d62828', '#f77f00', '#06a77d', '#9b59b6']

	# Find global min/max for consistent binning across all distributions
	all_values = [val for vals in value_sets for val in vals if vals]
	global_min = min(all_values)
	global_max = max(all_values)

	# Create consistent bin edges for all distributions
	bin_edges = [global_min + i * (global_max - global_min) / num_bins
				 for i in range(num_bins + 1)]

	# Calculate counts for each distribution
	all_counts = []
	all_stats = []

	for values in value_sets:
		if not values:
			all_counts.append([0] * num_bins)
			all_stats.append(None)
			continue

		# Calculate histogram counts
		counts = [0] * num_bins
		for val in values:
			for i in range(num_bins):
				if bin_edges[i] <= val < bin_edges[i + 1]:
					counts[i] += 1
					break
				elif i == num_bins - 1 and val == bin_edges[i + 1]:  # Include max value in last bin
					counts[i] += 1

		all_counts.append(counts)

		# Calculate statistics
		n = len(values)
		min_val = min(values)
		max_val = max(values)
		mean = sum(values) / n
		sorted_vals = sorted(values)
		median = sorted_vals[n // 2] if n % 2 == 1 else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2
		all_stats.append({'n': n, 'min': min_val, 'max': max_val, 'mean': mean, 'median': median})

	# Determine which bins to display
	if bin_range is not None:
		start_bin, end_bin = bin_range
		start_idx = max(0, start_bin - 1)
		end_idx = min(num_bins, end_bin)
		display_counts = [counts[start_idx:end_idx] for counts in all_counts]
		display_edges = bin_edges[start_idx:end_idx + 1]
		start_bin_num = start_bin
	else:
		display_counts = all_counts
		display_edges = bin_edges
		start_bin_num = 1

	num_display_bins = len(display_counts[0])
	num_distributions = len(value_sets)

	# Normalize if requested
	if normalize:
		display_values = []
		for i, counts in enumerate(display_counts):
			if all_stats[i] is not None:
				display_values.append([(c / all_stats[i]['n']) * 100 for c in counts])
			else:
				display_values.append([0] * num_display_bins)
	else:
		display_values = display_counts

	# Create grouped bar chart
	bar_width = 0.8 / num_distributions
	x_pos = range(num_display_bins)

	for i, (values, label) in enumerate(zip(display_values, labels)):
		offset = (i - num_distributions / 2 + 0.5) * bar_width
		bar_positions = [x + offset for x in x_pos]
		ax.bar(bar_positions, values, bar_width,
			   label=label, color=colors[i % len(colors)],
			   alpha=0.7, edgecolor='black', linewidth=1.0)

	# Create x-axis labels with bin numbers
	bin_labels = [f'{start_bin_num + i}' for i in range(num_display_bins)]
	ax.set_xticks(x_pos)
	ax.set_xticklabels(bin_labels, fontsize=9)

	# Apply log scale if requested
	if log_scale:
		ax.set_yscale('log')
		ax.set_ylim(bottom=0.5 if not normalize else 0.01)

	# Labels and formatting
	ax.set_xlabel('Visual Complexity Bin Number', fontsize=12, fontweight='bold')
	if normalize:
		ylabel = 'Percentage of Tables (log scale)' if log_scale else 'Percentage of Tables (%)'
	else:
		ylabel = 'Tables (log scale)' if log_scale else 'Tables'
	ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
	ax.set_title(title, fontsize=16, fontweight='bold')
	ax.grid(True, alpha=0.3, axis='y')
	ax.legend(loc='upper right', fontsize=10)

	# Add text box with statistics for all distributions
	stats_lines = []
	for i, (label, stats) in enumerate(zip(labels, all_stats)):
		if stats is not None:
			stats_lines.append(f"{label}:")
			stats_lines.append(f"  n={stats['n']}, μ={stats['mean']:.2f}, med={stats['median']:.2f}")

	if stats_lines:
		stats_text = '\n'.join(stats_lines)
		ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
				verticalalignment='top', horizontalalignment='left',
				bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
				fontsize=8, family='monospace')

def plot_distribution(ax, values, num_bins: int = 10, title: str = "Distribution",
				  log_scale: bool = False, bin_range: Optional[Tuple[int, int]] = None,
				  normalize: bool = False):
	"""
	Plot the distribution of float values as a histogram on a given axis.

	Args:
		ax: Matplotlib axis to plot on
		values: List of float values
		num_bins: Number of bins for histogram
		title: Title for the plot
		log_scale: If True, use logarithmic scale for y-axis
		bin_range: Optional tuple (start, end) to display only specific bins (1-indexed, inclusive)
				  E.g., (1, 7) will display bins 1 through 7
		normalize: If True, display percentages instead of absolute counts
	"""
	if not values:
		ax.text(0.5, 0.5, 'No data available',
				horizontalalignment='center', verticalalignment='center',
				transform=ax.transAxes, fontsize=12)
		ax.set_title(title, fontsize=16, fontweight='bold')
		return

	# Basic statistics
	n = len(values)
	min_val = min(values)
	max_val = max(values)
	mean = sum(values) / n
	sorted_vals = sorted(values)
	median = sorted_vals[n // 2] if n % 2 == 1 else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2

	# Create histogram and get counts
	counts, bin_edges, patches = ax.hist(values, bins=num_bins, color='#003049',
										 alpha=0.7, edgecolor='black', linewidth=1.2)

	# Clear the axis and create bar plot with bin numbers
	ax.clear()

	# Determine which bins to display
	if bin_range is not None:
		start_bin, end_bin = bin_range
		# Convert to 0-indexed and ensure valid range
		start_idx = max(0, start_bin - 1)
		end_idx = min(len(counts), end_bin)

		# Slice the data
		display_counts = counts[start_idx:end_idx]
		display_edges = bin_edges[start_idx:end_idx + 1]
		start_bin_num = start_bin
	else:
		display_counts = counts
		display_edges = bin_edges
		start_bin_num = 1

	if normalize:
		display_values = (display_counts / n) * 100
	else:
		display_values = display_counts

	# Create x-axis labels with bin numbers and ranges
	bin_labels = []
	for i, (count, edge_start, edge_end) in enumerate(zip(display_counts, display_edges[:-1], display_edges[1:])):
		bin_num = start_bin_num + i
		bin_labels.append(f'{bin_num}')#\n[{edge_start:.1f}-{edge_end:.1f})')

	x_pos = range(len(display_counts))
	ax.bar(x_pos, display_values, color='#003049', alpha=0.7, edgecolor='black', linewidth=1.2)

	# Set x-axis labels
	ax.set_xticks(x_pos)
	ax.set_xticklabels(bin_labels, fontsize=9)

	# Apply log scale if requested
	if log_scale:
		ax.set_yscale('log')
		# Ensure we handle zero counts for log scale
		ax.set_ylim(bottom=0.5 if not normalize else 0.01)

	# Labels and formatting
	ax.set_xlabel('Visual Complexity Bin Number', fontsize=12, fontweight='bold')
	if normalize:
		ylabel = 'Percentage of Tables (log scale)' if log_scale else 'Percentage of Tables (%)'
	else:
		ylabel = 'Tables (log scale)' if log_scale else 'Tables'
	ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
	ax.set_title(title, fontsize=16, fontweight='bold')
	ax.grid(True, alpha=0.3, axis='y')

	# Add text box with statistics
	stats_text = f'Total Tables = {n}\nMin VC Score: {min_val:.2f}\nMax VC Score: {max_val:.2f}\nMean: {mean:.2f}\nMedian: {median:.2f}'
	ax.text(0.98, 0.98, stats_text, transform=ax.transAxes,
			verticalalignment='top', horizontalalignment='right',
			bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
			fontsize=9)

def plot_model_performance(data_dict: Dict[int, pd.DataFrame],
						   distribution_values: Optional[List[float]] = None,
						   distribution_title: str = "Distribution",
						   num_bins:int = 10, log_scale_dist:bool = False,
						   n_columns:int = 4, only_for_tasks:list = None):
	"""
	Create a grid of line plots showing model performance across different metrics,
	with an optional distribution plot.

	Parameters:
	-----------
	data_dict : Dict[int, pd.DataFrame]
		Dictionary with numeric keys and DataFrames as values
	distribution_values : Optional[List[float]]
		Values to plot in distribution histogram. If provided, adds distribution plot to grid.
	distribution_title : str
		Title for the distribution plot
	"""
	if min(data_dict.keys()) == 0:
		data_dict = {g+1:df for g,df in data_dict.items()}
	# Get all unique columns (metrics) and models
	all_columns = set()
	all_models = set()

	for df in data_dict.values():
		all_columns.update([col for col in df.columns if col != 'model'])
		if 'model' in df.columns:
			all_models.update(df['model'].unique())

	all_columns = sorted(list(all_columns))
	all_models = sorted(list(all_models))

	# Sort dictionary keys
	sorted_keys = sorted(data_dict.keys())

	# Prepare data for plotting
	plot_data = {col: {model: {'x': [], 'y': []} for model in all_models}
				 for col in all_columns}

	# Extract and clean data
	for key in sorted_keys:
		df = data_dict[key].copy()

		# Clean all numeric columns that exist
		for col in all_columns:
			if col in df.columns:
				df[col] = df[col].apply(clean_value)

		for _, row in df.iterrows():
			model = row['model']
			for col in all_columns:
				# Only add data point if column exists in this dataframe
				if col in df.columns:
					plot_data[col][model]['x'].append(key)
					plot_data[col][model]['y'].append(row[col])

	plot_data = clean_plot_data(plot_data, only_for_tasks)
	if only_for_tasks is not None:
		all_columns = only_for_tasks

	# Calculate grid dimensions
	total_plots = len(all_columns)
	if distribution_values is not None:
		total_plots += 1  # Add one for distribution plot

	n_rows = (total_plots + n_columns - 1) // n_columns

	fig, axes = plt.subplots(n_rows, n_columns, figsize=(5 * n_columns, 5 * n_rows))
	axes = axes.flatten() if total_plots > 1 else [axes]

	# Plot each metric
	for idx, col in enumerate(all_columns):
		ax = axes[idx]

		for model in all_models:
			x_vals = plot_data[col][model]['x']
			y_vals = plot_data[col][model]['y']

			if x_vals:  # Only plot if there's data
				model_name = PLOT_MODEL_CONFIG.get(model, {}).get('name', model)
				model_color = PLOT_MODEL_CONFIG.get(model, {}).get('color', '#000000')

				ax.plot(x_vals, y_vals, marker='o', label=model_name,
						color=model_color, linewidth=2, markersize=6)

		ax.set_xlabel('Visual Complexity', fontsize=18, fontweight='bold')
		ax.set_ylabel(task_metric(col), fontsize=16, fontweight='bold')
		ax.set_title(col, fontsize=22, fontweight='bold')
		ax.grid(True, alpha=0.3)

		# Set x-axis to show only integers
		ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
		# Set y-axis to start from 0
		ax.set_ylim(bottom=0)

	# Add distribution plot if provided
	if distribution_values is not None:
		dist_idx = len(all_columns)
		# Plot only the dist for the shown bins
		min_bin, max_bin = 99999, 0
		for task, results in plot_data.items():
			for model_name, axis in results.items():
				min_bin = min(min_bin, min(axis['x']))
				max_bin = max(max_bin, max(axis['x']))
		plot_distribution(axes[dist_idx], distribution_values, title=distribution_title, num_bins=num_bins,
						  log_scale=log_scale_dist)#, bin_range=(min_bin, max_bin))

	# Hide unused subplots
	for idx in range(total_plots, len(axes)):
		axes[idx].set_visible(False)

	# Create single legend at bottom right with custom order
	# Get handles and labels from the first plot that has data
	handles, labels = axes[0].get_legend_handles_labels()

	# Create a mapping from label to handle
	label_to_handle = dict(zip(labels, handles))

	# Define the desired order for legend labels
	legend_order = [
		'Baseline',
		'Baseline - Gemma',
		'MMTab',
		'MMTab - Gemma',
		'TABLET-S',
		'TABLET-M',
		'TABLET-M - Gemma',
		'TABLET-L',
		'TABLET-B synth',
		'TABLET-B org',
		'TABLET-B mix',
	]

	# Reorder based on legend_order
	ordered_handles = []
	ordered_labels = []
	for model_key in legend_order:
		model_name = PLOT_MODEL_CONFIG.get(model_key, {}).get('name', model_key)
		if model_name in label_to_handle:
			ordered_handles.append(label_to_handle[model_name])
			ordered_labels.append(model_name)

	# Add legend to the figure (not individual axes)
	if only_for_tasks is None:
		fig.legend(ordered_handles, ordered_labels, loc='lower right', fontsize=16,
				   bbox_to_anchor=(0.98, 0.10), framealpha=0.9)
	elif "tat-qa" in only_for_tasks:
		fig.legend(ordered_handles, ordered_labels, loc='lower right', fontsize=11,
				   bbox_to_anchor=(0.99, 0.37), framealpha=0.9)
	elif "tabmwp" in only_for_tasks:
		fig.legend(ordered_handles, ordered_labels, loc='lower right', fontsize=16,
				   bbox_to_anchor=(0.885, 0.10), framealpha=0.9)

	plt.tight_layout()
	plt.subplots_adjust(bottom=0.1)  # Make room for the legend
	plt.show()


def analyze_html_table(html_string):
	"""
	Analyze an HTML table and return statistics about its structure and styling.
	"""

	class TableAnalyzer(HTMLParser):
		def __init__(self):
			super().__init__()
			self.image_count = 0
			self.colspans = defaultdict(int)
			self.rowspans = defaultdict(int)
			self.bg_colors = set()
			self.text_colors = set()
			self.font_families = set()
			self.in_table = False
			self.total_cells = 0

		def handle_starttag(self, tag, attrs):
			attrs_dict = dict(attrs)

			if tag == 'table':
				self.in_table = True
				self._extract_styles(attrs_dict)

			if not self.in_table:
				return

			if tag == 'img':
				self.image_count += 1

			if tag in ['td', 'th', 'tr', 'table', 'thead', 'tbody', 'tfoot']:
				if tag in ['td', 'th']:
					self.total_cells += 1
					colspan = int(attrs_dict.get('colspan', 1))
					rowspan = int(attrs_dict.get('rowspan', 1))
					self.colspans[colspan] += 1
					self.rowspans[rowspan] += 1

				self._extract_styles(attrs_dict)

		def handle_endtag(self, tag):
			if tag == 'table':
				self.in_table = False

		def _extract_styles(self, attrs_dict):
			style = attrs_dict.get('style', '')
			if style:
				self._parse_style(style)

			if 'bgcolor' in attrs_dict:
				self.bg_colors.add(self._normalize_color(attrs_dict['bgcolor']))

			if 'color' in attrs_dict:
				self.text_colors.add(self._normalize_color(attrs_dict['color']))

		def _parse_style(self, style_string):
			bg_match = re.search(r'background(?:-color)?:\s*([^;]+)', style_string, re.IGNORECASE)
			if bg_match:
				self.bg_colors.add(self._normalize_color(bg_match.group(1)))

			color_match = re.search(r'(?<!background-)color:\s*([^;]+)', style_string, re.IGNORECASE)
			if color_match:
				self.text_colors.add(self._normalize_color(color_match.group(1)))

			font_match = re.search(r'font-family:\s*([^;]+)', style_string, re.IGNORECASE)
			if font_match:
				self.font_families.add(font_match.group(1).strip().strip('"\''))

		def _normalize_color(self, color):
			return color.strip().lower()

	parser = TableAnalyzer()
	parser.feed(html_string)

	if not parser.bg_colors:
		parser.bg_colors.add('default')
	if not parser.text_colors:
		parser.text_colors.add('default')

	font_count = max(1, len(parser.font_families))

	return {
		'image_count': parser.image_count,
		'colspans': dict(parser.colspans) if parser.colspans else {1: 0},
		'rowspans': dict(parser.rowspans) if parser.rowspans else {1: 0},
		'bg_color_count': len(parser.bg_colors),
		'text_color_count': len(parser.text_colors),
		'font_style_count': font_count,
		'total_cells': parser.total_cells
	}


def analyze_table_image(image_path_or_array):
	"""
	Analyze the visual properties of a table image using CV2.

	Args:
		image_path_or_array: Either a path to an image file or a numpy array

	Returns:
		dict: Visual metrics including color complexity, entropy, edge density, etc.
	"""
	# Load image
	if isinstance(image_path_or_array, str):
		img = cv2.imread(image_path_or_array)
	else:
		img = image_path_or_array

	if img is None:
		raise ValueError("Could not load image")

	# Convert to different color spaces
	gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

	metrics = {}

	# 1. Color Complexity - unique colors normalized
	unique_colors = len(np.unique(img.reshape(-1, img.shape[2]), axis=0))
	total_pixels = img.shape[0] * img.shape[1]
	metrics['color_complexity'] = min(unique_colors / (total_pixels * 0.1), 1.0)

	# 2. Color Variance - standard deviation of colors
	color_std = np.std(img, axis=(0, 1)).mean() / 255.0
	metrics['color_variance'] = color_std

	# 3. Visual Entropy - measure of randomness
	hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
	hist = hist / hist.sum()  # normalize
	hist = hist[hist > 0]  # remove zeros for entropy calculation
	visual_entropy = scipy_entropy(hist) / np.log(256)  # normalize to [0,1]
	metrics['visual_entropy'] = visual_entropy

	# 4. Edge Density - how much structure/borders exist
	edges = cv2.Canny(gray, 50, 150)
	edge_density = np.sum(edges > 0) / total_pixels
	metrics['edge_density'] = edge_density

	# 9. Line separation detection - tables without clear borders are more complex
	# Detect horizontal and vertical lines using morphological operations
	horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
	vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))

	horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
	vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)

	line_pixels = np.sum((horizontal_lines > 0) | (vertical_lines > 0))
	line_density = line_pixels / total_pixels

	# Inverse: low line density = fewer separators = more complex
	metrics['line_separation_deficit'] = max(0, 1.0 - (line_density / 0.05))  # normalize around 5% line coverage

	# 5. Color Saturation - how colorful vs grayscale
	saturation_mean = np.mean(hsv[:, :, 1]) / 255.0
	metrics['color_saturation'] = saturation_mean

	# 6. Brightness Variance - detect irregular lighting/shading
	brightness_std = np.std(hsv[:, :, 2]) / 255.0
	metrics['brightness_variance'] = brightness_std

	# 7. Non-white background ratio
	# Detect pixels that are not close to white (assuming white = [255, 255, 255])
	white_threshold = 240
	non_white = np.any(img < white_threshold, axis=2)
	metrics['non_white_ratio'] = np.sum(non_white) / total_pixels

	# 8. Horizontal/Vertical line regularity (inverse - lower is more regular)
	# Detect if edges form regular grid patterns
	sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
	sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
	edge_direction_variance = np.std([np.abs(sobelx).mean(), np.abs(sobely).mean()])
	metrics['edge_irregularity'] = min(edge_direction_variance / 50.0, 1.0)

	return metrics

# Default weights for each component
COMPONENT_WEIGHTS = {
	'span_irregularity': 0.13,
	'color_diversity': 0.14,
	'font_diversity': 0.07,
	'image_presence': 0.11,
	'visual_entropy': 0.13,
	'color_complexity': 0.12,
	'edge_irregularity': 0.09,
	'color_saturation': 0.09,
	'non_white_background': 0.07,
	'line_separation_deficit': 0.05
}

def compute_table_complexity_score(html_string, image_path_or_array, weights=None):
	"""
	Compute a complexity score from 0 to 1 for a table.

	0 = Simple, regular matrix-like table (black/white, minimal styling, grid structure)
	1 = Complex, barely resembles a table (many colors, images, irregular structure)

	Args:
		html_string: HTML string of the table
		image_path_or_array: Path to rendered table image or numpy array
		weights: Optional dict to customize feature weights

	Returns:
		float: Complexity score between 0 and 1
		dict: Detailed breakdown of component scores
	"""

	default_weights = COMPONENT_WEIGHTS

	if weights:
		default_weights.update(weights)

	# Analyze HTML structure
	html_metrics = analyze_html_table(html_string)

	# Analyze visual properties
	visual_metrics = analyze_table_image(image_path_or_array)

	# Component scores (all normalized to 0-1)
	component_scores = {}

	# 1. Span Irregularity Score
	# Simple tables have mostly colspan=1 and rowspan=1
	# Also consider how large the spans are (larger spans = more irregular)
	total_cells = html_metrics['total_cells']
	if total_cells > 0:
		# Calculate proportion of non-regular cells
		colspan_irregularity = 1.0 - (html_metrics['colspans'].get(1, 0) / total_cells)
		rowspan_irregularity = 1.0 - (html_metrics['rowspans'].get(1, 0) / total_cells)

		# Calculate weighted average span size (penalize larger spans more)
		colspan_weighted = sum(
			(span_size - 1) * count / max(span_size, 1)
			for span_size, count in html_metrics['colspans'].items()
		) / total_cells if total_cells > 0 else 0

		rowspan_weighted = sum(
			(span_size - 1) * count / max(span_size, 1)
			for span_size, count in html_metrics['rowspans'].items()
		) / total_cells if total_cells > 0 else 0

		# Combine proportion irregularity with span size impact
		colspan_score = (colspan_irregularity * 0.5) + (min(colspan_weighted, 1.0) * 0.5)
		rowspan_score = (rowspan_irregularity * 0.5) + (min(rowspan_weighted, 1.0) * 0.5)

		component_scores['span_irregularity'] = (colspan_score + rowspan_score) / 2
	else:
		component_scores['span_irregularity'] = 0.0

	# 2. Color Diversity Score
	# Simple tables use 1-2 colors max
	bg_color_score = min((html_metrics['bg_color_count'] - 1) / 5, 1.0)
	text_color_score = min((html_metrics['text_color_count'] - 1) / 5, 1.0)
	component_scores['color_diversity'] = (bg_color_score + text_color_score) / 2

	# 3. Font Diversity Score
	# Simple tables use 1 font
	component_scores['font_diversity'] = min((html_metrics['font_style_count'] - 1) / 3, 1.0)

	# 4. Image Presence Score
	# Simple tables have no images
	# Adjusted to be less sensitive to single large images in small tables
	# and more sensitive to many images in larger tables
	if total_cells > 0:
		# Use square root to dampen the effect of single images
		# and require multiple images for high scores
		#image_ratio = html_metrics['image_count'] / max(total_cells, 1)

		# Apply diminishing returns for low cell counts
		# Tables with few cells need proportionally more images to score high
		#cell_count_factor = min(total_cells / 10, 1.0)  # Normalized by 10 cells

		# Combined score: requires both multiple images AND sufficient table complexity
		#base_score = np.sqrt(image_ratio) * cell_count_factor
		#component_scores['image_presence'] = min(base_score * 2, 1.0)
		component_scores['image_presence'] = min(html_metrics['image_count'] / (total_cells * 0.3), 1.0)
	else:
		component_scores['image_presence'] = min(html_metrics['image_count'] / 5, 1.0)

	# 5-10. Visual metrics (already normalized)
	component_scores['visual_entropy'] = visual_metrics['visual_entropy']
	component_scores['color_complexity'] = visual_metrics['color_complexity']
	component_scores['edge_irregularity'] = visual_metrics['edge_irregularity']
	component_scores['color_saturation'] = visual_metrics['color_saturation']
	component_scores['non_white_background'] = visual_metrics['non_white_ratio']
	component_scores['line_separation_deficit'] = visual_metrics['line_separation_deficit']

	return {
		'complexity_score': calc_final_score(component_scores, default_weights),
		'component_scores': component_scores,
		'weights': default_weights,
		'html_metrics': html_metrics,
		'visual_metrics': visual_metrics,
		#'interpretation': _interpret_score(final_score)
	}

def calc_final_score(component_scores, component_weights):

	# Calculate weighted final score
	final_score = sum(component_scores[key] * component_weights[key] for key in component_scores.keys())

	# Ensure score is in [0, 1]
	return max(0.0, min(1.0, final_score))


def update_image_presence_score(result_dict, weights=None):
	"""
	Update the image_presence score and final complexity_score in an existing result dictionary
	to account for table size (small tables with images should score lower).

	Args:
		result_dict (dict): Dictionary containing:
			- complexity_score: old final score
			- component_scores: dict with all component scores including 'image_presence'
			- weights: dict with weight for each component
			- html_metrics: dict with 'total_cells', 'colspans', 'rowspans', 'image_count'
			- visual_metrics: dict with visual analysis metrics

	Returns:
		dict: Updated result dictionary with corrected image_presence and complexity_score
	"""

	default_weights = COMPONENT_WEIGHTS

	if weights:
		default_weights.update(weights)

	# Extract necessary data
	html_metrics = result_dict['html_metrics']
	component_scores = result_dict['component_scores']
	weights = result_dict['weights']

	total_cells = html_metrics['total_cells']
	image_count = html_metrics['image_count']

	# 4. Image Presence Score
	# Simple tables have no images
	# Adjusted to be less sensitive to single large images in small tables
	# and more sensitive to many images in larger tables
	if total_cells > 0:
		# Use square root to dampen the effect of single images
		# and require multiple images for high scores
		image_ratio = html_metrics['image_count'] / max(total_cells, 1)

		# Apply diminishing returns for low cell counts
		# Tables with few cells need proportionally more images to score high
		cell_count_factor = min(total_cells / 10, 1.0)  # Normalized by 10 cells

		# Combined score: requires both multiple images AND sufficient table complexity
		base_score = np.sqrt(image_ratio) * cell_count_factor
		new_image_score = min(base_score * 2, 1.0)
	else:
		new_image_score = min(html_metrics['image_count'] / 5, 1.0)

	# Update the component score
	component_scores['image_presence'] = new_image_score

	# Update the result dictionary
	result_dict['component_scores'] = component_scores
	result_dict['complexity_score'] = calc_final_score(component_scores, default_weights)

	return result_dict

def _interpret_score(score):
	"""Provide a human-readable interpretation of the complexity score."""
	if score < 0.2:
		return "Very simple, regular table - minimal styling, clear grid structure"
	elif score < 0.4:
		return "Simple table - some basic styling but maintains regular structure"
	elif score < 0.6:
		return "Moderate complexity - noticeable styling and some structural variations"
	elif score < 0.8:
		return "Complex table - significant styling, colors, and irregular structure"
	else:
		return "Very complex - heavily styled, barely resembles a traditional table"


# -----------------

from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import os
from tqdm import tqdm


def process_single_table(man, existing_vf_man, db_path, pbar_lock, pbar):
	"""
	Process a single table entry for visual analysis.

	Args:
		man: Manifest entry
		existing_vf_man: Dictionary of existing visual data
		db_path: Path to database
		pbar_lock: Thread lock for progress bar updates only
		pbar: Progress bar to update

	Returns:
		tuple: (updated_man, error_id or None)
	"""
	visual_data = existing_vf_man.get(man["demeter_table_id"], {}).get("visual_data", None)
	error_id = None

	try:
		if visual_data is None:
			with get_db() as db:
				if table_exists(
						demeter_table_id=man["demeter_table_id"],
						seed_dataset=man["seed_dataset"],
						table_type="html",
						db=db
				):
					html = get_table(
						demeter_table_id=man["demeter_table_id"],
						seed_dataset=man["seed_dataset"],
						table_type="html",
						db=db,
						out_format="html"
					)
					img_path = os.path.join(
						db['db_path'],
						get_key(
							demeter_table_id=man['demeter_table_id'],
							seed_dataset=man['seed_dataset'],
							db=db
						)
					)

			# CV2 operations are thread-safe for reading different images
			if html and img_path:
				visual_data = compute_table_complexity_score(
					html_string=html,
					image_path_or_array=img_path
				)
	except Exception as e:
		error_id = man["demeter_table_id"]

	man["visual_data"] = visual_data

	# Update progress bar (lock only needed for tqdm updates)
	with pbar_lock:
		pbar.update(1)

	return man, error_id


def generate_html_visual_analysis_extra(expand_existing: bool = False, num_threads: int = 6):
	"""
	Generate visual analysis for HTML tables in parallel.

	Args:
		expand_existing: If True, expand existing cache with new entries
		num_threads: Number of parallel threads to use (default: 6)

	Returns:
		list: Updated manifest with visual data
	"""
	OUT_PATH = "./out/cache/visual_data_manifest.jsonl"
	existing_vf_man = {}

	if os.path.isfile(OUT_PATH):
		if not expand_existing:
			return load_jsonl(OUT_PATH)
		else:
			existing_vf_man = load_jsonl(
				OUT_PATH,
				indexed=True,
				id_key_name="demeter_table_id",
				append_duplicates=False
			)
			print("Expanding cached analysis...")
	else:
		print("Cached analysis not found. Generating...")

	wiki_man = load_jsonl(MANIFEST_PATH)
	# Remove TURL to speed up
	wiki_man = [
		man for man in wiki_man
		if man['seed_dataset'] != turl_utils.DATASET_NAME
	]

	errors = []
	results = [None] * len(wiki_man)  # Preserve order
	pbar_lock = Lock()  # Only needed for progress bar updates

	# Get db_path once
	with get_db() as db:
		db_path = db['db_path']

	# Create progress bar outside the executor
	with tqdm(total=len(wiki_man), desc="Processing tables", unit="table") as pbar:
		# Process tables in parallel
		with ThreadPoolExecutor(max_workers=num_threads) as executor:
			# Submit all tasks
			future_to_idx = {
				executor.submit(
					process_single_table,
					man.copy(),  # Pass a copy to avoid race conditions
					existing_vf_man,
					db_path,
					pbar_lock,  # Only for progress bar
					pbar
				): idx
				for idx, man in enumerate(wiki_man)
			}

			# Collect results
			for future in as_completed(future_to_idx):
				idx = future_to_idx[future]
				try:
					updated_man, error_id = future.result()
					results[idx] = updated_man
					if error_id:
						errors.append(error_id)
				except Exception as e:
					tqdm.write(f"Unexpected error in thread: {str(e)}")
					errors.append(wiki_man[idx]["demeter_table_id"])
					results[idx] = wiki_man[idx]
					results[idx]["visual_data"] = None

	# Save results
	save_jsonl(OUT_PATH, results)
	print(f"Errors: {len(errors)}")

	if errors:
		print(f"Failed table IDs: {errors[:10]}..." if len(errors) > 10 else f"Failed table IDs: {errors}")

	return results

def analyse_batch(jobid, manifest, out_path):
	out_path = f"{out_path}.part{jobid}"
	errors = []
	updated = []
	with get_db() as db:
		for i, man in enumerate(manifest):
			visual_data = None
			try:
				if visual_data is None and table_exists(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="html", db=db):
					html = get_table(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"], table_type="html", db=db, out_format="html")
					img_path = os.path.join(db['db_path'], get_key(demeter_table_id=man['demeter_table_id'], seed_dataset=man['seed_dataset'], db=db))
					visual_data = compute_table_complexity_score(html_string=html, image_path_or_array=img_path)
			except Exception:
				errors.append(man["demeter_table_id"])
			man["visual_data"] = visual_data
			updated.append(man)
			if i % 1000 == 0 and i != 0:
				save_jsonl(out_path, updated)
	print(f"Errors: {len(errors)}")

def generate_vc_manifest(out_path:str=VC_PATH, num_processes= 6, extend_existing:bool=False):
	OUT_PATH = out_path
	existing_vc_manifest = []
	if os.path.isfile(OUT_PATH):
		existing_vc_manifest = load_jsonl(OUT_PATH)
		if not extend_existing:
			return existing_vc_manifest
	else:
		print("Cached analysis not found. Generating...")
	idx_existing_vc_manifest = reindex_by(existing_vc_manifest, new_index_key="demeter_table_id")
	manifest = load_jsonl(MANIFEST_PATH)
	og_manifest_len = len(manifest)
	manifest = [man for man in manifest if man["demeter_table_id"] not in idx_existing_vc_manifest]
	if len(existing_vc_manifest) > 0:
		new_tables = len(manifest)
		expected_total = new_tables+len(existing_vc_manifest)
		print(f"Computing score for additonal {new_tables} examples. Should be a total of {expected_total} ({expected_total/og_manifest_len*100:.1f}% of total manifest)")

	# Include also tables from outside the manifest like MMTab
	"""
	mmtab_path = "data/Demeter/exports/used_in_experiments/MMTab_mixed-aligned"
	mmtab_tables = {}
	for pred_path in tqdm(list(Path(mmtab_path).glob('*.jsonl')), desc="Loading MMTab tables"):
		mmtab_dataset = load_jsonl(str(pred_path))
		idx_mmtab_dataset = reindex_by(mmtab_dataset, new_index_key="img_path", key_process_fn=lambda a: hashlib.md5(a.encode('utf-8')).hexdigest(), append_duplicates=False)
		for key, example in idx_mmtab_dataset.items():
			mmtab_dataset[key] = {}
	mmtab_tables = list(mmtab_tables.values())
	print(f"Including {len(mmtab_tables)} tables from MMTab")
	manifest.extend(mmtab_tables)
	"""

	chunk_manifest = list(chunks(manifest, num_processes))
	Parallel(n_jobs=num_processes)(delayed(analyse_batch)(i, man_chunk, OUT_PATH) for i, man_chunk in enumerate(chunk_manifest))
	for part_path in glob.glob(f"{OUT_PATH}.part*"):
		existing_vc_manifest.extend(load_jsonl(part_path))
	save_jsonl(OUT_PATH, existing_vc_manifest)

# -----------------

def test():
	manifest = load_jsonl(MANIFEST_PATH)
	# man = manifest[232917]
	random.seed(117)
	random.shuffle(manifest)
	results = {}
	with get_db() as db:
		for man in tqdm(manifest, total=len(manifest)):
			if table_exists(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"],
							table_type="html", db=db):
				html = get_table(demeter_table_id=man["demeter_table_id"], seed_dataset=man["seed_dataset"],
								 table_type="html", db=db, out_format="html")
				img_path = os.path.join(db['db_path'], get_key(demeter_table_id=man['demeter_table_id'],
															   seed_dataset=man['seed_dataset'], db=db))
				result = compute_table_complexity_score(html_string=html, image_path_or_array=img_path)
				shutil.copy(img_path,
							f"out/vc_analysis/{str(int(result['complexity_score'] * 10000)).zfill(4)}_{os.path.basename(img_path)}")
				results[man["demeter_table_id"]] = result
			if len(results) >= 350:
				break
	save_json("out/vc_analysis/results.json", results)

# Example usage:
# Assuming your dictionary is named `results_dict`
# plot_model_performance(results_dict)

def test_plot_performance():
	# Sample data structure
	sample_dict = {
		0: pd.DataFrame({
			'model': ['Qwen/Qwen2.5-VL-7B-Instruct', 'Qwen/Qwen2.5-VL-7B-Instruct_Unbalanced-mix'],
			'PubHealthTab': ['64.7', '[*70.2]'],
			'tabfact': ['73.9', '79.5'],
			'wikitq': ['53.4', '55.5']
		}),
		50: pd.DataFrame({
			'model': ['Qwen/Qwen2.5-VL-7B-Instruct', 'Qwen/Qwen2.5-VL-7B-Instruct_Unbalanced-mix'],
			'PubHealthTab': ['66.0', '71.5'],
			'tabfact': ['75.0', '80.2'],
			'wikitq': ['54.0', '56.0']
		}),
		100: pd.DataFrame({
			'model': ['Qwen/Qwen2.5-VL-7B-Instruct', 'Qwen/Qwen2.5-VL-7B-Instruct_Unbalanced-mix'],
			'PubHealthTab': ['67.5', '*72.8'],
			'tabfact': ['76.5', '*81.0'],
			'wikitq': ['55.0', '*57.5']
		})
	}

	plot_model_performance(sample_dict)

def extract_top(vc_path:str, total, start_from:int=0, skip_n:int=1, skip_seed_datasets:list=None, prepend_score:bool=True):
	skip_seed_datasets = [] if skip_seed_datasets is None else skip_seed_datasets
	vc_manifest = load_jsonl(vc_path)
	vc_manifest = [man for man in vc_manifest if man["seed_dataset"] not in skip_seed_datasets and man["visual_data"] is not None]
	vc_manifest = sorted(vc_manifest, key=lambda x: -1*x["visual_data"]["complexity_score"])
	out_path = os.path.join(OUT, f"vc_top_{start_from}_{start_from+total}")
	os.makedirs(out_path, exist_ok=True)
	with get_db() as db:
		for i in tqdm(range(start_from, ((start_from+total) * skip_n) + 1, skip_n), total=total): # if skip_n=20 -> 0, 20, 40, ... to avoid local clusters
			man = vc_manifest[i]
			score = man["visual_data"]["complexity_score"]
			img_path = os.path.join(db['db_path'], get_key(demeter_table_id=man['demeter_table_id'], seed_dataset=man['seed_dataset'], db=db))
			out_file_name = f"{str(int(score * 10000)).zfill(4)}_{os.path.basename(img_path)}" if prepend_score else os.path.basename(img_path)
			#out_file_name = f"{man['seed_dataset']}_{out_file_name}"
			shutil.copy(img_path, os.path.join(out_path, out_file_name))

def load_vc_scores(dataset_path:str=None, key:str = "complexity_score", vc_manifest:list = None):
	"""
	Returns all visual complexity scores in the manifest or for a given dataset dir (if the same table is reused it counts as many times as it apperars)
	:param dataset_path:
	:param key:
	:param vc_manifest:
	:return:
	"""
	if vc_manifest is None:
		vc_manifest = generate_vc_manifest()
	vc_manifest = [man for man in vc_manifest if man["visual_data"] is not None]
	if dataset_path is not None:
		idx_vc_manifest = reindex_by(vc_manifest, new_index_key="demeter_table_id", append_duplicates=False)
		all_scores = []
		for dataset_path in list(Path(dataset_path).glob('*_train.jsonl')):
			dataset = load_jsonl(str(dataset_path), load_only_these_fields={"table_id"})#, indexed=True, id_key_name="table_id", append_duplicates=False)
			all_scores.extend([idx_vc_manifest[ex['table_id']]["visual_data"][key] for ex in dataset if ex['table_id'] in idx_vc_manifest])
		return all_scores
	return [man["visual_data"][key] for man in vc_manifest]

def compare_dataset_vc_distributions(dataset_paths:list):
	THIS_CACHE_PATH = os.path.join(CACHE_PATH, "compare_dataset_vc_distributions")
	scores_cache_paths = {dataset_path: os.path.join(THIS_CACHE_PATH, f"{os.path.basename(dataset_path)}_scores.pkl") for dataset_path in dataset_paths}
	all_scores = {}
	vc_manifest = None
	for dataset_path, scores_cache_path in scores_cache_paths.items():
		if os.path.isfile(scores_cache_path):
			all_scores[dataset_path] = load_pkl(scores_cache_path)
		else:
			all_scores[dataset_path] = load_vc_scores(dataset_path=dataset_path, vc_manifest=vc_manifest)
			save_pkl(scores_cache_path, all_scores[dataset_path])

	labels = [key.split("/")[-1] for key in all_scores.keys()]
	"""
	# Create figure
	fig, axes = plt.subplots(1, 2, figsize=(16, 6))

	# Plot absolute counts
	plot_distribution_comparison(axes[0], list(all_scores.values()), labels, num_bins=20,
								 title="Distribution Comparison (Counts)")

	# Plot normalized percentages
	plot_distribution_comparison(axes[1], list(all_scores.values()), labels, num_bins=20,
								 title="Distribution Comparison (Normalized)",
								 normalize=True)

	plt.tight_layout()
	plt.show()
	"""
	# Create comparison
	fig, axes = compare_distributions(
		list(all_scores.values())[0],
		list(all_scores.values())[1],
		label1=labels[0],
		label2=labels[1],
		num_bins=20
	)

	plt.show()


import matplotlib.pyplot as plt
import numpy as np
from typing import List, Optional, Tuple


def compare_distributions(values1: List[float], values2: List[float],
						  label1: str = "Distribution 1",
						  label2: str = "Distribution 2",
						  num_bins: int = 10,
						  figsize: Tuple[int, int] = (16, 10)):
	"""
	Create a comprehensive comparison of two distributions using multiple visualization methods.
	Optimized for speed.
	"""

	# Convert to numpy arrays once (major speedup)
	arr1 = np.array(values1)
	arr2 = np.array(values2)

	# Calculate statistics using numpy (much faster)
	stats1 = {
		'n': len(arr1),
		'min': np.min(arr1),
		'max': np.max(arr1),
		'mean': np.mean(arr1),
		'median': np.median(arr1),
		'q25': np.percentile(arr1, 25),
		'q75': np.percentile(arr1, 75),
		'std': np.std(arr1)
	}

	stats2 = {
		'n': len(arr2),
		'min': np.min(arr2),
		'max': np.max(arr2),
		'mean': np.mean(arr2),
		'median': np.median(arr2),
		'q25': np.percentile(arr2, 25),
		'q75': np.percentile(arr2, 75),
		'std': np.std(arr2)
	}

	# Create figure with subplots
	fig = plt.figure(figsize=figsize)
	gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

	# Define colors
	color1 = '#003049'
	color2 = '#d62828'

	# Calculate bins once for all histograms
	global_min = min(stats1['min'], stats2['min'])
	global_max = max(stats1['max'], stats2['max'])
	bins = np.linspace(global_min, global_max, num_bins + 1)

	# Pre-calculate histogram counts (reuse across plots)
	counts1, bin_edges = np.histogram(arr1, bins=bins)
	counts2, _ = np.histogram(arr2, bins=bins)
	pct1 = (counts1 / len(arr1)) * 100
	pct2 = (counts2 / len(arr2)) * 100

	# Pre-sort arrays for CDF (only sort once)
	sorted1 = np.sort(arr1)
	sorted2 = np.sort(arr2)
	cdf1 = np.arange(1, len(sorted1) + 1) / len(sorted1) * 100
	cdf2 = np.arange(1, len(sorted2) + 1) / len(sorted2) * 100

	# ====== 1. Overlapping Histograms (Absolute) ======
	ax1 = fig.add_subplot(gs[0, 0])
	ax1.bar(bin_edges[:-1], counts1, width=np.diff(bins), align='edge',
			alpha=0.6, color=color1, label=label1, edgecolor='black', linewidth=0.8)
	ax1.bar(bin_edges[:-1], counts2, width=np.diff(bins), align='edge',
			alpha=0.6, color=color2, label=label2, edgecolor='black', linewidth=0.8)
	ax1.set_xlabel('Value', fontsize=10, fontweight='bold')
	ax1.set_ylabel('Count', fontsize=10, fontweight='bold')
	ax1.set_title('Overlapping Histograms (Absolute)', fontsize=12, fontweight='bold')
	ax1.legend()
	ax1.grid(True, alpha=0.3, axis='y')

	# ====== 2. Overlapping Histograms (Normalized) ======
	ax2 = fig.add_subplot(gs[0, 1])
	ax2.bar(bin_edges[:-1], pct1, width=np.diff(bins), align='edge',
			alpha=0.6, color=color1, label=label1, edgecolor='black', linewidth=0.8)
	ax2.bar(bin_edges[:-1], pct2, width=np.diff(bins), align='edge',
			alpha=0.6, color=color2, label=label2, edgecolor='black', linewidth=0.8)
	ax2.set_xlabel('Value', fontsize=10, fontweight='bold')
	ax2.set_ylabel('Percentage (%)', fontsize=10, fontweight='bold')
	ax2.set_title('Overlapping Histograms (Normalized)', fontsize=12, fontweight='bold')
	ax2.legend()
	ax2.grid(True, alpha=0.3, axis='y')

	# ====== 3. Box Plot Comparison ======
	ax3 = fig.add_subplot(gs[0, 2])
	bp = ax3.boxplot([arr1, arr2], labels=[label1, label2], patch_artist=True,
					 widths=0.6, showmeans=True, meanline=True)
	bp['boxes'][0].set_facecolor(color1)
	bp['boxes'][0].set_alpha(0.6)
	bp['boxes'][1].set_facecolor(color2)
	bp['boxes'][1].set_alpha(0.6)
	ax3.set_ylabel('Value', fontsize=10, fontweight='bold')
	ax3.set_title('Box Plot Comparison', fontsize=12, fontweight='bold')
	ax3.grid(True, alpha=0.3, axis='y')

	# ====== 4. Side-by-Side Bars (Absolute) ======
	ax4 = fig.add_subplot(gs[1, 0])
	x = np.arange(num_bins)
	width = 0.35
	ax4.bar(x - width / 2, counts1, width, label=label1, color=color1, alpha=0.7,
			edgecolor='black', linewidth=0.8)
	ax4.bar(x + width / 2, counts2, width, label=label2, color=color2, alpha=0.7,
			edgecolor='black', linewidth=0.8)
	ax4.set_xlabel('Bin Number', fontsize=10, fontweight='bold')
	ax4.set_ylabel('Count', fontsize=10, fontweight='bold')
	ax4.set_title('Side-by-Side Comparison (Absolute)', fontsize=12, fontweight='bold')
	ax4.set_xticks(x)
	ax4.set_xticklabels([str(i + 1) for i in range(num_bins)])
	ax4.legend()
	ax4.grid(True, alpha=0.3, axis='y')

	# ====== 5. Side-by-Side Bars (Normalized) ======
	ax5 = fig.add_subplot(gs[1, 1])
	ax5.bar(x - width / 2, pct1, width, label=label1, color=color1, alpha=0.7,
			edgecolor='black', linewidth=0.8)
	ax5.bar(x + width / 2, pct2, width, label=label2, color=color2, alpha=0.7,
			edgecolor='black', linewidth=0.8)
	ax5.set_xlabel('Bin Number', fontsize=10, fontweight='bold')
	ax5.set_ylabel('Percentage (%)', fontsize=10, fontweight='bold')
	ax5.set_title('Side-by-Side Comparison (Normalized)', fontsize=12, fontweight='bold')
	ax5.set_xticks(x)
	ax5.set_xticklabels([str(i + 1) for i in range(num_bins)])
	ax5.legend()
	ax5.grid(True, alpha=0.3, axis='y')

	# ====== 6. Cumulative Distribution Function (CDF) ======
	ax6 = fig.add_subplot(gs[1, 2])
	ax6.plot(sorted1, cdf1, color=color1, linewidth=2, label=label1, alpha=0.8)
	ax6.plot(sorted2, cdf2, color=color2, linewidth=2, label=label2, alpha=0.8)
	ax6.set_xlabel('Value', fontsize=10, fontweight='bold')
	ax6.set_ylabel('Cumulative Percentage (%)', fontsize=10, fontweight='bold')
	ax6.set_title('Cumulative Distribution Function', fontsize=12, fontweight='bold')
	ax6.legend()
	ax6.grid(True, alpha=0.3)

	# Add overall statistics text box
	stats_text = f"{label1}:\n"
	stats_text += f"  n={stats1['n']}, μ={stats1['mean']:.2f}, σ={stats1['std']:.2f}\n"
	stats_text += f"  median={stats1['median']:.2f}, range=[{stats1['min']:.2f}, {stats1['max']:.2f}]\n\n"
	stats_text += f"{label2}:\n"
	stats_text += f"  n={stats2['n']}, μ={stats2['mean']:.2f}, σ={stats2['std']:.2f}\n"
	stats_text += f"  median={stats2['median']:.2f}, range=[{stats2['min']:.2f}, {stats2['max']:.2f}]"

	fig.text(0.5, 0.02, stats_text, ha='center', fontsize=9, family='monospace',
			 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

	plt.suptitle('Comprehensive Distribution Comparison', fontsize=16, fontweight='bold', y=0.98)

	return fig, fig.axes

if __name__ == "__main__":
	#test()
	#generate_vc_manifest(out_path=VC_PATH, num_processes=6, extend_existing=True)  # Last time 321 errors
	extract_top(vc_path=VC_PATH, total=4000, start_from=0, prepend_score=False, skip_seed_datasets=[infotabs_utils.DATASET_NAME, wikibio_utils.DATASET_NAME, totto_utils.DATASET_NAME, pubtabnet_utils.DATASET_NAME, tabmwp_utils.DATASET_NAME])
	#compare_dataset_vc_distributions(["data/Demeter/exports/used_in_experiments/Balanced-original/tmp_others", "data/Demeter/exports/used_in_experiments/Balanced-original/tmp_turl"])#"data/Demeter/exports/used_in_experiments/MMTab_mixed"])
	#compare_dataset_vc_distributions(["data/Demeter/exports/used_in_experiments/Balanced-mix", "data/Demeter/exports/used_in_experiments/Unbalanced-mix"])#"data/Demeter/exports/used_in_experiments/MMTab_mixed"])