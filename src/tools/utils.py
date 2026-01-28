import html
import os
import pickle
import re
from itertools import zip_longest

import math
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from selenium.webdriver.remote.webelement import WebElement

import Levenshtein
import matplotlib.pyplot as plt
import seaborn as sns

import ijson
import jsonlines

hex_translation_table = {0xa0: ' ', 0x200b: None, 0xfeff: None}


def lists_to_html(table, header=True,
	cell_padding: str = "6px 10px",
	border_spacing: str = "0",
	cell_align: str = "center"):
	"""
	Converts a list-of-lists table into an HTML table.

	Args:
		table (list of list of str): The table data.
		header (bool): Whether the first row is a header.

	Returns:
		str: HTML representation of the table.
	"""
	# Compose common cell style
	pad_style = f"padding:{cell_padding};" if cell_padding else ""
	align_style = f"text-align:{cell_align};" if cell_align else ""
	cell_style = f' style="{pad_style}{align_style}"' if (pad_style or align_style) else ""

	table_style = f' style="border-collapse:separate;border-spacing:{border_spacing};"' \
		if border_spacing is not None else ""

	html = [f'<table {table_style}>']

	if header and table:
		html.append('<thead>')
		html.append('<tr>' + ''.join(f'<th{cell_style}>{cell}</th>' for cell in table[0]) + '</tr>')
		html.append('</thead>')
		html.append('<tbody>')
		for row in table[1:]:
			html.append('<tr>' + ''.join(f'<td{cell_style}>{cell}</td>' for cell in row) + '</tr>')
		html.append('</tbody>')
	else:
		for row in table:
			html.append('<tr>' + ''.join(f'<td{cell_style}>{cell}</td>' for cell in row) + '</tr>')

	html.append('</table>')
	return '\n'.join(html)

def markdown_table_to_html(md_table: str) -> str:
	"""
	Convert a (possibly messy) Markdown table to an HTML table string.

	Tolerances & heuristics
	-----------------------
	• Leading / trailing pipes are optional on every row.
	• Cells can be separated by `|` with any amount of surrounding space.
	• Escaped pipes (`\|`) are respected inside cell content.
	• A header-divider line of dashes/colons (e.g. `|---|:---:|`) is optional;
	  when it exists, the row immediately **above** it becomes the header.
	• Rows may hold more or fewer cells than others; they are **padded** with
	  empty cells or truncated so every row ends up the same width.
	• Blank lines are ignored.

	Parameters
	----------
	md_table : str
		The raw Markdown table text.

	Returns
	-------
	str
		A complete `<table> … </table>` HTML fragment.
	"""
	# 1 tidy up the raw text -------------------------------------------------
	lines = [ln.strip() for ln in md_table.strip().splitlines() if ln.strip()]
	if not lines:
		return ""

	# 2 helper to split a single row permissively ---------------------------
	def split_row(row: str):
		# strip optional edge pipes
		row = row[1:] if row.startswith("|") else row
		row = row[:-1] if row.endswith("|") else row
		# split on *unescaped* pipe
		parts = re.split(r'(?<!\\)\|', row)
		return [p.replace(r"\|", "|").strip() for p in parts]

	# 3 detect a “divider” row (----, :---:, etc.) --------------------------
	divider_pat = re.compile(r'^[:\-\s|]+$')   # only dashes, colons, pipes
	divider_idx = next((i for i, ln in enumerate(lines)
						if divider_pat.match(ln) and '-' in ln), None)

	header_rows, body_rows = [], []
	if divider_idx is not None and divider_idx > 0:
		header_rows = [split_row(lines[divider_idx - 1])]
		body_candidates = lines[:divider_idx - 1] + lines[divider_idx + 1:]
	else:
		body_candidates = lines

	body_rows = [split_row(l) for l in body_candidates]

	# 4 normalise row widths -------------------------------------------------
	col_count = max(len(r) for r in header_rows + body_rows)
	def pad(row): return (row + [''] * col_count)[:col_count]
	header_rows = [pad(r) for r in header_rows]
	body_rows   = [pad(r) for r in body_rows]

	# 5 build the HTML -------------------------------------------------------
	html_out = ["<table>"]
	if header_rows:
		html_out.append("<thead>")
		for row in header_rows:
			html_out.append("<tr>" +
							"".join(f"<th>{html.escape(c)}</th>" for c in row) +
							"</tr>")
		html_out.append("</thead>")
	html_out.append("<tbody>")
	for row in body_rows:
		html_out.append("<tr>" +
						"".join(f"<td>{html.escape(c)}</td>" for c in row) +
						"</tr>")
	html_out.append("</tbody>\n</table>")
	return "\n".join(html_out)

def linearize_lists_to_markdown(list_of_lists, add_header_sep:bool = False):
	res = list(zip_longest(*list_of_lists))
	res = list(map(list, zip(*res)))
	list_of_lists = [[('' if x is None else x) for x in sublist] for sublist in res]
	if len(list_of_lists) > 0 and add_header_sep:
		list_of_lists.insert(1, ['---']*len(list_of_lists[0]))
	return '\n'.join([f"| {' | '.join(sublist)} |" for sublist in list_of_lists])

def html_table_to_list_of_lists(html_table):
	table_data = []
	for row in html_table.find_all('tr'):
		row_data = []
		for cell in row.find_all(['td', 'th']):
			row_data.append(cell.get_text().strip())  # Extract text and strip whitespace
		table_data.append(row_data)

	return table_data

def numeric_only(text) -> str:
	if not isinstance(text, str):
		return text
	else:
		clean_text = ''.join(c for c in text if c.isdigit())
		return clean_text if clean_text != '' else 1

def html_table_to_list_of_lists_gpt(html):
	soup = BeautifulSoup(html, 'html.parser')
	table = soup.find('table')
	rows = table.find_all('tr')

	# First pass to get the maximum number of columns
	max_cols = 0
	for row in rows:
		cols = row.find_all(['td', 'th'])
		#col_count = sum(int(numeric_only(col.get('colspan', 1)) if col.get('colspan', 1) != '' else 1) for col in cols)
		# It's the maximum number of <td>s what matter, not the col span. If I set colspan to 99 and there are only 5 <td> the table will only show 5 columns
		col_count = len(cols)
		max_cols = max(max_cols, col_count)

	# Initialize the table with None values
	table_data = []
	for _ in range(len(rows)):
		table_data.append([None] * max_cols)

	try:
		for row_idx, row in enumerate(rows):
			cols = row.find_all(['td', 'th'])
			col_offset = 0  # Track the column offset due to colspans
			for col_idx, col in enumerate(cols):
				while table_data[row_idx][col_idx + col_offset] is not None:
					col_offset += 1  # Skip filled cells

				rowspan = min(int(numeric_only(col.get('rowspan', 1)) if col.get('rowspan', 1) != '' else 1), len(rows))
				colspan = min(int(numeric_only(col.get('colspan', 1)) if col.get('colspan', 1) != '' else 1), max_cols)
				for r in range(rowspan):
					for c in range(colspan):
							table_data[row_idx + r][col_idx + col_offset + c] = ''
				table_data[row_idx][col_idx + col_offset] = col.get_text().strip()

				col_offset += colspan - 1  # Adjust for the next cell
	except IndexError:
		# Some edge cases lead to index errors, we return what we have parsed so far
		return table_data

	return table_data

def html_table_to_markdown(table_element:WebElement=None, str_html:str=None, add_header_sep:bool = False):
	if table_element is not None:
		str_html = table_element.get_attribute('outerHTML')
	#soup = BeautifulSoup(html, 'html.parser')
	#table_html = soup.find('table')
	#table_data = html_table_to_list_of_lists(table_html)
	# Remove hex characters
	table_data = html_table_to_list_of_lists_gpt(str_html)
	add_header_sep = add_header_sep and "<thead>" in str_html # Naive, I know
	md_table = linearize_lists_to_markdown(table_data, add_header_sep)
	md_table = md_table.translate(hex_translation_table)
	return md_table

def chunks(lst, n):
	"""Yield successive n-sized chunks from lst."""
	n = min(len(lst), n)
	if n == 0:
		return []
	step = int(np.ceil(len(lst)/n))
	for i in range(0, step*n, step):
		yield lst[i:min(i + step, len(lst))]

def batches(lst, n):
	"""Yield successive n-sized chunks from lst."""
	for i in range(0, len(lst), n):
		yield lst[i:i + n]

def get_most_similar_str(reference:str, candidates:list) -> (int, str, float):
	similarities = []
	for string in candidates:
		similarity_score = 1 - (Levenshtein.distance(reference, string) / max([len(reference), len(string), 0.00000001]))
		similarities.append(similarity_score)
	# corpus_bleu(str_tables, reference)
	return np.argmax(similarities), candidates[np.argmax(similarities)], similarities[np.argmax(similarities)]

def build_log_bins(min_val:int, max_val:int, num_bins:int):
	"""
	Logarithmic series of numbers to fit min_val and max_val into num_bins bins
	:param min_val:
	:param max_val:
	:param num_bins:
	:return:
	"""
	log_min = math.log(min_val)
	log_max = math.log(max_val)
	log_range = log_max - log_min
	log_step = log_range / num_bins
	bins = [math.exp(log_min + n * log_step) for n in range(num_bins)]
	bins.append(max_val)
	return bins

def multiple_dist(df:pd.DataFrame, x_col:str, hue_col:str, hue_label:str, y_label:str, x_label:str, num_bins: int = 50, bins: list = None):
	"""
	Plots multiple overlapping distributions
	:param df: DataFrame with
	:param x_col: column name for the X axis of the histogram
	:param hue_col: Column for the categorical value that will separate different individual distributions
	:param hue_label: Text for the plot to differentiate the hue_col
	:param y_label: Text for Y axis of the plot
	:param x_label: Text for X axis of the plot
	:param num_bins: If precomputed bins are not provided, provide a number of bins and the function will calculate the limits in a log scale
	:param bins: precomputed limits of the bins
	:return:
	"""
	#df = pd.DataFrame.from_dict(data)
	if bins is None:
		bins = build_log_bins(min(df[x_col]), max(df[x_col]), num_bins)

	df[x_col] = pd.cut(df[x_col], bins=bins, labels=list(range(1, len(bins))))
	df[x_col] = pd.to_numeric(df[x_col])
	# Normalize data within each hue
	df['proportion'] = df.groupby([x_col, hue_col])[x_col].transform('count')
	df['total_docs'] = df.groupby(hue_col)['proportion'].transform('sum')
	df['proportion'] = df['proportion'] / df['total_docs'] *100
	#df = df.replace({x: x + " tokens" for x in df[hue_col].unique()})
	df[hue_label] = df[hue_col]

	sns.histplot(data=df, x=x_col, weights='proportion', hue=hue_label, discrete=True)
	plt.ylabel(y_label)
	plt.xlabel(x_label)
	plt.show()

def convert_json_to_jsonl(json_path: str, out_jsonl_path: str):
	with jsonlines.open(out_jsonl_path, mode='w') as writer:
		with open(json_path, "rb") as f_in:
			for record in ijson.items(f_in, "item"):
				writer.write(record)

def safe_file_name(input_string):
	"""
	Converts a string into a safe file name for Linux systems.

	Parameters:
		input_string (str): The original string to be converted.

	Returns:
		str: A safe file name.
	"""
	# Replace spaces with underscores
	safe_name = input_string.replace(" ", "_")

	# Remove invalid characters
	safe_name = re.sub(r'[<>:"/\\|?*]', '', safe_name)

	# Remove any control characters or invisible characters
	safe_name = re.sub(r'[\x00-\x1F\x7F]', '', safe_name)

	# Replace multiple underscores or dashes with a single one
	safe_name = re.sub(r'[_-]+', '_', safe_name)

	# Trim leading and trailing underscores or dashes
	safe_name = safe_name.strip("_-")

	# Return the cleaned and safe name
	return safe_name

def add_suffix_to_last_dir(path: str, suffix: str = "_25") -> str:
	parent, filename = os.path.split(path)
	grandparent, lastdir = os.path.split(parent)
	new_parent = os.path.join(grandparent, lastdir + suffix)
	return os.path.join(new_parent, filename)

def find_index(string:str, substring:str):
	start = string.find(substring)
	if start == -1:
		raise ValueError(f"Substring '{substring}' not found in '{string}'")
	end = start + len(substring)
	return [start, end]


def bin_by_equal_mass_log(data, num_bins=10):
	"""
	Bin dictionary keys into groups with approximately equal total mass (values).
	Bins are created on a logarithmic scale.

	Args:
		data: Dictionary with numeric keys and values
		num_bins: Number of bins to create (default: 10)

	Returns:
		List of tuples: [(bin_range, total_mass, keys_in_bin), ...]
	"""
	# Sort items by key
	sorted_items = sorted(data.items())

	# Calculate total mass and target mass per bin
	total_mass = sum(data.values())
	target_mass_per_bin = total_mass / num_bins

	# Get min and max keys (excluding 0 for log scale)
	keys = [k for k in data.keys() if k > 0]
	if not keys:
		return []

	min_key = min(keys)
	max_key = max(keys)

	# Create logarithmic bin boundaries
	log_min = math.log10(min_key) if min_key > 0 else 0
	log_max = math.log10(max_key)
	log_step = (log_max - log_min) / num_bins

	# Generate bin edges on log scale
	bin_edges = [10 ** (log_min + i * log_step) for i in range(num_bins + 1)]
	bin_edges[0] = 0  # Include 0 in the first bin
	bin_edges[-1] = float('inf')  # Ensure last bin captures everything

	# Assign items to bins and calculate mass
	bins = []
	for i in range(num_bins):
		lower = bin_edges[i]
		upper = bin_edges[i + 1]

		# Find items in this bin range
		bin_items = [(k, v) for k, v in sorted_items if lower <= k < upper]

		if bin_items:
			bin_keys = [k for k, v in bin_items]
			bin_mass = sum(v for k, v in bin_items)
			bin_range = (min(bin_keys), max(bin_keys))
			bins.append((bin_range, bin_mass, bin_keys))

	return bins


def get_bin_limits(data: list[int], num_bins: int, log_scale: bool = False) -> list[tuple[float, float]]:
	"""
	Calculate bin limits to separate a list of integers into bins.

	Parameters:
	-----------
	data : list[int]
		List of integers to be binned
	num_bins : int
		Number of bins to create
	log_scale : bool, optional
		If True, use logarithmic scaling for bin limits. Default is False (linear scaling)

	Returns:
	--------
	list[tuple[float, float]]
		List of tuples where each tuple contains (lower_limit, upper_limit) for each bin

	Examples:
	---------
	get_bin_limits([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 3)
	[(1.0, 4.0), (4.0, 7.0), (7.0, 10.0)]
	"""
	if not data:
		return []

	if num_bins <= 0:
		raise ValueError("Number of bins must be positive")

	min_val = min(data)
	max_val = max(data)

	if min_val == max_val:
		return [(float(min_val), float(max_val))]

	bin_limits = []

	if log_scale:
		if min_val <= 0:
			raise ValueError("Log scale requires all values to be positive")

		import math
		log_min = math.log10(min_val)
		log_max = math.log10(max_val)
		log_step = (log_max - log_min) / num_bins

		for i in range(num_bins):
			lower = 10 ** (log_min + i * log_step)
			upper = 10 ** (log_min + (i + 1) * log_step)
			bin_limits.append((lower, upper))
	else:
		# Linear scale
		step = (max_val - min_val) / num_bins

		for i in range(num_bins):
			lower = min_val + i * step
			upper = min_val + (i + 1) * step
			bin_limits.append((lower, upper))

	return bin_limits


def assign_to_bins(data: list[int], bin_limits: list[tuple[float, float]]) -> list[int]:
	"""
	Assign each value in data to its corresponding bin.

	Parameters:
	-----------
	data : list[int]
		List of integers to be assigned to bins
	bin_limits : list[tuple[float, float]]
		List of (lower_limit, upper_limit) tuples for each bin

	Returns:
	--------
	list[int]
		List of bin indices (0-based) corresponding to each value in data

	Examples:
	---------
	bin_limits = [(1.0, 4.0), (4.0, 7.0), (7.0, 10.0)]
	assign_to_bins([1, 3, 5, 7, 9], bin_limits)
	[0, 0, 1, 2, 2]
	"""
	bin_assignments = []

	for value in data:
		assigned = False
		for bin_idx, (lower, upper) in enumerate(bin_limits):
			# For the last bin, include the upper boundary
			if bin_idx == len(bin_limits) - 1:
				if lower <= value <= upper:
					bin_assignments.append(bin_idx)
					assigned = True
					break
			else:
				# For other bins, exclude the upper boundary
				if lower <= value < upper:
					bin_assignments.append(bin_idx)
					assigned = True
					break

		if not assigned:
			# Value is outside all bins - assign to closest
			if value < bin_limits[0][0]:
				bin_assignments.append(0)
			else:
				bin_assignments.append(len(bin_limits) - 1)

	return bin_assignments


def print_distribution(values, num_bins:int = 10):
	"""
	Print the distribution of float values in a list.
	Example:
	test_data = [1.2, 3.4, 2.1, 5.6, 3.2, 4.5, 2.8, 3.9, 4.1, 2.5,
				 3.7, 4.8, 2.3, 3.1, 4.2, 5.1, 2.9, 3.5, 4.6, 3.3]

	print_distribution(test_data)

	Args:
		values: List of float values
	"""
	if not values:
		print("Empty list - no distribution to display")
		return

	# Basic statistics
	n = len(values)
	min_val = min(values)
	max_val = max(values)
	mean = sum(values) / n
	sorted_vals = sorted(values)
	median = sorted_vals[n // 2] if n % 2 == 1 else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2

	print(f"Distribution Summary")
	print(f"{'=' * 50}")
	print(f"Count:   {n}")
	print(f"Min:     {min_val:.2f}")
	print(f"Max:     {max_val:.2f}")
	print(f"Mean:    {mean:.2f}")
	print(f"Median:  {median:.2f}")
	print(f"\nHistogram:")
	print(f"{'-' * 50}")

	# Create histogram bins
	num_bins = min(num_bins, n)  # Use up to 10 bins
	if max_val == min_val:
		print(f"All values are {min_val:.2f}")
		return

	bin_width = (max_val - min_val) / num_bins
	bins = [0] * num_bins

	# Count values in each bin
	for val in values:
		bin_idx = int((val - min_val) / bin_width)
		if bin_idx >= num_bins:  # Handle edge case for max value
			bin_idx = num_bins - 1
		bins[bin_idx] += 1

	# Find max count for scaling
	max_count = max(bins)
	bar_width = 40

	# Print histogram
	for i, count in enumerate(bins):
		bin_start = min_val + i * bin_width
		bin_end = bin_start + bin_width
		bar_length = int((count / max_count) * bar_width) if max_count > 0 else 0
		bar = '█' * bar_length
		print(f"{bin_start:7.2f} - {bin_end:7.2f} | {bar} {count}")

# Pickle
def save_pkl(path: str, data) -> None:
	os.makedirs(os.path.dirname(path), exist_ok=True)
	with open(path, "wb") as f:
		pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pkl(path: str):
	with open(path, "rb") as f:
		return pickle.load(f)