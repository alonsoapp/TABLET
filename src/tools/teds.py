# Copyright 2020 IBM
# Author: peter.zhong@au1.ibm.com
#
# This is free software; you can redistribute it and/or modify
# it under the terms of the Apache 2.0 License.
#
# This software is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# Apache 2.0 License for more details.

import distance
from apted import APTED, Config
from apted.helpers import Tree
from lxml import etree, html
from collections import deque
#from parallel import parallel_process
from tqdm import tqdm
from lxml import html
import re

# Optional deps:
#   pip install markdown pypandoc
# If you don't want pypandoc, the code below has a tiny LaTeX tabular fallback.

def _markdown_to_html(s: str) -> str:
	try:
		import markdown as md
	except ImportError:
		raise RuntimeError("Please `pip install markdown` to parse Markdown.")
	return md.markdown(
		s,
		extensions=[
			"tables",          # GitHub-style tables
			"fenced_code",
			"toc",
			"sane_lists",
			"nl2br"
		]
	)

def _latex_to_html_pandoc(s: str) -> str:
	try:
		import pypandoc
	except ImportError:
		return None
	try:
		# relies on pandoc being installed on the system
		return pypandoc.convert_text(s, to="html", format="latex")
	except Exception:
		return None

# Extremely small fallback for very simple \begin{tabular}...\end{tabular} only.
# It strips \hline and ignores most LaTeX formatting.
def _latex_tabular_fallback_to_html(s: str) -> str:
	tab_match = re.search(r"\\begin{tabular}[^}]*}(.*?)\\end{tabular}", s, flags=re.S)
	if not tab_match:
		return None
	body = tab_match.group(1)
	rows = []
	# split on \\ not preceded by backslash
	for row in re.split(r"(?<!\\)\\\\", body):
		row = row.strip()
		if not row or r"\hline" in row:
			row = row.replace(r"\hline", "").strip()
		if not row:
			continue
		cells = [c.strip() for c in re.split(r"(?<!\\)&", row)]
		rows.append(cells)

	# build html table
	out = ["<table>", "<tbody>"]
	for r in rows:
		out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>")
	out.extend(["</tbody>", "</table>"])
	return "\n".join(out)

def _looks_like_html(s: str) -> bool:
	# fast checks for actual HTML fragments
	return s.lstrip().startswith("<") and ("</" in s or "/>" in s)

def _looks_like_latex(s: str) -> bool:
	return "\\begin{tabular" in s or "\\begin{table" in s or "\\documentclass" in s

def _looks_like_markdown(s: str) -> bool:
	# very lightweight checks
	s2 = s.strip()
	if re.search(r"^\s*#\s+\S", s2, flags=re.M):
		return True
	if re.search(r"^\s*\|.*\|\s*$", s2, flags=re.M) and "---" in s2:
		return True  # pipe table
	if re.search(r"^\s*[-*+]\s+\S", s2, flags=re.M):
		return True
	return False

def parse_pred_to_html_element(pred_str: str):
	pred_str = pred_str.strip()

	# 1) If it's already HTML, just parse it.
	if _looks_like_html(pred_str):
		return html.document_fromstring(pred_str, parser=html.HTMLParser(remove_comments=True, encoding="utf-8"))

	# 2) If it looks like LaTeX, try pandoc; if that fails, use the tiny tabular fallback.
	if _looks_like_latex(pred_str):
		html_str = _latex_to_html_pandoc(pred_str)
		if html_str is None:
			html_str = _latex_tabular_fallback_to_html(pred_str)
			if html_str is None:
				return html.document_fromstring("<table></table>", parser=html.HTMLParser(remove_comments=True, encoding="utf-8"))
				#raise RuntimeError("Couldn't convert LaTeX to HTML. Install pandoc+pypandoc for robust conversion.")
		# Wrap into a full document so <body> exists
		return html.document_fromstring(html_str, parser=html.HTMLParser(remove_comments=True, encoding="utf-8"))

	# 3) Otherwise, treat it as Markdown by default.
	if _looks_like_markdown(pred_str) or True:
		html_str = _markdown_to_html(pred_str)
		return html.document_fromstring(html_str, parser=html.HTMLParser(remove_comments=True, encoding="utf-8"))


class TableTree(Tree):
	def __init__(self, tag, colspan=None, rowspan=None, content=None, *children):
		self.tag = tag
		self.colspan = colspan
		self.rowspan = rowspan
		self.content = content
		self.children = list(children)

	def bracket(self):
		"""Show tree using brackets notation"""
		if self.tag == 'td':
			result = '"tag": %s, "colspan": %d, "rowspan": %d, "text": %s' % \
					 (self.tag, self.colspan, self.rowspan, self.content)
		else:
			result = '"tag": %s' % self.tag
		for child in self.children:
			result += child.bracket()
		return "{{{}}}".format(result)


class CustomConfig(Config):
	@staticmethod
	def maximum(*sequences):
		"""Get maximum possible value
		"""
		return max(map(len, sequences))

	def normalized_distance(self, *sequences):
		"""Get distance from 0 to 1
		"""
		return float(distance.levenshtein(*sequences)) / self.maximum(*sequences)

	def rename(self, node1, node2):
		"""Compares attributes of trees"""
		if (node1.tag != node2.tag) or (node1.colspan != node2.colspan) or (node1.rowspan != node2.rowspan):
			return 1.
		if node1.tag == 'td':
			if node1.content or node2.content:
				return self.normalized_distance(node1.content, node2.content)
		return 0.


class TEDS(object):
	''' Tree Edit Distance basead Similarity
	'''
	def __init__(self, structure_only=False, n_jobs=1, ignore_nodes=None):
		assert isinstance(n_jobs, int) and (n_jobs >= 1), 'n_jobs must be an integer greather than 1'
		self.structure_only = structure_only
		self.n_jobs = n_jobs
		self.ignore_nodes = ignore_nodes
		self.__tokens__ = []

	def tokenize(self, node):
		''' Tokenizes table cells
		'''
		self.__tokens__.append('<%s>' % node.tag)
		if node.text is not None:
			self.__tokens__ += list(node.text)
		for n in node.getchildren():
			self.tokenize(n)
		if node.tag != 'unk':
			self.__tokens__.append('</%s>' % node.tag)
		if node.tag != 'td' and node.tail is not None:
			self.__tokens__ += list(node.tail)

	def load_html_tree(self, node, parent=None):
		''' Converts HTML tree to the format required by apted
		'''
		global __tokens__
		if node.tag == 'td':
			if self.structure_only:
				cell = []
			else:
				self.__tokens__ = []
				self.tokenize(node)
				cell = self.__tokens__[1:-1].copy()
			new_node = TableTree(node.tag,
								 int(node.attrib.get('colspan', '1')),
								 int(node.attrib.get('rowspan', '1')),
								 cell, *deque())
		else:
			new_node = TableTree(node.tag, None, None, None, *deque())
		if parent is not None:
			parent.children.append(new_node)
		if node.tag != 'td':
			for n in node.getchildren():
				self.load_html_tree(n, new_node)
		if parent is None:
			return new_node

	def evaluate(self, pred, true):
		''' Computes TEDS score between the prediction and the ground truth of a
			given sample
		'''
		try:
			if (not pred) or (not true):
				return 0.0
			parser = html.HTMLParser(remove_comments=True, encoding='utf-8')
			#pred = html.fromstring(pred, parser=parser)
			#true = html.fromstring(true, parser=parser)
			pred = parse_pred_to_html_element(pred)
			true = parse_pred_to_html_element(true)
			#pred = html.document_fromstring(pred, parser=parser)
			#true = html.document_fromstring(true, parser=parser)
			#print("pred:",pred)
			#print("true:",true)
			if pred.xpath('//table') and true.xpath('//table'):
				pred = pred.xpath('//table')[0]
				true = true.xpath('//table')[0]
				if self.ignore_nodes:
					etree.strip_tags(pred, *self.ignore_nodes)
					etree.strip_tags(true, *self.ignore_nodes)
				n_nodes_pred = len(pred.xpath(".//*"))
				n_nodes_true = len(true.xpath(".//*"))
				n_nodes = max(n_nodes_pred, n_nodes_true)
				tree_pred = self.load_html_tree(pred)
				tree_true = self.load_html_tree(true)
				distance = APTED(tree_pred, tree_true, CustomConfig()).compute_edit_distance()
				return 1.0 - (float(distance) / n_nodes)
			else:
				return 0.0
		except:
			return 0.0

	def batch_evaluate(self, pred_json, true_json):
		''' Computes TEDS score between the prediction and the ground truth of
			a batch of samples
			@params pred_json: {'FILENAME': 'HTML CODE', ...}
			@params true_json: {'FILENAME': {'html': 'HTML CODE'}, ...}
			@output: {'FILENAME': 'TEDS SCORE', ...}
		'''
		samples = true_json.keys()
		if self.n_jobs == 1:
			scores = [self.evaluate(pred_json.get(filename, ''), true_json[filename]['html']) for filename in tqdm(samples)]
		else:
			#inputs = [{'pred': pred_json.get(filename, ''), 'true': true_json[filename]['html']} for filename in samples]
			inputs = [{'pred': pred_json.get(filename, ''), 'true': true_json[filename]} for filename in samples]
			scores = parallel_process(inputs, self.evaluate, use_kwargs=True, n_jobs=self.n_jobs, front_num=1)
		scores = dict(zip(samples, scores))
		return scores

if __name__ == '__main__':
	import json
	import pprint
	pred_json = '<table border="1" cellspacing="0">\n<tr> <th colspan="2"> Minutes spent practicing </th> </tr><tr> <th> Day </th> <th> Minutes </th></tr>\n<tr> <td> Saturday </td> <td> 93 </td></tr>\n<tr> <td> Sunday </td> <td> 94 </td></tr>\n<tr> <td> Monday </td> <td> 96 </td></tr>\n<tr> <td> Tuesday </td> <td> 90 </td></tr>\n</table>'
	true_json = '<table border="1" cellspacing="0">\n</tr><tr> <th> Day </th> <th> Minutes </th></tr>\n<tr> <td> Saturday </td> <td> 93 </td></tr>\n<tr> <td> Sunday </td> <td> 94 </td></tr>\n<tr> <td> Monday </td> <td> 96 </td></tr>\n<tr> <td> Tuesday </td> <td> 90 </td></tr>\n</table>'

	teds = TEDS()
	#teds.batch_evaluate(pred_json, true_json)
	scores = teds.evaluate(pred_json, true_json)
	pp = pprint.PrettyPrinter()
	pp.pprint(scores)