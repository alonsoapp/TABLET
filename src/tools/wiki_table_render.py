import shutil
from collections import defaultdict
from pathlib import Path
from typing import List

import requests
from bs4 import BeautifulSoup
import imgkit
import argparse
import os
import tempfile

from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.webdriver import WebDriver
from selenium.webdriver.remote.webelement import WebElement
from PIL import Image
import io

from datasource.demeter import image_generation
from datasource.demeter.image_generation import load_selenium_driver, MANIFEST_PATH, CACHE_PATH
from datasource.utils import load_jsonl, reindex_by


def fetch_wikipedia_table(url, table_class="wikitable"):
	"""
	Fetch a table with the given class from a Wikipedia page.

	Args:
		url (str): URL of the Wikipedia page
		table_class (str): Class of the table to extract (default: "wikitable")

	Returns:
		str: HTML content of the table with Wikipedia styling
	"""
	# Get the page content
	response = requests.get(url)
	if response.status_code != 200:
		raise Exception(f"Failed to fetch the page. Status code: {response.status_code}")

	# Parse the HTML content
	soup = BeautifulSoup(response.text, 'html.parser')

	# Find the table with the specified class
	table = soup.find('table', class_=table_class)
	if not table:
		raise Exception(f"No table with class '{table_class}' found on the page")

	# Extract CSS links from the page
	css_links = []
	for link in soup.find_all('link', rel='stylesheet'):
		href = link.get('href')
		if href:
			# Handle relative URLs
			if href.startswith('//'):
				href = 'https:' + href
			css_links.append(href)

	# Create a complete HTML document with the table and styling
	html_template = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Wikipedia Table</title>
        {''.join([f'<link rel="stylesheet" href="{css}">' for css in css_links])}
        <style>
            body {{ background-color: white; padding: 20px; }}
            table {{ border-collapse: collapse; width: auto; }}
        </style>
    </head>
    <body>
        {str(table)}
    </body>
    </html>
    """

	return html_template

def fetch_style(url:str):
	response = requests.get(url)
	if response.status_code != 200:
		raise Exception(f"Failed to fetch the page. Status code: {response.status_code}")

	# Parse the HTML content
	soup = BeautifulSoup(response.text, 'html.parser')

	# Extract CSS links from the page
	css_links = []
	for link in soup.find_all('link', rel='stylesheet'):
		href = link.get('href')
		if href:
			# Handle relative URLs
			if href.startswith('//'):
				href = 'https:' + href
			css_links.append(href)
	print(css_links)


CSS_LINKS = [
	'https://en.wikipedia.org/w/load.php?lang=en&modules=ext.cite.styles%7Cext.uls.interlanguage%7Cext.visualEditor.desktopArticleTarget.noscript%7Cext.wikimediaBadges%7Cext.wikimediamessages.styles%7Cjquery.makeCollapsible.styles%7Cjquery.tablesorter.styles%7Cskins.vector.icons%2Cstyles%7Cskins.vector.search.codex.styles%7Cwikibase.client.init&only=styles&skin=vector-2022',
	'https://en.wikipedia.org/w/load.php?lang=en&modules=site.styles&only=styles&skin=vector-2022']

def enrich_html_table(html_table):
	# Naive approach to image fix
	html_table = html_table.replace("//upload.wikimedia.org", "https://upload.wikimedia.org")

	return f"""
	    <!DOCTYPE html>
	    <html>
	    <head>
	        <meta charset="UTF-8">
	        <title>Wikipedia Table</title>
	        {''.join([f'<link rel="stylesheet" href="{css}">' for css in CSS_LINKS])}
	        <style>
	            body {{ background-color: white; padding: 20px; }}
	            table {{ border-collapse: collapse; width: auto; }}
	        </style>
	    </head>
	    <body>
	        {str(html_table)}
	    </body>
	    </html>
	    """

def enrich_html_sync(html_dir:str = "out/html_sync", out_dir:str = "out/html_rich"):
	"""
	Gets all html tables in html_dir and creates an enriched version (with styles ready to render) in out_dir
	:param html_dir:
	:param out_dir:
	:return:
	"""
	folders = [d for d in os.listdir(html_dir) if os.path.isdir(os.path.join(html_dir, d))]
	for folder in folders:
		cur_html_dir = os.path.join(html_dir, folder)
		cur_out_dir = os.path.join(out_dir, folder)
		os.makedirs(cur_out_dir, exist_ok=True)
		for html_path in [f for f in Path(cur_html_dir).glob("*.html")]:
			with open(html_path, "r", encoding="utf-8") as f:
				html_table = f.read()
			if html_table:
				out_html_path = os.path.join(cur_out_dir, os.path.basename(html_path))
				rich_html_table = enrich_html_table(html_table)
				with open(out_html_path, "w", encoding='utf-8') as f:
					f.write(rich_html_table)

def create_sync(html_dir:str = "out/html_sync", out_dir:str = "out/html_rich"):
	folders = [d for d in os.listdir(html_dir) if os.path.isdir(os.path.join(html_dir, d))]
	for folder in folders:
		cur_html_dir = os.path.join(html_dir, folder)
		cur_out_dir = cur_html_dir.replace("html_sync", "img_sync")
		os.makedirs(cur_out_dir, exist_ok=True)
		for html_path in [f for f in Path(cur_html_dir).glob("*.html")]:
			out_path = os.path.join(cur_out_dir, os.path.basename(html_path).replace(".html", ".png"))
			src_path = out_path.replace("img_sync", "img")
			if os.path.isfile(src_path):
				shutil.copy(src_path, out_path)
			else:
				print(src_path)

def sync_html_img(root_dir:str = "out"):
	"""
	Checks which table do we have in html but not in img and viceversa
	:return:
	"""
	html_dir = os.path.join(root_dir, "html")
	img_dir = os.path.join(root_dir, "img")
	rec_dir = os.path.join(root_dir, "recoverable", "html")

	#report = load_jsonl(image_generation.CRAWLING_REPORT_PATH)
	#idx_report = reindex_by(report, "demeter_table_id", append_duplicates=False)

	results = {"img":defaultdict(list), "html":defaultdict(list)}
	folders = [d for d in os.listdir(html_dir) if os.path.isdir(os.path.join(html_dir, d))]
	for folder in folders:
		cur_html_dir = os.path.join(html_dir, folder)
		cur_img_dir = os.path.join(img_dir, folder)
		cur_rec_dir = os.path.join(rec_dir, folder)
		# html -> img
		for html_path in [f for f in Path(cur_html_dir).glob("*.html")]:
			demeter_table_id = str(html_path).split('/')[-1].split('.')[0]
			img_path = os.path.join(cur_img_dir, f"{demeter_table_id}.png")
			if not os.path.isfile(img_path):
				results["img"][folder].append(img_path)
				os.makedirs(cur_rec_dir, exist_ok=True)
				with open(html_path, "r", encoding="utf-8") as f:
					html_table = f.read()
				if html_table:
					rich_html_table = enrich_html_table(html_table)
					with open(os.path.join(cur_rec_dir, f"{demeter_table_id}.html"), "w", encoding='utf-8') as f:
						f.write(rich_html_table)
		# img -> html
		"""
		for img_path in [f for f in Path(cur_img_dir).glob("*.png")]:
			demeter_table_id = str(img_path).split('/')[-1].split('.')[0]
			html_path = os.path.join(cur_html_dir, f"{demeter_table_id}.html")
			if not os.path.isfile(html_path):
				results["html"][folder].append(html_path)
		"""
	print(f"HTML -> IMG\n{' '.join([f'{folder}: {len(paths)}' for folder, paths in dict(results['img']).items()])}\n")
	#print(f"IMG -> HTML\n{' '.join([f'{folder}: {len(paths)}' for folder, paths in dict(results['html']).items()])}\n")

def html_to_image(html_content, output_path):
	"""
	Convert HTML content to an image.

	Args:
		html_content (str): HTML content to convert
		output_path (str): Path to save the output image
	"""
	# Naive approach to image fix
	html_content = html_content.replace("//upload.wikimedia.org", "https://upload.wikimedia.org")
	# Create a temporary HTML file
	with tempfile.NamedTemporaryFile(suffix='.html', delete=False, mode='w', encoding='utf-8') as f:
		f.write(html_content)
		temp_html_path = f.name

	try:
		# Configure options for imgkit
		options = {
			'width': 1200,
			'quality': 100,
			'quiet': ''
		}

		# Convert HTML to image
		imgkit.from_file(temp_html_path, output_path, options=options)
		print(f"Image saved to {output_path}")
	finally:
		# Clean up temporary file
		os.unlink(temp_html_path)

def main():
	parser = argparse.ArgumentParser(description='Convert a Wikipedia table to an image.')
	parser.add_argument('--url', default='https://en.wikipedia.org/wiki/List_of_presidents_of_the_United_States', help='URL of the Wikipedia page')
	parser.add_argument('--output', '-o', default='wikipedia_table.png', help='Output image path')
	parser.add_argument('--table-class', default='wikitable', help='Class of the table to extract')

	args = parser.parse_args()

	try:
		html_content = fetch_wikipedia_table(args.url, args.table_class)
		html_to_image(html_content, args.output)
	except Exception as e:
		print(f"Error: {e}")

def render_html(example:dict, enrich:bool=True, driver:WebDriver=None, out_dir:str = "out/render_test"):
	if driver is None:
		driver = load_selenium_driver()
	seed_dataset = example["seed_dataset"]
	demeter_table_id = example['demeter_table_id']
	html_path = os.path.join(HTML_RAW_PATH, seed_dataset, f"{demeter_table_id}.html")
	if not os.path.isfile(html_path):
		raise FileNotFoundError(f"HTML not found in {html_path}")
	with open(html_path, "r", encoding="utf-8") as f:
		html_table = f.read()
		if enrich:
			html_table = enrich_html_table(html_table)
		#rich_html_path = os.path.join(Path.cwd(), "out", "tmp", f"{demeter_table_id}.html")
		with tempfile.NamedTemporaryFile(dir=CACHE_PATH, suffix='.html', delete=True, mode='w', encoding='utf-8') as f:
			f.write(html_table)
			html_table_path = f.name
			#html_table_path = "/home/alonsoapp/Developer/PhD/Projects/Demeter/out/tmpe67vpixx.html"
			html_uri = Path(html_table_path).as_uri()
			driver.get(html_uri)
			tables: List[WebElement] = driver.find_elements(By.CLASS_NAME, 'table')
			tables.extend(driver.find_elements(By.TAG_NAME, 'table'))
			table_element = tables[0]
			# Save image
			out_img_path = os.path.join(out_dir, seed_dataset)
			Path(out_img_path).mkdir(parents=True, exist_ok=True)
			img = Image.open(io.BytesIO(table_element.screenshot_as_png))
			img.save(os.path.join(out_img_path, f"{demeter_table_id}.png"))

def run():
	#manifest = load_jsonl(MANIFEST_PATH)
	manifest = [{"seed_dataset": "TURL", "demeter_table_id": "0000045b7e466c41e18f9d8bfdbcde91"}]
	driver = load_selenium_driver()
	for ex in manifest:
		render_html(ex, driver=driver)

if __name__ == "__main__":
	#main()
	#run()
	#create_sync()
	#sync_html_img()
	#fetch_style("https://en.wikipedia.org/wiki?curid=23846247&oldid=802783776")
	run()