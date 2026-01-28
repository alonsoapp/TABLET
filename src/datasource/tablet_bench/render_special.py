from tqdm import tqdm

from datasource.dataset_loader import load_dataset
from datasource.resource_dao import add_table, get_db, get_table
from datasource.tablet_bench import utils as tabletbench_utils
from html.parser import HTMLParser
from html import escape

from tools.image.render_engine import render_html_selenium, load_selenium_driver


class StyleStripper(HTMLParser):
	def __init__(self):
		super().__init__()
		self.result = []

	def handle_starttag(self, tag, attrs):
		# Filter out style, class, and color-related attributes
		clean_attrs = []
		for attr, value in attrs:
			if attr.lower() not in ['style', 'class', 'bgcolor', 'color']:
				clean_attrs.append(f'{attr}="{escape(value, quote=True)}"')

		if clean_attrs:
			self.result.append(f'<{tag} {" ".join(clean_attrs)}>')
		else:
			self.result.append(f'<{tag}>')

	def handle_endtag(self, tag):
		self.result.append(f'</{tag}>')

	def handle_data(self, data):
		self.result.append(data)

	def get_clean_html(self):
		return ''.join(self.result)


def strip_table_styling(html_str):
	"""
	Remove all styling attributes from an HTML table string.

	Args:
		html_str: HTML string containing a table

	Returns:
		Clean HTML string without style, class, bgcolor, or color attributes
	"""
	parser = StyleStripper()
	parser.feed(html_str)
	return parser.get_clean_html()

def render_no_visual():
	tabletbench = load_dataset(tabletbench_utils.DATASET_NAME, "test")
	driver = load_selenium_driver()
	with get_db(db_dir="./data/TABLET_Bench/special_tables/no_visual/") as db:
		for example in tqdm(tabletbench, total=len(tabletbench)):
			html_key = example["table_html_path"]
			png_table = render_html_selenium(html_table=strip_table_styling(get_table(key=html_key, out_format="html")), driver=driver, safe=False, enrich=False)
			demeter_table_id = str(html_key).split('/')[-1].split('.')[0]
			add_table(table=png_table, demeter_table_id=demeter_table_id, seed_dataset=example["table_seed_dataset"], override_existing=False, db=db)

	driver.quit()


if __name__ == '__main__':
	render_no_visual()