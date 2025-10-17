import glob
import tempfile
import time
import uuid
from pathlib import Path
from typing import List

import pdfkit
from pdf2image import convert_from_path
from PyPDF2 import PdfReader
import os
import json

from selenium.webdriver import Firefox
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.webdriver import WebDriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.remote.webelement import WebElement
from PIL import Image
import io

from tools.paths import *
from datasource.utils import load_jsonl, reindex_by
from tools.utils import chunks
from joblib import Parallel, delayed
import warnings

MAX_IMAGE_PIXELS = 1_000_000_000

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS # Raise the pixel limit set a higher ceiling (we are dealing with very large images)
warnings.simplefilter('ignore', Image.DecompressionBombWarning)

CSS_FILE_PATH = "resources/default_style.css"

SIZE_A1 = "841mm"
SIZE_A2 = "594mm"
SIZE_A3 = "420mm"
SIZE_A4 = "297mm"
SIZE_A5 = "210mm"
SIZE_HUGE = "2000mm"

HTML_TEMPLATE = """
				<html lang="en">
				<head>
					<meta charset="UTF-8">
					<meta name="viewport" content="width=device-width, initial-scale=1.0">
					<style>{style}</style>
				</head>
				<body>
					{html_str}
				</body>
				</html>
				"""

PNG = "png"

class ImageRenderer:
	def __init__(self, canvas_size:str=SIZE_A4, dpi:int=120, error_report_folder_path:str= "", img_extension:str=PNG):
		self.styles = {}
		# With canvas size we can control the size of the canvas in which we render the image, for now is fixed
		# Set a large one (2000mm) in case the dataset contains large tables. The larger, the slower, 297mm is A4 height
		# It would be nice to build an 'auto' mode where the 'page-width' and 'page-height' is estimated based on the given html
		self.canvas_size = canvas_size
		self.dpi = dpi
		self.pdf_options = {
			'quiet': '',
			'encoding': 'UTF-8',
			'disable-smart-shrinking': '',
			'no-outline': None,
			'page-width': self.canvas_size,
			'page-height': self.canvas_size,
			'margin-top': '0mm',
			'margin-right': '0mm',
			'margin-bottom': '0mm',
			'margin-left': '0mm',
			"enable-local-file-access": ""
		}
		self.img_extension = img_extension
		self.error_report_folder = error_report_folder_path
		with open(CSS_FILE_PATH, 'r') as file:
			self.styles['default'] = file.read()

	def img_path(self, output_image_folder, img_id):
		return os.path.join(output_image_folder, f"{img_id}.{self.img_extension}")

	def render_html(self, html_str, output_image_path, style:str='default'):
		# Create a temporary HTML file with the CSS linked
		timestamp = int(time.time() * 1000)
		temp_initial_pdf_file = f'out/render_tmp/tmp_{timestamp}_initial.pdf'
		os.makedirs(os.path.dirname(temp_initial_pdf_file), exist_ok=True)
		temp_final_pdf_file = None

		full_html = HTML_TEMPLATE.format(style=self.styles[style], html_str=html_str)

		# Convert HTML to initial PDF
		pdfkit.from_string(full_html, temp_initial_pdf_file, options=self.pdf_options)
		#pdfkit.from_file(temp_html_file, temp_initial_pdf_file, options=self.pdf_options)

		if int(self.canvas_size.replace('mm','')) > int(SIZE_A4.replace('mm', '')):
			# If canvas size is larger than A4 we crop PDF to avoid decompression bomb
			# Get the size of the content in the initial PDF
			content_width, content_height = get_pdf_content_size(temp_initial_pdf_file)

			# Adjust the options based on the content size
			adjusted_options = self.pdf_options.copy()
			adjusted_options['page-width'] = f'{content_width / 3.78}mm'  # Convert points to mm
			adjusted_options['page-height'] = f'{content_height / 3.78}mm'  # Convert points to mm

			temp_final_pdf_file = f'out/render_tmp/tmp_{timestamp}_final.pdf'
			# Convert HTML to final PDF with adjusted size
			#pdfkit.from_file(temp_html_file, temp_final_pdf_file, options=adjusted_options)
			pdfkit.from_string(full_html, temp_final_pdf_file, options=self.pdf_options)

			# Convert PDF to images
			images = convert_from_path(temp_final_pdf_file, dpi=self.dpi)
		else:
			# Convert PDF to images
			images = convert_from_path(temp_initial_pdf_file, dpi=self.dpi)

		# Assuming the first page is the one we want (for single-page PDFs)
		if images:
			img = images[0]
			img = crop_white_margin(img)
			# Save the resulting image
			img.save(output_image_path, quality=.8)
		else:
			# We should at least have one page in the pdf
			raise Exception("PDF contains zero pages during ")

		# Clean up temporary files
		os.remove(temp_initial_pdf_file)
		if temp_final_pdf_file:
			os.remove(temp_final_pdf_file)

	def _render_html_list(self, jobid, collection:list, output_image_folder:str):
		with open(os.path.join(self.error_report_folder, f"err_{jobid}.jsonl"), 'a') as err_file:
			for img_id, html_table in collection:
				try:
					out_path = self.img_path(output_image_folder, img_id)
					self.render_html(html_table, out_path)
				except Exception as e:
					json.dump({"error":str(e), "img_id":img_id, "table":html_table}, err_file, ensure_ascii=False)
					err_file.write('\n')

	def render_html_parallel(self, collection:list, output_image_folder:str, skip_exist:bool=True):
		"""
		:param collection: list of [(tab_id, html)]
		:param output_image_folder:
		:param skip_exist:
		:return: {tab_id: img_path} of the successful images
		"""
		# Cleanup last execution error files
		Path(self.error_report_folder).mkdir(parents=True, exist_ok=True)
		last_error_files = glob.glob(os.path.join(self.error_report_folder, "*"))
		for f in last_error_files:
			os.remove(f)
		num_processes = 4#max(os.cpu_count() - 4, 1)
		# Filter out already rendered images
		if skip_exist:
			collection = [example for example in collection if not os.path.isfile(self.img_path(output_image_folder, example[0]))]
		print(f"Rendering {len(collection)} images...")
		collection_splits = list(chunks(collection, num_processes))
		#collection = collection[0:2]
		#self._render_html_list(99, collection, output_image_folder)
		Parallel(n_jobs=num_processes)(delayed(self._render_html_list)(i, split, output_image_folder) for i, split in enumerate(collection_splits))

		# Collect errors
		errors = {}
		errors_paths = glob.glob(os.path.join(self.error_report_folder, "*"))
		for file_name in errors_paths:
			errors |= reindex_by(load_jsonl(file_name), new_index_key="img_id")
		print(f"Done! Finished with {len(errors)} errors.")
		return {tab_id: self.img_path(output_image_folder, tab_id) for tab_id, _ in collection if tab_id not in errors}


def get_pdf_content_size(pdf_path):
	reader = PdfReader(pdf_path)
	page = reader.pages[0]
	width = page.mediabox.upper_right[0]
	height = page.mediabox.upper_right[1]
	return float(width), float(height)

def crop_white_margin(img):
	pixels = img.load()

	# Initialize cropping coordinates
	left, top, right, bottom = 0, 0, img.width, img.height

	# Find the right margin
	for x in range(img.width - 1, -1, -1):
		if any(pixels[x, y] != (255, 255, 255) for y in range(img.height)):
			right = x + 1
			break

	# Find the bottom margin
	for y in range(img.height - 1, -1, -1):
		if any(pixels[x, y] != (255, 255, 255) for x in range(img.width)):
			bottom = y + 1
			break

	# Apply the margin of 15 pixels
	right = min(right + 10, img.width)
	bottom = min(bottom + 10, img.height)

	# Crop the image
	return img.crop((left, top, right, bottom))


############################################################
################### FULL HTML RENDERING ###################
############################################################

CSS_LINKS = [
	'https://en.wikipedia.org/w/load.php?lang=en&modules=ext.cite.styles%7Cext.uls.interlanguage%7Cext.visualEditor.desktopArticleTarget.noscript%7Cext.wikimediaBadges%7Cext.wikimediamessages.styles%7Cjquery.makeCollapsible.styles%7Cjquery.tablesorter.styles%7Cskins.vector.icons%2Cstyles%7Cskins.vector.search.codex.styles%7Cwikibase.client.init&only=styles&skin=vector-2022',
	'https://en.wikipedia.org/w/load.php?lang=en&modules=site.styles&only=styles&skin=vector-2022']

H_CELL_CLASS = "demeter_highlighted_cell"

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
			<style>
			  .{H_CELL_CLASS} {{
				  position: relative;
				  z-index: 1;
				  box-shadow: inset 0 0 0 3px #1F51FF !important;
				  background-color: #FFFACD88 !important;
				  border: 3px solid #ff0000 !important;
			  }}
			</style>
		</head>
		<body>
			{str(html_table)}
		</body>
		</html>
		"""

def load_selenium_driver():
	options = Options()
	options.add_argument("--headless")
	service = Service(executable_path=os.environ.get("GECKODRIVER_PATH"))#"/snap/bin/geckodriver")#"/hitz_data/ialonso134/.conda/envs/Demeter/bin/geckodriver")
	return Firefox(options=options, service=service)

def get_table_element_height(table_element:WebElement, driver:WebDriver):
	return driver.execute_script("""
    var table = arguments[0];
    var rows = table.querySelectorAll('tr');
    var totalHeight = 0;

    for (var i = 0; i < rows.length; i++) {
        totalHeight += rows[i].offsetHeight;
    }

    return totalHeight;
	""", table_element)

def render_html_selenium(html_table:str, enrich:bool=True, driver:WebDriver=None, out_path:str=None, safe:bool = True) -> bytes:
	"""
	:param enrich:
	:param driver:
	:param out_dir:
	:param variant: Table variant to render (raw | highlighted)
	:param safe: True we attempt tail rendering even if the image is too large
	:return:
	"""
	quit_driver = False
	if driver is None:
		driver = load_selenium_driver()
		quit_driver = True
	#if html_table is None:
	#	html_table = get_table(example=example, demeter_id=demeter_id, demeter_table_id=demeter_table_id, seed_dataset=seed_dataset,
	#			  task=task, variant=variant, table_type="html", split=split, db=db, mode=mode, out_format="raw")
	if enrich:
		html_table = enrich_html_table(html_table)
	#rich_html_path = os.path.join(Path.cwd(), "out", "tmp", f"{demeter_table_id}.html")
	with tempfile.NamedTemporaryFile(dir=CACHE_PATH, suffix='.html', delete=True, mode='w', encoding='utf-8') as f:
		f.write(html_table)
		f.flush()
		html_table_path = f.name
		html_uri = Path(html_table_path).as_uri()
		try:
			driver.get(html_uri)
			tables: List[WebElement] = driver.find_elements(By.CLASS_NAME, 'table')
			tables.extend(driver.find_elements(By.TAG_NAME, 'table'))
			table_element = tables[0]
			# Save image
			#element_scrolable_height = driver.execute_script("return arguments[0].scrollHeight", table_element)
			#element_visible_height = table_element.size['height']
			element_size = table_element.size
			# element_height = get_table_element_height(table_element, driver)
			if element_size['width'] < 30000 and element_size['height'] < 30000:
				table_png = table_element.screenshot_as_png
			elif element_size['width'] < 60000 and element_size['height'] < 60000:
				table_png = get_screenshot_large_element(driver, table_element)
			elif not safe:
				table_png = get_screenshot_large_element(driver, table_element)
			else:
				raise ValueError(f"Table height is too large: {element_size}")
			if out_path is not None:
				Image.open(io.BytesIO(table_png)).save(out_path)
			return table_png
		finally:
			driver.delete_all_cookies()
			driver.get("about:blank")
			if quit_driver:
				driver.quit()

def set_viewport_size(driver, width=None, height=None):
	width = width or driver.execute_script("return window.innerWidth;")
	height = height or driver.execute_script("return window.innerHeight;")
	window_size = driver.execute_script("""
		return [window.outerWidth - window.innerWidth + arguments[0],
		  window.outerHeight - window.innerHeight + arguments[1]];
		""", width, height)
	driver.set_window_size(*window_size)

def get_screenshot_large_element(driver:WebDriver, element:WebElement, patch_dir:str = CACHE_PATH, save_tiles:bool = False, viewport_height:int = 1364):
	# Get element dimensions
	#total_height = driver.execute_script("return arguments[0].scrollHeight", element)
	total_height = int(element.size['height'])
	#total_width = driver.execute_script("return arguments[0].scrollWidth", element)
	total_width = int(element.size['width'])

	# Get element's position on the page (not inside the scrollable element)
	#location = element.location_once_scrolled_into_view
	location = element.location
	x_pad = location['x']
	y_pad = location['y']

	if viewport_height is not None:
		set_viewport_size(driver, width=total_width+x_pad, height=viewport_height)

	# Prepare list to store image parts
	screenshot_parts = []
	scroll_y = 0
	index = 0
	if save_tiles:
		patch_dir = os.path.join(patch_dir, str(uuid.uuid4()))
		os.makedirs(patch_dir, exist_ok=True)
	while scroll_y < total_height:
		# Scroll to position
		driver.execute_script(f"window.scrollTo(0, {scroll_y})")

		# Take full screenshot of the page and crop the element's current visible area
		png = driver.get_screenshot_as_png()
		full_img = Image.open(io.BytesIO(png))
		viewport_height = full_img.size[1]

		x = x_pad # x padding is constant
		y = y_pad if index == 0 else 0 # y padding applies only to first tile

		# Crop visible part
		cropped = full_img.crop((x, y, x + total_width, viewport_height))
		screenshot_parts.append(cropped)
		if save_tiles:
			cropped.save(os.path.join(patch_dir, f"{index}.png"))

		scroll_y += viewport_height
		index += 1
	# Get the last bit
	parts_height = sum([part.size[1] for part in screenshot_parts])
	if total_height > parts_height:
		# Scroll to position
		driver.execute_script(f"window.scrollTo(0, {total_height})")

		# Take full screenshot of the page and crop the element's current visible area
		png = driver.get_screenshot_as_png()
		full_img = Image.open(io.BytesIO(png))

		x = x_pad  # x padding is constant
		y = full_img.size[1] - (total_height - parts_height)

		# Crop visible part
		cropped = full_img.crop((x, y, x + total_width, full_img.size[1]))
		screenshot_parts.append(cropped)
		if save_tiles:
			cropped.save(os.path.join(patch_dir, f"{index+1}.png"))

	# Stitch images vertically
	total_image = Image.new('RGB', (total_width, total_height))
	current_y = 0

	for i, part in enumerate(screenshot_parts):
		if part.height > (total_height - current_y):
			y = part.height - (total_height - current_y)
			part = part.crop((0, y, part.width, part.height))
		total_image.paste(part, (0, current_y))
		current_y += part.height

	# Save final image
	#total_image.save(out_path)
	return get_png_bytes(total_image)

def get_png_bytes(image:Image):
	# Save the image to a BytesIO object
	buffer = io.BytesIO()
	image.save(buffer, format='PNG')  # or 'JPEG', etc.
	image_bytes = buffer.getvalue()

	# Optional: close the buffer if you're done with it
	buffer.close()
	return image_bytes

IMG_FORMAT_MAP = {
	b"\xFF\xD8\xFF": "jpg",
	b"\x89PNG\r\n\x1a\n": "png",
	b"GIF87a": "gif",
	b"GIF89a": "gif",
	b"RIFF": "webp",   # needs extra check for "WEBP" at byte 8
	b"BM": "bmp",
}

def detect_img_format(data: bytes) -> str | None:
	for sig, name in IMG_FORMAT_MAP.items():
		if data.startswith(sig):
			if name == "webp" and data[8:12] != b"WEBP":
				continue
			return name
	return None

from io import BytesIO
from typing import Literal
from PIL import Image, UnidentifiedImageError


from io import BytesIO
from typing import Literal

from PIL import Image, UnidentifiedImageError


def to_png_or_jpg(data: bytes, target: str, out_path:str=None, *, jpeg_quality: int = 85, png_compress_level: int = 6) -> bytes:
	"""
	Re-encode an image already held in `data` to PNG or JPEG.

	Parameters
	----------
	data : bytes
		The original image in any Pillow-readable format.
	target : {"png", "jpg", "jpeg"}
		Output format (case-insensitive).
	jpeg_quality : int, default 85
		1-95, higher = better quality / larger file.
	png_compress_level : int, default 6
		0-9, higher = smaller file / slower.

	Returns
	-------
	bytes
		The image re-encoded in the requested format.

	Raises
	------
	ValueError
		If `target` is not "png" or "jpg"/"jpeg", or if `data`
		is not a valid image.
	"""
	target = target.lower()
	if target not in ("png", "jpg", "jpeg"):
		raise ValueError("target must be 'png' or 'jpg'/'jpeg'")

	try:
		with Image.open(BytesIO(data)) as im:
			im.load()  # make sure the whole image is read

			# --- mode adjustments with *Image.convert* -------------
			"""
			if target in ("jpg", "jpeg"):
				# JPEG can't store alpha or palettes
				if im.mode in ("RGBA", "LA", "P"):
					im = im.convert("RGB")
			else:  # PNG
				# Keep transparency if present, convert P-mode + tRNS to RGBA
				if im.mode == "P" and "transparency" in im.info:
					im = im.convert("RGBA")
			"""
			# Remove transparnecy
			im = im.convert("RGB")

			# --- re-encode -----------------------------------------
			buf_path = BytesIO() if out_path is None else out_path
			if target in ("jpg", "jpeg"):
				im.save(
					buf_path,
					format="JPEG",
					quality=jpeg_quality,
					optimize=True,
					progressive=True,
				)
			else:
				im.save(
					buf_path,
					format="PNG",
					compress_level=png_compress_level,
				)
			return buf_path.getvalue() if out_path is None else out_path

	except UnidentifiedImageError as exc:
		raise ValueError("Input bytes do not represent a valid image") from exc