import os

RESOURCES = "resources"
RESOURCES_PATH = os.environ.get('TABLET_RESOURCES', default=f"{RESOURCES}/")
OUT = "out"
TABLE_DIR = f"{RESOURCES}/tables"
TMP_WIKI_IDS_PATH = f"{OUT}/tmp_wiki_ids"
TMP_CRAWLING_REPORT_PATH = "out/tmp_crawling_report"
TMP_CONVERSION_REPORT_PATH = "out/tmp_conversion_report"
TMP_TABLE_VARIANT_REPORT_PATH = "out/tmp_table_variant_report"
TMP_TABLE_RENDER_REPORT_PATH = "out/tmp_table_render_report"
CRAWLING_REPORT_PATH = "out/crawling_report.jsonl"
MANIFEST_PATH = "out/table_manifest.jsonl"
ERROR_ANALYSIS_FOLDER = "out/crawling_error_analysis/"
ALL_WIKI_IDS_PATH = "out/all_wiki_ids.jsonl"
CACHE_PATH = "out/cache/"
PREDICTIONS_PATH = "out/predictions/"
RESTORED_RECORD_PATH = "out/restored_imgs.jsonl"
VC_PATH = "./out/visual_data_manifest.jsonl"