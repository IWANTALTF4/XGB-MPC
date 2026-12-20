from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw"
DEFAULT_DATASET = RAW_DATA / "default of credit card clients.csv"
PARTITIONS = ROOT / "data" / "partitions" / "default"
RESULTS = ROOT / "artifacts" / "results"
SUMMARIES = ROOT / "artifacts" / "summaries"
PAPERS = ROOT / "papers"
