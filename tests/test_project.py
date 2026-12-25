from pathlib import Path
from ner_project.data_utils import load_jsonl, validate_dataset

ROOT = Path(__file__).parents[1]

def test_splits_exist_and_load():
    for split in ("train", "dev", "test"):
        rows = load_jsonl(ROOT / "data" / f"{split}.jsonl")
        assert rows
        validate_dataset(rows)

def test_spans_match_text():
    rows = load_jsonl(ROOT / "data" / "train.jsonl")
    for row in rows:
        for start, end, label in row["entities"]:
            assert row["text"][start:end].strip()
            assert label in {"PERSON", "ORG", "GPE", "DATE", "MONEY", "PRODUCT", "EVENT"}
