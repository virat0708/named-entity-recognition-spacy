from __future__ import annotations
import json
from pathlib import Path
import spacy
from spacy.training import Example

def load_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            text = row["text"]
            for start, end, label in row.get("entities", []):
                if not (isinstance(start, int) and isinstance(end, int)
                        and 0 <= start < end <= len(text)):
                    raise ValueError(f"Invalid entity span at {path}:{line_no}: {(start, end, label)}")
                if not label:
                    raise ValueError(f"Empty entity label at {path}:{line_no}")
            records.append(row)
    return records

def make_examples(nlp, records: list[dict]) -> list[Example]:
    examples = []
    for row in records:
        doc = nlp.make_doc(row["text"])
        spans = [(start, end, label) for start, end, label in row.get("entities", [])]
        examples.append(Example.from_dict(doc, {"entities": spans}))
    return examples

def validate_dataset(records: list[dict]) -> None:
    for i, row in enumerate(records, 1):
        text = row["text"]
        spans = sorted(row.get("entities", []))
        previous_end = -1
        for start, end, label in spans:
            if start < previous_end:
                raise ValueError(f"Overlapping entities in record {i}; spaCy NER does not support overlapping spans.")
            if text[start:end] == "":
                raise ValueError(f"Empty span in record {i}.")
            previous_end = end
