from __future__ import annotations
import argparse
from pathlib import Path
import spacy

ROOT = Path(__file__).parent
DEFAULT_MODEL = ROOT / "models" / "transfer_ner"

def load_model(model_path: str | Path | None = None):
    path = Path(model_path) if model_path else DEFAULT_MODEL
    if not path.exists():
        raise FileNotFoundError("Fine-tuned model not found. Run: python train_transfer.py")
    return spacy.load(path)

def extract_entities(text: str, nlp=None) -> list[dict]:
    nlp = nlp or load_model()
    doc = nlp(text)
    return [{
        "text": ent.text,
        "label": ent.label_,
        "start": ent.start_char,
        "end": ent.end_char
    } for ent in doc.ents]

def main():
    parser = argparse.ArgumentParser(description="Named Entity Recognition using spaCy")
    parser.add_argument("text", nargs="*", help="Text to analyse")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to spaCy model")
    args = parser.parse_args()
    text = " ".join(args.text) or input("Enter text: ")
    for ent in extract_entities(text, load_model(args.model)):
        print(f"{ent['text']:<32} {ent['label']:<12} [{ent['start']}:{ent['end']}]")

if __name__ == "__main__":
    main()
