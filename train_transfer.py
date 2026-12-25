from __future__ import annotations
import random
from pathlib import Path
import spacy
from spacy.util import minibatch
from ner_project.data_utils import load_jsonl, make_examples, validate_dataset

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUTPUT = ROOT / "models" / "transfer_ner"

def main():
    random.seed(42)
    train_rows = load_jsonl(DATA / "train.jsonl")
    dev_rows = load_jsonl(DATA / "dev.jsonl")
    validate_dataset(train_rows)
    validate_dataset(dev_rows)

    print("Loading en_core_web_sm...")
    nlp = spacy.load("en_core_web_sm")
    ner = nlp.get_pipe("ner")
    labels = sorted({label for row in train_rows for _, _, label in row["entities"]})
    missing = set(labels) - set(ner.labels)
    if missing:
        raise ValueError(f"Pretrained NER is missing labels: {sorted(missing)}")

    train_examples = make_examples(nlp, train_rows)
    dev_examples = make_examples(nlp, dev_rows)
    optimizer = nlp.resume_training()
    optimizer.learn_rate = 0.00005

    best_f1 = -1.0
    epochs = 20
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Update only the NER component; preserve the other pretrained pipeline components.
    with nlp.select_pipes(enable=["ner"]):
        for epoch in range(epochs):
            random.shuffle(train_examples)
            losses = {}
            for batch in minibatch(train_examples, size=4):
                nlp.update(batch, sgd=optimizer, drop=0.15, losses=losses)

            scores = nlp.evaluate(dev_examples)
            f1 = float(scores.get("ents_f", 0.0))
            print(f"Epoch {epoch+1:02d}/{epochs} | loss={losses.get('ner', 0):.4f} | dev_F1={f1:.4f}")

            if f1 > best_f1:
                best_f1 = f1
                nlp.to_disk(OUTPUT)
                print("  Saved new best validation checkpoint.")

    print(f"\nBest validation F1: {best_f1:.4f}")
    print(f"Saved model: {OUTPUT}")

if __name__ == "__main__":
    main()
