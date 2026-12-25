from pathlib import Path
import spacy
from ner_project.data_utils import load_jsonl, make_examples

ROOT = Path(__file__).parent
TEST = load_jsonl(ROOT / "data" / "test.jsonl")

def evaluate_model(name: str, model_ref: str | Path):
    ref = str(model_ref)
    is_local_path = Path(ref).exists()
    if not is_local_path and ref != "en_core_web_sm":
        print(f"\n{name}: not available ({ref})")
        return
    try:
        nlp = spacy.load(ref)
    except (OSError, IOError) as exc:
        print(f"\n{name}: could not load model: {exc}")
        return
    examples = make_examples(nlp, TEST)
    scores = nlp.evaluate(examples)
    print(f"\n{name}")
    print(f"Precision: {scores.get('ents_p', 0):.4f}")
    print(f"Recall:    {scores.get('ents_r', 0):.4f}")
    print(f"F1:        {scores.get('ents_f', 0):.4f}")
    print("Per-label:")
    for label, values in scores.get("ents_per_type", {}).items():
        print(f"  {label:12s} P={values.get('p',0):.3f} R={values.get('r',0):.3f} F1={values.get('f',0):.3f}")

def main():
    print(f"Held-out examples: {len(TEST)}")
    evaluate_model("Pretrained spaCy baseline", "en_core_web_sm")
    evaluate_model("Original custom model", ROOT / "models" / "custom_ner")
    evaluate_model("Fine-tuned transfer model", ROOT / "models" / "transfer_ner")

if __name__ == "__main__":
    main()
