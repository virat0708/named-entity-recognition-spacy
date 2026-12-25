# Named Entity Recognition (NER) using spaCy

An end-to-end NLP portfolio project that identifies named entities in text using spaCy. It includes a custom-trained baseline, a pretrained spaCy baseline, a transfer-learning training script, held-out evaluation, command-line inference, a Streamlit interface, TXT upload and CSV export.

## Entity types
PERSON, ORG, GPE, DATE, MONEY, PRODUCT, EVENT.

## Stack
Python, spaCy 3.8, NLP, transfer learning, Streamlit, Pandas, pytest.

## Setup (Windows CMD)
```cmd
cd /d "D:\DSA\spacy_ner_advanced_project\spacy_ner_advanced"
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

If you extracted this repository to a different directory, `cd` to that directory instead.

## Train and evaluate
```cmd
python train_transfer.py
python evaluate.py
```
The fine-tuned model is saved to `models/transfer_ner`. The original model, if present, remains in `models/custom_ner`.

## Run inference
```cmd
python predict.py "Sundar Pichai is the CEO of Google and lives in California."
```

## Launch the web app
```cmd
streamlit run app.py
```
The app supports pasted text and TXT uploads, and exports detected entities to CSV.

## Tests
```cmd
pytest -q
```

## Dataset and evaluation caveat
The included dataset is a small educational seed dataset: 30 training, 5 validation and 5 test examples. It is not a benchmark and is far too small to support claims of production-level accuracy. Scores can vary substantially with such a small test set. For a credible hiring portfolio, expand the dataset with manually reviewed, diverse examples; split by source document; report per-label precision, recall and F1; and include error analysis. Do not claim a target score unless it is measured on a sufficiently large, independent test set.

## Suggested GitHub checklist
- Add a clear project description and setup instructions.
- Include screenshots of the Streamlit app.
- Include actual evaluation output and dataset split sizes.
- Explain annotation format and limitations.
- Do not upload virtual environments, secrets or personal data.

## Resume bullet (edit only after completing and verifying all listed features)
**Named Entity Recognition using spaCy | Python, NLP, Streamlit**
- Built an NLP application using spaCy to extract and classify person, organization, location, date, monetary, product and event entities from text.
- Implemented a transfer-learning workflow using a pretrained spaCy pipeline and evaluated entity-level precision, recall and F1-score.
- Developed a Streamlit interface supporting text analysis, TXT document upload and CSV export of extracted entities.
