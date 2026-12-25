from pathlib import Path
import pandas as pd
import streamlit as st
from predict import extract_entities, load_model

st.set_page_config(page_title="NER Studio | spaCy", page_icon="🔎", layout="wide")
st.title("Named Entity Recognition Studio")
st.caption("Custom spaCy NER • PERSON · ORG · GPE · DATE · MONEY · PRODUCT · EVENT")

@st.cache_resource
def get_nlp():
    return load_model()

try:
    nlp = get_nlp()
except Exception as exc:
    st.error(f"Model could not be loaded: {exc}")
    st.info("Train the fine-tuned model first with: python train_transfer.py")
    st.stop()

tab_text, tab_file = st.tabs(["Text input", "Upload TXT"])
with tab_text:
    text = st.text_area("Enter text", height=180,
        value="Sundar Pichai is the CEO of Google and lives in California.")
    if st.button("Extract entities", type="primary", key="text_extract"):
        if not text.strip():
            st.warning("Enter some text first.")
        else:
            entities = extract_entities(text, nlp)
            if entities:
                st.success(f"Detected {len(entities)} entities")
                st.dataframe(pd.DataFrame(entities), use_container_width=True, hide_index=True)
            else:
                st.info("No entities detected.")

with tab_file:
    uploaded = st.file_uploader("Upload a UTF-8 text file", type=["txt"])
    if uploaded is not None:
        file_text = uploaded.getvalue().decode("utf-8", errors="replace")
        st.text_area("Document preview", file_text, height=160, disabled=True)
        if st.button("Analyse document", type="primary"):
            entities = extract_entities(file_text, nlp)
            if entities:
                st.dataframe(pd.DataFrame(entities), use_container_width=True, hide_index=True)
                csv = pd.DataFrame(entities).to_csv(index=False).encode("utf-8")
                st.download_button("Download extracted entities (CSV)", csv,
                                   file_name="ner_entities.csv", mime="text/csv")
            else:
                st.info("No entities detected.")
