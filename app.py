import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =====================
# CONFIG
# =====================
MODEL_NAME = "Masgeee/indobert-sentiment-uas"

id_to_label = {
    0: "Negatif",
    1: "Netral",
    2: "Positif"
}

# =====================
# LOAD MODEL
# =====================
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# =====================
# UI
# =====================
st.set_page_config(page_title="Analisis Sentimen PPN 12%", layout="centered")

st.title("📊 Analisis Sentimen PPN 12%")
st.write("Model: **IndoBERT Fine-Tuned**")

text = st.text_area("Masukkan teks:", height=150)

if st.button("Prediksi Sentimen"):
    if text.strip() == "":
        st.warning("Teks tidak boleh kosong.")
    else:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            conf, pred = torch.max(probs, dim=1)

        label = id_to_label[pred.item()]
        confidence = conf.item() * 100

        st.success(f"**Sentimen: {label}**")
        st.info(f"Tingkat kepercayaan: **{confidence:.2f}%**")
