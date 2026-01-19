import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ===============================
# LOAD MODEL & TOKENIZER
# ===============================
MODEL_PATH = "best_indobert_model"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    return tokenizer, model

tokenizer, model = load_model()

# ===============================
# STREAMLIT UI
# ===============================
st.title("Analisis Sentimen Publik Terhadap Kebijakan PPN 12% pada Media Sosial X Menggunakan Model IndoBERT")
st.write("Model: IndoBERT")

text = st.text_area("Masukkan teks untuk dianalisis:")

label_map = {0: "Negatif", 1: "Netral", 2: "Positif"}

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

        prediction = torch.argmax(outputs.logits, dim=1).item()
        st.success(f"Hasil Prediksi: **{label_map[prediction]}**")
