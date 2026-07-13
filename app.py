from pathlib import Path
import pickle

import streamlit as st

from src.preprocess import clean_text


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "model" / "vectorizer.pkl"


with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

with open(VECTORIZER_PATH, "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)


st.title("Fake News Detector")

user_input = st.text_area("Enter a news headline or article text")

if st.button("Predict"):
    cleaned_text = clean_text(user_input)

    if not cleaned_text:
        st.warning("Please enter some news text.")
        st.stop()

    text_vector = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_vector)[0]

    if prediction == 1:
        st.success("Real News")
    else:
        st.error("Fake News")
