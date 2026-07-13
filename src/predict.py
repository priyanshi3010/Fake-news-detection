from pathlib import Path
import pickle

from preprocess import clean_text


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "model" / "model.pkl"
VECTORIZER_PATH = BASE_DIR.parent / "model" / "vectorizer.pkl"


with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

with open(VECTORIZER_PATH, "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)


def predict_news(text):
    """Predict whether a news article is real or fake."""
    cleaned_text = clean_text(text)
    text_vector = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_vector)[0]

    if prediction == 1:
        return "Real News"
    return "Fake News"


if __name__ == "__main__":
    sample_text = "Aliens landed in India"
    print(predict_news(sample_text))
