from pathlib import Path
import pickle

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocess import clean_text


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "data" / "news.csv"
MODEL_PATH = BASE_DIR.parent / "model" / "model.pkl"
VECTORIZER_PATH = BASE_DIR.parent / "model" / "vectorizer.pkl"


def main():
    # Load dataset, model, and vectorizer.
    data = pd.read_csv(DATA_PATH)

    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)

    with open(VECTORIZER_PATH, "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)

    # Clean text and convert it into TF-IDF features.
    data["text"] = data["text"].fillna("").apply(clean_text)
    X = vectorizer.transform(data["text"])
    y_true = data["label"]

    # Predict labels and calculate evaluation metrics.
    y_pred = model.predict(X)
    matrix = confusion_matrix(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred)

    print("Confusion Matrix:")
    print(matrix)
    print()
    print(f"Accuracy: {accuracy:.4f}")
    print()
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["Fake News", "Real News"]))


if __name__ == "__main__":
    main()
