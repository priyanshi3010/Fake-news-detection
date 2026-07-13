from pathlib import Path
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from preprocess import clean_text


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "data" / "news.csv"
MODEL_PATH = BASE_DIR.parent / "model" / "model.pkl"
VECTORIZER_PATH = BASE_DIR.parent / "model" / "vectorizer.pkl"


def main():
    # Load the dataset.
    data = pd.read_csv(DATA_PATH)

    # Clean the news text before training.
    data["text"] = data["text"].fillna("").apply(clean_text)

    X = data["text"]
    y = data["label"]

    # Convert text into numerical features.
    vectorizer = TfidfVectorizer(max_features=5000)
    X_vectorized = vectorizer.fit_transform(X)

    # Train the classifier.
    model = LogisticRegression()
    model.fit(X_vectorized, y)

    # Save the trained model and vectorizer.
    with open(MODEL_PATH, "wb") as model_file:
        pickle.dump(model, model_file)

    with open(VECTORIZER_PATH, "wb") as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)

    print("Model trained and saved successfully")


if __name__ == "__main__":
    main()
