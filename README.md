# Fake News Detection

This project detects whether a news article is fake or real using machine learning. It uses cleaned news text, converts it into TF-IDF features, and predicts the label with a Logistic Regression model.

## Tech Stack

- Python
- pandas
- scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit

## How It Works

1. The dataset is prepared with two columns: `text` and `label`.
2. The text is cleaned using simple preprocessing.
3. `TfidfVectorizer` converts text into numerical features.
4. `LogisticRegression` learns patterns from the dataset.
5. The trained model is used in a Streamlit app to predict whether news is real or fake.

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Create the combined dataset:

```bash
python src/create_dataset.py
```

3. Train the model:

```bash
python src/train.py
```

4. Run the Streamlit app:

```bash
streamlit run app.py
```
