from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
FAKE_PATH = DATA_DIR / "FakeNews.csv"
TRUE_PATH = DATA_DIR / "TrueNews.csv"
OUTPUT_PATH = DATA_DIR / "news.csv"


def main():
    # Use headlines as the main text field because the app is often used
    # with short news titles instead of full article bodies.
    fake_news = pd.read_csv(FAKE_PATH, usecols=["title"], low_memory=False)
    true_news = pd.read_csv(TRUE_PATH, usecols=["title"], low_memory=False)

    fake_news["text"] = fake_news["title"].fillna("")
    true_news["text"] = true_news["title"].fillna("")

    fake_news["label"] = 0
    true_news["label"] = 1

    combined_data = pd.concat([fake_news, true_news], ignore_index=True)
    combined_data = combined_data.sample(frac=1, random_state=42).reset_index(drop=True)
    combined_data = combined_data[["text", "label"]]

    combined_data.to_csv(OUTPUT_PATH, index=False)
    print("Combined dataset saved successfully")


if __name__ == "__main__":
    main()
