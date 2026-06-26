"""
Prediction pipeline for sentiment analysis.
"""

import joblib
import pandas as pd

from src.config import (
    CLASSIFIERS_DIR,
    BEST_MODEL_FILE,
    PREDICTIONS_DIR,
)

from src.preprocessing import clean_text

from src.feature_engineering import (
    load_vectorizer,
    transform_data,
)

"""
Load the best trained model.
"""

def load_best_model():
    model = joblib.load(CLASSIFIERS_DIR / BEST_MODEL_FILE)

    return model


"""
Predict sentiment for a single review.
"""

def predict_sentiment(text: str) -> str:
    model = load_best_model()
    vectorizer = load_vectorizer()
    cleaned_text = clean_text(text)
    features = transform_data(
        vectorizer,
        [cleaned_text],
    )
    prediction = model.predict(features)

    return prediction[0]


"""
Predict sentiment for an entire dataframe.
"""

def predict_batch(df: pd.DataFrame):
    model = load_best_model()
    vectorizer = load_vectorizer()

    df = df.copy()
    df["review"] = df["review"].apply(clean_text)
    features = transform_data(
        vectorizer,
        df["review"],
    )

    df["prediction"] = model.predict(features)

    return df


"""
Save batch predictions.
"""

def save_predictions(
    predictions_df: pd.DataFrame,
):
    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_file = (PREDICTIONS_DIR /"predictions.csv")
    predictions_df.to_csv(
        output_file,
        index=False,
    )

    print(f"Predictions saved to {output_file}")


"""
Interactive prediction.
"""

def main():
    print("=" * 60)
    print("Sentiment Prediction")
    print("=" * 60)

    while True:
        review = input("\nEnter a movie review:\n\n")
        prediction = predict_sentiment(review)
        print("\nPrediction:", prediction)
        choice = input(
            "\nPredict another review? (y/n): "
        ).lower()
        if choice != "y":
            break
    print("\nPrediction session ended.")

if __name__ == "__main__":
    main()