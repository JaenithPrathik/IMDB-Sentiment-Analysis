"""
Model training pipeline for sentiment analysis.
"""

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from src.config import (
    IMDB_DATASET,
    CLASSIFIERS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    MODEL_NAMES,
)

from src.preprocessing import clean_text
from src.feature_engineering import (
    fit_transform_data,
    save_vectorizer,
)

"""
Load the IMDb dataset.
"""

def load_dataset() -> pd.DataFrame:

    try:
        df = pd.read_csv(IMDB_DATASET)

        print(f"Dataset loaded successfully: {df.shape}")

        return df

    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset not found at: {IMDB_DATASET}"
        )

"""
Apply text preprocessing to the review column.
"""
        
def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:

    # Create a copy to avoid modifying the original dataframe
    df = df.copy()

    # Apply preprocessing to every review
    df["review"] = df["review"].apply(clean_text)

    return df

"""
Split the dataset into training and testing sets.
"""

def split_dataset(df: pd.DataFrame):
    X = df["review"]
    y = df["sentiment"]
    return train_test_split(
        X,y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

"""
Create all machine learning models.
"""

def create_models():
    models = {
        "Naive Bayes": MultinomialNB(),

        "Logistic Regression": LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
        ),

        "Linear SVM": LinearSVC(
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            random_state=RANDOM_STATE,
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),
    }

    return models

"""
Train all machine learning models.
"""

def train_models(X_train, y_train):
    vectorizer, X_train_features = fit_transform_data(X_train)
    save_vectorizer(vectorizer)
    models = create_models()
    trained_models = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(
            X_train_features,
            y_train,
        )

        trained_models[name] = model
    return trained_models, vectorizer

"""
Save all trained models.
"""

def save_models(trained_models):
    CLASSIFIERS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, model in trained_models.items():
        filename = MODEL_NAMES[name]
        joblib.dump(
            model,
            CLASSIFIERS_DIR / filename,
        )
        print(f"{name} saved successfully.")
        
"""
Execute the complete model training pipeline.
"""        
        
def main():
    print("=" * 60)
    print("Starting Model Training Pipeline")
    print("=" * 60)

    df = load_dataset()

    print("\nPreprocessing dataset...")
    df = preprocess_dataset(df)

    print("\nSplitting dataset...")
    X_train, X_test, y_train, y_test = split_dataset(df)

    print("\nTraining machine learning models...")
    trained_models, vectorizer = train_models(
        X_train,
        y_train,
    )

    print("\nSaving trained models...")
    save_models(trained_models)

    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)

    return (
        trained_models,
        vectorizer,
        X_test,
        y_test,
    )

if __name__ == "__main__":
    main()