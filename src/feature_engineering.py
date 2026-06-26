"""
Feature engineering functions for NLP projects.

This module converts cleaned text into numerical
features using TF-IDF.
"""

import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from src.config import (
    MAX_FEATURES,
    VECTORIZERS_DIR,
    TFIDF_VECTORIZER,
)

"""
Create and return a TF-IDF vectorizer.
"""

def create_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=MAX_FEATURES
    )

"""
Fit the TF-IDF vectorizer on the training text and transform the text into TF-IDF features.
"""

def fit_transform_data(text_data):    
    vectorizer = create_tfidf_vectorizer()
    features = vectorizer.fit_transform(text_data)
    return vectorizer, features

"""
Transform text data using an already trained TF-IDF vectorizer.
"""

def transform_data(vectorizer: TfidfVectorizer, text_data):
    return vectorizer.transform(text_data)

"""
Save the trained TF-IDF vectorizer.
"""

def save_vectorizer(
    vectorizer: TfidfVectorizer,
    filename: str = TFIDF_VECTORIZER,
) -> None:
    VECTORIZERS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    joblib.dump(
        vectorizer,
        VECTORIZERS_DIR / filename,
    )

"""
Load a previously saved TF-IDF vectorizer.
"""

def load_vectorizer(
    filename: str = TFIDF_VECTORIZER,
) -> TfidfVectorizer:
    return joblib.load(
        VECTORIZERS_DIR / filename,
    )