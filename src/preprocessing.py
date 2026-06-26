"""
Text preprocessing functions for NLP projects.

This module contains reusable functions for cleaning text
before feature extraction and model training.
"""

import re
import string

import nltk

from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

"""
Remove HTML tags from the input text.
"""

def remove_html(text: str) -> str:
    return BeautifulSoup(text, "html.parser").get_text()

"""
Remove URLs from the input text.
"""

def remove_urls(text: str) -> str:
    url_pattern = r"https?://\S+|www\.\S+"

    return re.sub(url_pattern, "", text)

"""
Remove numerical digits from the input text.
"""

def remove_numbers(text: str) -> str:
    return re.sub(r"\d+", "", text)

"""
Remove punctuation characters from the input text.
"""

def remove_punctuation(text: str) -> str:
    translator = str.maketrans("", "", string.punctuation)
    return text.translate(translator)

"""
Remove English stopwords from the input text.
"""

def remove_stopwords(text: str) -> str:
    words = text.split()
    filtered_words = [
        word for word in words
        if word.lower() not in stop_words
    ]
    return " ".join(filtered_words)

"""
Convert words to their base (lemma) form.
"""

def lemmatize_text(text: str) -> str:
    words = text.split()

    lemmatized_words = [
        lemmatizer.lemmatize(word)
        for word in words
    ]
    return " ".join(lemmatized_words)

"""
Remove extra spaces from the text.
"""

def remove_extra_spaces(text: str) -> str:
    return " ".join(text.split())

"""
    Apply the complete preprocessing pipeline to the input text.
    Steps:
    1. Remove HTML tags
    2. Remove URLs
    3. Convert text to lowercase
    4. Remove numbers
    5. Remove punctuation
    6. Remove stopwords
    7. Lemmatize words
    8. Remove extra spaces
"""

def clean_text(text: str) -> str:

    text = remove_html(text)
    text = remove_urls(text)
    text = text.lower()
    text = remove_numbers(text)
    text = remove_punctuation(text)
    text = remove_stopwords(text)
    text = lemmatize_text(text)
    text = " ".join(text.split())

    return text

if __name__ == "__main__":
    sample = """
    <p>I LOVED this movie!!!</p>
    Visit https://imdb.com
    I watched it 10 times.
    """

    print("Original Text:")
    print(sample)

    print("\nCleaned Text:")
    print(clean_text(sample))