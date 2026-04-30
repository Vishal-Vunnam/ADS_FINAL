# text cleanup functions
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


START_RE = re.compile(r"\*\*\*\s*START OF.*?\*\*\*", re.IGNORECASE)
END_RE = re.compile(r"\*\*\*\s*END OF.*?\*\*\*", re.IGNORECASE)

stop_words = None
lemmatizer = None


def setup_nltk():
    global stop_words, lemmatizer

    if stop_words is not None and lemmatizer is not None:
        return

    packages = ["stopwords", "wordnet", "omw-1.4"]
    for package in packages:
        try:
            nltk.data.find("corpora/" + package)
        except LookupError:
            pass

    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        stop_words = set()

    lemmatizer = WordNetLemmatizer()


def strip_boilerplate(raw_text):
    start = START_RE.search(raw_text)
    end = END_RE.search(raw_text)

    if not start or not end:
        raise ValueError("missing Gutenberg START/END markers")

    return raw_text[start.end():end.start()].strip()


def remove_punctuation(text):
    clean = re.sub(r"[^a-z_\s]", " ", text)
    return clean


def remove_double_space(text):
    clean = re.sub(r"\s+", " ", text)
    return clean.strip()


def clean_text(text):
    setup_nltk()

    text = text.lower()
    text = remove_punctuation(text)

    words = text.split()
    clean_words = []
    for word in words:
        if word in stop_words:
            continue
        if len(word) <= 1:
            continue
        try:
            clean_words.append(lemmatizer.lemmatize(word))
        except LookupError:
            clean_words.append(word)

    return remove_double_space(" ".join(clean_words))


def normalize(text):
    return clean_text(text)
