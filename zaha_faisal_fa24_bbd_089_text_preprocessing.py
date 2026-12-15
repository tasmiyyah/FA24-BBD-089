"""Text cleaning shared by training and the web app (Zaha Faisal, FA24-BBD-089).

The file name uses underscores only, because Python cannot import a name with hyphens.
"""
import re

from nltk.stem.snowball import SnowballStemmer

stemmer = SnowballStemmer("english")

# Small custom list: question words and negations (how, where, not, no) are KEPT
# because they help to tell intents apart.
STOPWORDS = {"a", "an", "the", "is", "am", "are", "was", "were", "be", "been",
             "of", "to", "in", "on", "at", "and", "please", "pls", "plz"}


def clean_text(text):
    text = str(text).lower()                              # 1. lowercase
    text = re.sub(r"\{\{.*?\}\}", " ", text)              # 2. remove {{Order Number}} placeholders
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", text)  # 3. remove URLs and emails
    text = re.sub(r"[^a-z\s]", " ", text)                 # 4. remove digits and punctuation
    words = [stemmer.stem(w) for w in text.split() if w not in STOPWORDS]  # 5, 6
    return " ".join(words)                                # 7. single spaces
