import re


def normalize_text(text):
    """Normalization used for both WER alignment and phonetic scoring:
    lowercase, curly apostrophes to straight, drop characters other than
    a-z, 0-9, apostrophes and whitespace, collapse whitespace."""
    text = str(text).lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
