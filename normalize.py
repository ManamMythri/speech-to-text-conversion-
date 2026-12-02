"""Stage 4: Unicode / whitespace clean-up of ASR output."""
import re
import unicodedata


def normalize(text: str) -> str:
    """Light clean-up for display and translation (keeps punctuation and ZWNJ/ZWJ)."""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_scoring(text: str, lang: str = "") -> str:
    """Stronger normalisation used ONLY when computing WER/CER (apply to refs and hyps alike).
    Removes punctuation/symbols by Unicode category so Indic vowel signs are kept."""
    text = unicodedata.normalize("NFC", text)
    if lang == "en":
        text = text.lower()
    text = "".join(" " if unicodedata.category(c)[0] in ("P", "S") else c for c in text)
    return re.sub(r"\s+", " ", text).strip()
