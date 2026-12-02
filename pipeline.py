"""Glues all stages together: audio -> LID -> ASR -> normalise -> translate."""
import time
from app import audio, asr, normalize, translate
from app.config import SUPPORTED


def run(source, lang=None, do_translate: bool = True, denoise: bool = False, sr: int = 16000) -> dict:
    t0 = time.time()
    y = audio.load_audio(source, denoise=denoise, sr=sr)

    confidence = 1.0
    if lang is None:
        lang, confidence = asr.detect_language(y)
    if lang not in SUPPORTED:
        raise ValueError(f"Unsupported language '{lang}'. Use one of {list(SUPPORTED)}")

    text = normalize.normalize(asr.transcribe(y, lang))
    t_asr = time.time()

    english = None
    if do_translate:
        english = text if lang == "en" else translate.to_english(text, SUPPORTED[lang])

    t1 = time.time()
    return {
        "lang_detected": lang,
        "confidence": round(float(confidence), 3),
        "transcript_native": text,
        "translation_en": english,
        "audio_seconds": round(len(y) / 16000, 2),
        "asr_seconds": round(t_asr - t0, 2),
        "total_seconds": round(t1 - t0, 2),
    }
