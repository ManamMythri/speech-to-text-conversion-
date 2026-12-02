"""Stages 2-3: language identification and speech recognition (Whisper via faster-whisper)."""
from faster_whisper import WhisperModel
from app.config import WHISPER_MODEL, DEVICE, COMPUTE_TYPE, SUPPORTED

_model = None


def get_model() -> WhisperModel:
    global _model
    if _model is None:
        print(f"[asr] loading Whisper '{WHISPER_MODEL}' on {DEVICE} ({COMPUTE_TYPE}) ...")
        _model = WhisperModel(WHISPER_MODEL, device=DEVICE, compute_type=COMPUTE_TYPE)
    return _model


def detect_language(audio):
    """Return (lang_code, confidence), restricted to the 5 supported languages."""
    out = get_model().detect_language(audio)
    probs = out[2] if isinstance(out, tuple) and len(out) >= 3 else []
    items = probs.items() if isinstance(probs, dict) else probs
    scores = {l: p for l, p in items if l in SUPPORTED}
    if not scores:
        return "en", 0.0
    total = sum(scores.values()) or 1.0
    best = max(scores, key=scores.get)
    return best, scores[best] / total


def transcribe(audio, lang: str) -> str:
    segments, _ = get_model().transcribe(
        audio,
        language=lang,
        task="transcribe",          # NOT "translate": we want native-script text
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segments).strip()
