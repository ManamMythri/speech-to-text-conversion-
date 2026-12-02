"""Stage 5: Indic -> English translation with IndicTrans2."""
import re
from app.config import MT_MODEL, DEVICE

_tok = _mt = _ip = None


def _get_processor():
    try:
        from IndicTransToolkit.processor import IndicProcessor
    except ImportError:
        try:
            from IndicTransToolkit import IndicProcessor
        except ImportError as e:
            raise RuntimeError(
                "IndicTransToolkit is not installed. On Windows it needs the Microsoft C++ Build Tools "
                "(or use WSL/Colab).") from e
    return IndicProcessor(inference=True)


def _load():
    global _tok, _mt, _ip
    if _mt is None:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        print(f"[mt] loading {MT_MODEL} on {DEVICE} ...")
        _ip = _get_processor()
        _tok = AutoTokenizer.from_pretrained(MT_MODEL, trust_remote_code=True)
        _mt = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL, trust_remote_code=True).to(DEVICE)
        _mt.eval()


def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?।۔؟])\s+", text.strip())
    return [p for p in parts if p]


def to_english(text: str, src_code: str, batch_size: int = 8) -> str:
    """src_code is an IndicTrans2 code such as 'hin_Deva'."""
    import torch
    _load()
    sentences = split_sentences(text)
    if not sentences:
        return ""
    results = []
    for i in range(0, len(sentences), batch_size):
        chunk = sentences[i:i + batch_size]
        batch = _ip.preprocess_batch(chunk, src_lang=src_code, tgt_lang="eng_Latn")
        inputs = _tok(batch, return_tensors="pt", padding=True, truncation=True,
                      max_length=256).to(DEVICE)
        with torch.no_grad():
            out = _mt.generate(**inputs, num_beams=5, num_return_sequences=1, max_length=256)
        decoded = _tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        results.extend(_ip.postprocess_batch(decoded, lang="eng_Latn"))
    return " ".join(results)
