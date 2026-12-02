"""Central settings. Override any of them with environment variables."""
import os

# "small" is fast enough for CPU development. Use "large-v3" for final results.
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
# dist-200M is light for development. Use ai4bharat/indictrans2-indic-en-1B for final results.
MT_MODEL = os.getenv("MT_MODEL", "ai4bharat/indictrans2-indic-en-dist-200M")
DEVICE = os.getenv("DEVICE", "cpu")                      # "cuda" if you have an NVIDIA GPU
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8" if DEVICE == "cpu" else "float16")

# Whisper language code -> IndicTrans2 language code
SUPPORTED = {
    "hi": "hin_Deva",
    "en": "eng_Latn",
    "ur": "urd_Arab",
    "bn": "ben_Beng",
    "pa": "pan_Guru",
}
LANG_NAMES = {"hi": "Hindi", "en": "English (Indian)", "ur": "Urdu",
              "bn": "Bengali", "pa": "Punjabi"}

# Google FLEURS config names (used by the test/eval scripts)
FLEURS_CFG = {"hi": "hi_in", "en": "en_us", "ur": "ur_pk", "bn": "bn_in", "pa": "pa_in"}
