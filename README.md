# BharatVoice

Hindi / Indian English / Urdu / Bengali / Punjabi speech-to-text (Whisper) + translation to English (IndicTrans2).

Order of use (Windows PowerShell, venv active):

1. `python scripts/check_env.py`
2. `huggingface-cli login`  (or `hf auth login`)
3. `python scripts/download_models.py`
4. `python scripts/transcribe.py --fleurs hi`
5. `uvicorn app.main:app --reload`  -> open http://127.0.0.1:8000  (API docs at /docs)
6. `python scripts/eval_asr.py --langs hi --n 20`
7. `pytest`

Switch to the paper's final models:

    $env:WHISPER_MODEL="large-v3"
    $env:MT_MODEL="ai4bharat/indictrans2-indic-en-1B"
