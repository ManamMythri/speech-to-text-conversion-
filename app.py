
import os
import tempfile
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor


# Model IDs
EN_TO_INDIC_MODEL = "ai4bharat/indictrans2-en-indic-1B"
INDIC_TO_EN_MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}

# Whisper language codes and IndicTrans2 language codes
LANGUAGES = {
    "hi": {"name": "Hindi", "code": "hin_Deva"},
    "ur": {"name": "Urdu", "code": "urd_Arab"},
    "bn": {"name": "Bengali", "code": "ben_Beng"},
    "pa": {"name": "Punjabi", "code": "pan_Guru"},
    "en": {"name": "English", "code": "eng_Latn"},
}

app = FastAPI(
    title="BharatVoiceAI API",
    description="Multilingual speech transcription and translation",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model instances
whisper = None

en_indic_tokenizer = None
en_indic_model = None

indic_en_tokenizer = None
indic_en_model = None

processor = None

# Protect model loading and inference on the CPU
model_lock = threading.RLock()


def load_whisper():
    global whisper

    with model_lock:
        if whisper is None:
            print("Loading Whisper model...")
            whisper = WhisperModel(
                "medium",
                device="cpu",
                compute_type="int8",
            )
            print("Whisper loaded successfully.")


def load_processor():
    global processor

    if processor is None:
        processor = IndicProcessor(inference=True)


def load_en_indic_model():
    global en_indic_tokenizer, en_indic_model

    with model_lock:
        if en_indic_model is None:
            print("Loading English-to-Indic model...")

            en_indic_tokenizer = AutoTokenizer.from_pretrained(
                EN_TO_INDIC_MODEL,
                trust_remote_code=True,
            )

            en_indic_model = AutoModelForSeq2SeqLM.from_pretrained(
                EN_TO_INDIC_MODEL,
                trust_remote_code=True,
            ).to("cpu")

            en_indic_model.eval()
            print("English-to-Indic model loaded.")

        load_processor()


def load_indic_en_model():
    global indic_en_tokenizer, indic_en_model

    with model_lock:
        if indic_en_model is None:
            print("Loading Indic-to-English model...")

            indic_en_tokenizer = AutoTokenizer.from_pretrained(
                INDIC_TO_EN_MODEL,
                trust_remote_code=True,
            )

            indic_en_model = AutoModelForSeq2SeqLM.from_pretrained(
                INDIC_TO_EN_MODEL,
                trust_remote_code=True,
            ).to("cpu")

            indic_en_model.eval()
            print("Indic-to-English model loaded.")

        load_processor()


def translate_text(text: str, src_lang: str, tgt_lang: str) -> str:
    if not text.strip():
        return ""

    if src_lang == "eng_Latn":
        load_en_indic_model()
        tokenizer = en_indic_tokenizer
        model = en_indic_model
    else:
        load_indic_en_model()
        tokenizer = indic_en_tokenizer
        model = indic_en_model

    with model_lock:
        prepared = processor.preprocess_batch(
            [text],
            src_lang=src_lang,
            tgt_lang=tgt_lang,
        )

        inputs = tokenizer(
            prepared,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        with torch.no_grad():
            output_tokens = model.generate(
                **inputs,
                max_length=128,
                num_beams=3,
            )

        decoded = tokenizer.batch_decode(
            output_tokens,
            skip_special_tokens=True,
        )

        result = processor.postprocess_batch(
            decoded,
            lang=tgt_lang,
        )

    return result[0]


@app.get("/")
def home():
    return {
        "message": "Welcome to BharatVoiceAI",
        "supported_languages": {
            code: details["name"]
            for code, details in LANGUAGES.items()
        },
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "running",
        "whisper_loaded": whisper is not None,
        "english_to_indic_loaded": en_indic_model is not None,
        "indic_to_english_loaded": indic_en_model is not None,
    }


@app.get("/languages")
def get_languages():
    return {
        code: details["name"]
        for code, details in LANGUAGES.items()
    }


@app.post("/transcribe")
def transcribe_audio(
    file: UploadFile = File(...),
    source_language: str = Form("auto"),
):
    # Validate the requested source language
    if source_language != "auto" and source_language not in LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail="Choose auto, en, hi, ur, bn, or pa.",
        )

    extension = Path(file.filename or "").suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Upload a WAV, MP3, M4A, FLAC, or OGG audio file.",
        )

    temp_path = None

    try:
        # Save the uploaded audio to a temporary file
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension,
        ) as temp_file:
            temp_path = temp_file.name

            while True:
                chunk = file.file.read(1024 * 1024)

                if not chunk:
                    break

                temp_file.write(chunk)

        if os.path.getsize(temp_path) == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded audio file is empty.",
            )

        # Load Whisper once
        load_whisper()

        # Use the selected language, or automatic detection
        selected_language = (
            source_language if source_language != "auto" else None
        )

        # Transcribe audio
        with model_lock:
            
            transcribe_options = {
                "beam_size": 5,
                "condition_on_previous_text": False,
            }

            if selected_language:
                transcribe_options["language"] = selected_language

            

            segments, info = whisper.transcribe(
                temp_path,
                **transcribe_options
            )

            segments = list(segments)

            transcript = " ".join(
                segment.text.strip() for segment in segments
            ).strip()

            print("Selected language:", selected_language or "auto")
            print("Whisper detected language:", info.language)
            print("Language confidence:", info.language_probability)
            print("Transcript:", transcript)


            # Consume the generator while inside the lock
            transcript_parts = [
                segment.text.strip()
                for segment in segments
            ]

        transcript = " ".join(
            part for part in transcript_parts if part
        ).strip()

        detected_code = info.language
        language_info = LANGUAGES.get(detected_code)

        if not transcript:
            raise HTTPException(
                status_code=422,
                detail="No speech was detected in the audio.",
            )

        # Translate based on the detected/selected source language
        translation = None
        target_language = None

        if detected_code == "en":
            translation = translate_text(
                transcript,
                src_lang="eng_Latn",
                tgt_lang="hin_Deva",
            )
            target_language = "Hindi"

        elif detected_code in {"hi", "ur", "bn", "pa"}:
            language_info = LANGUAGES[detected_code]

            translation = translate_text(
                transcript,
                src_lang=language_info["code"],
                tgt_lang="eng_Latn",
            )
            target_language = "English"

        return {
            "message": (
                "Transcription and translation completed."
                if translation
                else "Transcription completed, but no translation route is configured for the detected language."
            ),
            "detected_language": detected_code,
            "detected_language_name": (
                language_info["name"]
                if language_info
                else "Other/Unknown"
            ),
            "transcript": transcript,
            "target_language": target_language,
            "translation": translation,
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(f"Processing error: {type(exc).__name__}: {exc}")

        raise HTTPException(
            status_code=500,
            detail=(
                "Audio processing failed. Check the server terminal "
                "for the underlying error."
            ),
        ) from exc

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

        file.file.close()
