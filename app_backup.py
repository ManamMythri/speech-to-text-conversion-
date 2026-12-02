
import os
import tempfile
import threading
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from faster_whisper import WhisperModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

app = FastAPI(
    title="BharatVoiceAI API",
    description="Speech transcription and English-to-Hindi translation",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

TRANSLATION_MODEL = "ai4bharat/indictrans2-en-indic-1B"
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}

whisper = None
translator = None
tokenizer = None
processor = None
model_lock = threading.Lock()


def load_models():
    global whisper, translator, tokenizer, processor

    if whisper is not None and translator is not None:
        return

    with model_lock:
        if whisper is not None and translator is not None:
            return

        print("Loading Whisper...")
        whisper = WhisperModel(
            "small",
            device="cpu",
            compute_type="int8",
        )

        print("Loading IndicTrans2...")
        tokenizer = AutoTokenizer.from_pretrained(
            TRANSLATION_MODEL,
            trust_remote_code=True,
        )
        translator = AutoModelForSeq2SeqLM.from_pretrained(
            TRANSLATION_MODEL,
            trust_remote_code=True,
        ).to("cpu")
        translator.eval()

        processor = IndicProcessor(inference=True)
        print("All models loaded successfully.")


def translate_to_hindi(text: str) -> str:
    prepared = processor.preprocess_batch(
        [text],
        src_lang="eng_Latn",
        tgt_lang="hin_Deva",
    )

    inputs = tokenizer(
        prepared,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )

    with torch.no_grad():
        output_tokens = translator.generate(
            **inputs,
            max_length=128,
            num_beams=3,
        )

    decoded = tokenizer.batch_decode(
        output_tokens,
        skip_special_tokens=True,
    )

    return processor.postprocess_batch(
        decoded,
        lang="hin_Deva",
    )[0]


@app.get("/")
def home():
    return {
        "message": "Welcome to BharatVoiceAI",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "running",
        "models_loaded": whisper is not None and translator is not None,
    }


@app.post("/transcribe")
def transcribe_audio(file: UploadFile = File(...)):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Upload a WAV, MP3, M4A, FLAC, or OGG audio file.",
        )

    temp_path = None

    try:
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

        load_models()

        segments, info = whisper.transcribe(
            temp_path,
            beam_size=3,
        )

        transcript = " ".join(
            segment.text.strip() for segment in segments
        ).strip()

        if not transcript:
            raise HTTPException(
                status_code=422,
                detail="No speech was detected in the audio.",
            )

        translation = None
        message = "Transcription completed."

        if info.language == "en":
            translation = translate_to_hindi(transcript)
            message = "Transcription and Hindi translation completed."
        else:
            message = (
                "Transcription completed. "
                "Hindi translation currently supports English audio only."
            )

        return {
            "message": message,
            "detected_language": info.language,
            "transcript": transcript,
            "target_language": "Hindi",
            "translation": translation,
        }

    except HTTPException:
        raise
    except Exception as exc:
        print(f"Processing error: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Audio processing failed. Check the server terminal.",
        ) from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        file.file.close()
