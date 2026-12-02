
import torch
from faster_whisper import WhisperModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

TRANSLATION_MODEL = "ai4bharat/indictrans2-en-indic-1B"

def main():
    audio_path = "sample.wav"

    # 1. Load Whisper for speech recognition
    print("Loading Whisper...")
    whisper = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )

    # 2. Transcribe the audio
    print("Transcribing audio...")
    segments, info = whisper.transcribe(
        audio_path,
        beam_size=3
    )
    transcript = " ".join(
        segment.text.strip() for segment in segments
    ).strip()

    print("\nDetected language:", info.language)
    print("Transcript:", transcript)

    if not transcript:
        print("No speech was detected.")
        return

    # This first version translates English speech into Hindi.
    if info.language != "en":
        print(
            "This test currently supports English audio only. "
            "Please use an English recording."
        )
        return

    # 3. Load IndicTrans2
    print("\nLoading IndicTrans2...")
    tokenizer = AutoTokenizer.from_pretrained(
        TRANSLATION_MODEL,
        trust_remote_code=True
    )
    translator = AutoModelForSeq2SeqLM.from_pretrained(
        TRANSLATION_MODEL,
        trust_remote_code=True
    ).to("cpu")
    translator.eval()

    processor = IndicProcessor(inference=True)

    # 4. Prepare and translate the transcript
    prepared = processor.preprocess_batch(
        [transcript],
        src_lang="eng_Latn",
        tgt_lang="hin_Deva"
    )

    inputs = tokenizer(
        prepared,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    with torch.no_grad():
        output_tokens = translator.generate(
            **inputs,
            max_length=128,
            num_beams=3
        )

    translated = tokenizer.batch_decode(
        output_tokens,
        skip_special_tokens=True
    )

    translated = processor.postprocess_batch(
        translated,
        lang="hin_Deva"
    )

    print("\nHindi translation:", translated[0])


if __name__ == "__main__":
    main()
