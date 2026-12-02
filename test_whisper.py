
from faster_whisper import WhisperModel

print("Loading Whisper model...")

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

print("Whisper model loaded successfully.")

segments, info = model.transcribe(
    "sample.wav",
    beam_size=3
)

print("Detected language:", info.language)
print("Transcript:")

for segment in segments:
    print(segment.text)
