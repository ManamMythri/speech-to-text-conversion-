
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

MODEL_NAME = "ai4bharat/indictrans2-en-indic-1B"

device = "cpu"
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

print("Loading translation model...")
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
).to(device)

ip = IndicProcessor(inference=True)

source_text = ["How are you?"]
batch = ip.preprocess_batch(
    source_text,
    src_lang="eng_Latn",
    tgt_lang="hin_Deva"
)

inputs = tokenizer(
    batch,
    truncation=True,
    padding="longest",
    return_tensors="pt",
    return_attention_mask=True
).to(device)

with torch.no_grad():
    generated_tokens = model.generate(
        **inputs,
        max_length=128,
        num_beams=3
    )

translated = tokenizer.batch_decode(
    generated_tokens,
    skip_special_tokens=True
)

translated = ip.postprocess_batch(
    translated,
    lang="hin_Deva"
)

print("English:", source_text[0])
print("Hindi:", translated[0])
