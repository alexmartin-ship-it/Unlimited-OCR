import base64
import json
import mimetypes
import sys
import requests


from sglang.srt.sampling.custom_logit_processor import DeepseekOCRNoRepeatNGramLogitProcessor

SERVER = "http://127.0.0.1:10000/v1/chat/completions"
MODEL = "Unlimited-OCR"

image_path = sys.argv[1]

# mime = mimetypes.guess_type(image_path)[0] or "image/png"
# with open(image_path, "rb") as f:
#     b64 = base64.b64encode(f.read()).decode("utf-8")

from PIL import Image
import io

MAX_SIDE = 1000  # try 1200 or 1000 if still too large

img = Image.open(image_path).convert("RGB")
img.thumbnail((MAX_SIDE, MAX_SIDE))

buf = io.BytesIO()
img.save(buf, format="JPEG", quality=90)
b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
mime = "image/jpeg"

payload = {
    "model": MODEL,
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "document parsing."},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ],
    }],
    "temperature": 0,
    "max_tokens": 512,
    "skip_special_tokens": False,
    "images_config": {"image_mode": "gundam"},
    "custom_logit_processor": DeepseekOCRNoRepeatNGramLogitProcessor.to_str(),
    "custom_params": {
        "ngram_size": 35,
        "window_size": 128,
    },
    "stream": True,
}

with requests.post(SERVER, json=payload, stream=True, timeout=300) as r:

    if not r.ok:
        print(r.status_code)
        print(r.text[:4000])
        r.raise_for_status()

    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break

        obj = json.loads(data)
        delta = obj["choices"][0].get("delta", {})
        text = delta.get("content")
        if text:
            print(text, end="", flush=True)

print()
