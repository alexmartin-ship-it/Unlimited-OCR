# Unlimited-OCR Investigation Notes (24 Jun 2026)

## Environment

Hardware:

* NVIDIA RTX 2080
* Compute Capability: sm_75 (Turing)

Server:

```bash
python -m sglang.launch_server \
  --model baidu/Unlimited-OCR \
  --served-model-name Unlimited-OCR \
  --enable-multimodal \
  --attention-backend flashinfer \
  --page-size 1 \
  --mem-fraction-static 0.85 \
  --context-length 4096 \
  --enable-custom-logit-processor \
  --disable-overlap-schedule \
  --skip-server-warmup \
  --disable-cuda-graph \
  --host 0.0.0.0 \
  --port 10000
```

Model successfully registered:

```json
{
  "id": "Unlimited-OCR",
  "max_model_len": 4096
}
```

---

## Findings

### 1. Initial client payload was incorrect

Using:

```json
{
  "type": "text",
  "text": "<image>document parsing."
}
```

plus an OpenAI-style `image_url`.

Result:

```text
Mismatch: More 'IMAGE' tokens found than corresponding data provided.
```

Cause:

* SGLang interpreted `<image>` as an image placeholder.
* OpenAI multimodal message already supplies the image.
* Effectively two image markers but only one image.

Fix:

```json
{
  "type": "text",
  "text": "document parsing."
}
```

with separate `image_url`.

---

### 2. Multimodal image loading works

After fixing the prompt format:

* Image loading progressed.
* No more IMAGE token mismatch.
* Server reached tokenization and generation stages.

Therefore:

✅ PNG file is valid.

✅ Base64 encoding path is valid.

✅ Unlimited-OCR multimodal processor is functioning.

---

### 3. Context length is extremely restrictive

With:

```python
max_tokens = 2048
```

Received:

```text
Requested token count exceeds the model's maximum context length of 4096 tokens.

Input tokens: 3117
Output tokens: 2048
Total: 5165
```

Reducing output tokens:

```python
max_tokens = 512
```

allowed request to proceed further.

---

### 4. Image resizing provided little benefit

Tested:

```python
MAX_SIDE = 1000
max_tokens = 512
```

Still observed:

```text
Multimodal prompt is too long after expanding multimodal tokens.
After expanding len(...)=3117 => 3117 >= 916
```

Observation:

* Unlimited-OCR internally expands image patches into a large number of visual tokens.
* Reducing JPEG dimensions does not appear to significantly reduce effective token count.
* Model likely expects substantially larger context windows.

Likely intended configuration:

```text
8192+
16384+
32768 (recommended by examples)
```

rather than 4096.

---

### 5. RTX 2080 / sm_75 compatibility issue

Generation reached FlashInfer kernels and then crashed:

```text
KeyError: 'sm_75'
```

Stack:

```text
flashinfer
 -> cutlass
 -> rmsnorm
 -> KeyError: sm_75
```

Interpretation:

* Model loads.
* Image loads.
* Tokenization completes.
* Generation starts.
* FlashInfer attempts to compile/load a kernel.
* Current stack does not support sm_75.

This is a hardware / kernel support issue, not an OCR issue.

---

### 6. Attempted removal of FlashInfer

Removing:

```bash
--attention-backend flashinfer
```

avoided the sm_75 crash.

However startup then failed with:

```text
RuntimeError:
Not enough memory.
Please try to increase --mem-fraction-static.
Current value: mem_fraction_static=0.51775
```

Meaning:

* Non-FlashInfer backend requires more VRAM.
* RTX 2080 appears unable to allocate sufficient KV cache for Unlimited-OCR.

---

## Conclusions

Current blocker is no longer OCR request formatting.

Current blockers are:

### A. Hardware generation support

```text
sm_75
RTX 2080
```

appears unsupported by the FlashInfer path being used.

### B. Memory

4096 context is already tight.

Alternative backends require more VRAM than available.

### C. Recommended model configuration

Unlimited-OCR appears designed around:

```text
8k–32k context
Ampere/Ada/Hopper GPUs
Newer FlashInfer kernels
```

rather than Turing-era cards.

---

## Recommended Next Step

Move testing to a larger GPU machine.

Prefer:

* RTX 3090
* RTX 4090
* A5000
* A6000
* L40
* A100
* H100

Then start with:

```bash
--context-length 8192
```

and only increase if required.

Once running on newer hardware:

1. Verify single PNG OCR.
2. Verify streaming output.
3. Test multi-page PDF.
4. Build live OCR stream from webcam/screenshot feed.
