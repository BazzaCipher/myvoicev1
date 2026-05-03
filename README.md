# myvoicev1

Cold-storage archive of the LoRA adapters from the Beeper-DM voice-clone project.
Three checkpoints from successive iterations on Qwen2.5-7B with QLoRA.

## Contents

| dir           | base model                              | r  | alpha | size  |
|---------------|------------------------------------------|----|-------|-------|
| `adapter_v1/` | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`   | 16 | 32    | 155MB |
| `adapter_v3/` | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`   | 8  | 16    | 78MB  |
| `adapter_v4/` | `unsloth/Qwen2.5-7B-bnb-4bit` (base)     | 8  | 16    | 78MB  |

v4 is the shipped one. v1 was the first overfit pass; v3 was the multi-turn
chat-format attempt that kept reverting to assistant defaults; v4 swapped to
the non-Instruct base and is the version the blog post documents.

The training data (private DMs) is intentionally not included.

## How to use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B")  # or -Instruct for v1/v3
tok  = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")
model = PeftModel.from_pretrained(base, "./adapter_v4")
```

For Ollama: merge with the base, convert to GGUF (`llama.cpp/convert_hf_to_gguf.py`),
quantize with `llama-quantize` (Q4_K_M used in production).

## LFS

`adapter_v1/adapter_model.safetensors` is 155MB and tracked via Git LFS;
the v3 and v4 weights are under 100MB and stored as regular blobs.
