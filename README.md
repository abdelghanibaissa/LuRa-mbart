# LuRa-mbart — Moroccan Darija → Modern Standard Arabic Translation with LoRA

Parameter-efficient fine-tuning (**LoRA**) of [`facebook/mbart-large-50-many-to-many-mmt`](https://huggingface.co/facebook/mbart-large-50-many-to-many-mmt) (`PEFT`) for translating **Moroccan Darija** into **Modern Standard Arabic (MSA)**, built on top of Microsoft's LoRA codebase (`loralib/`).

---

## Project Highlights

- **Base Model:** `facebook/mbart-large-50-many-to-many-mmt` (`SEQ_2_SEQ_LM`)
- **Adapter Method:** LoRA via `peft` (`0.10.0`)
  - Rank `r = 8`, `lora_alpha = 32`, `lora_dropout = 0.1`
  - Target modules: `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`
- **Dataset:** Parallel Moroccan Darija ↔ MSA corpus (`dataset/train.csv`, `dataset/test.csv`)
- **Artifacts Included:**
  - `lora_mbart_dialect/`: Trained LoRA adapter weights (`adapter_model.safetensors`), `adapter_config.json`, SentencePiece tokenizer files
  - `lora_mbart_results/`: Saved training checkpoints (`checkpoint-5`, `checkpoint-10`, `checkpoint-15`)
  - `lora_only_weights.pt`: Exported lightweight LoRA weights

---

## Repository Structure

```text
LuRa-mbart/
├── dataset/
│   ├── train.csv                  # Darija -> MSA parallel training pairs
│   └── test.csv                   # Evaluation split
├── lora_mbart_dialect/            # Saved PEFT LoRA adapter & tokenizer
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer_config.json
├── lora_mbart_results/            # Training checkpoints
├── loralib/                       # Upstream Microsoft LoRA library
└── lora_only_weights.pt           # Standalone LoRA checkpoint
```

---

## Quick Inference with PEFT

```python
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
from peft import PeftModel

base_model_id = "facebook/mbart-large-50-many-to-many-mmt"
tokenizer = MBart50TokenizerFast.from_pretrained("./lora_mbart_dialect")
base_model = MBartForConditionalGeneration.from_pretrained(base_model_id)
model = PeftModel.from_pretrained(base_model, "./lora_mbart_dialect")

tokenizer.src_lang = "ar_AR"
inputs = tokenizer("شنو كتدير", return_tensors="pt")
generated_tokens = model.generate(
    **inputs,
    forced_bos_token_id=tokenizer.lang_code_to_id["ar_AR"],
    max_new_tokens=64,
)
print(tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0])
```

---

## Acknowledgements

Includes the upstream [`loralib`](https://github.com/microsoft/LoRA) reference implementation (Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685) in `loralib/` and `examples/`.
