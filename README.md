
# TinyPEFT

TinyPEFT is a minimal, clean, pure-PyTorch implementation of **Parameter-Efficient Fine-Tuning (PEFT)** techniques for large language models.

TinyPEFT makes it easy to inject PEFT layers into any HuggingFace Transformer, train them, and export or load only the lightweight weights. 
Works with local models as well.

## Installation

### From PyPI (recommended)

```bash
pip install tinypeft
````

## Quick Start

Below is a complete example of injecting Low-Rank Adaptation (LoRA) into a GPT-2 model and performing a training step.

```python
from tinypeft import inject_lora, PEFTTrainer, load_model_and_tokenizer
import torch

# 1. Load base model
model, tokenizer = load_model_and_tokenizer("gpt2")

# 2. Inject LoRA layers
# This freezes the base model and adds trainable LoRA parameters
model, peft_config = inject_lora(model, r=8, alpha=16,dropout=0.1)

# 3. Initialize the lightweight trainer
trainer = PEFTTrainer(model, [peft_config])

# 4. Training step
batch = tokenizer("hello world", return_tensors="pt")
loss = trainer.train_step(batch)

print("Training loss:", loss)
```

## Supported Methods

TinyPEFT currently supports the following fine-tuning methods:

  * **LoRA (Low-Rank Adaptation):** Injects trainable rank decomposition matrices into existing weights.
  * **Adapters:** Inserts lightweight adapter layers between existing transformer layers.
  * **BitFit:** Fine-tunes only the bias terms of the model.
  * **Prompt Tuning:** Prepends trainable continuous tokens to the input embeddings.

## Combining Methods

You can combine multiple PEFT strategies using the `CompositePEFT` class. This allows for flexible experimentation, such as using LoRA for attention mechanisms while simultaneously using Adapters for feed-forward networks.

```python
from tinypeft import CompositePEFT, inject_lora, inject_adapters

# Example concept
model = ...
lora_config = inject_lora(model, ...)
adapter_config = inject_adapters(model, ...)

# Combine configurations
peft = CompositePEFT(lora_config, adapter_config)
```

## Project Structure

The codebase is designed to be flat and easy to navigate.

```text
tinypeft/
    adapters/
    bitfit/
    loader/
    lora/
    prompt_tuning/
    trainer/
    utils/
    composite.py
pyproject.toml
README.md
LICENSE
```

## Why TinyPEFT?

  * **Pure PyTorch:** Easy to read, debug, and modify without digging through abstract wrappers.
  * **Zero Infrastructure Dependencies:** No lock-in to specific training frameworks like Accelerate or DeepSpeed.
  * **Minimal Codebase:** Approximately 300 lines of code.
  * **Plug-and-Play:** Works seamlessly with standard HuggingFace Transformers.
  * **Educational:** Built specifically for experimentation, teaching, and research purposes.

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

## License

MIT License

