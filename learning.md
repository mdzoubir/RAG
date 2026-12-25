# RAG Generation Module (`Qwen/Qwen3-0.6B`)

## Overview: Transformer vs. `transformers`

A **Transformer** (the architecture) and **`transformers`** (the library) are related:

- **The Transformer (architecture):** A neural network design introduced in 2017 (_"Attention Is All You Need"_) that processes sequences (like text) using **self-attention** instead of reading strictly one word at a time like older RNNs. Self-attention lets every token look at every other token in the sequence in parallel to understand context and relationships. Models like `Qwen/Qwen3-0.6B` are built on this architecture (specifically, a _decoder-only_ Transformer).
- **`transformers` (Hugging Face Python library):** The open-source toolkit that implements those Transformer architectures in PyTorch and gives you a standard interface (`AutoTokenizer`, `AutoModelForCausalLM`, `from_pretrained`, `.generate()`) to download, load, tokenize for, and run pre-trained models without writing the architecture or generation loop yourself.

---

## Core Dependencies

- **`torch` (PyTorch):** The math/tensor engine that runs the neural network layers on CPU or GPU and provides `torch.no_grad()` for memory-efficient inference.
- **`transformers` (Hugging Face):** Handles downloading/caching `Qwen/Qwen3-0.6B`, chat template formatting, tokenization, and text generation.
- **`accelerate` (optional for 0.6B):** Enables `device_map="auto"` for automatic device placement across GPU/CPU.

---

## `AutoTokenizer`

A factory/helper class in `transformers`. You give it a model name (`"Qwen/Qwen3-0.6B"`), and it inspects the repo's config files to automatically pick the exact right tokenizer class for that model (so you don't have to import `Qwen2TokenizerFast` or anything model-specific yourself).

### `self.tokenizer`

The actual translator instance used at runtime. It does three things:

- **Formats chat prompts (`apply_chat_template`):** Turns your `messages` list (`system` / `user`) into the exact special-token string Qwen3 expects (using `tokenize=False`, `add_generation_prompt=True`, and `enable_thinking=False` to skip `<think>...</think>` blocks).
- **Encodes (Text → IDs):** Converts that formatted prompt string into numerical token IDs (PyTorch tensors) that the model can read.
- **Decodes (IDs → Text):** Converts the newly generated token IDs back into a clean Python string at the end (stripping special tokens like `<|im_end|>` via `skip_special_tokens=True`).

---

## `AutoModelForCausalLM`

The matching factory class for **Causal Language Models** (decoder-only models that predict the next token from left to right). When you call `.from_pretrained(MODEL_NAME)`, it:

1. Reads `config.json` to determine the architecture (`Qwen3ForCausalLM`).
2. Builds the Qwen3 neural network architecture.
3. Loads the `.safetensors` weights into memory (caching them locally under `~/.cache/huggingface/hub/` after the first download).
4. Puts the model in evaluation mode (`.eval()`).

### `self.model`

The actual neural network sitting in memory. At runtime, it takes the token IDs from `self.tokenizer` and runs the autoregressive generation loop (`.generate(...)`):

1. Runs the forward pass to get logits for the next token.
2. Picks the next token (greedy or sampled).
3. Appends that token and repeats until it hits an end-of-sequence token or `max_new_tokens`.
4. Returns the full sequence of token IDs (**prompt + newly generated answer**).

> **Important:** Because `.generate()` returns both your prompt and the new answer, you must slice off the prompt tokens (`input_len:`) before decoding with `self.tokenizer.decode(..., skip_special_tokens=True)`.

---

## Chat Templating (`apply_chat_template`)

Every chat model was fine-tuned on a specific layout using special marker tokens. `apply_chat_template` uses the Jinja2 template stored inside `tokenizer_config.json` to convert your Python `messages` list into that exact format.

### Key Arguments

- **`messages`:**
  Wraps each entry in Qwen's ChatML delimiters (`<|im_start|><role>\n<content><|im_end|>\n`). These markers are **single special token IDs** in Qwen's vocabulary that act as hard turn boundaries. Because causal self-attention only attends backward, placing strict grounding rules in the `system` role guarantees every subsequent token in `user` and `assistant` can attend to them.

- **`tokenize` (`False` vs. `True`):**
  - `tokenize=True` (default): Renders and immediately encodes into a raw Python `list[int]` (no PyTorch tensors or `attention_mask` unless you also pass `return_tensors="pt"` and `return_dict=True`).
  - `tokenize=False`: Stops after Jinja2 rendering and returns the plain formatted `str`. This lets you inspect the exact prompt while debugging, and then pass it to `self.tokenizer(..., return_tensors="pt")` to get a clean dictionary containing both `input_ids` and `attention_mask`.

- **`add_generation_prompt` (`True` vs. `False`):**
  Appends `<|im_start|>assistant\n` at the end of the prompt. Without it, the prompt ends on `<|im_end|>\n`, leaving the model unsure whose turn is next (it may hallucinate another user/system header or stop immediately). Set to `True` for inference; `False` is used during fine-tuning or pre-filling partial assistant replies.

- **`enable_thinking` (`False` vs. `True`) — Qwen3-specific:**
  A Jinja2 template conditional—**not** a switch that disables neural network layers. All layers still run and predict next tokens identically.
  - `enable_thinking=True` (default): The prompt ends at `<|im_start|>assistant\n`. Qwen3 generates "scratchpad" tokens (rough-draft reasoning inside `<think> ... </think>`) before the final answer, costing extra latency and `max_new_tokens`.
  - `enable_thinking=False`: Pre-fills an already-closed empty thinking block (`<think>\n\n</think>\n\n`). Seeing `</think>` in the prompt shifts the next-token probabilities so the model skips the scratchpad and predicts the final answer immediately.
