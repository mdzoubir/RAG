"""Grounded answer generation using Qwen/Qwen3-0.6B."""

from typing import List
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models import MinimalSource


def format_context(sources: List[MinimalSource], max_chars: int = 6000) -> str:
    """Read retrieved source spans from disk up to max_chars."""
    chunks: List[str] = []
    total_chars = 0
    for source in sources:
        if total_chars >= max_chars:
            break
        start = source.first_character_index
        remaining = max_chars - total_chars
        end = min(source.last_character_index, start + remaining)
        try:
            with open(source.file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue
        snippet = f"File: {source.file_path}\n" + content[start:end]
        chunks.append(snippet)
        total_chars += len(snippet)
    return "\n\n---\n\n".join(chunks)


class AnswerGenerator:
    """Wrapper around Qwen/Qwen3-0.6B for context-grounded QA."""

    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B") -> None:
        """Load tokenizer and model once."""
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto"
        )

    def generate(
        self,
        question: str,
        sources: List[MinimalSource],
        max_new_tokens: int = 256,
    ) -> str:
        """Generate an answer grounded strictly in sources."""
        context = format_context(sources)
        if not context:
            return "No relevant context found to answer the question."
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer concisely using only the provided context. "
                    "If the answer is not in the context, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer([prompt], return_tensors="pt").to(
            self.model.device
        )
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                min_p=0.0,
            )
        new_tokens = output_ids[0][len(inputs.input_ids[0]):]
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return str(decoded).strip()
