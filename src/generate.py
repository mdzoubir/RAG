import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen3-0.6B"
STRICT_RULES = "answer only from the provided context, be concise, " \
        "say you don't know if the answer isn't there"


class AnswerGenerator:
    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    def generate(self, question: str, context: str) -> str:
        content = f"{context}\n\nQuestion:{question}"
        messages = [
            {"role": "system", "content": STRICT_RULES},
            {"role": "user", "content": content}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        model_inputs = self.tokenizer(text, return_tensors="pt")
        # shape is tensor function return the row column dimentions
        # we can use alse len and cast the tensor result to list
        tokens_len = model_inputs["input_ids"].shape[1]
        with torch.no_grad():
            output_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=100,
                do_sample=False
            )[0]
        answer = self.tokenizer.decode(
            output_ids[tokens_len:], skip_special_tokens=True
        )
        return str(answer).strip()
