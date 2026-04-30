"""
llm_router.py - Uses Groq API (free, no billing needed)
Groq is OpenAI-compatible, just different base_url and api_key.
"""

import os
import time
from enum import Enum
from pathlib import Path

from openai import OpenAI
from loguru import logger

_local_model = None
_local_tokenizer = None


class ModelMode(str, Enum):
    BASELINE = "baseline"
    PROMPT_ENGINEERED = "prompt_engineered"
    FINETUNED = "finetuned"


class TokenUsageTracker:
    def __init__(self, max_daily_spend_usd: float = 2.0):
        self.max_daily_spend = max_daily_spend_usd
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_requests = 0

    def record(self, input_tokens: int, output_tokens: int):
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_requests += 1

    def estimated_spend(self) -> float:
        return 0.0  # Groq free tier

    def is_over_budget(self) -> bool:
        return False

    def summary(self) -> dict:
        return {
            "total_requests": self.total_requests,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "estimated_cost_usd": 0.0,
            "budget_usd": self.max_daily_spend,
            "budget_remaining_usd": self.max_daily_spend,
        }


usage_tracker = TokenUsageTracker(
    max_daily_spend_usd=float(os.getenv("MAX_DAILY_SPEND", "2.0"))
)


def _call_groq(system_prompt: str, user_message: str, max_tokens: int = 1000, model: str = None) -> tuple[str, dict]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set in .env. Get free key at https://console.groq.com")

    if model is None:
        model = os.getenv("BASELINE_MODEL", "llama-3.1-8b-instant")

    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

    start = time.time()
    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    latency_ms = int((time.time() - start) * 1000)

    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    usage_tracker.record(input_tokens, output_tokens)

    usage_info = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
        "model": model,
        "estimated_cost_usd": 0.0,
    }

    logger.info(f"Groq call | {input_tokens}in/{output_tokens}out | {latency_ms}ms")
    return response.choices[0].message.content, usage_info


def _load_local_model():
    global _local_model, _local_tokenizer
    if _local_model is not None:
        return _local_model, _local_tokenizer

    model_path = os.getenv("FINETUNED_MODEL_PATH", "./fine_tuning/outputs/final_model")
    base_model_id = os.getenv("LOCAL_MODEL_ID", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _local_tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    _local_tokenizer.pad_token = _local_tokenizer.eos_token

    if Path(model_path).exists():
        base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float32)
        _local_model = PeftModel.from_pretrained(base, model_path)
    else:
        logger.warning("Fine-tuned model not found, using base TinyLlama.")
        _local_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float32)

    _local_model.eval()
    return _local_model, _local_tokenizer


def _call_local_model(prompt: str, max_new_tokens: int = 512) -> tuple[str, dict]:
    import torch
    model, tokenizer = _load_local_model()
    formatted = f"### Instruction:\n{prompt}\n\n### Response:\n"
    start = time.time()
    inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, temperature=0.7,
                                  do_sample=True, pad_token_id=tokenizer.eos_token_id)
    latency_ms = int((time.time() - start) * 1000)
    generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated.strip(), {
        "input_tokens": inputs["input_ids"].shape[1],
        "output_tokens": len(outputs[0]) - inputs["input_ids"].shape[1],
        "latency_ms": latency_ms, "model": "finetuned_local_tinyllama", "estimated_cost_usd": 0.0,
    }


def generate(system_prompt: str, user_message: str, mode: ModelMode = ModelMode.PROMPT_ENGINEERED, max_tokens: int = 1000) -> dict:
    logger.debug(f"Routing request | mode={mode}")
    if mode == ModelMode.FINETUNED:
        response_text, usage = _call_local_model(user_message, max_new_tokens=max_tokens)
    elif mode == ModelMode.BASELINE:
        response_text, usage = _call_groq("You are a helpful assistant.", user_message, max_tokens)
    else:
        response_text, usage = _call_groq(system_prompt, user_message, max_tokens)
    return {"response": response_text, "mode": mode.value, "usage": usage}


def get_usage_summary() -> dict:
    return usage_tracker.summary()