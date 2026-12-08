"""Local Hugging Face model loading and prompt-based response generation."""
from functools import lru_cache
from typing import Dict, List, Optional
from prompts import DEFAULT_MODE, SYSTEM_PROMPTS

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_CONTEXT_MESSAGES = 8

@lru_cache(maxsize=1)
def load_model(model_name: str = MODEL_NAME):
    """Load once; the first run downloads model files from Hugging Face."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype="auto", device_map="auto" if device == "cuda" else None
    )
    if device == "cpu":
        model.to(device)
    model.eval()
    return tokenizer, model

def build_messages(question: str, history: Optional[List[Dict[str, str]]] = None,
                   mode: str = DEFAULT_MODE) -> List[Dict[str, str]]:
    """Create model chat messages with a bounded amount of recent history."""
    if not question or not question.strip():
        raise ValueError("Please enter a question.")
    if mode not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown response mode: {mode}")
    messages = [{"role": "system", "content": SYSTEM_PROMPTS[mode]}]
    valid = [{"role": m["role"], "content": m["content"]} for m in (history or [])
             if isinstance(m, dict) and m.get("role") in ("user", "assistant")
             and isinstance(m.get("content"), str)]
    messages.extend(valid[-MAX_CONTEXT_MESSAGES:])
    messages.append({"role": "user", "content": question.strip()})
    return messages

def generate_response(question: str, history: Optional[List[Dict[str, str]]] = None,
                      mode: str = DEFAULT_MODE, max_new_tokens: int = 256) -> str:
    """Generate a response locally; errors can be displayed by the UI."""
    import torch
    messages = build_messages(question, history, mode)
    tokenizer, model = load_model()
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                                temperature=0.7, top_p=0.9,
                                pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:],
                              skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("The model returned an empty response. Please try again.")
    return answer
