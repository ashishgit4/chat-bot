# Basic Prompt-Based AI Chatbot

A beginner-friendly chatbot that runs Hugging Face's Qwen2.5-0.5B-Instruct locally with Python, Streamlit, Transformers and PyTorch. No paid API key is needed. The model downloads from Hugging Face on first use and is cached on your computer.

## Problem statement and objectives

The project answers natural-language questions using a pre-trained instruction model. It demonstrates local inference, system prompts, recent conversation context and a simple chat interface.

## Technology stack

- Python 3.10 or newer
- Streamlit for the interface
- Transformers for model and tokenizer access
- PyTorch for CPU or CUDA inference
- `Qwen/Qwen2.5-0.5B-Instruct`

## System architecture

```mermaid
flowchart LR
  U[User] --> A[Streamlit app.py]
  A --> C[chatbot.py]
  P[prompts.py: mode prompt] --> C
  H[Recent chat history] --> C
  C --> T[Hugging Face tokenizer]
  T --> M[Qwen local model]
  M --> C --> A --> U
```

## Workflow

1. Select General, Study, or Coding Assistant.
2. Enter a question or choose a suggested question.
3. The selected system prompt and recent conversation are formatted for the model.
4. Transformers uses a compatible GPU when available, otherwise the CPU.
5. The generated answer appears in chat; the model stays cached for future requests.

## Install on Windows

Open PowerShell in this folder. Python 3.10+ is recommended.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch's best command can depend on your CUDA setup. Use the official PyTorch installation selector if you specifically need a CUDA build.

## Run

```powershell
streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`. The first run downloads model files (around 1 GB, depending on format), so it can take time and needs internet. Inference is local once downloaded.

Run tests:

```powershell
python -m unittest discover -s tests -v
```

## Prompt engineering

`prompts.py` provides a different system instruction for each mode. General mode favors clear, concise replies; Study mode requests definitions, examples and applications; Coding mode asks for plain explanations and readable code. Up to eight recent messages are kept as context to limit memory use.

## Sample input and output

**Study Assistant input:** Explain cloud computing with a real-life example.

**Illustrative output:** Cloud computing means using computer services over the internet instead of owning all the hardware. Saving photos in an online drive is one example: the provider stores them so you can open them from different devices.

Generated answers vary; this example is illustrative.

## Advantages and limitations

**Advantages:** no paid API, private local inference after download, three response styles, and a small modular codebase.

**Limitations:** answers can be incorrect; a small model has limited knowledge and reasoning; CPU generation can be slow; first use needs internet and disk space; GPU speed depends on compatible PyTorch/CUDA software. Verify important facts.

## Future scope

- Add controls for response length and sampling.
- Add transcript downloads.
- Add optional model selection and more languages.
- Improve accessibility and document private server deployment.

## Viva questions and answers

1. **What is a pre-trained model?** A model already trained on data that can be used without training it from scratch.
2. **What is prompt engineering?** Writing instructions that guide a language model's response.
3. **Why use a system prompt?** It sets the assistant's role and response style.
4. **What is a tokenizer?** Software that converts text into tokens the model can process.
5. **Why keep chat history?** Earlier messages help answer follow-up questions.
6. **What does caching do?** It avoids loading the model again on each app rerun.
7. **Can it run without a GPU?** Yes, PyTorch can run it on CPU, usually more slowly.
8. **Are model answers always correct?** No. Verify important information.

## Files

- `app.py` ? Streamlit UI and chat state
- `chatbot.py` ? model loading and response generation
- `prompts.py` ? three response mode prompts
- `tests/test_chatbot.py` ? offline unit tests with a mocked model
