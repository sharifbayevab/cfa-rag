#!/bin/bash
# downloads for E3 on the Spark: HF readers for ContextCite and the Ollama thinking model (pull only; no config change)
cd ~/cfa_ext/e3
~/venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["microsoft/Phi-4-mini-instruct", "ibm-granite/granite-3.3-2b-instruct"]:
    try: snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.jinja"]); print(m, "OK", flush=True)
    except Exception as e: print(m, "FAIL", type(e).__name__, str(e)[:200], flush=True)
PY
ollama pull qwen3:8b 2>&1 | tail -1
ollama list | grep "qwen3:8b"; echo SETUP_DONE
