#!/bin/bash
# stop the Ollama-based E3b job (by tmux session name) and start the HF-based one
tmux kill-session -t abdu_e3b 2>/dev/null
cd ~/cfa_ext/e3
~/venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B', allow_patterns=['*.json','*.safetensors','*.txt','tokenizer*','*.jinja']); print('Qwen3-8B OK')" 2>&1 | tail -1
tmux new-session -d -s abdu_e3bhf "cd ~/cfa_ext/e3 && ~/venv/bin/python e3b_hf.py --limit 90 --deadline 1797037200 --bs 12 --memfrac 0.3 > ../logs/e3b_hf.log 2>&1"
