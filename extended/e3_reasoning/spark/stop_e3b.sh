#!/bin/bash
# stop the local thinking reader by tmux session name (never pkill)
tmux kill-session -t abdu_e3bhf 2>/dev/null; sleep 5; tmux ls | grep abdu; wc -l ~/cfa_ext/e3/e3b_qwen3_8b_think_hf.jsonl 2>/dev/null; free -g | sed -n 2p; systemctl --user is-active ugc-comfyui.service
