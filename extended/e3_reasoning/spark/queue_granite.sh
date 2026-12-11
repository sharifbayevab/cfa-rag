#!/bin/bash
# start the second ContextCite reader only after the first one has finished (at most two CUDA jobs of ours at a time)
while tmux has-session -t abdu_cc_phi 2>/dev/null; do sleep 30; done
bash ~/cfa_ext/e3/run_cc.sh ibm-granite/granite-3.3-2b-instruct cc_granite33_2b.jsonl 0.2 8
