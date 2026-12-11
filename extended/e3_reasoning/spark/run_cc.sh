#!/bin/bash
# usage: run_cc.sh <hf model> <out name> <memfrac> [batch]
cd ~/cfa_ext/e3
~/venv/bin/python cc_reader.py --model "$1" --out "$2" --pools cc_input.jsonl --bs "${4:-8}" --memfrac "$3" --deadline 1797037200 >> ../logs/$2.log 2>&1
