#!/bin/bash
cd ~/cfa_ext/e3
~/venv/bin/python e3b_ollama.py --limit 90 --deadline 1797037200 --workers 4 > ../logs/e3b.log 2>&1
