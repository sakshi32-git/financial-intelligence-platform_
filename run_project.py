#!/usr/bin/env python
"""Entry point script for the Financial Intelligence Platform.
It simply invokes the existing `run_all.py` workflow.
"""
import subprocess
import sys
import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
script_path = os.path.join(BASE_DIR, "run_all.py")
if not os.path.isfile(script_path):
    print(f"Error: {script_path} not found.", file=sys.stderr)
    sys.exit(1)

# Execute run_all.py using the current Python interpreter
subprocess.run([sys.executable, script_path], check=True)
