#!/usr/bin/env python
"""Start the Dash dashboard and open the chat page directly.
It runs the Dash app (src/dashboard/app.py) and, after a short delay,
opens the default web browser to the chat page using the configured port.
"""
import subprocess
import sys
import os
import time
import webbrowser

# Import settings to get the configured dashboard port
try:
    from config import settings
except Exception:
    settings = None

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app_path = os.path.join(BASE_DIR, "src", "dashboard", "app.py")
if not os.path.isfile(app_path):
    print(f"Error: {app_path} not found.", file=sys.stderr)
    sys.exit(1)

# Start the Dash server
proc = subprocess.Popen([sys.executable, app_path], cwd=BASE_DIR)
# Wait a moment for the server to start
time.sleep(5)
# Determine port (fallback to 8050)
port = getattr(settings.dashboard, "port", 8050) if settings else 8050
# Open the chat page in the default browser
webbrowser.open(f"http://127.0.0.1:{port}/chat")
# Keep the script alive until the server is stopped
try:
    proc.wait()
except KeyboardInterrupt:
    proc.terminate()
    proc.wait()
