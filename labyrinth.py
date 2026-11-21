#!/usr/bin/env python3
"""Labyrinth Training Dashboard — desktop app.

Double-click or run: python3 labyrinth.py
"""

import os
import sys
import threading
import time
import webview

# Reuse the existing serve.py backend
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dashboard.serve import DashboardHandler, main as _serve_main

import http.server

PORT = 8787  # Avoid conflict with any running serve.py on 8080


def start_server():
    server = http.server.HTTPServer(("127.0.0.1", PORT), DashboardHandler)
    server.serve_forever()


def main():
    # Start backend in background thread
    t = threading.Thread(target=start_server, daemon=True)
    t.start()
    time.sleep(0.3)  # Let server bind

    window = webview.create_window(
        "Labyrinth",
        f"http://127.0.0.1:{PORT}",
        width=1280,
        height=860,
        min_size=(900, 600),
    )
    webview.start()


if __name__ == "__main__":
    main()
