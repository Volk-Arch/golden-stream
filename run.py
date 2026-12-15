#!/usr/bin/env python3
# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""One-command launcher: `python run.py` opens the interactive Golden Stream browser studio."""

from golden_stream.app import serve_ui

if __name__ == "__main__":
    serve_ui()