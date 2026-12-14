#!/usr/bin/env python3
# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""One-command launcher: `python run.py` opens the interactive Golden Stream browser studio."""

import sys

from golden_stream.app import serve_ui
from golden_stream.cli import main as cli_main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        serve_ui()
    else:
        cli_main()
