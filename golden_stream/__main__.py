# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""Allow `python -m golden_stream` to launch the interactive browser studio (like `python -m goldlab`)."""

import sys

from .app import serve_ui
from .cli import main as cli_main


def main():
    if len(sys.argv) == 1:
        serve_ui()
    else:
        cli_main()


if __name__ == "__main__":
    main()
