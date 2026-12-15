# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""Allow `python -m golden_stream` to launch the interactive browser studio."""

from .app import serve_ui

if __name__ == "__main__":
    serve_ui()