# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""Golden Stream — Galois Shadow Streaming & QMC Ray Tracing on Z[tau]."""

from .galois import (
    TAU,
    galois_order_1d,
    galois_orders_2d,
    galois_shadow_1d,
    load_image_array,
    make_comparison_strip,
    make_demo_image,
    run_stream_experiment,
)
from .raytrace import fibonacci_hemisphere, golden_r_sequence, plastic_root, render_raytrace, run_raytrace_comparison
from .video import VideoStreamSession, render_video_frame
from .hybrid import run_hybrid_experiment

__version__ = "0.1.0"
__all__ = [
    "TAU",
    "galois_shadow_1d",
    "galois_order_1d",
    "galois_orders_2d",
    "load_image_array",
    "make_comparison_strip",
    "make_demo_image",
    "run_stream_experiment",
    "plastic_root",
    "golden_r_sequence",
    "fibonacci_hemisphere",
    "render_raytrace",
    "run_raytrace_comparison",
    "VideoStreamSession",
    "render_video_frame",
    "run_hybrid_experiment",
]
