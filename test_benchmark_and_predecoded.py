"""Regression tests for benchmark stock kwargs, RGBA pre_decoded handling, and wheel config."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import benchmark
from vision_ops import open_image_rgb


def test_open_image_rgb_handles_rgba_and_grayscale() -> None:
    rgba = Image.new("RGBA", (32, 24), (10, 20, 30, 128))
    gray = Image.new("L", (32, 24), 120)
    rgb = Image.new("RGB", (32, 24), (10, 20, 30))
    assert open_image_rgb(rgba).mode == "RGB"
    assert open_image_rgb(gray).mode == "RGB"
    assert open_image_rgb(rgb) is rgb


def test_prepare_stock_inputs_passes_max_soft_tokens_and_guards_patches() -> None:
    seen: dict[str, Any] = {}

    def ok_proc(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"pixel_values": np.zeros((len(kwargs["images"]), 630, 768))}

    imgs = benchmark.make_synthetic_images(2, width=64, height=48)
    out = benchmark._prepare_stock_inputs(ok_proc, imgs, 70)
    assert seen["max_soft_tokens"] == 70
    assert "image_max_soft_tokens" not in seen
    assert out["pixel_values"].shape == (2, 630, 768)

    def bad_proc(**kwargs: Any) -> dict[str, Any]:
        return {"pixel_values": np.zeros((1, 2520, 768))}

    with pytest.raises(RuntimeError, match="ignored max_soft_tokens=70"):
        benchmark._prepare_stock_inputs(bad_proc, imgs[:1], 70)


def test_wheel_only_includes_python_modules() -> None:
    cfg = tomllib.loads(
        (Path(__file__).resolve().parent / "pyproject.toml").read_text(encoding="utf-8")
    )
    wheel = cfg["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert "only-include" in wheel and "packages" not in wheel
