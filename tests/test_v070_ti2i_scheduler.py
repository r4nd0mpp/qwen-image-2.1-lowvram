import pytest
import torch
from PIL import Image

from src.scheduler import build_shifted_sigmas
from src.vision_encoder import preprocess_qwen3vl_image


def test_shifted_sigmas_length_bounds_and_monotonic() -> None:
    for num_steps in (8, 20, 28, 40, 50):
        sigmas = build_shifted_sigmas(num_steps)
        assert len(sigmas) == num_steps
        assert sigmas[0] == 1.0
        assert all(0.0 < s <= 1.0 for s in sigmas)
        assert all(a > b for a, b in zip(sigmas, sigmas[1:]))


def test_shifted_sigmas_higher_res_shifts_higher() -> None:
    low_res = build_shifted_sigmas(num_steps=28, height=512, width=512)
    high_res = build_shifted_sigmas(num_steps=28, height=2048, width=2048)

    assert len(high_res) == len(low_res) == 28
    assert high_res[0] == low_res[0] == 1.0
    assert all(hi > lo for hi, lo in zip(high_res[1:], low_res[1:]))


def test_shifted_sigmas_invalid_steps_raises() -> None:
    for invalid_steps in (0, -1):
        with pytest.raises(ValueError):
            build_shifted_sigmas(invalid_steps)


def test_preprocess_qwen3vl_image_shapes_and_range() -> None:
    image = Image.new("RGB", (1536, 1024), color=(64, 128, 255))
    pixel_values, grid_thw = preprocess_qwen3vl_image(image)

    assert grid_thw.shape == (1, 3)
    assert grid_thw.dtype == torch.int64
    grid_t, grid_h, grid_w = grid_thw[0].tolist()
    assert grid_t == 1
    assert grid_h > 0 and grid_h % 2 == 0
    assert grid_w > 0 and grid_w % 2 == 0

    assert pixel_values.dtype == torch.float32
    assert pixel_values.shape == (grid_h * grid_w, 3 * 2 * 16 * 16)
    assert torch.isfinite(pixel_values).all()
    assert float(pixel_values.min()) >= -1.01
    assert float(pixel_values.max()) <= 1.01


def test_preprocess_qwen3vl_image_handles_rgba_input() -> None:
    image = Image.new("RGBA", (640, 480), color=(200, 100, 50, 128))
    pixel_values, grid_thw = preprocess_qwen3vl_image(image)

    assert grid_thw.shape == (1, 3)
    assert grid_thw.dtype == torch.int64
    grid_t, grid_h, grid_w = grid_thw[0].tolist()
    assert grid_t == 1
    assert grid_h > 0 and grid_h % 2 == 0
    assert grid_w > 0 and grid_w % 2 == 0

    assert pixel_values.dtype == torch.float32
    assert pixel_values.shape == (grid_h * grid_w, 3 * 2 * 16 * 16)
    assert torch.isfinite(pixel_values).all()
    assert float(pixel_values.min()) >= -1.01
    assert float(pixel_values.max()) <= 1.01
