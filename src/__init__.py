"""Qwen-Image-2.1-Turbo 4 GB VRAM Inference Engine."""

from src.auto_config import HardwareProfile, RuntimeConfig, PRESETS, detect_hardware, auto_config

__all__ = ["HardwareProfile", "RuntimeConfig", "PRESETS", "detect_hardware", "auto_config"]
