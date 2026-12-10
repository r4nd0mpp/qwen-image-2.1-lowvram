import pytest
from src.auto_config import PRESETS, auto_config, detect_hardware


def test_hardware_detection():
    hw = detect_hardware()
    assert hw.ram_total_gb > 0
    assert hw.cpu_threads >= 1
    assert hw.disk_free_gb > 0


def test_all_presets_valid():
    for name in PRESETS:
        cfg = auto_config(preset=name)
        assert cfg.width % 16 == 0
        assert cfg.height % 16 == 0
        assert (cfg.width // 16) * (cfg.height // 16) <= cfg.max_safe_tokens


def test_oom_guardrail_on_4gb():
    hw = detect_hardware()
    if hw.vram_total_mb < 6000:
        with pytest.raises(ValueError, match="exceeds safe limit"):
            auto_config(preset="fast", width=2560, height=2560)


def test_multiple_of_16_validation():
    with pytest.raises(ValueError, match="multiples of 16"):
        auto_config(preset="fast", width=1000, height=1024)
