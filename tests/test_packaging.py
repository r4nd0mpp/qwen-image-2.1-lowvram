import glob
import os

from src.setup_models import run_doctor, run_setup


def test_no_hardcoded_personal_paths():
    for pattern in ("src/*.py", "tests/*.py", "pyproject.toml", "install.sh"):
        for path in glob.glob(pattern):
            if os.path.basename(path) == "test_packaging.py":
                continue
            with open(path) as f:
                text = f.read()
            assert "/home/srengg" not in text, f"Hardcoded personal path found in {path}"


def test_doctor_and_setup_check():
    doc = run_doctor()
    assert "python" in doc and "pytorch" in doc and "gpu" in doc and "models" in doc
    assert isinstance(doc["ok"], bool)

    res = run_setup(check_only=True)
    assert res["check_only"] is True
    assert res["created_dirs"] == []
    assert "doctor" in res
