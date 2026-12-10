from fastapi.testclient import TestClient
from src.web_demo import app


def test_index_and_info():
    c = TestClient(app)
    r = c.get("/")
    assert r.status_code == 200
    assert "Qwen-Image-2.1-Turbo" in r.text

    info = c.get("/api/info")
    assert info.status_code == 200
    data = info.json()
    assert "config" in data and "presets" in data
    assert any(p["name"] == "fast" for p in data["presets"])


def test_guardrails():
    c = TestClient(app)
    assert c.post("/api/generate", json={"prompt": "   "}).status_code == 400
    assert c.post("/api/generate", json={"prompt": "hi", "preset": "nonexistent"}).status_code == 400
