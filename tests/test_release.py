"""Check setup and failed integrity checks without any private weights."""
from streamlit.testing.v1 import AppTest
import pytest


@pytest.mark.parametrize("bad_file", [False, True])
def test_safe_startup(monkeypatch, tmp_path, bad_file):
    path = tmp_path / "bundle.pt"
    monkeypatch.setenv("INSPECTIQ_BUNDLE", str(path))
    monkeypatch.delenv("BUNDLE_URL", raising=False)
    monkeypatch.delenv("BUNDLE_SHA256", raising=False)
    if bad_file:
        path.write_bytes(b"unexpected model")
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert any("Setup required" in notice.value for notice in app.info)
    assert next(b for b in app.button if b.label == "Run inspection").disabled
    assert bool(app.error) == bad_file
