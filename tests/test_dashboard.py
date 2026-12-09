import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from pathlib import Path

APP = str(Path(__file__).resolve().parents[1] / "host/paxini_grip/dashboard.py")


def test_dashboard_runs_a_mock_test(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value("Mock (simulated)")
    at.run()
    next(c for c in at.sidebar.checkbox if c.label == "Save recordings").uncheck()
    at.run()
    at.button[0].click()  # Firmness
    at.run()
    assert not at.exception
    assert any("firmness" in s.value for s in at.success)
    labels = [m.label for m in at.metric]
    assert any("Firmness F25" in l for l in labels)
