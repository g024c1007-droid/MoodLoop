from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_data_mode_persists_after_page_change():
    at = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()

    assert at.session_state["data_mode"] == "demo"

    at.radio[0].set_value("personal")
    at.run()
    assert at.session_state["data_mode"] == "personal"

    at.radio[1].set_value("記録履歴")
    at.run()
    assert at.session_state["data_mode"] == "personal"
    assert len(at.exception) == 0
