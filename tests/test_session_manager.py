"""Session persistence tests; filesystem is isolated under pytest tmp_path."""
import json

import pytest

import backend.session_manager as session_module
from backend.session_manager import SessionManager


def make_manager(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path / "sessions")
    return SessionManager()


def test_session_save_and_restore_is_atomic_and_round_trips(tmp_path, monkeypatch):
    manager = make_manager(tmp_path, monkeypatch)
    session = manager.create_session()
    session["chat_history"].append({"role": "user", "content": "test"})

    saved_path = manager.save_session_state(session)
    restored = manager.load_session_state(session["session_id"])

    assert saved_path.endswith(".json")
    assert restored["session_id"] == session["session_id"]
    assert restored["chat_history"] == session["chat_history"]
    assert not list((tmp_path / "sessions").glob("*.tmp"))


def test_invalid_session_id_is_rejected(tmp_path, monkeypatch):
    manager = make_manager(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="Invalid session ID"):
        manager.load_session_state("../../outside")


def test_workspace_names_are_trimmed_and_empty_names_rejected(tmp_path, monkeypatch):
    manager = make_manager(tmp_path, monkeypatch)
    session = manager.create_session()
    manager.set_active_workspace(session, "  Research  ")
    assert manager.get_active_workspace(session) == "Research"
    with pytest.raises(ValueError, match="cannot be empty"):
        manager.set_active_workspace(session, "   ")
