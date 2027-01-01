import logging
import pytest

from app.logging_config import configure_logging


@pytest.fixture(autouse=True)
def _restore_app_logger():
    lg = logging.getLogger("app")
    handlers, level = list(lg.handlers), lg.level
    yield
    lg.handlers[:] = handlers
    lg.setLevel(level)


def _ours():
    return [h for h in logging.getLogger("app").handlers if getattr(h, "_rag_handler", False)]


def test_default_level_is_info(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    assert configure_logging() == logging.INFO
    assert logging.getLogger("app").level == logging.INFO


def test_level_from_env_case_insensitive(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "debug")
    assert configure_logging() == logging.DEBUG


def test_invalid_level_falls_back_to_info(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "bogus")
    assert configure_logging() == logging.INFO


def test_idempotent_single_handler(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    configure_logging()
    configure_logging()
    assert len(_ours()) == 1


def test_child_logger_emits_info(monkeypatch):
    import io
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    configure_logging()
    buf = io.StringIO()
    _ours()[0].setStream(buf)
    logging.getLogger("app.main").info("hello-logging")
    assert "INFO app.main: hello-logging" in buf.getvalue()
