"""Logging setup so app.* loggers emit at LOG_LEVEL (default INFO) under uvicorn."""
from __future__ import annotations
import logging
import os

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging() -> int:
    """Attach a stream handler to the 'app' logger. Idempotent. Returns the level used."""
    name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = logging.getLevelName(name)
    if not isinstance(level, int):
        level = logging.INFO
    app_logger = logging.getLogger("app")
    app_logger.setLevel(level)
    if not any(getattr(h, "_rag_handler", False) for h in app_logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler._rag_handler = True
        app_logger.addHandler(handler)
    return level
