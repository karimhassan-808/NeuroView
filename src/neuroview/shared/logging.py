"""Logging configuration.

NeuroView logs to the ``neuroview`` logger hierarchy rather than the root
logger.  This keeps third-party chatter out of the application log and makes
it straightforward to attach an in-memory handler for the GUI later.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from neuroview.shared.config import default_log_file

_LOGGER_NAME = "neuroview"
_HANDLER_MARKER = "_neuroview_handler"
_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a logger inside the NeuroView hierarchy."""
    if name == _LOGGER_NAME or name.startswith(f"{_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_LOGGER_NAME}.{name}")


def _remove_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)
            handler.close()


def configure_logging(
    level: int | str = logging.INFO,
    *,
    log_file: Path | None = None,
    console: bool = True,
    console_level: int | str | None = None,
) -> None:
    """Configure application logging idempotently.

    The logger and file handler use ``level``.  The console handler uses
    ``console_level`` when given, which lets the CLI keep stdout/stderr clean
    during normal operation while still writing detailed logs to disk.  If
    ``log_file`` is omitted the default per-user log file is used.  File-handler
    failures degrade to console logging rather than preventing startup.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    _remove_handlers(logger)

    formatter = logging.Formatter(_FORMAT)

    if console:
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        stream.setLevel(level if console_level is None else console_level)
        setattr(stream, _HANDLER_MARKER, True)
        logger.addHandler(stream)

    target = log_file if log_file is not None else default_log_file()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            target,
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_MARKER, True)
        logger.addHandler(file_handler)
    except OSError:
        logger.warning("Could not open log file %s; continuing with console logging.", target)


def reset_logging() -> None:
    """Remove NeuroView handlers.  Intended for tests and process teardown."""
    _remove_handlers(logging.getLogger(_LOGGER_NAME))
