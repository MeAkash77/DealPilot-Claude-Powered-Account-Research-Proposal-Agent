"""Structured logging setup via ``structlog``.

JSON output in production (``LOG_FORMAT=json``) and human-friendly, coloured
output in development. Call :func:`configure_logging` once at process start
(the CLI does this); everywhere else just call :func:`get_logger`.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, cast

import structlog

from sales_research_agent.config import LogFormat, Settings

_configured = False


class _LazyStderrLogger:
    """A minimal structlog logger that writes to the *current* ``sys.stderr``.

    Resolving the stream at write-time (rather than binding it once) keeps
    logging correct when the stream is swapped or closed underneath us — e.g.
    under CLI test runners that replace ``sys.stderr`` between invocations.
    """

    def msg(self, message: str) -> None:
        """Write one already-rendered log line to stderr."""
        print(message, file=sys.stderr)

    log = debug = info = warning = warn = error = err = critical = fatal = exception = msg


class _LazyStderrLoggerFactory:
    """structlog logger factory returning :class:`_LazyStderrLogger` instances."""

    def __call__(self, *args: Any) -> _LazyStderrLogger:
        """Return a lazy stderr logger.

        Returns:
            A new lazy logger.
        """
        return _LazyStderrLogger()


def configure_logging(settings: Settings) -> None:
    """Configure structlog and the stdlib logging bridge.

    Idempotent: calling more than once is a no-op so tests and the CLI can both
    call it safely.

    Args:
        settings: Application settings controlling format and level.
    """
    global _configured
    if _configured:
        return

    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer()
        if settings.log_format is LogFormat.JSON
        else structlog.dev.ConsoleRenderer()
    )

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=_LazyStderrLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger.

    Args:
        name: Optional logger name (typically ``__name__``).

    Returns:
        A bound logger ready to use.
    """
    return cast("structlog.stdlib.BoundLogger", structlog.get_logger(name))
