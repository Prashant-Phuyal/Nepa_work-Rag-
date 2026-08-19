"""Structured application logging configuration.

The API writes the same JSON log events to stdout and `logs/app.log`. JSON is
preferred over free-form messages because fields such as latency and token usage
can be searched, charted, and aggregated by an observability platform.
"""

import logging
import sys
from pathlib import Path

import structlog


def configure_logging(level: str = "INFO") -> None:
    """Configure machine-readable JSON logs for console and local audit output."""
    # Create the runtime directory lazily. The generated log file is ignored by Git.
    Path("logs").mkdir(exist_ok=True)
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # Every Structlog event receives context variables, an ISO timestamp, log
    # level, optional stack information, and final JSON serialization.
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.stdlib.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer(),
    ]

    # Standard-library logging is still configured because Uvicorn and third-party
    # libraries use it. Both handlers receive the rendered Structlog JSON string.
    logging.basicConfig(
        level=numeric_level,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("logs/app.log", encoding="utf-8"),
        ],
        force=True,
    )
    structlog.configure(
        processors=shared_processors,
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
