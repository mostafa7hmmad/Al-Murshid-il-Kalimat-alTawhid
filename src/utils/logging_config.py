"""Structured logging setup with automatic API credential redaction."""

from __future__ import annotations

import logging
import re


_SECRET_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z\-_]{20,}|GEMINI_[A-Z_]*API_KEY\s*=\s*\S+|api_key\s*=\s*['\"]?[^'\"\s]+['\"]?)",
    re.IGNORECASE,
)


class SecretRedactingFilter(logging.Filter):
    """Mask accidental API key appearances in log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub("[REDACTED_SECRET]", record.msg)
        if record.args:
            redacted_args = []
            for arg in record.args:
                if isinstance(arg, str):
                    redacted_args.append(_SECRET_PATTERN.sub("[REDACTED_SECRET]", arg))
                else:
                    redacted_args.append(arg)
            record.args = tuple(redacted_args)
        return True


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root application logger cleanly once."""
    logger = logging.getLogger("al_murshid_rag")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SecretRedactingFilter())
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    return logger
