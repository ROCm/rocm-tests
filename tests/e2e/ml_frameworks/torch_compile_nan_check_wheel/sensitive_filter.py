# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Credential redaction for the logs of ``torch_compile_nan_test.py``.

The script runs as its own process, so it attaches ``SensitiveDataFilter`` to
its root handlers and logs tracebacks through ``log_exc``.
"""

import logging
import os
import re
import traceback

# Runtime values of these env vars never appear in the log.
_SENSITIVE_ENV_VARS = frozenset(
    {
        "GH_TOKEN",
        "GH_USER",
        "GITHUB_TOKEN",
        "GITLAB_PASSWORD",
        "GITLAB_USERNAME",
        "ARTIFACTORY_USERNAME",
        "ARTIFACTORY_PASSWORD",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "GERRIT_USERNAME",
        "GERRIT_PASSWORD",
        "HF_TOKEN",
        "TEST_PASSWORD",
    }
)
# Shorter values would mask common words.
_MIN_SECRET_LEN = 4

_PATTERNS = [
    # curl / wget credentials, also in list-repr form
    (re.compile(r"(?<=-u\s)(\S+:\S+)"), "***:***"),
    (re.compile(r"(?<=--user\s)(\S+:\S+)"), "***:***"),
    (re.compile(r"""(?<='-u',\s')[^']+(?=')"""), "***:***"),
    (re.compile(r"""(?<='--user',\s')[^']+(?=')"""), "***:***"),
    (re.compile(r"(Authorization\s*:\s*(?:Bearer|Basic|Token)\s+)\S+", re.IGNORECASE), r"\1***"),
    (re.compile(r'(GetBytes\(["\'])[^"\']+(["\'])', re.IGNORECASE), r"\1***\2"),
    # key=value forms only; bare "pwd" is the shell command
    (re.compile(r'(password\s*=\s*)[^\s&\'"\\,]+', re.IGNORECASE), r"\1***"),
    (re.compile(r'(passwd\s*=\s*)[^\s&\'"\\,]+', re.IGNORECASE), r"\1***"),
    (re.compile(r'(pwd\s*=\s*)[^\s&\'"\\,]+', re.IGNORECASE), r"\1***"),
    (re.compile(r'(secret\s*=\s*)[^\s&\'"\\,]+', re.IGNORECASE), r"\1***"),
    (re.compile(r'(api[_-]?key\s*=\s*)[^\s&\'"\\,]+', re.IGNORECASE), r"\1***"),
    (re.compile(r'(token\s*=\s*)[^\s&\'"\\,]+', re.IGNORECASE), r"\1***"),
    (re.compile(r'(access[_-]?key\s*=\s*)[^\s&\'"\\,]+', re.IGNORECASE), r"\1***"),
    # scheme://user:pass@host, then user:pass@host anywhere (paths included)
    (re.compile(r"(://)[^:/@\s]+(?::[^@\s]*)?(@)", re.IGNORECASE), r"\1***\2"),
    (re.compile(r"(?<![A-Za-z0-9._])[A-Za-z0-9._-]+:[^@\s/]{0,200}@(?=[A-Za-z0-9.-]+)"), "***@"),
    (re.compile(r"(aws[_-]?secret[_-]?access[_-]?key\s*[=:]\s*)\S+", re.IGNORECASE), r"\1***"),
    (re.compile(r'(echo\s+["\'])[^"\']+(["\'\s]\s*\|\s*sudo)', re.IGNORECASE), r"\1***\2"),
    (
        re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----.*?-----END [A-Z ]+ PRIVATE KEY-----", re.DOTALL),
        "[REDACTED PRIVATE KEY]",
    ),
]


def _live_secret_values() -> list[str]:
    values = (os.environ.get(key, "") for key in _SENSITIVE_ENV_VARS)
    return [value for value in values if len(value) >= _MIN_SECRET_LEN]


def redact(message: str) -> str:
    for pattern, replacement in _PATTERNS:
        message = pattern.sub(replacement, message)
    # Longest first, so a secret inside a longer one cannot leave a suffix exposed.
    for secret in sorted(_live_secret_values(), key=len, reverse=True):
        message = message.replace(secret, "***")
    return message


def log_exc(logger: logging.Logger, level: int = logging.ERROR) -> None:
    """Log the current traceback, redacted, through ``logger``."""
    tb = traceback.format_exc()
    if tb and tb.strip() != "NoneType: None":
        logger.log(level, redact(tb))


class SensitiveDataFilter(logging.Filter):
    """Redacts every record; attach it to handlers so all loggers are covered."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        record.msg = redact(msg)
        record.args = ()
        # The formatter renders exc_info after filters run, so redact it here.
        if record.exc_info:
            try:
                formatted = "".join(traceback.format_exception(*record.exc_info))
            except Exception:
                formatted = ""
            record.exc_text = redact(formatted) if formatted else None
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True

    @classmethod
    def attach_to_handlers(cls, *handlers: logging.Handler) -> "SensitiveDataFilter":
        instance = cls()
        for handler in handlers:
            handler.addFilter(instance)
        return instance
