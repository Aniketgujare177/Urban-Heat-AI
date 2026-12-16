"""Bounded retries for temporary external data-service failures."""

from functools import wraps
import re
import time

import requests


class TransientNetworkError(RuntimeError):
    """Raised when a transient external-service problem survives all retries."""


_TRANSIENT_MESSAGE_MARKERS = (
    "could not resolve host",
    "could not resolve",
    "failed to resolve",
    "name resolution",
    "getaddrinfo failed",
    "temporary failure in name resolution",
    "connection timed out",
    "read timed out",
    "connect timeout",
    "connection reset",
    "connection aborted",
    "remote end closed connection",
    "max retries exceeded",
    "curl error",
    "read failed. see previous exception for details",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "429 too many requests",
)


def is_transient_network_error(error):
    """Return True for DNS, timeout, connection and retryable HTTP failures."""
    if isinstance(error, TransientNetworkError):
        return True

    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))

        if isinstance(
            current,
            (requests.exceptions.ConnectionError, requests.exceptions.Timeout),
        ):
            return True

        response = getattr(current, "response", None)
        status_code = getattr(response, "status_code", None)
        if status_code == 429 or (
            isinstance(status_code, int) and 500 <= status_code <= 599
        ):
            return True

        message = str(current).lower()
        if re.search(
            r"\\b(?:http\\s+response\\s+code|response\\s+code|http)"
            r"\\s*[:=]?\\s*(?:429|5\\d{2})\\b",
            message,
        ):
            return True
        if any(marker in message for marker in _TRANSIENT_MESSAGE_MARKERS):
            return True

        current = current.__cause__ or current.__context__

    return False


def retry_transient_network(
    max_attempts=4,
    initial_delay_seconds=2.0,
    max_delay_seconds=12.0,
):
    """Retry only transient network errors with bounded exponential backoff.

    The final failure is wrapped in TransientNetworkError so batch jobs can
    stop cleanly and preserve completed work instead of continuing offline.
    """
    if not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer.")
    if initial_delay_seconds < 0 or max_delay_seconds < 0:
        raise ValueError("Retry delays must be non-negative.")

    def decorator(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return function(*args, **kwargs)
                except Exception as exc:
                    if not is_transient_network_error(exc):
                        raise

                    if attempt >= max_attempts:
                        raise TransientNetworkError(
                            f"{function.__name__} failed after {max_attempts} "
                            f"attempts because of a temporary network/service "
                            f"problem: {exc}"
                        ) from exc

                    delay = min(
                        max_delay_seconds,
                        initial_delay_seconds * (2 ** (attempt - 1)),
                    )
                    print(
                        f"[network retry {attempt}/{max_attempts}] "
                        f"{function.__name__} failed: {exc}. "
                        f"Retrying in {delay:g}s."
                    )
                    time.sleep(delay)

            raise RuntimeError("Retry loop exited unexpectedly.")

        return wrapped

    return decorator
