# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared HTTP helpers with distrusted-CA hardening and a CA-bundle fallback for bundled Python runtimes."""

from __future__ import annotations
from _lfs_path_io import native_path

import logging
import os
from functools import lru_cache
from typing import Optional
from .portal_security import redact

_log = logging.getLogger(__name__)
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


def read_bounded(response, limit=MAX_RESPONSE_BYTES):
    raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"HTTP response exceeds the {limit}-byte limit")
    return raw

# eMudhra's compromised intermediate CAs. Windows still lists the roots behind them, and
# OpenSSL ignores Windows' own distrust of them, so the bundled Python refuses them itself.
_DISTRUSTED_CAFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "distrusted_cas.pem")


def __getattr__(name):
    """Keep the historical lazy ``http.urllib`` patch surface for callers."""
    if name == "urllib":
        import urllib
        import urllib.error
        import urllib.request

        return urllib
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _load_ca_bundle_from_certifi() -> Optional[str]:
    for module_name in ("certifi", "pip._vendor.certifi"):
        try:
            module = __import__(module_name, fromlist=["where"])
        except ImportError:
            continue

        where = getattr(module, "where", None)
        if not callable(where):
            continue

        try:
            cafile = where()
        except Exception as exc:
            _log.debug("Failed to resolve CA bundle from %s: %s", module_name, redact(exc))
            continue

        if cafile and os.path.exists(native_path(cafile)):
            return cafile
    return None


def _context_with_distrusted_cas_first():
    """Create a client context whose store holds the distrusted CAs before any other CA.

    OpenSSL keeps the first copy of a certificate added to a store. A distrusted
    intermediate that arrives later as an ordinary CA, as Windows' "CA" store may
    supply it, would otherwise stay trusted.
    """
    import ssl

    return ssl.create_default_context(cafile=_DISTRUSTED_CAFILE)


@lru_cache(maxsize=1)
def _system_ssl_context():
    context = _context_with_distrusted_cas_first()
    context.load_default_certs()
    return context


@lru_cache(maxsize=1)
def _fallback_ssl_context() -> Optional[object]:
    cafile = _load_ca_bundle_from_certifi()
    if not cafile:
        return None

    try:
        context = _context_with_distrusted_cas_first()
        context.load_verify_locations(cafile=cafile)
        return context
    except Exception as exc:
        _log.warning("Failed to create fallback SSL context from '%s': %s", cafile, redact(exc))
        return None


def _is_cert_verify_error(exc: BaseException) -> bool:
    import ssl
    import urllib.error

    if isinstance(exc, ssl.SSLCertVerificationError):
        return True

    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, BaseException):
            return _is_cert_verify_error(reason)
        return "CERTIFICATE_VERIFY_FAILED" in str(reason)

    if isinstance(exc, ssl.SSLError):
        return "CERTIFICATE_VERIFY_FAILED" in str(exc)

    return False


def urlopen(url, *, timeout: float, no_redirect: bool = False, **kwargs):
    """Open a URL and retry certificate failures with a certifi CA bundle if available."""
    import urllib.request

    def open_request(**options):
        if not no_redirect:
            return urllib.request.urlopen(url, timeout=timeout, **options)

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        context = options.pop("context", None)
        opener = urllib.request.build_opener(NoRedirect(), urllib.request.HTTPSHandler(context=context))
        return opener.open(url, timeout=timeout, **options)

    try:
        return open_request(context=_system_ssl_context(), **kwargs)
    except Exception as exc:
        if not _is_cert_verify_error(exc):
            raise
        first_error = exc

    context = _fallback_ssl_context()
    if context is None:
        raise first_error

    _log.info("Retrying HTTPS request with fallback CA bundle")
    return open_request(context=context, **kwargs)


class KeepAliveOriginClient:
    """Thread-safe HTTP/1.1 persistent connection for one origin with distrusted-CA TLS hardening.

    Reuses the underlying TCP/TLS socket across consecutive telemetry batches so live
    training sync avoids repeated TCP + TLS handshakes. Falls back cleanly to ``urlopen``
    when an HTTP proxy is configured for the target host.
    """

    IDLE_TTL_SEC = 45.0

    def __init__(self, base_url: str) -> None:
        import threading
        import urllib.parse

        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Unsupported origin URL: {base_url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._lock = threading.Lock()
        self._conn = None
        self._last_used_at = 0.0
        self._use_fallback_ca = False
        self.connections_opened = 0

    def uses_proxy(self) -> bool:
        import urllib.request

        proxies = urllib.request.getproxies()
        if not proxies:
            return False
        if not (proxies.get(self._scheme) or proxies.get("all")):
            return False
        return not urllib.request.proxy_bypass(self._host)

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        conn = self._conn
        self._conn = None
        self._last_used_at = 0.0
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _is_socket_stale_unlocked(self, conn) -> bool:
        import select
        import time

        if self._last_used_at and (time.monotonic() - self._last_used_at) >= self.IDLE_TTL_SEC:
            return True
        sock = getattr(conn, "sock", None)
        if sock is None:
            return True
        pending = getattr(sock, "pending", None)
        if callable(pending):
            try:
                if pending() > 0:
                    return True
            except OSError:
                return True
        try:
            readable, _, _ = select.select([sock], [], [], 0.0)
            return bool(readable)
        except (OSError, ValueError):
            return True

    def _open_unlocked(self, timeout: float):
        import http.client

        if self._scheme == "https":
            ctx = _fallback_ssl_context() if self._use_fallback_ca else _system_ssl_context()
            if ctx is None:
                ctx = _system_ssl_context()
            conn = http.client.HTTPSConnection(self._host, self._port, timeout=timeout, context=ctx)
        else:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout)
        self._conn = conn
        self._last_used_at = 0.0
        self.connections_opened += 1
        return conn

    def request(
        self,
        method: str,
        path: str,
        *,
        data: Optional[bytes] = None,
        headers=None,
        timeout: float = 30.0,
        max_bytes: int = MAX_RESPONSE_BYTES,
        idempotent: bool = False,
    ):
        """Send one HTTP/1.1 request reusing the cached connection when healthy.

        Returns ``(status, response_headers, body_bytes)``. Non-idempotent requests
        proactively discard stale idle sockets before writing and never retry once
        bytes have been transmitted to the server.
        """
        import http.client
        import time

        req_headers = {"Connection": "keep-alive"}
        if headers:
            req_headers.update(headers)
        safe_to_retry_inflight = bool(idempotent) or method.upper() in ("GET", "HEAD", "OPTIONS")

        with self._lock:
            retried_stale = False
            retried_ca = False
            while True:
                if self._conn is not None and self._is_socket_stale_unlocked(self._conn):
                    self._close_unlocked()
                reused = self._conn is not None
                conn = self._conn if reused else self._open_unlocked(timeout)
                conn.timeout = timeout
                if getattr(conn, "sock", None) is not None:
                    try:
                        conn.sock.settimeout(timeout)
                    except OSError:
                        pass
                try:
                    conn.request(method, path, body=data, headers=req_headers)
                    resp = conn.getresponse()
                    raw = read_bounded(resp, max_bytes)
                    status = int(resp.status)
                    resp_headers = resp.msg
                    should_close = bool(resp.will_close) or status >= 500
                    if should_close:
                        self._close_unlocked()
                    else:
                        self._last_used_at = time.monotonic()
                    return status, resp_headers, raw
                except Exception as exc:
                    self._close_unlocked()
                    if reused and not retried_stale and (
                        isinstance(exc, http.client.CannotSendRequest)
                        or (
                            safe_to_retry_inflight
                            and isinstance(
                                exc,
                                (
                                    http.client.RemoteDisconnected,
                                    http.client.BadStatusLine,
                                    http.client.ResponseNotReady,
                                    ConnectionResetError,
                                    BrokenPipeError,
                                ),
                            )
                        )
                    ):
                        retried_stale = True
                        continue
                    if (
                        self._scheme == "https"
                        and not self._use_fallback_ca
                        and not retried_ca
                        and _is_cert_verify_error(exc)
                    ):
                        if _fallback_ssl_context() is not None:
                            self._use_fallback_ca = True
                            retried_ca = True
                            _log.info("Retrying keep-alive HTTPS request with fallback CA bundle")
                            continue
                    raise
