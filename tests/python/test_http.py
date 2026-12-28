# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for HTTP certificate fallback handling and distrusted-CA hardening."""

import base64
import datetime
import hashlib
import re
import io
import threading
import ssl
import textwrap
import urllib.error
from pathlib import Path

import pytest

# Certificates of the eight eMudhra intermediates and their Sectigo cross-signs, from
# https://emudhra.we-have-a-problem.com/impacted-intermediates.json
COMPROMISED_INTERMEDIATE_SHA256 = {
    "42c4accd12c4f59597925e1a08a7a90102608543809308d50ec427e118ba1493",
    "45a883f349aedfd5f3a649b5498ffb121712ba8b448f3f2a91dbc5a766fcddbe",
    "98b896625c0c230adeec3eb2cf6aad5001ecf9156a68644e82374ce5833bc25b",
    "5f1ded4dd590af74631290cf073b122a2aac6a1fa479778a0bd43579bd832699",
    "e7568fe6e12331f4fd7de61da4c7559d0f8eb192a218d4741a3ba75184333838",
    "579480aea166290bd3c643589e795fc0d0e54e86505d180f1dff99efd3199512",
    "0164d7ceae5bb909c272af151ff44b1177ae9b47d9424b94f1d9558c30934d19",
    "62b7f9868263f72f6911fc78ceaf72c1979158b7368bf648683bb2aa39b02e72",
    "cb6e15165ac802e9b3f993f16c25d41f4e81c21ebde71ae1b012ac00bf9c7c3f",
    "7485b51c0ed192878fa1d2f948fb529ae1842cc5086c4b67f7be5b2039de9489",
    "432ec25f0d28de9006d97bf752f17bbb2cd41f669933fcb072d9a1148d0261f3",
    "fd9d5c2dbbd4995ab69b8d50c439d9527b00529199c2fd01b2174eb58f07021f",
    "9e39de2881273acc225a149c72ba3e0f51424963669ab633ee1dc7df5db067b4",
    "a496e23ac0cab8155fc9b117b97eae368efcbb9041aec8804d5a308d2d01c2d8",
    "4b2460a466f95fd40113bcdcca2ceb29b3b093921de45474da7df48874c630b1",
    "84112972b8e59d14560ae7e7119654474aad119990cf3722bfc1e3b91615e1fd",
}

# X509_CERT_AUX holding only reject = { id-kp-serverAuth }.
REJECT_SERVER_AUTH_AUX = bytes.fromhex("300ca00a06082b06010505070301")


class _ResponseStub:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return b"ok"


def test_urlopen_retries_with_fallback_context(monkeypatch):
    from lfs_plugins import http

    system_context = object()
    fallback_context = object()
    calls = []

    monkeypatch.setattr(http, "_system_ssl_context", lambda: system_context)
    monkeypatch.setattr(http, "_fallback_ssl_context", lambda: fallback_context)

    cert_error = urllib.error.URLError(
        ssl.SSLCertVerificationError(1, "CERTIFICATE_VERIFY_FAILED")
    )

    def fake_urlopen(url, timeout=None, **kwargs):
        calls.append(kwargs.get("context"))
        if len(calls) == 1:
            raise cert_error
        return _ResponseStub()

    monkeypatch.setattr(http.urllib.request, "urlopen", fake_urlopen)

    resp = http.urlopen("https://example.com", timeout=5)

    assert isinstance(resp, _ResponseStub)
    assert calls == [system_context, fallback_context]


def test_urlopen_does_not_retry_non_certificate_errors(monkeypatch):
    from lfs_plugins import http

    system_context = object()
    calls = []

    monkeypatch.setattr(http, "_system_ssl_context", lambda: system_context)
    monkeypatch.setattr(http, "_fallback_ssl_context", lambda: object())

    def fake_urlopen(url, timeout=None, **kwargs):
        calls.append(kwargs.get("context"))
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(http.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(urllib.error.URLError, match="connection refused"):
        http.urlopen("https://example.com", timeout=5)

    assert calls == [system_context]


def test_urlopen_propagates_cert_error_without_fallback_context(monkeypatch):
    from lfs_plugins import http

    system_context = object()
    calls = []
    cert_error = urllib.error.URLError(
        ssl.SSLCertVerificationError(1, "CERTIFICATE_VERIFY_FAILED")
    )

    monkeypatch.setattr(http, "_system_ssl_context", lambda: system_context)
    monkeypatch.setattr(http, "_fallback_ssl_context", lambda: None)

    def fake_urlopen(url, timeout=None, **kwargs):
        calls.append(kwargs.get("context"))
        raise cert_error

    monkeypatch.setattr(http.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(urllib.error.URLError):
        http.urlopen("https://example.com", timeout=5)

    assert calls == [system_context]


def test_distrusted_bundle_rejects_every_compromised_intermediate_for_server_auth():
    from lfs_plugins import http

    text = Path(http._DISTRUSTED_CAFILE).read_text(encoding="ascii")
    blocks = re.findall(
        r"-----BEGIN TRUSTED CERTIFICATE-----(.*?)-----END TRUSTED CERTIFICATE-----", text, re.S
    )
    fingerprints = set()
    for block in blocks:
        der = base64.b64decode("".join(block.split()))
        length_bytes = der[1] & 0x7F
        cert_end = 2 + length_bytes + int.from_bytes(der[2 : 2 + length_bytes], "big")
        fingerprints.add(hashlib.sha256(der[:cert_end]).hexdigest())
        assert der[cert_end:] == REJECT_SERVER_AUTH_AUX

    assert len(blocks) == len(COMPROMISED_INTERMEDIATE_SHA256)
    assert fingerprints == COMPROMISED_INTERMEDIATE_SHA256


@pytest.fixture(scope="module")
def tls_chain(tmp_path_factory):
    """Write a throwaway root -> distrusted intermediate -> leaf chain for lichtfeld.test."""
    pytest.importorskip("cryptography")
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = datetime.datetime.now(datetime.timezone.utc)

    def issue(common_name, key, issuer_cert, issuer_key, *, ca, path_length=None):
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
        builder = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer_cert.subject if issuer_cert else subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=ca, path_length=path_length), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=not ca, content_commitment=False, key_encipherment=False,
                    data_encipherment=False, key_agreement=False, key_cert_sign=ca, crl_sign=ca,
                    encipher_only=False, decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        )
        if issuer_cert:
            builder = builder.add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()), critical=False
            )
        if not ca:
            builder = builder.add_extension(
                x509.SubjectAlternativeName([x509.DNSName("lichtfeld.test")]), critical=False
            ).add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        return builder.sign(issuer_key, hashes.SHA256())

    root_key, intermediate_key, leaf_key = (ec.generate_private_key(ec.SECP256R1()) for _ in range(3))
    root = issue("LichtFeld Test Root", root_key, None, root_key, ca=True)
    intermediate = issue("LichtFeld Test Distrusted Intermediate", intermediate_key, root, root_key,
                         ca=True, path_length=0)
    leaf = issue("lichtfeld.test", leaf_key, intermediate, intermediate_key, ca=False)

    def pem(cert):
        return cert.public_bytes(serialization.Encoding.PEM).decode("ascii")

    trusted = base64.b64encode(intermediate.public_bytes(serialization.Encoding.DER) + REJECT_SERVER_AUTH_AUX)
    directory = tmp_path_factory.mktemp("tls_distrust")
    (directory / "root.pem").write_text(pem(root))
    (directory / "intermediate.pem").write_text(pem(intermediate))
    (directory / "intermediate-rejected.pem").write_text(
        "-----BEGIN TRUSTED CERTIFICATE-----\n"
        + "\n".join(textwrap.wrap(trusted.decode("ascii"), 64))
        + "\n-----END TRUSTED CERTIFICATE-----\n"
    )
    (directory / "leaf-chain.pem").write_text(pem(leaf) + pem(intermediate))
    (directory / "leaf.key").write_bytes(
        leaf_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    return directory


def _tls_pair(client_context, server_context, host):
    """Let OpenSSL perform both sides of the handshake without a listening socket."""
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    client = client_context.wrap_bio(incoming, outgoing, server_hostname=host)
    server = server_context.wrap_bio(outgoing, incoming, server_side=True)
    for _ in range(10):
        for peer in (client, server):
            try:
                peer.do_handshake()
            except ssl.SSLWantReadError:
                pass
        if client.version() and server.version():
            return client, server
    pytest.fail("TLS handshake did not complete")


def _handshake(client_context, chain):
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(chain / "leaf-chain.pem", chain / "leaf.key")
    _tls_pair(client_context, server_context, "lichtfeld.test")


def test_generated_chain_verifies_without_distrust(tls_chain):
    _handshake(ssl.create_default_context(cafile=tls_chain / "root.pem"), tls_chain)


# Loading the OS store before the distrusted CAs would let the ordinary copy of the
# intermediate win, so the handshakes below would succeed.
def test_system_context_refuses_distrusted_intermediate_listed_by_the_os(monkeypatch, tls_chain):
    from lfs_plugins import http

    def load_os_store_with_plain_intermediate(context, purpose=ssl.Purpose.SERVER_AUTH):
        """Stand-in for Windows, whose "CA" store can list a distrusted intermediate as an ordinary CA."""
        context.load_verify_locations(cafile=tls_chain / "root.pem")
        context.load_verify_locations(cafile=tls_chain / "intermediate.pem")

    monkeypatch.setattr(http, "_DISTRUSTED_CAFILE", str(tls_chain / "intermediate-rejected.pem"))
    monkeypatch.setattr(ssl.SSLContext, "load_default_certs", load_os_store_with_plain_intermediate)

    with pytest.raises(ssl.SSLCertVerificationError, match="certificate rejected"):
        _handshake(http._system_ssl_context.__wrapped__(), tls_chain)


def test_fallback_context_refuses_distrusted_intermediate_in_ca_bundle(monkeypatch, tmp_path, tls_chain):
    from lfs_plugins import http

    bundle = tmp_path / "cacert.pem"
    bundle.write_text((tls_chain / "root.pem").read_text() + (tls_chain / "intermediate.pem").read_text())
    monkeypatch.setattr(http, "_DISTRUSTED_CAFILE", str(tls_chain / "intermediate-rejected.pem"))
    monkeypatch.setattr(http, "_load_ca_bundle_from_certifi", lambda: str(bundle))

    with pytest.raises(ssl.SSLCertVerificationError, match="certificate rejected"):
        _handshake(http._fallback_ssl_context.__wrapped__(), tls_chain)


@pytest.fixture
def serve_http(monkeypatch, request):
    """Keep TCP coverage on normal hosts and use in-memory streams in restricted CI."""
    from http.server import ThreadingHTTPServer

    def serve(handler, context=None):
        origin = "https://127.0.0.1" if context else "http://127.0.0.1"
        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        except PermissionError:
            _memory_http(monkeypatch, handler, context)
            return origin
        request.addfinalizer(server.server_close)
        if context:
            server.socket = context.wrap_socket(server.socket, server_side=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        request.addfinalizer(server.shutdown)
        return f"{origin}:{server.server_port}"
    return serve


def _memory_http(monkeypatch, handler, context):
    """Drive http.client and the server handler in memory, including TLS records."""
    import http.client
    import select

    class Stream:
        def __init__(self, connection):
            self.data = bytearray()
            self.closed = False
            if context:
                self.client, self.server = _tls_pair(connection._context, context, connection.host)

        def sendall(self, data):
            if context:
                self.client.write(data)
                data = self.server.read(len(data))
            self.data.extend(data)

        def makefile(self, mode):
            request = handler.__new__(handler)
            request.rfile, request.wfile = io.BytesIO(self.data), io.BytesIO()
            self.data.clear()
            request.handle_one_request()
            self.closed = request.close_connection
            data = request.wfile.getvalue()
            if context and data:
                self.server.write(data)
                data = self.client.read(len(data))
            return io.BytesIO(data)

        def close(self):
            self.closed = True

        def settimeout(self, timeout):
            pass

    cls = http.client.HTTPSConnection if context else http.client.HTTPConnection
    monkeypatch.setattr(cls, "connect", lambda conn: setattr(conn, "sock", Stream(conn)))
    original = select.select

    def poll(read, write, error, timeout=None):
        if read and isinstance(read[0], Stream):
            return (read if read[0].closed else []), [], []
        return original(read, write, error, timeout)

    monkeypatch.setattr(select, "select", poll)


def _start_tls_http_server(serve_http, cert_chain_path, key_path):
    from http.server import BaseHTTPRequestHandler

    hits = []

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            hits.append(self.path)
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(cert_chain_path), str(key_path))
    return serve_http(_Handler, ctx), hits


def _make_loopback_tls_pair(tmp_path):
    pytest.importorskip("cryptography")
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    import ipaddress

    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    leaf_key = ec.generate_private_key(ec.SECP256R1())

    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Loopback Test Root")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False, content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=True, crl_sign=True,
                encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )
    leaf_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(ca_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.IPv4Address("127.0.0.1"))]),
            critical=False,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    ca_pem = tmp_path / "loopback_ca.pem"
    leaf_pem = tmp_path / "loopback_leaf.pem"
    leaf_key_pem = tmp_path / "loopback_leaf.key"
    ca_pem.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    leaf_pem.write_bytes(leaf_cert.public_bytes(serialization.Encoding.PEM))
    leaf_key_pem.write_bytes(
        leaf_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    return ca_pem, leaf_pem, leaf_key_pem


def test_keepalive_https_retries_with_fallback_ca_and_reuses_tls_socket(serve_http, monkeypatch, tmp_path):
    from lfs_plugins import http

    ca_pem, leaf_pem, leaf_key_pem = _make_loopback_tls_pair(tmp_path)
    origin, hits = _start_tls_http_server(serve_http, leaf_pem, leaf_key_pem)

    # System context lacks loopback CA; fallback context trusts loopback CA.
    empty_system = ssl.create_default_context()
    fallback_ctx = ssl.create_default_context(cafile=str(ca_pem))
    monkeypatch.setattr(http, "_system_ssl_context", lambda: empty_system)
    monkeypatch.setattr(http, "_fallback_ssl_context", lambda: fallback_ctx)

    client = http.KeepAliveOriginClient(origin)
    try:
        st1, _, body1 = client.request("GET", "/ping-1", timeout=5.0)
        st2, _, body2 = client.request("GET", "/ping-2", timeout=5.0)
        assert st1 == 200 and body1 == b'{"ok":true}'
        assert st2 == 200 and body2 == b'{"ok":true}'
        assert hits == ["/ping-1", "/ping-2"]
        # 1st attempt failed TLS with system ctx; 2nd opened fallback TLS conn and reused it for /ping-2!
        assert client.connections_opened == 2
        assert client._use_fallback_ca is True
    finally:
        client.close()


def test_keepalive_https_rejects_distrusted_intermediate_on_both_contexts(serve_http, monkeypatch, tmp_path, tls_chain):
    from lfs_plugins import http

    origin, _ = _start_tls_http_server(serve_http, tls_chain / "leaf-chain.pem", tls_chain / "leaf.key")
    bundle = tmp_path / "cacert.pem"
    bundle.write_text((tls_chain / "root.pem").read_text() + (tls_chain / "intermediate.pem").read_text())

    def make_hardened_ctx():
        ctx = ssl.create_default_context(cafile=str(tls_chain / "intermediate-rejected.pem"))
        ctx.load_verify_locations(cafile=str(bundle))
        ctx.check_hostname = False  # isolate intermediate distrust check over 127.0.0.1 loopback
        return ctx

    monkeypatch.setattr(http, "_system_ssl_context", make_hardened_ctx)
    monkeypatch.setattr(http, "_fallback_ssl_context", make_hardened_ctx)

    client = http.KeepAliveOriginClient(origin)
    try:
        with pytest.raises(ssl.SSLCertVerificationError, match="certificate rejected"):
            client.request("GET", "/blocked", timeout=5.0)
    finally:
        client.close()


def test_keepalive_uses_proxy_detection_and_non_idempotent_post_safety(serve_http, monkeypatch):
    from http.server import BaseHTTPRequestHandler
    import http.client as http_client
    from lfs_plugins import http

    # 1. Proxy detection respects HTTPS_PROXY and NO_PROXY
    monkeypatch.setenv("HTTPS_PROXY", "http://corp-proxy.internal:8080")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    proxied = http.KeepAliveOriginClient("https://portal.lichtfeld.io")
    assert proxied.uses_proxy() is True
    monkeypatch.setenv("NO_PROXY", "portal.lichtfeld.io")
    assert proxied.uses_proxy() is False
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)

    # 2. Non-idempotent POST must NEVER retry after a server drops the connection mid-response,
    #    whereas a proactively closed idle keep-alive socket IS replaced cleanly before writing!
    post_hits = []
    mode = {"drop_post": True, "close_after_get": False}

    class _SafetyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            if mode["close_after_get"]:
                self.close_connection = True

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            post_hits.append(self.path)
            if mode["drop_post"]:
                self.close_connection = True
                return
            body = b'{"created":true}'
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    origin = serve_http(_SafetyHandler)
    client = http.KeepAliveOriginClient(origin)
    try:
        with pytest.raises(ValueError, match="exceeds"):
            client.request("GET", "/oversized", max_bytes=4)
        # Prime keep-alive socket, then send non-idempotent POST that drops mid-response -> MUST NOT retry!
        st, _, _ = client.request("GET", "/prime", timeout=2.0)
        assert st == 200
        with pytest.raises((http_client.RemoteDisconnected, ConnectionResetError)):
            client.request("POST", "/fork", data=b"{}", timeout=2.0, idempotent=False)
        assert post_hits == ["/fork"], f"Non-idempotent POST was retried! {post_hits}"

        # Now server closes the idle socket right after GET; pre-send stale check opens fresh socket -> POST succeeds once!
        post_hits.clear()
        mode["drop_post"] = False
        mode["close_after_get"] = True
        st2, _, _ = client.request("GET", "/close-after", timeout=2.0)
        assert st2 == 200
        import select
        assert select.select([client._conn.sock], [], [], 2)[0]
        st3, _, body3 = client.request("POST", "/fork-clean", data=b"{}", timeout=2.0, idempotent=False)
        assert st3 == 201 and body3 == b'{"created":true}'
        assert post_hits == ["/fork-clean"]
    finally:
        client.close()


def test_training_client_reuses_keepalive_connection(serve_http, monkeypatch):
    from lfs_plugins import training_sync as ts
    import json
    from http.server import BaseHTTPRequestHandler

    requests_seen = []
    close_after_n = [3]

    class _KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            requests_seen.append((self.path, self.headers.get("Content-Encoding"), self.headers.get("Connection"), len(body)))
            if close_after_n[0] and len(requests_seen) == close_after_n[0]:
                # Force close to verify transparent stale-socket reconnect on next request
                self.close_connection = True
            resp = json.dumps({"ok": True, "ackedSeq": len(requests_seen)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    origin = serve_http(_KeepAliveHandler)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    client = ts.PortalTrainingClient(token="lfg_keepalive_test", base_url=origin)
    try:
        for seq in (1, 2, 3):
            res = client.ingest_metrics(
                "run-ka",
                {"batchSeq": seq, "scalars": {"train/loss_total": {"steps": [seq * 10], "wallMs": [seq * 100], "values": [0.2 / seq]}}},
            )
            assert res["ok"] is True
        assert client._account._keepalive_client is not None
        assert client._account._keepalive_client.connections_opened == 1
        assert all(r[1] == "gzip" for r in requests_seen)
        assert all((r[2] or "").lower() == "keep-alive" for r in requests_seen)
        # Server closed socket after 3rd response; 4th request reconnects transparently!
        res4 = client.ingest_metrics(
            "run-ka",
            {"batchSeq": 4, "scalars": {"train/loss_total": {"steps": [40], "wallMs": [400], "values": [0.05]}}},
        )
        assert res4["ok"] is True
        assert client._account._keepalive_client.connections_opened == 2
    finally:
        client.close()
