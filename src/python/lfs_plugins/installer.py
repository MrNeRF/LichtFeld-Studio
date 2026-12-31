# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Plugin dependency installer using uv."""
from _lfs_path_io import native_path, open, executable_kwargs

from collections import deque
import csv
from dataclasses import asdict, dataclass
import hashlib
import hmac
import io
import json
import logging
import os
import platform
from _lfs_path_io import Path
from pathlib import PurePosixPath
import queue
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Optional, Callable, Tuple
from urllib.parse import urldefrag
import zipfile

logger = logging.getLogger(__name__)

from .http import urlopen
from .plugin import PluginInstance
from .errors import PluginDependencyError, PluginError, PluginLoadCancelled
try:
    import tomllib
except ImportError:
    import tomli as tomllib


PLUGIN_SOURCE_METADATA_NAME = ".lichtfeld-source.json"
GITHUB_API_URL = "https://api.github.com/repos"
HTTP_USER_AGENT = "LichtFeld-PluginInstaller/1.0"
PROCESS_POLL_SECONDS = 0.05
PROCESS_TERMINATE_GRACE_SECONDS = 0.5
PROCESS_OUTPUT_TAIL_LINES = 100


def __getattr__(name):
    """Keep the historical lazy ``installer.urllib`` patch surface."""
    if name == "urllib":
        import urllib
        import urllib.error
        import urllib.request

        return urllib
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _localized_progress(key: str, fallback: str, *args: object, **values: object) -> str:
    from .localization import safe_format

    try:
        import lichtfeld as lf

        text = lf.ui.tr(key)
        if text and text != key:
            return safe_format(text, *args, **values)
    except Exception:
        pass
    return safe_format(fallback, *args, **values)


def _install_digest(url: str, sha256: Optional[str]) -> tuple[str, str]:
    """Return a URL without its digest fragment and a normalized SHA-256."""
    clean_url, fragment = urldefrag(str(url).strip())
    fragment_digest = ""
    if fragment.lower().startswith("sha256="):
        fragment_digest = fragment.split("=", 1)[1].strip()
    elif len(fragment) == 64:
        fragment_digest = fragment

    supplied = str(sha256 or "").strip()
    if supplied.lower().startswith("sha256:") or supplied.lower().startswith("sha256="):
        supplied = supplied[7:]
    if fragment_digest and supplied and not hmac.compare_digest(fragment_digest.lower(), supplied.lower()):
        message = _localized_progress(
            "plugin_marketplace.error.digest_conflict",
            "The URL digest and sha256 argument do not match.",
        )
        raise PluginError(message)
    digest = supplied or fragment_digest
    if digest and (len(digest) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in digest)):
        message = _localized_progress(
            "plugin_marketplace.error.invalid_digest",
            "The SHA-256 digest must contain exactly 64 hexadecimal characters.",
        )
        raise PluginError(message)
    return (clean_url if fragment_digest else str(url).strip()), digest.lower()


def verify_archive_sha256(archive: Path | bytes, expected: str) -> None:
    """Reject an archive whose bytes do not match the supplied SHA-256."""
    archive_bytes = archive if isinstance(archive, bytes) else Path(archive).read_bytes()
    if not hmac.compare_digest(hashlib.sha256(archive_bytes).hexdigest(), expected.lower()):
        raise PluginError(_localized_progress(
            "plugin_marketplace.error.checksum_mismatch",
            "Plugin archive SHA-256 verification failed.",
        ))


def _is_windows() -> bool:
    return os.name == "nt"


def _cancel_requested(should_cancel: Optional[Callable[[], bool]]) -> bool:
    return bool(should_cancel and should_cancel())


def _wait_for_process(proc: subprocess.Popen, timeout: float) -> bool:
    try:
        proc.wait(timeout=timeout)
        return True
    except subprocess.TimeoutExpired:
        return False


def _terminate_process_tree(proc: subprocess.Popen) -> None:
    """Best-effort termination of a process and descendants on supported hosts."""
    if proc.poll() is not None:
        return

    if sys.platform == "win32":
        # CREATE_NEW_PROCESS_GROUP gives uv its own console group. taskkill /T is
        # the best portable stdlib-only tree termination available on Windows;
        # a Job Object would provide stronger guarantees but is not used here.
        try:
            tree_kill = subprocess.Popen(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if not _wait_for_process(tree_kill, PROCESS_TERMINATE_GRACE_SECONDS):
                tree_kill.kill()
                _wait_for_process(tree_kill, PROCESS_TERMINATE_GRACE_SECONDS)
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            proc.terminate()

    if _wait_for_process(proc, PROCESS_TERMINATE_GRACE_SECONDS):
        return

    if sys.platform == "win32":
        proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            proc.kill()
    _wait_for_process(proc, PROCESS_TERMINATE_GRACE_SECONDS)


def _process_group_popen_kwargs() -> dict:
    if sys.platform == "win32":
        return {
            "creationflags": getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
            )
        }
    return {"start_new_session": True}


def _run_cancellable_process(
    cmd: list[str],
    *,
    env: Optional[dict] = None,
    on_output: Optional[Callable[[str], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> subprocess.CompletedProcess:
    """Run a child in its own process group while streaming bounded output."""
    if _cancel_requested(should_cancel):
        raise PluginLoadCancelled("Plugin loading cancelled before starting dependency process")

    popen_kwargs = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "bufsize": 1,
        "env": env,
    }
    popen_kwargs.update(_process_group_popen_kwargs())
    popen_kwargs.update(executable_kwargs(cmd))

    proc = subprocess.Popen(cmd, **popen_kwargs)
    output_queue: queue.Queue[Optional[str]] = queue.Queue()
    output_tail: deque[str] = deque(maxlen=PROCESS_OUTPUT_TAIL_LINES)

    def read_output() -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    output_queue.put(line.rstrip())
        finally:
            output_queue.put(None)

    reader = threading.Thread(target=read_output, name="plugin-process-output", daemon=True)
    reader.start()
    output_finished = False

    try:
        while not output_finished or proc.poll() is None:
            if _cancel_requested(should_cancel):
                _terminate_process_tree(proc)
                raise PluginLoadCancelled("Plugin dependency process cancelled")

            try:
                line = output_queue.get(timeout=PROCESS_POLL_SECONDS)
            except queue.Empty:
                continue

            if line is None:
                output_finished = True
            else:
                output_tail.append(line)
                if line and on_output:
                    on_output(line)

        returncode = proc.wait()
        if _cancel_requested(should_cancel):
            raise PluginLoadCancelled("Plugin dependency process cancelled")
        return subprocess.CompletedProcess(cmd, returncode, "\n".join(output_tail), "")
    except BaseException:
        if proc.poll() is None:
            _terminate_process_tree(proc)
        raise
    finally:
        reader.join(timeout=PROCESS_TERMINATE_GRACE_SECONDS)
        if proc.stdout is not None:
            proc.stdout.close()


@dataclass(frozen=True)
class PluginSourceInfo:
    """Persistent metadata describing how a plugin was installed."""

    transport: str
    origin: str = ""
    github_url: str = ""
    owner: str = ""
    repo: str = ""
    requested_ref: str = ""
    resolved_ref: str = ""
    registry_id: str = ""
    version: str = ""
    archive_url: str = ""
    checksum: str = ""
    git_remote: str = ""
    git_commit: str = ""
    schema: int = 1

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in ("", None)}

    @classmethod
    def from_dict(cls, data: dict) -> "PluginSourceInfo":
        return cls(
            transport=str(data.get("transport", "")).strip(),
            origin=str(data.get("origin", "")).strip(),
            github_url=str(data.get("github_url", "")).strip(),
            owner=str(data.get("owner", "")).strip(),
            repo=str(data.get("repo", "")).strip(),
            requested_ref=str(data.get("requested_ref", "")).strip(),
            resolved_ref=str(data.get("resolved_ref", "")).strip(),
            registry_id=str(data.get("registry_id", "")).strip(),
            version=str(data.get("version", "")).strip(),
            archive_url=str(data.get("archive_url", "")).strip(),
            checksum=str(data.get("checksum", "")).strip(),
            git_remote=str(data.get("git_remote", "")).strip(),
            git_commit=str(data.get("git_commit", "")).strip(),
            schema=int(data.get("schema", 1) or 1),
        )


def plugin_source_metadata_path(plugin_dir: Path) -> Path:
    """Return the metadata sidecar path for an installed plugin."""
    return plugin_dir / PLUGIN_SOURCE_METADATA_NAME


def read_plugin_source_metadata(plugin_dir: Path) -> Optional[PluginSourceInfo]:
    """Read persisted install-source metadata if present."""
    path = plugin_source_metadata_path(plugin_dir)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        logger.warning("Failed to read plugin source metadata '%s': %s", path, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("Ignoring invalid plugin source metadata '%s': expected object", path)
        return None
    try:
        return PluginSourceInfo.from_dict(data)
    except Exception as exc:
        logger.warning("Ignoring malformed plugin source metadata '%s': %s", path, exc)
        return None


def write_plugin_source_metadata(plugin_dir: Path, info: PluginSourceInfo) -> None:
    """Persist install-source metadata next to an installed plugin."""
    path = plugin_source_metadata_path(plugin_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info.to_dict(), f, indent=2, ensure_ascii=False)


def is_git_available() -> bool:
    """Return whether git is currently available on PATH."""
    return shutil.which("git") is not None


def github_repo_url(owner: str, repo: str) -> str:
    """Return the canonical GitHub repo URL for an owner/repo pair."""
    return f"https://github.com/{owner}/{repo}"


def github_archive_url(owner: str, repo: str, ref: Optional[str] = None) -> str:
    """Return the GitHub API tarball URL for a repo/ref."""
    from urllib.parse import quote

    base = f"{GITHUB_API_URL}/{owner}/{repo}/tarball"
    if ref:
        return f"{base}/{quote(ref, safe='')}"
    return base


def _download_url_to_temp(
    url: str,
    *,
    on_progress: Optional[Callable[[str], None]] = None,
    headers: Optional[dict] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Path:
    """Download a URL to a temporary file and return its path."""
    import urllib.request

    req_headers = {"User-Agent": HTTP_USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)

    if on_progress:
        on_progress(_localized_progress("plugin_marketplace.progress.download_url", "Downloading {url}...", url=url))

    tmp_path: Optional[Path] = None
    try:
        if _cancel_requested(should_cancel):
            raise PluginLoadCancelled("Plugin installation cancelled before download")
        with urlopen(req, timeout=60) as resp:
            with tempfile.NamedTemporaryFile(suffix=".archive", delete=False) as tmp:
                tmp_path = Path(tmp.name)

                class _CancellableResponse:
                    def read(self, size=-1):
                        if _cancel_requested(should_cancel):
                            raise PluginLoadCancelled("Plugin installation cancelled during download")
                        try:
                            return resp.read(size)
                        except TypeError:
                            return resp.read()

                shutil.copyfileobj(_CancellableResponse(), tmp, length=1024 * 1024)
        return tmp_path
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _sanitize_archive_path(name: str) -> Optional[Path]:
    raw = str(name or "").replace("\\", "/").strip()
    if not raw:
        return None
    raw = raw.lstrip("/")
    posix = PurePosixPath(raw)
    parts = [part for part in posix.parts if part not in ("", ".")]
    if not parts:
        return None
    if any(part == ".." for part in parts):
        raise PluginError(f"Unsafe path in plugin archive: {name}")
    return Path(*parts)


def _strip_common_prefix(paths: list[Path]) -> Optional[str]:
    first_parts = [path.parts[0] for path in paths if path.parts]
    if not first_parts:
        return None
    prefix = first_parts[0]
    if all(path.parts and path.parts[0] == prefix for path in paths):
        return prefix
    return None


def _extract_zip_archive(
    src: Path | io.BytesIO,
    dest: Path,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> None:
    with zipfile.ZipFile(native_path(src)) as archive:
        members: list[tuple[zipfile.ZipInfo, Path]] = []
        for member in archive.infolist():
            rel_path = _sanitize_archive_path(member.filename)
            if rel_path is None:
                continue
            members.append((member, rel_path))

        prefix = _strip_common_prefix([path for _, path in members])
        for member, rel_path in members:
            if _cancel_requested(should_cancel):
                raise PluginLoadCancelled("Plugin installation cancelled during extraction")
            if prefix and rel_path.parts and rel_path.parts[0] == prefix:
                rel_path = Path(*rel_path.parts[1:])
            if not rel_path.parts:
                continue
            target = dest / rel_path
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as in_file, open(target, "wb") as out_file:
                shutil.copyfileobj(in_file, out_file)


def _extract_tar_archive(
    src: Path | io.BytesIO,
    dest: Path,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> None:
    if isinstance(src, io.BytesIO):
        archive_file = tarfile.open(fileobj=src, mode="r:*")
    else:
        archive_file = tarfile.open(native_path(src), "r:*")
    with archive_file as archive:
        members: list[tuple[tarfile.TarInfo, Path]] = []
        for member in archive.getmembers():
            rel_path = _sanitize_archive_path(member.name)
            if rel_path is None:
                continue
            members.append((member, rel_path))

        prefix = _strip_common_prefix([path for _, path in members])
        for member, rel_path in members:
            if _cancel_requested(should_cancel):
                raise PluginLoadCancelled("Plugin installation cancelled during extraction")
            if prefix and rel_path.parts and rel_path.parts[0] == prefix:
                rel_path = Path(*rel_path.parts[1:])
            if not rel_path.parts:
                continue
            target = dest / rel_path
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if member.issym() or member.islnk():
                raise PluginError(f"Symlinks are not allowed in plugin archives: {member.name}")
            if not member.isfile():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            with extracted, open(target, "wb") as out_file:
                shutil.copyfileobj(extracted, out_file)


def extract_archive(
    src: Path | bytes,
    dest: Path,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> None:
    """Extract a plugin archive into dest with path sanitization."""
    if _cancel_requested(should_cancel):
        raise PluginLoadCancelled("Plugin installation cancelled before extraction")
    source = io.BytesIO(src) if isinstance(src, bytes) else src
    if zipfile.is_zipfile(source):
        if isinstance(source, io.BytesIO):
            source.seek(0)
        _extract_zip_archive(source, dest, should_cancel)
        return
    try:
        if isinstance(source, io.BytesIO):
            source.seek(0)
        _extract_tar_archive(source, dest, should_cancel)
        return
    except tarfile.ReadError:
        raise PluginError(f"Unsupported plugin archive format: {src}") from None


def prepare_archive_from_download_url(
    download_url: str,
    staging_parent: Path,
    *,
    temp_prefix: str,
    on_progress: Optional[Callable[[str], None]] = None,
    request_headers: Optional[dict] = None,
    archive_validator: Optional[Callable[[bytes], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Path:
    """Download and extract an archive into a staging directory."""
    archive_path: Optional[Path] = None
    staging_dir: Optional[Path] = None
    try:
        archive_path = _download_url_to_temp(
            download_url,
            on_progress=on_progress,
            headers=request_headers,
            should_cancel=should_cancel,
        )
        if _cancel_requested(should_cancel):
            raise PluginLoadCancelled("Plugin installation cancelled before staging")
        staging_dir = Path(tempfile.mkdtemp(prefix=temp_prefix, dir=native_path(staging_parent)))
        archive = archive_path.read_bytes()
        if archive_validator is not None:
            archive_validator(archive)
        extract_archive(archive, staging_dir, should_cancel)
        return staging_dir
    except BaseException:
        if staging_dir is not None:
            shutil.rmtree(native_path(staging_dir, force_extended=True), ignore_errors=True)
        raise
    finally:
        if archive_path is not None:
            archive_path.unlink(missing_ok=True)


def prepare_github_archive(
    url: str,
    staging_parent: Path,
    on_progress: Optional[Callable[[str], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    archive_validator: Optional[Callable[[bytes], None]] = None,
) -> tuple[Path, PluginSourceInfo]:
    """Download a GitHub repository archive into a staging directory."""
    owner, repo, ref = parse_github_url(url)
    archive_url = github_archive_url(owner, repo, ref)

    if on_progress:
        ref_text = f"@{ref}" if ref else ""
        on_progress(_localized_progress(
            "plugin_marketplace.progress.download_archive",
            "Downloading {owner}/{repo}{ref} archive...",
            owner=owner,
            repo=repo,
            ref=ref_text,
        ))

    staging_dir = prepare_archive_from_download_url(
        archive_url,
        staging_parent,
        temp_prefix=f".{repo}-",
        request_headers={"Accept": "application/vnd.github+json"},
        archive_validator=archive_validator,
        should_cancel=should_cancel,
    )
    return staging_dir, PluginSourceInfo(
        transport="archive",
        origin=url.strip(),
        github_url=github_repo_url(owner, repo),
        owner=owner,
        repo=repo,
        requested_ref=ref or "",
        resolved_ref=ref or "",
        archive_url=archive_url,
    )


class PluginInstaller:
    """Install plugin dependencies using uv."""

    def __init__(self, plugin: PluginInstance):
        self.plugin = plugin
        self._embedded_python_checked = False
        self._embedded_python_cache: Optional[Path] = None

    def _get_embedded_python(self) -> Optional[Path]:
        """Get path to the embedded Python executable."""
        if self._embedded_python_checked:
            return self._embedded_python_cache

        result: Optional[Path] = None
        try:
            import lichtfeld
            python_path = lichtfeld.packages.embedded_python_path()
            if python_path:
                python = self._normalize_path(Path(python_path))
                if python.exists():
                    result = python
                else:
                    logger.warning("embedded_python_path() returned missing path: %s", python)
            else:
                logger.warning("embedded_python_path() returned empty")
        except (ImportError, AttributeError):
            logger.warning("lichtfeld.packages not available while resolving bundled Python")

        self._embedded_python_cache = result
        self._embedded_python_checked = True
        return result

    def _require_bundled_python(self) -> Path:
        """Return the bundled Python path or raise with actionable guidance."""
        bundled_python = self._get_embedded_python()
        if bundled_python:
            return bundled_python

        raise PluginDependencyError(
            "Bundled Python not found. Plugin environments must use LichtFeld Studio's bundled "
            "Python interpreter. Refusing fallback to system or uv-managed Python."
        )

    def _is_portable_bundle(self) -> bool:
        """Detect portable runtime layout (bin/python.exe + bin/python312._pth)."""
        embedded = self._get_embedded_python()
        if not embedded:
            return False
        return (embedded.parent / "python312._pth").exists()

    @staticmethod
    def _uv_env(set_pythonhome: bool = False) -> dict:
        """Return env dict tailored for uv subprocesses."""
        env = os.environ.copy()
        env["UV_NO_MANAGED_PYTHON"] = "1"
        env["UV_PYTHON_DOWNLOADS"] = "never"
        env.pop("UV_MANAGED_PYTHON", None)
        if set_pythonhome:
            # Some runtimes (embedded/portable Python) need PYTHONHOME for stdlib discovery.
            env["PYTHONHOME"] = sys.prefix
        else:
            env.pop("PYTHONHOME", None)
        return env

    @staticmethod
    def _normalize_path(path: Path) -> Path:
        """Return an absolute path when possible."""
        try:
            return path.expanduser().resolve(strict=False)
        except OSError:
            return Path(os.path.abspath(str(path)))

    def _bundled_uv_candidates(self, portable_bundle: bool) -> list[Path]:
        """Build uv candidate paths near bundled/runtime locations."""
        candidates: list[Path] = []
        seen: set[str] = set()

        def add(path: Path) -> None:
            key = str(path)
            if key not in seen:
                seen.add(key)
                candidates.append(path)

        # Prefer C++-resolved bundled uv path.
        try:
            import lichtfeld
            uv_path = lichtfeld.packages.uv_path()
            if uv_path:
                add(self._normalize_path(Path(uv_path)))
        except (ImportError, AttributeError):
            pass

        embedded = self._get_embedded_python()
        base_dirs: list[Path] = []
        if embedded:
            base_dirs.append(embedded.parent)

        # lfs_plugins/installer.py lives in bin/lfs_plugins for portable builds.
        module_dir = self._normalize_path(Path(__file__)).parent
        base_dirs.append(module_dir.parent)

        for base in base_dirs:
            if os.name == "nt":
                add(base / "uv.exe")
            add(base / "uv")
            if os.name == "nt":
                add(base / "bin" / "uv.exe")
            add(base / "bin" / "uv")

        return candidates

    def _venv_creation_attempts(self) -> list[tuple[str, dict, str]]:
        """Build uv venv attempts (bundled Python only)."""
        bundled_python = self._require_bundled_python()
        return [(str(bundled_python), self._uv_env(set_pythonhome=True), "bundled")]

    def _venv_uses_bundled_python(self, venv_path: Path, bundled_python: Path) -> bool:
        """Best-effort check that an existing venv was created from bundled Python."""
        cfg_path = venv_path / "pyvenv.cfg"
        if not cfg_path.exists():
            return False

        try:
            cfg = cfg_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False

        def normalize_str(path: Path) -> str:
            return os.path.normcase(str(self._normalize_path(path)))

        expected = {
            normalize_str(bundled_python),
            normalize_str(bundled_python.parent),
            normalize_str(bundled_python.parent.parent),
        }

        config_matches = False
        home_matches = False
        for line in cfg.splitlines():
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().lower()
            if key not in {"home", "executable", "base-executable"}:
                continue
            candidate = value.strip()
            if not candidate:
                continue
            candidate_path = os.path.normcase(str(self._normalize_path(Path(candidate))))
            if candidate_path in expected:
                config_matches = True
                if key == "home":
                    home_matches = True
        if _is_windows():
            return home_matches
        if not config_matches:
            return False

        venv_python = venv_path / "bin" / "python"
        if venv_python.is_symlink():
            return normalize_str(venv_python) == normalize_str(bundled_python)
        return True

    @staticmethod
    def _current_python_version() -> tuple[int, int]:
        if platform.python_implementation() != "CPython":
            raise RuntimeError("plugin venv repair requires CPython")
        return sys.version_info.major, sys.version_info.minor

    @staticmethod
    def _venv_python_version(venv_path: Path) -> tuple[int, int]:
        cfg_path = venv_path / "pyvenv.cfg"
        cfg = cfg_path.read_text(encoding="utf-8")
        versions: dict[str, str] = {}
        for line in cfg.splitlines():
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().lower()
            if key in {"version_info", "version"}:
                versions[key] = value.strip()

        version = versions.get("version_info", versions.get("version"))
        if version is None:
            raise ValueError("pyvenv.cfg has no version_info or version")

        parts = version.split(".")
        if len(parts) < 2:
            raise ValueError(f"invalid pyvenv.cfg version: {version}")
        try:
            major_minor = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"invalid pyvenv.cfg version: {version}") from exc
        if major_minor[0] < 0 or major_minor[1] < 0:
            raise ValueError(f"invalid pyvenv.cfg version: {version}")
        return major_minor

    def _repair_venv_interpreter(self, venv_path: Path, bundled_python: Path) -> None:
        current_version = self._current_python_version()
        venv_version = self._venv_python_version(venv_path)
        if venv_version != current_version:
            raise RuntimeError(
                f"plugin venv Python {venv_version[0]}.{venv_version[1]} is incompatible with "
                f"CPython {current_version[0]}.{current_version[1]}"
            )

        cfg_path = venv_path / "pyvenv.cfg"
        cfg = cfg_path.read_text(encoding="utf-8")
        bundled_python = self._normalize_path(bundled_python)
        new_home = bundled_python.parent
        old_home: Optional[str] = None
        found_home = False
        rewritten: list[str] = []
        for line in cfg.splitlines():
            if "=" not in line:
                rewritten.append(line)
                continue
            key_text, value = line.split("=", 1)
            key = key_text.strip().lower()
            if key == "home":
                if old_home is None:
                    old_home = value.strip()
                found_home = True
                rewritten.append(f"{key_text.rstrip()} = {new_home}")
            elif key in {"executable", "base-executable"}:
                rewritten.append(f"{key_text.rstrip()} = {bundled_python}")
            else:
                rewritten.append(line)
        if not found_home:
            rewritten.append(f"home = {new_home}")

        if not _is_windows():
            bin_path = venv_path / "bin"
            names = ("python", "python3", f"python{current_version[0]}.{current_version[1]}")
            links = [bin_path / name for name in names if os.path.lexists(native_path(bin_path / name))]
            if not links:
                bin_path.mkdir(parents=True, exist_ok=True)
                links = [bin_path / name for name in names]
            for link in links:
                if os.path.lexists(native_path(link)) and not link.is_symlink():
                    raise RuntimeError(f"plugin venv interpreter is not a symlink: {link}")
            for link in links:
                if link.is_symlink():
                    link.unlink()
                link.symlink_to(bundled_python)

        trailing_newline = "\n" if cfg.endswith("\n") else ""
        cfg_path.write_text("\n".join(rewritten) + trailing_newline, encoding="utf-8")

        if not self._get_venv_python().exists():
            raise RuntimeError("repaired plugin venv has no Python interpreter")
        if not self._venv_uses_bundled_python(venv_path, bundled_python):
            raise RuntimeError("repaired plugin venv does not use bundled Python")

        logger.info(
            "Repaired plugin venv interpreter: %s -> %s",
            old_home or "<missing>",
            new_home,
        )

    def ensure_venv(
        self,
        on_progress: Optional[Callable[[str], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Create plugin-specific venv using uv if needed."""
        if _cancel_requested(should_cancel):
            raise PluginLoadCancelled("Plugin loading cancelled before environment setup")

        venv_path = self.plugin.info.path / ".venv"
        self.plugin.venv_path = venv_path
        bundled_python = self._require_bundled_python()

        venv_python = self._get_venv_python()
        venv_python_exists = venv_python.exists()
        if venv_path.exists():
            if venv_python_exists and self._venv_uses_bundled_python(
                venv_path, bundled_python
            ):
                logger.info("Plugin venv ready: %s", venv_python)
                return True

            if _cancel_requested(should_cancel):
                raise PluginLoadCancelled("Plugin loading cancelled before environment repair")

            try:
                if self._venv_python_version(venv_path) == self._current_python_version():
                    self._repair_venv_interpreter(venv_path, bundled_python)
                    logger.info("Plugin venv ready: %s", self._get_venv_python())
                    return True
            except Exception as exc:
                logger.warning("Failed to repair plugin venv interpreter at %s: %s", venv_path, exc)

            if venv_python_exists:
                logger.warning(
                    "Existing plugin venv was not created from bundled Python, recreating: %s",
                    venv_path,
                )
            else:
                logger.warning("Broken venv (missing python), removing: %s", venv_path)
            _remove_venv_directory(venv_path)

        uv = self._find_uv()
        if not uv:
            raise PluginDependencyError("uv not found - cannot create plugin venv")

        failures: list[str] = []
        portable_bundle = self._is_portable_bundle()

        for python_arg, env, label in self._venv_creation_attempts():
            cmd = [
                str(uv),
                "venv",
                str(venv_path),
                "--python",
                python_arg,
                "--no-managed-python",
                "--no-python-downloads",
            ]
            logger.info("Creating venv (%s): %s", label, " ".join(cmd))
            if on_progress:
                on_progress(_localized_progress(
                    "plugin_marketplace.progress.create_environment",
                    "Creating plugin environment ({label})...",
                    label=label,
                ))

            result = _run_cancellable_process(
                cmd,
                env=env,
                on_output=on_progress,
                should_cancel=should_cancel,
            )

            if result.returncode == 0:
                logger.info("Plugin venv created (%s): %s", label, venv_path)
                return True

            stdout = (result.stdout or "").strip()
            detail = stdout or "no error output"
            logger.warning("uv venv failed using %s (exit %d): %s", label, result.returncode, detail)
            failures.append(f"[{label}] {detail}")

        if portable_bundle and os.name == "nt":
            embedded = self._get_embedded_python()
            if embedded:
                helper_dir = embedded.parent
                missing = [name for name in ("pythonw.exe", "venvlauncher.exe", "venvwlauncher.exe")
                           if not (helper_dir / name).exists()]
                if missing:
                    failures.append(
                        "[hint] Missing bundled Windows Python helpers in "
                        f"{helper_dir}: {', '.join(missing)}"
                    )

        raise PluginDependencyError("Failed to create venv:\n" + "\n".join(failures))

    DEPS_STAMP = ".deps_installed"
    SYNC_IN_PROGRESS_STAMP = ".deps_syncing"

    def _deps_stamp_path(self) -> Path:
        assert self.plugin.venv_path is not None
        return self.plugin.venv_path / self.DEPS_STAMP

    def _syncing_stamp_path(self) -> Path:
        assert self.plugin.venv_path is not None
        return self.plugin.venv_path / self.SYNC_IN_PROGRESS_STAMP

    def _deps_already_installed(self) -> bool:
        if self._syncing_stamp_path().exists():
            return False
        stamp = self._deps_stamp_path()
        if not stamp.exists():
            return False
        stamp_mtime = stamp.stat().st_mtime
        for name in ("pyproject.toml", "uv.lock"):
            src = self.plugin.info.path / name
            if src.exists() and src.stat().st_mtime > stamp_mtime:
                return False
        return True

    def find_corrupted_distributions(self, site_packages: Optional[Path] = None) -> list[str]:
        """Inspect *.dist-info/RECORD files and return distributions missing installed files."""
        sp = site_packages
        if sp is None and self.plugin.venv_path is not None:
            lib_dir = self.plugin.venv_path / "lib"
            if lib_dir.exists():
                for candidate in lib_dir.iterdir():
                    if candidate.name.startswith("python"):
                        unix_sp = candidate / "site-packages"
                        if unix_sp.exists():
                            sp = unix_sp
                            break
            if sp is None:
                win_sp = self.plugin.venv_path / "Lib" / "site-packages"
                if win_sp.exists():
                    sp = win_sp
        if sp is None or not sp.exists():
            return []

        corrupted: list[str] = []
        seen: set[str] = set()
        try:
            dist_infos = sorted(
                entry for entry in sp.iterdir()
                if entry.is_dir() and entry.name.endswith(".dist-info")
            )
        except OSError:
            return []

        for dist_info in dist_infos:
            record_path = dist_info / "RECORD"
            if not os.path.isfile(native_path(record_path)):
                continue

            missing_file = False
            try:
                with open(record_path, "r", encoding="utf-8", errors="replace", newline="") as f:
                    for row in csv.reader(f):
                        if not row:
                            continue
                        rel_str = row[0].strip()
                        if not rel_str:
                            continue
                        posix_rel = PurePosixPath(rel_str)
                        if posix_rel.is_absolute() or ".." in posix_rel.parts:
                            continue
                        if "__pycache__" in posix_rel.parts or posix_rel.suffix in (".pyc", ".pyo"):
                            continue
                        if len(posix_rel.parts) == 2 and posix_rel.parts[0] == dist_info.name and posix_rel.parts[1] == "RECORD":
                            continue
                        target = sp.joinpath(*posix_rel.parts)
                        if not os.path.exists(native_path(target)):
                            missing_file = True
                            break
            except OSError:
                missing_file = True

            if not missing_file:
                continue

            dist_name = ""
            metadata_path = dist_info / "METADATA"
            if os.path.isfile(native_path(metadata_path)):
                try:
                    with open(metadata_path, "r", encoding="utf-8", errors="replace") as mf:
                        for line in mf:
                            if line.startswith("Name:"):
                                dist_name = line.split(":", 1)[1].strip()
                                break
                            if line.strip() == "":
                                break
                except OSError:
                    pass
            if not dist_name:
                dist_name = dist_info.name[:-len(".dist-info")].split("-", 1)[0]
            key = dist_name.lower()
            if dist_name and key not in seen:
                seen.add(key)
                corrupted.append(dist_name)
        return corrupted

    def install_dependencies(
        self,
        on_progress: Optional[Callable[[str], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
        *,
        force_reinstall: bool = False,
        reinstall_packages: Optional[list[str]] = None,
    ) -> bool:
        """Install plugin dependencies via uv sync."""
        if _cancel_requested(should_cancel):
            raise PluginLoadCancelled("Plugin loading cancelled before dependency installation")

        self._require_bundled_python()

        plugin_path = self.plugin.info.path
        if not (plugin_path / "pyproject.toml").exists():
            return True

        syncing_stamp = self._syncing_stamp_path()
        was_interrupted = syncing_stamp.exists()
        requested_packages = [pkg for pkg in (reinstall_packages or []) if pkg]

        if not force_reinstall and not requested_packages and not was_interrupted and self._deps_already_installed():
            return True

        logger.info("Installing dependencies for %s...", self.plugin.info.name)

        uv = self._find_uv()
        if not uv:
            raise PluginDependencyError("uv not found")

        # Use the venv's python (created by ensure_venv)
        venv_python = self._get_venv_python()
        logger.info("uv sync python: %s", venv_python)

        cmd = [
            str(uv),
            "sync",
            "--project",
            str(plugin_path),
            "--python",
            str(venv_python),
            "--no-managed-python",
            "--no-python-downloads",
        ]
        if force_reinstall or was_interrupted:
            cmd.append("--reinstall")
        elif requested_packages:
            for pkg in requested_packages:
                cmd.extend(["--reinstall-package", pkg])

        logger.info("uv sync command: %s", " ".join(cmd))

        if on_progress:
            on_progress(_localized_progress(
                "plugin_marketplace.progress.sync_dependencies",
                "Syncing dependencies with uv...",
            ))

        deps_stamp = self._deps_stamp_path()
        try:
            deps_stamp.unlink(missing_ok=True)
        except OSError:
            pass
        syncing_stamp.touch()

        result = _run_cancellable_process(
            cmd,
            env=self._uv_env(set_pythonhome=False),
            on_output=on_progress,
            should_cancel=should_cancel,
        )

        if result.returncode != 0:
            tail = "\n".join((result.stdout or "").splitlines()[-10:])
            raise PluginDependencyError(f"uv sync failed:\n{tail}")

        if _cancel_requested(should_cancel):
            raise PluginLoadCancelled("Plugin loading cancelled after dependency installation")
        deps_stamp.touch()
        try:
            syncing_stamp.unlink(missing_ok=True)
        except OSError:
            pass
        logger.info("Dependencies installed for %s", self.plugin.info.name)
        return True

    def _find_uv(self) -> Optional[Path]:
        """Find uv binary."""
        portable_bundle = self._is_portable_bundle()

        for candidate in self._bundled_uv_candidates(portable_bundle):
            if candidate.exists():
                logger.info("uv resolved (bundled): %s", candidate)
                return candidate

        logger.error("uv not found in bundled runtime; refusing system uv fallback")
        return None

    def _get_venv_python(self) -> Path:
        """Get path to venv's Python interpreter."""
        assert self.plugin.venv_path is not None
        venv = self.plugin.venv_path

        if _is_windows():
            return venv / "Scripts" / "python.exe"
        return venv / "bin" / "python"


def parse_github_url(url: str) -> Tuple[str, str, Optional[str]]:
    """Parse GitHub URL into (owner, repo, branch).

    Supports:
        - https://github.com/owner/repo
        - https://github.com/owner/repo.git
        - https://github.com/owner/repo/tree/branch
        - github:owner/repo
        - github:owner/repo@branch
        - owner/repo (assumes GitHub)
    """
    from urllib.parse import urlparse

    url = url.strip()
    branch = None

    # Handle github: shorthand
    if url.startswith("github:"):
        url = url[7:]  # Remove "github:"
        if "@" in url:
            repo_part, branch = url.rsplit("@", 1)
        else:
            repo_part, branch = url, None

        parts = repo_part.split("/")
        if len(parts) != 2:
            raise PluginError(f"Invalid GitHub shorthand: {url}")
        return parts[0], parts[1], branch

    # Handle owner/repo shorthand
    if "/" in url and not url.startswith("http"):
        parts = url.split("/")
        if len(parts) == 2 and not url.startswith("."):
            return parts[0], parts[1], None

    # Handle full URLs with @ref suffix
    if "@" in url and url.startswith(("http://", "https://", "github.com/", "www.github.com/")):
        url, branch = url.rsplit("@", 1)

    # Normalize URLs without scheme (github.com/owner/repo -> https://github.com/owner/repo)
    if url.startswith("github.com/") or url.startswith("www.github.com/"):
        url = "https://" + url

    # Handle full URLs
    parsed = urlparse(url)
    if parsed.netloc not in ("github.com", "www.github.com"):
        raise PluginError(f"Not a GitHub URL: {url}")

    path_parts = parsed.path.strip("/").split("/")
    if len(path_parts) < 2:
        raise PluginError(f"Invalid GitHub URL: {url}")

    owner = path_parts[0]
    repo = path_parts[1].removesuffix(".git")

    # Check for /tree/branch pattern
    if len(path_parts) >= 4 and path_parts[2] == "tree":
        branch = path_parts[3]

    return owner, repo, branch


def normalize_repo_name(repo: str) -> str:
    """Apply the same prefix/suffix stripping that clone_from_url uses."""
    repo_lower = repo.lower()
    if repo_lower.startswith("lichtfeld-plugin-"):
        return repo[17:]
    if repo_lower.startswith("lfs-plugin-"):
        return repo[11:]
    if repo_lower.startswith("lichtfeld-") and repo_lower.endswith("-plugin"):
        return repo[10:-7]
    return repo


def clone_from_url(
    url: str,
    plugins_dir: Path,
    on_progress: Optional[Callable[[str], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Path:
    """Clone a plugin from GitHub URL.

    Args:
        url: GitHub URL or shorthand (github:owner/repo, owner/repo)
        plugins_dir: Directory to clone into
        on_progress: Optional progress callback

    Returns:
        Path to the cloned plugin directory
    """
    owner, repo, branch = parse_github_url(url)
    clone_url = f"https://github.com/{owner}/{repo}.git"

    if _cancel_requested(should_cancel):
        raise PluginLoadCancelled("Plugin installation cancelled before git clone")
    plugins_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{repo}-", dir=native_path(plugins_dir)))
    keep_staging = False
    try:
        if on_progress:
            on_progress(_localized_progress(
                "plugin_marketplace.progress.cloning",
                "Cloning {owner}/{repo}...",
                owner=owner,
                repo=repo,
            ))

        git = shutil.which("git")
        if not git:
            raise PluginError("git not found in PATH")

        cmd = [git, "clone"]
        if branch:
            cmd.extend(["--branch", branch])
        cmd.extend([clone_url, str(temp_dir)])

        result = _run_cancellable_process(
            cmd,
            on_output=on_progress,
            should_cancel=should_cancel,
        )
        if result.returncode != 0:
            raise PluginError(f"Failed to clone repository: {result.stdout or 'no error output'}")

        manifest_path = temp_dir / "pyproject.toml"
        if not manifest_path.exists():
            raise PluginError("Repository is not a valid plugin (missing pyproject.toml)")

        with open(manifest_path, "rb") as f:
            data = tomllib.load(f)
        lf_section = data.get("tool", {}).get("lichtfeld", {})
        if not lf_section:
            raise PluginError("Repository is not a valid plugin (missing [tool.lichtfeld])")
        manifest_name = str(data.get("project", {}).get("name", "")).strip()
        if not manifest_name:
            raise PluginError("Repository is not a valid plugin (missing project.name)")
        target_dir = plugins_dir / manifest_name
        if target_dir.exists():
            raise PluginError(f"Plugin directory already exists: {target_dir}")

        if on_progress:
            on_progress(_localized_progress(
                "plugin_marketplace.progress.cloned",
                "Cloned {name}",
                name=manifest_name,
            ))
        keep_staging = True
        return temp_dir
    finally:
        if not keep_staging:
            shutil.rmtree(native_path(temp_dir, force_extended=True), ignore_errors=True)


def update_plugin(
    plugin_dir: Path,
    on_progress: Optional[Callable[[str], None]] = None,
) -> bool:
    """Update a plugin by pulling latest changes.

    Args:
        plugin_dir: Plugin directory (must be a git repo)
        on_progress: Optional progress callback

    Returns:
        True if updated successfully
    """
    git_dir = plugin_dir / ".git"
    if not git_dir.exists():
        raise PluginError(f"Plugin is not a git repository: {plugin_dir}")

    git = shutil.which("git")
    if not git:
        raise PluginError("git not found in PATH")

    if on_progress:
        on_progress(_localized_progress(
            "plugin_marketplace.progress.updating",
            "Updating {name}...",
            name=plugin_dir.name,
        ))

    result = subprocess.run(
        [git, "pull", "--ff-only"],
        **executable_kwargs([git]),
        cwd=plugin_dir,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise PluginError(f"Failed to update plugin: {result.stderr}")

    if on_progress:
        on_progress(_localized_progress(
            "plugin_marketplace.progress.updated",
            "Updated {name}",
            name=plugin_dir.name,
        ))

    return True


def _rmtree_with_retries(directory: Path) -> None:
    """Remove a directory tree, clearing read-only bits and retrying transient Windows locks."""
    def _on_remove_error(func, path, exc):
        if isinstance(exc, PermissionError):
            os.chmod(native_path(path), stat.S_IWRITE)
            func(path)
            return
        raise exc

    def _on_remove_error_legacy(func, path, exc_info):
        _on_remove_error(func, path, exc_info[1])

    rmtree_kwargs = (
        {"onexc": _on_remove_error}
        if sys.version_info >= (3, 12)
        else {"onerror": _on_remove_error_legacy}
    )

    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            shutil.rmtree(native_path(directory, force_extended=True), **rmtree_kwargs)
            return
        except PermissionError as e:
            last_error = e
            if os.name != "nt":
                raise
            # WinError 5 = access denied, 32 = sharing violation
            if getattr(e, "winerror", None) not in (5, 32):
                raise
            time.sleep(0.15 * (attempt + 1))

    assert last_error is not None
    raise last_error


def _remove_venv_directory(venv_path: Path) -> None:
    """Remove a broken/incompatible plugin venv without leaving a half-deleted tree behind."""
    if not venv_path.exists():
        return
    try:
        _rmtree_with_retries(venv_path)
    except OSError as exc:
        raise PluginDependencyError(
            f"Failed to remove existing plugin environment '{venv_path}': {exc}. "
            "A file inside .venv is likely locked by another process; restart LichtFeld Studio and retry."
        ) from exc
    if venv_path.exists():
        raise PluginDependencyError(
            f"Plugin environment '{venv_path}' could not be completely removed before recreation."
        )


def uninstall_plugin(plugin_dir: Path) -> bool:
    """Remove a plugin directory.

    Args:
        plugin_dir: Plugin directory to remove

    Returns:
        True if removed successfully
    """
    if not plugin_dir.exists():
        return False

    try:
        _rmtree_with_retries(plugin_dir)
        return True
    except PermissionError as e:
        raise PluginError(
            f"Failed to remove plugin directory '{plugin_dir}'. "
            "A file is likely locked by another process (or remains read-only)."
        ) from e
