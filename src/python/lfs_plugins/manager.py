# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Plugin manager for discovery, loading, and lifecycle."""
from _lfs_path_io import native_path, open

import importlib.machinery
import importlib.util
import logging
import os
import shutil
import sys
import threading
import time
import traceback
import types
import uuid
from contextlib import ExitStack
from _lfs_path_io import Path
from typing import Callable, Dict, List, Optional

from .capabilities import CapabilityRegistry
from .compat import (
    LICHTFELD_VERSION,
    PLUGIN_API_VERSION,
    SUPPORTED_PLUGIN_FEATURES,
    compatibility_errors,
    validate_manifest_compatibility_fields,
)
from .errors import PluginError, PluginLoadCancelled, PluginVersionError
from .installer import (
    PluginInstaller,
    PluginSourceInfo,
    _install_digest,
    _localized_progress,
    clone_from_url,
    prepare_archive_from_download_url,
    prepare_github_archive,
    read_plugin_source_metadata,
    normalize_repo_name,
    parse_github_url,
    uninstall_plugin,
    update_plugin,
    verify_archive_sha256,
    write_plugin_source_metadata,
)
from .plugin import PluginInfo, PluginInstance, PluginState, validate_plugin_name
from .private_directory import locked_sidecar
from .registry import RegistryClient, RegistryPluginInfo, RegistryVersionInfo
from .watcher import PluginWatcher

try:
    import tomllib
except ImportError:
    import tomli as tomllib

try:
    from packaging.version import Version
except ImportError:
    Version = None

_log = logging.getLogger(__name__)

try:
    import lichtfeld as _lf

    class _LfLogHandler(logging.Handler):
        def emit(self, record):
            try:
                msg = self.format(record)
                if record.levelno >= logging.ERROR:
                    _lf.log.error(msg)
                elif record.levelno >= logging.WARNING:
                    _lf.log.warn(msg)
                elif record.levelno >= logging.INFO:
                    _lf.log.info(msg)
                else:
                    _lf.log.debug(msg)
            except Exception:
                # Logging must not turn a worker failure into a second failure.
                pass

    _root_log = logging.getLogger()
    if not any(getattr(handler, "_lichtfeld_bridge", False) for handler in _root_log.handlers):
        _bridge = _LfLogHandler()
        _bridge._lichtfeld_bridge = True
        _root_log.addHandler(_bridge)
    _root_log.setLevel(logging.DEBUG)
except Exception:
    pass

MODULE_PREFIX = "lfs_plugins"
_PRELOAD_WARNING_SECONDS = 30


class PluginManager:
    """Singleton managing plugin discovery, loading, and lifecycle."""

    _instance: Optional["PluginManager"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._plugins: Dict[str, PluginInstance] = {}
        self._plugins_lock = threading.RLock()
        self._plugin_locks: Dict[str, threading.RLock] = {}
        self._plugin_locks_lock = threading.Lock()
        self._plugins_dir = Path(
            os.environ.get(
                "LFS_RESOLVED_PLUGIN_DIR",
                Path.home() / ".lichtfeld" / "plugins",
            )
        )
        self._watcher: Optional[PluginWatcher] = None
        self._on_plugin_loaded: List[Callable] = []
        self._on_plugin_unloaded: List[Callable] = []
        self._on_plugin_changed: List[Callable] = []
        self._registry: Optional[RegistryClient] = None
        self._discovery_errors: Dict[str, str] = {}

    @classmethod
    def instance(cls) -> "PluginManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @property
    def plugins_dir(self) -> Path:
        return self._plugins_dir

    @property
    def registry(self) -> RegistryClient:
        """Lazy-initialized registry client."""
        if self._registry is None:
            self._registry = RegistryClient()
        return self._registry

    @staticmethod
    def _normalize_install_transport(transport: str) -> str:
        value = str(transport or "archive").strip().lower()
        if value in {"", "auto"}:
            return "archive"
        if value not in {"archive", "git"}:
            raise PluginError(f"Unsupported plugin install transport: {transport}")
        return value

    @staticmethod
    def _safe_write_source_metadata(
        plugin_dir: Path,
        source_info: PluginSourceInfo,
        *,
        strict: bool = False,
    ) -> None:
        try:
            write_plugin_source_metadata(plugin_dir, source_info)
        except Exception as exc:
            _log.error("Failed to write plugin source metadata for '%s': %s", plugin_dir, exc)
            if strict:
                raise PluginError(
                    f"Failed to write plugin source metadata for '{plugin_dir}': {exc}"
                ) from exc

    @staticmethod
    def _validate_plugin_name(name: str) -> str:
        """Validate a name before using it as a plugin directory component."""
        try:
            return validate_plugin_name(name)
        except ValueError as exc:
            raise PluginError(str(exc)) from exc

    def _plugin_lifecycle(self, name: str):
        """Return a reentrant lock scoped to one plugin name."""
        name = self._validate_plugin_name(name)
        with self._plugin_locks_lock:
            lock = self._plugin_locks.get(name)
            if lock is None:
                lock = threading.RLock()
                self._plugin_locks[name] = lock
            return lock

    def _notify_plugin_changed(self, info: PluginInfo) -> None:
        for cb in list(self._on_plugin_changed):
            try:
                cb(info)
            except Exception as cb_err:
                _log.warning("on_plugin_changed callback failed: %s", cb_err)

    @staticmethod
    def _source_info_for_git_url(
        url: str,
        *,
        registry_id: str = "",
        version: str = "",
    ) -> PluginSourceInfo:
        from .installer import parse_github_url

        owner, repo, ref = parse_github_url(url)
        return PluginSourceInfo(
            transport="git",
            origin=url.strip(),
            github_url=f"https://github.com/{owner}/{repo}",
            owner=owner,
            repo=repo,
            requested_ref=ref or "",
            resolved_ref=ref or "",
            registry_id=registry_id,
            version=version,
            git_remote=f"https://github.com/{owner}/{repo}.git",
        )

    def _finalize_new_plugin_install(
        self,
        staging_dir: Path,
        source_info: PluginSourceInfo,
        on_progress: Optional[Callable[[str], None]],
        auto_load: bool,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> str:
        target_dir: Optional[Path] = None
        try:
            self._raise_if_cancelled(should_cancel)
            info = self._parse_manifest(staging_dir)
            name = self._validate_plugin_name(info.name)
            with self._plugin_lifecycle(name):
                plugin: Optional[PluginInstance] = None
                published = False
                target_dir = self._plugins_dir / name
                try:
                    if target_dir.exists() and target_dir != staging_dir:
                        raise PluginError(f"Plugin directory already exists: {target_dir}")

                    self._safe_write_source_metadata(staging_dir, source_info)
                    self._raise_if_cancelled(should_cancel)
                    info.path = target_dir
                    if auto_load:
                        plugin = PluginInstance(info=info)
                        with self._plugins_lock:
                            if name in self._plugins:
                                raise PluginError(f"Plugin '{name}' is already managed")
                            self._plugins[name] = plugin
                    # Imports and on_load may retain asset paths in Python or
                    # native panels, so activate only at the permanent location.
                    if staging_dir != target_dir:
                        staging_dir.replace(target_dir)
                        published = True
                    if auto_load:
                        loaded = self.load(name, on_progress, should_cancel=should_cancel)
                        if not loaded:
                            detail = plugin.error or f"Failed to load plugin '{name}'"
                            raise PluginError(detail)
                        self._raise_if_cancelled(should_cancel)

                    self._notify_plugin_changed(info)
                    return name
                except BaseException:
                    if plugin is not None:
                        if plugin.state == PluginState.ACTIVE:
                            self.unload(plugin.info.name)
                        with self._plugins_lock:
                            if self._plugins.get(name) is plugin:
                                del self._plugins[name]
                    if published and target_dir.exists():
                        # Loaded native libraries can prevent deletion on Windows.
                        # Restore the private path so a failed install remains retryable.
                        try:
                            target_dir.replace(staging_dir)
                        except OSError:
                            _log.exception("Failed to restore staging directory for '%s'", name)
                            shutil.rmtree(native_path(target_dir, force_extended=True), ignore_errors=True)
                    raise
        finally:
            if (
                staging_dir != target_dir and staging_dir.exists()
                and staging_dir.parent == self._plugins_dir and staging_dir.name.startswith(".")
            ):
                shutil.rmtree(native_path(staging_dir, force_extended=True), ignore_errors=True)

    def _replace_plugin_install(
        self,
        plugin_dir: Path,
        staging_dir: Path,
        source_info: PluginSourceInfo,
        after_replace: Optional[Callable[[], object]] = None,
    ) -> str:
        current_info = self._parse_manifest(plugin_dir)
        new_info = self._parse_manifest(staging_dir)
        self._validate_plugin_name(current_info.name)
        self._validate_plugin_name(new_info.name)
        if new_info.name != current_info.name:
            raise PluginError(
                f"Updated plugin manifest changed project.name from '{current_info.name}' to '{new_info.name}'"
            )

        backup_dir = self._plugins_dir / f".{plugin_dir.name}.backup-{uuid.uuid4().hex[:8]}"
        moved_venv = False
        committed = False
        try:
            plugin_dir.replace(backup_dir)
            staging_dir.replace(plugin_dir)

            old_venv = backup_dir / ".venv"
            new_venv = plugin_dir / ".venv"
            if old_venv.exists() and not new_venv.exists():
                old_venv.replace(new_venv)
                moved_venv = True

            self._safe_write_source_metadata(plugin_dir, source_info, strict=True)
            if after_replace is not None:
                result = after_replace()
                if result is False:
                    raise PluginError(f"Failed to reload updated plugin '{current_info.name}'")

            # The old tree is the rollback point until every replacement step,
            # including metadata and optional reload, has completed.
            shutil.rmtree(native_path(backup_dir, force_extended=True))
            committed = True
            return current_info.name
        except Exception:
            try:
                if moved_venv and new_venv.exists() and not old_venv.exists():
                    new_venv.replace(old_venv)
                if plugin_dir.exists():
                    shutil.rmtree(native_path(plugin_dir, force_extended=True))
                if backup_dir.exists() and not plugin_dir.exists():
                    backup_dir.replace(plugin_dir)
            except Exception:
                _log.exception("Failed to restore plugin backup for '%s'", current_info.name)
            raise
        finally:
            if staging_dir.exists():
                shutil.rmtree(native_path(staging_dir, force_extended=True), ignore_errors=True)
            if committed and backup_dir.exists():
                shutil.rmtree(native_path(backup_dir, force_extended=True), ignore_errors=True)

    def get_active_plugins_snapshot(self) -> List[tuple]:
        """Return thread-safe snapshot of active plugins."""
        with self._plugins_lock:
            return [(name, plugin) for name, plugin in self._plugins.items()
                    if plugin.state == PluginState.ACTIVE]

    def discover(self) -> List[PluginInfo]:
        """Scan plugins directory for valid plugins."""
        self._discovery_errors = {}
        if not self._plugins_dir.exists():
            self._plugins_dir.mkdir(parents=True, exist_ok=True)

        plugins = []
        for entry in self._plugins_dir.iterdir():
            if entry.is_dir() and (entry / "pyproject.toml").exists():
                try:
                    plugins.append(self._parse_manifest(entry))
                except Exception as e:
                    _log.warning("Skipping plugin '%s': invalid manifest. %s", entry.name, e)
                    self._discovery_errors[entry.name] = str(e)
        return plugins

    def get_discovery_errors(self) -> Dict[str, str]:
        """Return reasons installed plugins were omitted by the last scan."""
        return dict(self._discovery_errors)

    def pre_register(self, discovered: List[PluginInfo]) -> None:
        """Pre-register discovered plugins so load() skips re-discovery."""
        with self._plugins_lock:
            for info in discovered:
                if info.name not in self._plugins:
                    self._plugins[info.name] = PluginInstance(info=info)

    def _parse_manifest(self, plugin_dir: Path) -> PluginInfo:
        """Parse pyproject.toml manifest."""
        with open(plugin_dir / "pyproject.toml", "rb") as f:
            data = tomllib.load(f)

        project = data.get("project", {})
        lf = data.get("tool", {}).get("lichtfeld", {})

        if "tool" not in data or "lichtfeld" not in data["tool"]:
            raise ValueError("Missing [tool.lichtfeld] section")

        for field in ("name", "version", "description"):
            if field not in project:
                raise ValueError(f"Missing project.{field}")

        validate_plugin_name(project["name"])

        if "hot_reload" not in lf:
            raise ValueError("Missing tool.lichtfeld.hot_reload")

        compatibility_errors_in_manifest = validate_manifest_compatibility_fields(lf)
        if compatibility_errors_in_manifest:
            raise ValueError(compatibility_errors_in_manifest[0].removeprefix("pyproject.toml: "))

        authors = project.get("authors", [])
        author = authors[0].get("name", "") if authors else lf.get("author", "")

        return PluginInfo(
            name=project["name"],
            version=project["version"],
            path=plugin_dir,
            description=project["description"],
            author=author,
            entry_point=lf.get("entry_point", "__init__"),
            dependencies=project.get("dependencies", []),
            auto_start=lf.get("auto_start", False),
            hot_reload=bool(lf["hot_reload"]),
            plugin_api=lf["plugin_api"].strip(),
            lichtfeld_version=lf["lichtfeld_version"].strip(),
            required_features=list(lf["required_features"]),
            display_name=lf["display_name"].strip() if isinstance(lf.get("display_name"), str) else "",
        )

    @staticmethod
    def _raise_if_cancelled(should_cancel: Optional[Callable[[], bool]]) -> None:
        if should_cancel and should_cancel():
            raise PluginLoadCancelled("Plugin loading cancelled")

    @staticmethod
    def _emit_stage(
        on_stage: Optional[Callable[[str, str], None]],
        phase: str,
        detail: str,
    ) -> None:
        if on_stage:
            on_stage(phase, detail)

    def load(
        self,
        name: str,
        on_progress: Optional[Callable[[str], None]] = None,
        on_stage: Optional[Callable[[str, str], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Load a plugin by name."""
        with self._plugin_lifecycle(name):
            loaded = self._load_locked(name, on_progress, on_stage, should_cancel)
            if loaded:
                # Only a successful explicit retry lifts a previous quarantine.
                marker = self._preload_marker(name)
                try:
                    if marker.exists():
                        with locked_sidecar(marker.with_suffix(".lock"), blocking=False):
                            marker.unlink(missing_ok=True)
                except OSError as error:
                    _log.warning("Could not clear startup marker for %s: %s", name, error)
            return loaded

    def _preload_marker(self, name: str) -> Path:
        root = Path(os.environ.get("LFS_RESOLVED_DATA_DIR", self._plugins_dir.parent / "data"))
        return root / "plugin-preload" / f"plugin-{name}.loading"

    def load_startup(
        self,
        name: str,
        on_progress: Optional[Callable[[str], None]] = None,
        on_stage: Optional[Callable[[str, str], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> bool | None:
        """Load a pre-registered plugin, returning None for an interrupted startup."""
        with self._plugin_lifecycle(name), ExitStack() as locks:
            plugin = self._plugins[name]
            if plugin.state == PluginState.ACTIVE:
                return True
            self._raise_if_cancelled(should_cancel)
            marker = self._preload_marker(name)
            try:
                # Never mistake another running instance for a crashed one.
                locks.enter_context(locked_sidecar(marker.with_suffix(".lock"), blocking=False))
                if marker.exists():
                    plugin.state = PluginState.DISABLED
                    plugin.error = _localized_progress(
                        "startup.plugin_interrupted",
                        "{} skipped after an interrupted startup. Load it manually to retry.", name,
                    )
                    plugin.error_traceback = None
                    _log.warning("Skipping startup of %s: %s", name, plugin.error)
                    return None
            except OSError as error:
                _log.warning("Startup recovery unavailable for %s: %s", name, error)
                marker = None

            armed = False
            phase = "environment"
            worker = threading.get_ident()

            def report_stall():
                frame = sys._current_frames().get(worker)
                if frame is None:
                    return
                # Do not log source lines or locals from third-party plugins.
                stack = traceback.StackSummary.extract(traceback.walk_stack(frame), limit=20, lookup_lines=False)
                locations = "\n".join(f"  {item.filename}:{item.lineno} in {item.name}" for item in stack)
                _log.warning("Plugin %s still loading after %ss (phase=%s)\n%s",
                             name, _PRELOAD_WARNING_SECONDS, phase, locations)

            def stage(current, detail):
                nonlocal phase, armed
                phase = current
                _log.info("Plugin preload: %s (phase=%s)", name, phase)
                if on_stage:
                    on_stage(current, detail)
                # An interrupted uv sync has its own recovery path. Only mark
                # stages executing plugin code, including activation callbacks.
                if marker is not None:
                    try:
                        if phase == "import":
                            marker.touch(exist_ok=False)
                            armed = True
                        elif phase == "dependencies" and armed:
                            marker.unlink(missing_ok=True)
                            armed = False
                    except OSError as error:
                        _log.warning("Could not update startup marker for %s: %s", name, error)

            watchdog = threading.Timer(_PRELOAD_WARNING_SECONDS, report_stall)
            watchdog.daemon = True
            try:
                watchdog.start()
            except RuntimeError as error:
                _log.warning("Could not start plugin watchdog for %s: %s", name, error)
            try:
                return self._load_locked(name, on_progress, stage, should_cancel)
            finally:
                watchdog.cancel()
                if watchdog.is_alive():
                    watchdog.join()
                if armed:
                    try:
                        marker.unlink(missing_ok=True)
                    except OSError as error:
                        _log.warning("Could not clear startup marker for %s: %s", name, error)

    def _load_locked(
        self,
        name: str,
        on_progress: Optional[Callable[[str], None]],
        on_stage: Optional[Callable[[str, str], None]],
        should_cancel: Optional[Callable[[], bool]],
    ) -> bool:
        with self._plugins_lock:
            plugin = self._plugins.get(name)
            if not plugin:
                for info in self.discover():
                    if info.name == name:
                        plugin = PluginInstance(info=info)
                        self._plugins[name] = plugin
                        break

        if not plugin:
            raise PluginError(f"Plugin '{name}' not found")

        if plugin.state == PluginState.ACTIVE:
            return True

        self._check_version_compatibility(plugin, name)

        try:
            t0 = time.monotonic()
            plugin.error = None
            plugin.error_traceback = None
            self._raise_if_cancelled(should_cancel)
            plugin.state = PluginState.INSTALLING
            installer = PluginInstaller(plugin)
            progress_fn = on_progress or (lambda msg: _log.info("  [%s] %s", name, msg))
            self._emit_stage(on_stage, "environment", f"Preparing environment for {name}")
            installer.ensure_venv(progress_fn, should_cancel)
            t_venv = time.monotonic()
            self._raise_if_cancelled(should_cancel)
            self._emit_stage(on_stage, "dependencies", f"Installing dependencies for {name}")
            installer.install_dependencies(progress_fn, should_cancel)
            t_deps = time.monotonic()

            # Dependencies may first be imported by on_load. Both stages share
            # one repair attempt and must restart together after rollback.
            for attempt in range(2):
                self._raise_if_cancelled(should_cancel)
                plugin.state = PluginState.LOADING
                self._emit_stage(on_stage, "import", f"Importing {name}")
                try:
                    self._load_module(plugin)
                    t_module = time.monotonic()
                    self._raise_if_cancelled(should_cancel)
                    self._emit_stage(on_stage, "activation", f"Activating {name}")
                    if hasattr(plugin.module, "on_load"):
                        plugin.module.on_load()
                    break
                except ImportError as import_err:
                    self._raise_if_cancelled(should_cancel)
                    if attempt or not self._attempt_venv_import_repair(
                        plugin, installer, import_err, progress_fn, should_cancel, on_stage
                    ):
                        raise
            t_onload = time.monotonic()

            self._raise_if_cancelled(should_cancel)
            self._update_file_mtimes(plugin)
            plugin.state = PluginState.ACTIVE
            self._emit_stage(on_stage, "complete", f"Loaded {name}")

            _log.info(
                "load(%s) timing: venv=%.0fms deps=%.0fms module=%.0fms on_load=%.0fms total=%.0fms",
                name,
                (t_venv - t0) * 1000,
                (t_deps - t_venv) * 1000,
                (t_module - t_deps) * 1000,
                (t_onload - t_module) * 1000,
                (t_onload - t0) * 1000,
            )

            for cb in list(self._on_plugin_loaded):
                try:
                    cb(plugin.info)
                except Exception as cb_err:
                    _log.warning("on_plugin_loaded callback failed: %s", cb_err)

            return True

        except PluginLoadCancelled:
            self._rollback_failed_load(plugin)
            plugin.state = PluginState.UNLOADED
            plugin.error = None
            plugin.error_traceback = None
            raise
        except Exception as e:
            error_traceback = traceback.format_exc()
            self._rollback_failed_load(plugin, e)
            plugin.state = PluginState.ERROR
            plugin.error = str(e)
            plugin.error_traceback = error_traceback
            _log.error("load(%s) failed: %s\n%s", name, e, plugin.error_traceback)
            return False

    def _check_version_compatibility(self, plugin: PluginInstance, name: str):
        """Raise PluginVersionError if plugin compatibility contract is not satisfied."""
        issues = compatibility_errors(
            plugin.info.plugin_api,
            plugin.info.lichtfeld_version,
            plugin.info.required_features,
            current_plugin_api=PLUGIN_API_VERSION,
            current_lichtfeld_version=LICHTFELD_VERSION,
            supported_features=SUPPORTED_PLUGIN_FEATURES,
        )
        if issues:
            raise PluginVersionError(f"Plugin '{name}' {'; '.join(issues)}")

    _SLOW_TOTAL_THRESHOLD_MS = 500

    def _load_module(self, plugin: PluginInstance):
        """Import plugin module with persistent venv path."""
        paths_to_add = []
        venv_site = self._get_venv_site_packages(plugin)
        if venv_site and venv_site.exists():
            paths_to_add.append(native_path(venv_site))
        paths_to_add.append(native_path(plugin.info.path))

        # Persistently add paths so lazy imports work later
        plugin.sys_paths = []
        for p in paths_to_add:
            if p not in sys.path:
                sys.path.insert(0, p)
                plugin.sys_paths.append(p)

        module_name = f"{MODULE_PREFIX}.{plugin.info.name}"
        importlib.invalidate_caches()

        entry_file = plugin.info.path / f"{plugin.info.entry_point}.py"
        source_code = entry_file.read_text(encoding="utf-8")
        code = compile(source_code, str(entry_file), "exec")

        module = types.ModuleType(module_name)
        module.__file__ = native_path(entry_file)
        module.__loader__ = importlib.machinery.SourceFileLoader(module_name, native_path(entry_file))
        module.__package__ = module_name
        module.__path__ = [native_path(plugin.info.path)]
        module.__spec__ = importlib.util.spec_from_file_location(module_name, entry_file, loader=module.__loader__, submodule_search_locations=[native_path(plugin.info.path)])
        module.__lfs_plugin_name__ = plugin.info.name

        sys.modules[module_name] = module

        try:
            self._exec_module_timed(code, module, plugin.info.name)
        except Exception:
            sys.modules.pop(module_name, None)
            # Clean up paths on failure
            for p in plugin.sys_paths:
                if p in sys.path:
                    sys.path.remove(p)
            plugin.sys_paths = []
            raise
        plugin.module = module

    def _exec_module_timed(self, code, module, plugin_name: str):
        """Execute plugin code and report owner-scoped total import time."""
        t0 = time.monotonic()
        exec(code, module.__dict__)

        total_ms = (time.monotonic() - t0) * 1000
        if total_ms >= self._SLOW_TOTAL_THRESHOLD_MS:
            _log.warning("Plugin '%s' module load took %.0fms", plugin_name, total_ms)

    def _rollback_failed_load(self, plugin: PluginInstance, cause: Exception | None = None) -> None:
        """Best-effort cleanup after import or activation fails."""
        name = plugin.info.name
        if plugin.module and hasattr(plugin.module, "on_unload"):
            try:
                plugin.module.on_unload()
            except Exception as error:
                # Cleanup may repeat the same lazy import that failed on activation.
                if not (isinstance(cause, ImportError) and isinstance(error, ImportError)
                        and str(error) == str(cause)):
                    _log.exception("Failed to run on_unload while rolling back '%s'", name)

        try:
            CapabilityRegistry.instance().unregister_all_for_plugin(name)
        except Exception:
            _log.exception("Failed to unregister capabilities while rolling back '%s'", name)

        try:
            from .ui.subscription_registry import SubscriptionRegistry

            SubscriptionRegistry.instance().unsubscribe_all(name)
        except Exception:
            _log.exception("Failed to remove subscriptions while rolling back '%s'", name)

        try:
            import lichtfeld as lf
        except Exception:
            _log.exception("Failed to access UI registrations while rolling back '%s'", name)
        else:
            cleanup_calls = (
                (
                    "panels",
                    lambda: lf.ui.unregister_panels_for_module(f"{MODULE_PREFIX}.{name}"),
                ),
                ("icons", lambda: lf.ui.free_plugin_icons(name)),
                ("textures", lambda: lf.ui.free_plugin_textures(name)),
            )
            for resource, cleanup in cleanup_calls:
                try:
                    cleanup()
                except Exception:
                    _log.exception(
                        "Failed to remove %s while rolling back '%s'", resource, name
                    )

        module_prefix = f"{MODULE_PREFIX}.{name}"
        for module_name in [
            item
            for item in sys.modules
            if item == module_prefix or item.startswith(f"{module_prefix}.")
        ]:
            sys.modules.pop(module_name, None)

        for path in plugin.sys_paths:
            if path in sys.path:
                sys.path.remove(path)
        plugin.sys_paths = []
        plugin.module = None

    @staticmethod
    def _normalize_path_for_prefix(candidate: str) -> str:
        # Strip Windows extended-length prefixes (\\?\ or \\?\UNC\) so paths
        # returned via _lfs_path_io.native_path match standard Path strings.
        if candidate.startswith("\\\\?\\UNC\\"):
            candidate = "\\\\" + candidate[8:]
        elif candidate.startswith("\\\\?\\"):
            candidate = candidate[4:]
        return os.path.normcase(os.path.abspath(candidate))

    @classmethod
    def _path_within_dir(cls, candidate: str, root_norm: str) -> bool:
        if not candidate:
            return False
        try:
            norm = cls._normalize_path_for_prefix(candidate)
        except OSError:
            return False
        return norm == root_norm or norm.startswith(root_norm + os.sep)

    def _traceback_originates_in_venv(self, exc: BaseException, venv_path: Path) -> bool:
        root_norm = self._normalize_path_for_prefix(str(venv_path))
        tb = exc.__traceback__
        while tb is not None:
            filename = tb.tb_frame.f_code.co_filename
            if self._path_within_dir(filename, root_norm):
                return True
            tb = tb.tb_next
        return False

    def _evict_venv_modules(self, plugin: PluginInstance) -> int:
        """Evict cached sys.modules loaded from this plugin's .venv before a repair retry."""
        venv = plugin.venv_path
        if not venv:
            return 0
        root_norm = self._normalize_path_for_prefix(str(venv))
        to_remove: list[str] = []
        for module_name, mod in list(sys.modules.items()):
            if mod is None:
                continue
            mod_file = getattr(mod, "__file__", None)
            if isinstance(mod_file, str) and self._path_within_dir(mod_file, root_norm):
                to_remove.append(module_name)
                continue
            mod_path = getattr(mod, "__path__", None)
            if mod_path is not None:
                try:
                    if any(
                        isinstance(entry, str) and self._path_within_dir(entry, root_norm)
                        for entry in mod_path
                    ):
                        to_remove.append(module_name)
                        continue
                except TypeError:
                    pass
            spec = getattr(mod, "__spec__", None)
            if spec is not None:
                origin = getattr(spec, "origin", None)
                if isinstance(origin, str) and self._path_within_dir(origin, root_norm):
                    to_remove.append(module_name)
        for module_name in to_remove:
            sys.modules.pop(module_name, None)
        importlib.invalidate_caches()
        return len(to_remove)

    def _attempt_venv_import_repair(
        self,
        plugin: PluginInstance,
        installer: PluginInstaller,
        import_err: ImportError,
        progress_fn: Callable[[str], None],
        should_cancel: Optional[Callable[[], bool]],
        on_stage: Optional[Callable[[str, str], None]],
    ) -> bool:
        """Detect a broken plugin .venv after an ImportError and run one reinstall repair."""
        if not plugin.venv_path or not (plugin.info.path / "pyproject.toml").exists():
            return False
        if should_cancel is not None and should_cancel():
            return False

        venv_site = self._get_venv_site_packages(plugin)
        corrupted = installer.find_corrupted_distributions(venv_site)
        # _load_module publishes the module only after import succeeds. During
        # activation a missing driver can also raise inside a healthy venv.
        # Only replay on_load when RECORD identifies a broken distribution.
        if not corrupted and (plugin.module is not None or
                              not self._traceback_originates_in_venv(import_err, plugin.venv_path)):
            return False

        _log.warning(
            "Plugin '%s' failed to import due to an apparently corrupted environment (%s; "
            "corrupted distributions=%s); repairing dependencies and retrying once",
            plugin.info.name,
            import_err,
            corrupted or "unknown",
        )
        self._rollback_failed_load(plugin, import_err)
        self._evict_venv_modules(plugin)

        self._raise_if_cancelled(should_cancel)
        plugin.state = PluginState.INSTALLING
        self._emit_stage(on_stage, "dependencies", f"Repairing dependencies for {plugin.info.name}")
        installer.install_dependencies(
            progress_fn,
            should_cancel,
            force_reinstall=not bool(corrupted),
            reinstall_packages=corrupted or None,
        )
        return True

    def _get_venv_site_packages(self, plugin: PluginInstance) -> Optional[Path]:
        """Get site-packages path for plugin venv."""
        venv = plugin.venv_path
        if not venv or not venv.exists():
            return None

        # Unix layout
        lib_dir = venv / "lib"
        if lib_dir.exists():
            for d in lib_dir.iterdir():
                if d.name.startswith("python"):
                    sp = d / "site-packages"
                    if sp.exists():
                        return sp

        # Windows layout
        sp = venv / "Lib" / "site-packages"
        return sp if sp.exists() else None

    # Sub-package discovery relies on __path__ and __spec__ (set in
    # _load_module) which Python's PathFinder uses to locate and load
    # sub-packages on demand — no pre-registration needed.

    def unload(self, name: str) -> bool:
        """Unload a plugin."""
        with self._plugin_lifecycle(name):
            return self._unload_locked(name)

    def _unload_locked(self, name: str) -> bool:
        with self._plugins_lock:
            plugin = self._plugins.get(name)
            if not plugin or plugin.state != PluginState.ACTIVE:
                return False

        module_prefix = f"{MODULE_PREFIX}.{plugin.info.name}"
        unload_ok = True

        try:
            if plugin.module and hasattr(plugin.module, "on_unload"):
                try:
                    plugin.module.on_unload()
                except Exception as e:
                    unload_ok = False
                    plugin.error = str(e)
                    _log.exception("Plugin '%s' on_unload failed", name)

            CapabilityRegistry.instance().unregister_all_for_plugin(name)

            try:
                import lichtfeld as lf
                lf.ui.free_plugin_icons(name)
                lf.ui.free_plugin_textures(name)
            except Exception:
                pass

            try:
                from .ui.subscription_registry import SubscriptionRegistry
                SubscriptionRegistry.instance().unsubscribe_all(name)
            except Exception:
                _log.exception("Failed to cleanup signal subscriptions for '%s'", name)

            try:
                import lichtfeld as lf
                lf.ui.unregister_panels_for_module(module_prefix)
                if hasattr(lf.ui, "clear_hooks_for_module"):
                    lf.ui.clear_hooks_for_module(module_prefix)
            except Exception:
                pass

            to_remove = [m for m in sys.modules if m == module_prefix or m.startswith(f"{module_prefix}.")]
            for m in to_remove:
                sys.modules.pop(m, None)

            # Clean up sys.path entries added during load
            for p in plugin.sys_paths:
                if p in sys.path:
                    sys.path.remove(p)
            plugin.sys_paths = []

            plugin.module = None
            with self._plugins_lock:
                plugin.state = PluginState.UNLOADED

            if self._watcher:
                self._watcher.clear_plugin_hashes(name)

            for cb in list(self._on_plugin_unloaded):
                try:
                    cb(plugin.info)
                except Exception as cb_err:
                    _log.warning("on_plugin_unloaded callback failed: %s", cb_err)

            return unload_ok

        except Exception as e:
            plugin.error = str(e)
            with self._plugins_lock:
                plugin.state = PluginState.UNLOADED
            return False

    def reload(self, name: str) -> bool:
        """Hot reload a plugin.

        Note: PyTorch models cannot be safely unloaded (corrupts shared CUDA context).
        This reload keeps old models in memory - will leak GPU memory on each reload.
        Restart the application to fully reclaim memory.
        """
        with self._plugin_lifecycle(name):
            return self._reload_locked(name)

    def _reload_locked(self, name: str) -> bool:
        from .utils import get_gpu_memory

        plugin = self._plugins.get(name)
        if not plugin or plugin.state != PluginState.ACTIVE:
            return self.load(name)

        if not plugin.info.hot_reload:
            plugin.needs_restart = True
            _log.warning("Plugin '%s' hot_reload is disabled; restart required to apply changes", name)
            return False

        mem_before = get_gpu_memory()

        module_prefix = f"{MODULE_PREFIX}.{plugin.info.name}"

        try:
            if plugin.module and hasattr(plugin.module, "on_unload"):
                try:
                    plugin.module.on_unload()
                except Exception as e:
                    plugin.error = str(e)
                    _log.exception("Plugin '%s' on_unload failed during reload", name)

            CapabilityRegistry.instance().unregister_all_for_plugin(name)

            try:
                from .ui.subscription_registry import SubscriptionRegistry
                SubscriptionRegistry.instance().unsubscribe_all(name)
            except Exception:
                _log.exception("Failed to cleanup signal subscriptions for '%s'", name)

            try:
                import lichtfeld as lf
                lf.ui.unregister_panels_for_module(module_prefix)
                if hasattr(lf.ui, "clear_hooks_for_module"):
                    lf.ui.clear_hooks_for_module(module_prefix)
            except Exception:
                pass

            to_remove = [m for m in sys.modules if m == module_prefix or m.startswith(f"{module_prefix}.")]
            for m in to_remove:
                sys.modules.pop(m, None)

            self._load_module(plugin)

            if hasattr(plugin.module, "on_load"):
                plugin.module.on_load()

            self._update_file_mtimes(plugin)

            for cb in list(self._on_plugin_loaded):
                try:
                    cb(plugin.info)
                except Exception as cb_err:
                    _log.warning("on_plugin_loaded callback failed: %s", cb_err)

            mem_after = get_gpu_memory()
            growth_mb = (mem_after - mem_before) / (1024 * 1024)
            if growth_mb > 10:
                _log.warning(
                    f"Plugin '{name}' reload: GPU +{growth_mb:.0f}MB "
                    "(PyTorch models leak on reload - restart app to reclaim)"
                )

            plugin.needs_restart = False
            return True

        except Exception as e:
            plugin.state = PluginState.ERROR
            plugin.error = str(e)
            plugin.error_traceback = traceback.format_exc()
            _log.error("reload(%s) failed: %s", name, e)
            return False

    def load_all(self) -> Dict[str, bool]:
        """Load all discovered plugins where the user enabled load_on_startup."""
        from .settings import SettingsManager

        discovered = self.discover()
        self.pre_register(discovered)
        _log.info("load_all: discovered %d plugins: %s", len(discovered), [p.name for p in discovered])
        results = {}
        for info in discovered:
            prefs = SettingsManager.instance().get(info.name)
            if prefs.get("load_on_startup", False):
                _log.info("load_all: loading %s (user-enabled)", info.name)
                success = bool(self.load_startup(info.name))
                results[info.name] = success
                if not success:
                    plugin = self._plugins.get(info.name)
                    if plugin and plugin.error:
                        _log.error("load_all: %s failed: %s", info.name, plugin.error)
        return results

    def list_loaded(self) -> List[str]:
        """List names of loaded plugins."""
        return [name for name, p in self._plugins.items() if p.state == PluginState.ACTIVE]

    def get_info(self, name: str) -> Optional[PluginInfo]:
        plugin = self._plugins.get(name)
        return plugin.info if plugin else None

    def get_state(self, name: str) -> Optional[PluginState]:
        plugin = self._plugins.get(name)
        return plugin.state if plugin else None

    def is_restart_required(self, name: str) -> bool:
        """Return True if the plugin requires an application restart to apply changes."""
        plugin = self._plugins.get(name)
        return bool(plugin and plugin.needs_restart)

    def get_error(self, name: str) -> Optional[str]:
        plugin = self._plugins.get(name)
        return plugin.error if plugin else None

    def get_traceback(self, name: str) -> Optional[str]:
        plugin = self._plugins.get(name)
        return plugin.error_traceback if plugin else None

    def _update_file_mtimes(self, plugin: PluginInstance):
        """Publish a complete snapshot for the concurrent hot reload watcher."""
        file_mtimes = {}
        for py_file in plugin.info.path.rglob("*.py"):
            if ".venv" not in py_file.parts:
                file_mtimes[py_file] = py_file.stat().st_mtime
        plugin.file_mtimes = file_mtimes

    def start_watcher(self, poll_interval: float = 1.0):
        """Start hot reload file watcher."""
        if self._watcher:
            return
        self._watcher = PluginWatcher(self, poll_interval)
        self._watcher.start()

    def stop_watcher(self):
        """Stop hot reload file watcher."""
        if self._watcher:
            self._watcher.stop()
            self._watcher = None

    def on_plugin_loaded(self, callback: Callable):
        self._on_plugin_loaded.append(callback)

    def on_plugin_unloaded(self, callback: Callable):
        self._on_plugin_unloaded.append(callback)

    def on_plugin_changed(self, callback: Callable):
        """Subscribe to successful install, update, and uninstall changes."""
        self._on_plugin_changed.append(callback)

    def remove_plugin_loaded_callback(self, callback: Callable):
        try:
            self._on_plugin_loaded.remove(callback)
        except ValueError:
            pass

    def remove_plugin_unloaded_callback(self, callback: Callable):
        try:
            self._on_plugin_unloaded.remove(callback)
        except ValueError:
            pass

    def remove_plugin_changed_callback(self, callback: Callable):
        try:
            self._on_plugin_changed.remove(callback)
        except ValueError:
            pass

    def install(
        self,
        url: str,
        on_progress: Optional[Callable[[str], None]] = None,
        auto_load: bool = True,
        transport: str = "archive",
        source_info: Optional[PluginSourceInfo] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
        sha256: Optional[str] = None,
    ) -> str:
        """Install a plugin archive or GitHub checkout using the selected transport."""
        self._raise_if_cancelled(should_cancel)
        mode = self._normalize_install_transport(transport)
        url, digest = _install_digest(url, sha256 or (source_info.checksum if source_info else None))
        if mode == "git" and digest:
            raise PluginError(_localized_progress(
                "plugin_marketplace.error.digest_requires_archive",
                "SHA-256 verification requires archive install transport.",
            ))
        if not digest:
            warning = _localized_progress(
                "plugin_marketplace.warning.unverified_source",
                "Warning: this plugin source has no SHA-256 digest; its archive is unverified.",
            )
            if on_progress:
                on_progress(warning)
            else:
                _log.warning(warning)
        if mode == "git":
            # Git cloning chooses its target from the repository name before
            # the manifest is available. Hold the predicted name lock for that
            # filesystem phase, then validate and lock the manifest name too.
            predicted_name = normalize_repo_name(parse_github_url(url)[1])
            with self._plugin_lifecycle(predicted_name):
                clone_args = (url, self._plugins_dir, on_progress)
                if should_cancel is None:
                    staging_dir = clone_from_url(*clone_args)
                else:
                    staging_dir = clone_from_url(*clone_args, should_cancel=should_cancel)
                return self._finalize_new_plugin_install(
                    staging_dir,
                    source_info or self._source_info_for_git_url(url),
                    on_progress,
                    auto_load,
                    should_cancel,
                )

        predicted_name = None
        try:
            predicted_name = normalize_repo_name(parse_github_url(url)[1])
            self._validate_plugin_name(predicted_name)
        except (PluginError, ValueError):
            predicted_name = None
        archive_validator = (lambda archive: verify_archive_sha256(archive, digest)) if digest else None
        if predicted_name:
            with self._plugin_lifecycle(predicted_name):
                if should_cancel is None:
                    if archive_validator is None:
                        staging_dir, source_info = prepare_github_archive(
                            url, self._plugins_dir, on_progress
                        )
                    else:
                        staging_dir, source_info = prepare_github_archive(
                            url, self._plugins_dir, on_progress,
                            archive_validator=archive_validator,
                        )
                else:
                    staging_dir, source_info = prepare_github_archive(
                        url, self._plugins_dir, on_progress,
                        should_cancel=should_cancel,
                        archive_validator=archive_validator,
                    )
        else:
            source_url = url
            if "#" in url:
                source_url = url.split("#", 1)[0]
            archive_kwargs = {
                "temp_prefix": ".plugin-",
                "on_progress": on_progress,
                "archive_validator": archive_validator,
            }
            if should_cancel is not None:
                archive_kwargs["should_cancel"] = should_cancel
            staging_dir = prepare_archive_from_download_url(
                source_url, self._plugins_dir, **archive_kwargs
            )
            source_info = PluginSourceInfo(
                transport="archive",
                origin=url,
                archive_url=source_url,
                checksum=digest,
            )
        return self._finalize_new_plugin_install(
            staging_dir, source_info, on_progress, auto_load, should_cancel
        )

    def update(self, name: str, on_progress: Optional[Callable[[str], None]] = None) -> bool:
        """Update a plugin according to its recorded install transport."""
        with self._plugin_lifecycle(name):
            return self._update_locked(name, on_progress)

    def _update_locked(self, name: str, on_progress: Optional[Callable[[str], None]]) -> bool:
        plugin = self._plugins.get(name)
        plugin_dir = plugin.info.path if plugin else self._find_plugin_dir(name)
        current_info = self._parse_manifest(plugin_dir)

        was_loaded = plugin and plugin.state == PluginState.ACTIVE
        if was_loaded:
            if not self.unload(name):
                raise PluginError(
                    f"Cannot update plugin '{name}': unload failed"
                    + (f": {plugin.error}" if plugin.error else "")
                )

        source_info = read_plugin_source_metadata(plugin_dir)
        replacement_started = False

        def reload_replacement():
            if was_loaded and not self.load(name, on_progress):
                raise PluginError(
                    f"Failed to load updated plugin '{name}': "
                    f"{self.get_error(name) or 'unknown error'}"
                )
            return True

        try:
            if source_info and source_info.transport == "archive":
                replacement_started = True
                if source_info.registry_id:
                    self._update_archive_plugin_from_registry(
                        plugin_dir, source_info, on_progress,
                        after_replace=reload_replacement,
                    )
                else:
                    self._update_archive_plugin_from_github(
                        plugin_dir, source_info, on_progress,
                        after_replace=reload_replacement,
                    )
            elif source_info and source_info.transport == "git":
                if not update_plugin(plugin_dir, on_progress):
                    raise PluginError(f"Failed to update plugin '{name}'")
            elif (plugin_dir / ".git").exists():
                if not update_plugin(plugin_dir, on_progress):
                    raise PluginError(f"Failed to update plugin '{name}'")
            else:
                raise PluginError(
                    f"Plugin '{name}' was not installed from a known remote source and cannot be updated automatically"
                )

            refreshed_info = self._parse_manifest(plugin_dir)
            if plugin:
                plugin.info = refreshed_info
                plugin.error = None
                plugin.error_traceback = None

            if was_loaded and not replacement_started:
                if not self.load(name, on_progress):
                    raise PluginError(
                        f"Failed to load updated plugin '{name}': "
                        f"{self.get_error(name) or 'unknown error'}"
                    )
            self._notify_plugin_changed(refreshed_info)
            return True
        except Exception:
            if plugin and replacement_started:
                plugin.info = current_info
                if was_loaded:
                    if plugin.state == PluginState.ACTIVE:
                        self.unload(name)
                    if not self.load(name, on_progress):
                        _log.error("Failed to reload restored plugin '%s': %s", name, self.get_error(name))
            raise

    def uninstall(self, name: str) -> bool:
        """Uninstall a plugin by removing its directory."""
        with self._plugin_lifecycle(name):
            return self._uninstall_locked(name)

    def _uninstall_locked(self, name: str) -> bool:
        with self._plugins_lock:
            plugin = self._plugins.get(name)
            plugin_dir = plugin.info.path if plugin else None

        if plugin and plugin.state == PluginState.ACTIVE:
            if not self.unload(name):
                _log.error("Cannot uninstall plugin '%s': unload failed", name)
                return False
            if plugin.state == PluginState.ACTIVE:
                _log.error("Cannot uninstall plugin '%s': plugin was reactivated during unload", name)
                return False

        if plugin_dir is None:
            plugin_dir = self._find_plugin_dir(name)

        try:
            removed = uninstall_plugin(plugin_dir)
        except Exception as exc:
            _log.error("Failed to uninstall plugin '%s': %s", name, exc)
            raise
        if not removed:
            _log.error("Failed to uninstall plugin '%s': plugin directory was not removed", name)
            return False

        with self._plugins_lock:
            if self._plugins.get(name) is plugin:
                del self._plugins[name]
        if plugin:
            self._notify_plugin_changed(plugin.info)
        else:
            self._notify_plugin_changed(PluginInfo(name=name, version="", path=plugin_dir))
        return True

    def _find_plugin_dir(self, name: str) -> Path:
        """Find plugin directory by name."""
        for info in self.discover():
            if info.name == name:
                return info.path
        raise PluginError(f"Plugin '{name}' not found")

    def search(self, query: str, compatible_only: bool = True) -> List[RegistryPluginInfo]:
        """Search plugin registry."""
        return self.registry.search(
            query,
            compatible_only,
            LICHTFELD_VERSION,
            plugin_api=PLUGIN_API_VERSION,
            supported_features=SUPPORTED_PLUGIN_FEATURES,
        )

    def install_from_registry(
        self,
        plugin_id: str,
        version: Optional[str] = None,
        on_progress: Optional[Callable[[str], None]] = None,
        auto_load: bool = True,
        transport: str = "archive",
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> str:
        """Install plugin from registry."""
        self._raise_if_cancelled(should_cancel)
        mode = self._normalize_install_transport(transport)
        version_info = self.registry.resolve_version(
            plugin_id,
            version,
            LICHTFELD_VERSION,
            plugin_api=PLUGIN_API_VERSION,
            supported_features=SUPPORTED_PLUGIN_FEATURES,
        )
        plugin_data = self.registry.get_plugin(plugin_id)
        repo_url = plugin_data.get("repository", "")

        if mode == "git":
            if version_info.git_ref and repo_url:
                install_url = f"{repo_url}@{version_info.git_ref}"
                source_info = self._source_info_for_git_url(
                    install_url,
                    registry_id=plugin_id,
                    version=version_info.version,
                )
                return self.install(
                    install_url,
                    on_progress,
                    auto_load,
                    transport="git",
                    source_info=source_info,
                    should_cancel=should_cancel,
                )
            raise PluginError(f"No git install method available for {plugin_id}")

        if version_info.download_url:
            if not version_info.checksum:
                warning = _localized_progress(
                    "plugin_marketplace.warning.unverified_source",
                    "Warning: this plugin source has no SHA-256 digest; its archive is unverified.",
                )
                if on_progress:
                    on_progress(warning)
                else:
                    _log.warning(warning)
            source_info = PluginSourceInfo(
                transport="archive",
                origin=repo_url or version_info.download_url,
                registry_id=plugin_id,
                version=version_info.version,
                archive_url=version_info.download_url,
                checksum=version_info.checksum,
            )
            archive_kwargs = {
                "temp_prefix": f".{plugin_id.replace(':', '-')}-",
                "on_progress": on_progress,
                "archive_validator": (
                    (lambda archive: self._verify_registry_archive_checksum(archive, version_info, plugin_id))
                    if version_info.checksum
                    else None
                ),
            }
            if should_cancel is not None:
                archive_kwargs["should_cancel"] = should_cancel
            staging_dir = prepare_archive_from_download_url(
                version_info.download_url,
                self._plugins_dir,
                **archive_kwargs,
            )
            return self._finalize_new_plugin_install(
                staging_dir, source_info, on_progress, auto_load, should_cancel
            )

        if repo_url:
            if not version_info.checksum:
                warning = _localized_progress(
                    "plugin_marketplace.warning.unverified_source",
                    "Warning: this plugin source has no SHA-256 digest; its archive is unverified.",
                )
                if on_progress:
                    on_progress(warning)
                else:
                    _log.warning(warning)
            install_url = f"{repo_url}@{version_info.git_ref}" if version_info.git_ref else repo_url
            if should_cancel is None:
                validator = (
                    lambda archive: self._verify_registry_archive_checksum(archive, version_info, plugin_id)
                    if version_info.checksum else None
                )
                if validator is None:
                    staging_dir, source_info = prepare_github_archive(
                        install_url, self._plugins_dir, on_progress
                    )
                else:
                    staging_dir, source_info = prepare_github_archive(
                        install_url, self._plugins_dir, on_progress,
                        archive_validator=validator,
                    )
            else:
                validator = (
                    lambda archive: self._verify_registry_archive_checksum(archive, version_info, plugin_id)
                    if version_info.checksum else None
                )
                staging_dir, source_info = prepare_github_archive(
                    install_url,
                    self._plugins_dir,
                    on_progress,
                    should_cancel=should_cancel,
                    archive_validator=validator,
                )
            source_info = PluginSourceInfo(
                transport=source_info.transport,
                origin=source_info.origin,
                github_url=source_info.github_url,
                owner=source_info.owner,
                repo=source_info.repo,
                requested_ref=source_info.requested_ref,
                resolved_ref=source_info.resolved_ref,
                registry_id=plugin_id,
                version=version_info.version,
                archive_url=source_info.archive_url,
                checksum=version_info.checksum,
            )
            return self._finalize_new_plugin_install(
                staging_dir, source_info, on_progress, auto_load, should_cancel
            )

        raise PluginError(f"No download method available for {plugin_id}")

    def _verify_registry_archive_checksum(
        self,
        archive: bytes,
        version_info: RegistryVersionInfo,
        plugin_id: str,
    ) -> None:
        if version_info.checksum and not self.registry.verify_checksum(archive, version_info.checksum):
            raise PluginError(f"Checksum verification failed for {plugin_id}")

    def _update_archive_plugin_from_registry(
        self,
        plugin_dir: Path,
        source_info: PluginSourceInfo,
        on_progress: Optional[Callable[[str], None]] = None,
        after_replace: Optional[Callable[[], object]] = None,
    ) -> None:
        plugin_id = source_info.registry_id
        if not plugin_id:
            raise PluginError(f"Missing registry id for archive-installed plugin: {plugin_dir.name}")

        version_info = self.registry.resolve_version(
            plugin_id,
            None,
            LICHTFELD_VERSION,
            plugin_api=PLUGIN_API_VERSION,
            supported_features=SUPPORTED_PLUGIN_FEATURES,
        )
        plugin_data = self.registry.get_plugin(plugin_id)
        repo_url = plugin_data.get("repository", "")

        if version_info.download_url:
            new_source_info = PluginSourceInfo(
                transport="archive",
                origin=repo_url or version_info.download_url,
                registry_id=plugin_id,
                version=version_info.version,
                archive_url=version_info.download_url,
                checksum=version_info.checksum,
            )
            staging_dir = prepare_archive_from_download_url(
                version_info.download_url,
                self._plugins_dir,
                temp_prefix=f".{plugin_dir.name}-",
                on_progress=on_progress,
                archive_validator=(
                    (lambda archive: self._verify_registry_archive_checksum(archive, version_info, plugin_id))
                    if version_info.checksum
                    else None
                ),
            )
            self._replace_plugin_install(
                plugin_dir, staging_dir, new_source_info, after_replace=after_replace
            )
            return

        if repo_url:
            install_url = f"{repo_url}@{version_info.git_ref}" if version_info.git_ref else repo_url
            staging_dir, github_source_info = prepare_github_archive(install_url, self._plugins_dir, on_progress)
            new_source_info = PluginSourceInfo(
                transport="archive",
                origin=github_source_info.origin,
                github_url=github_source_info.github_url,
                owner=github_source_info.owner,
                repo=github_source_info.repo,
                requested_ref=github_source_info.requested_ref,
                resolved_ref=github_source_info.resolved_ref,
                registry_id=plugin_id,
                version=version_info.version,
                archive_url=github_source_info.archive_url,
                checksum=version_info.checksum,
            )
            self._replace_plugin_install(
                plugin_dir, staging_dir, new_source_info, after_replace=after_replace
            )
            return

        raise PluginError(f"No archive update method available for {plugin_id}")

    def _update_archive_plugin_from_github(
        self,
        plugin_dir: Path,
        source_info: PluginSourceInfo,
        on_progress: Optional[Callable[[str], None]] = None,
        after_replace: Optional[Callable[[], object]] = None,
    ) -> None:
        origin = source_info.origin or source_info.github_url
        if not origin:
            raise PluginError(f"Missing GitHub source for archive-installed plugin: {plugin_dir.name}")
        install_url = origin
        if source_info.requested_ref and "@" not in install_url and "/tree/" not in install_url:
            install_url = f"{install_url}@{source_info.requested_ref}"
        staging_dir, new_source_info = prepare_github_archive(install_url, self._plugins_dir, on_progress)
        merged_source_info = PluginSourceInfo(
            transport="archive",
            origin=new_source_info.origin,
            github_url=new_source_info.github_url,
            owner=new_source_info.owner,
            repo=new_source_info.repo,
            requested_ref=new_source_info.requested_ref,
            resolved_ref=new_source_info.resolved_ref,
            registry_id=source_info.registry_id,
            version=source_info.version,
            archive_url=new_source_info.archive_url,
            checksum=source_info.checksum,
        )
        self._replace_plugin_install(
            plugin_dir, staging_dir, merged_source_info, after_replace=after_replace
        )

    def check_updates(self) -> Dict[str, tuple]:
        """Check for available updates. Returns {name: (current, available)}."""
        updates = {}
        for info in self.discover():
            try:
                registry_plugin_id = self._resolve_registry_plugin_id(info.name)
                if not registry_plugin_id:
                    continue
                registry_info = self.registry.get_plugin(registry_plugin_id)
                latest = registry_info.get("latest_version", "0.0.0")
                if Version is not None and Version(latest) > Version(info.version):
                    updates[info.name] = (info.version, latest)
                elif Version is None and latest != info.version:
                    updates[info.name] = (info.version, latest)
            except Exception:
                pass
        return updates

    def _resolve_registry_plugin_id(self, plugin_name: str) -> Optional[str]:
        matches = [entry for entry in self.search(plugin_name, compatible_only=False) if entry.name == plugin_name]
        if len(matches) == 1:
            return matches[0].full_id
        return None
