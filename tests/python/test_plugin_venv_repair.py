# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for in-place plugin venv interpreter repair."""

import logging
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

import lfs_plugins.installer as installer_module
from lfs_plugins.installer import PluginInstaller
from lfs_plugins.plugin import PluginInfo, PluginInstance


@pytest.fixture
def venv_case(tmp_path, monkeypatch):
    """Create an installer with a fake POSIX bundled CPython 3.12 runtime."""
    plugin_path = tmp_path / "plugin"
    plugin_path.mkdir()
    (plugin_path / "pyproject.toml").write_text(
        '[project]\nname = "repair-test"\nversion = "1.0.0"\n',
        encoding="utf-8",
    )

    bundled_python = tmp_path / "current" / "bin" / "python3.12"
    bundled_python.parent.mkdir(parents=True)
    bundled_python.touch()

    plugin = PluginInstance(
        info=PluginInfo(name="repair-test", version="1.0.0", path=plugin_path)
    )
    installer = PluginInstaller(plugin)
    monkeypatch.setattr(installer, "_get_embedded_python", lambda: bundled_python)
    monkeypatch.setattr(installer, "_current_python_version", lambda: (3, 12))
    monkeypatch.setattr(installer_module, "_is_windows", lambda: False)
    return installer, plugin_path, bundled_python


@pytest.fixture
def windows_venv_case(venv_case, monkeypatch):
    """Create an installer with an emulated Windows bundled runtime."""
    installer, plugin_path, _ = venv_case
    bundled_python = plugin_path.parent / "current-windows" / "python.exe"
    bundled_python.parent.mkdir(parents=True)
    bundled_python.write_bytes(b"bundled")
    monkeypatch.setattr(installer, "_get_embedded_python", lambda: bundled_python)
    monkeypatch.setattr(installer_module, "_is_windows", lambda: True)
    return installer, plugin_path, bundled_python


def _fabricate_venv(
    plugin_path: Path,
    bundled_python: Path,
    *,
    version: str = "3.12.7",
    version_key: str = "version_info",
    matching: bool = False,
    config_matching: bool = False,
    dangling: bool = False,
    python_names: tuple[str, ...] = ("python", "python3", "python3.12"),
) -> tuple[Path, Path]:
    venv_path = plugin_path / ".venv"
    bin_path = venv_path / "bin"
    bin_path.mkdir(parents=True)

    if matching:
        base_python = bundled_python
    else:
        base_python = plugin_path.parent / "old" / "bin" / "python3.12"
        if not dangling:
            base_python.parent.mkdir(parents=True)
            base_python.touch()

    for name in python_names:
        (bin_path / name).symlink_to(base_python)

    config_python = bundled_python if matching or config_matching else base_python
    (venv_path / "pyvenv.cfg").write_text(
        f"home = {config_python.parent}\n"
        "implementation = CPython\n"
        "uv = 0.7.12\n"
        f"{version_key} = {version}\n"
        f"executable = {config_python}\n"
        f"base-executable = {config_python}\n"
        "include-system-site-packages = false\n",
        encoding="utf-8",
    )
    stamp = venv_path / PluginInstaller.DEPS_STAMP
    stamp.write_text("installed", encoding="utf-8")
    return venv_path, stamp


def _fabricate_windows_venv(
    plugin_path: Path,
    bundled_python: Path,
    *,
    matching: bool = False,
    executable_matching: bool = False,
    python_exists: bool = True,
) -> tuple[Path, Path, Path]:
    venv_path = plugin_path / ".venv"
    scripts_path = venv_path / "Scripts"
    scripts_path.mkdir(parents=True)
    venv_python = scripts_path / "python.exe"
    if python_exists:
        venv_python.write_bytes(b"launcher")

    old_python = plugin_path.parent / "old-windows" / "python.exe"
    old_python.parent.mkdir(parents=True)
    old_python.write_bytes(b"old")
    config_home = bundled_python if matching else old_python
    config_python = bundled_python if matching or executable_matching else old_python
    (venv_path / "pyvenv.cfg").write_text(
        f"home = {config_home.parent}\n"
        "implementation = CPython\n"
        "uv = 0.7.12\n"
        "version_info = 3.12.7\n"
        f"executable = {config_python}\n"
        f"base-executable = {config_python}\n"
        "include-system-site-packages = false\n",
        encoding="utf-8",
    )
    stamp = venv_path / PluginInstaller.DEPS_STAMP
    stamp.write_text("installed", encoding="utf-8")
    return venv_path, venv_python, stamp


def _mock_recreation(monkeypatch, installer: PluginInstaller, plugin_path: Path):
    uv = plugin_path / "uv"
    uv.touch()
    monkeypatch.setattr(installer, "_find_uv", lambda: uv)
    run = Mock(
        return_value=subprocess.CompletedProcess(
            args=[], returncode=0, stdout="ok", stderr=""
        )
    )
    monkeypatch.setattr(installer_module, "_run_cancellable_process", run)
    real_rmtree = installer_module.shutil.rmtree
    rmtree = Mock(wraps=real_rmtree)
    monkeypatch.setattr(installer_module.shutil, "rmtree", rmtree)
    return rmtree, run


def test_stale_home_same_minor_repairs_without_removal(venv_case, monkeypatch):
    """A stale same-minor venv is repaired without losing its dependency stamp."""
    installer, plugin_path, bundled_python = venv_case
    venv_path, stamp = _fabricate_venv(plugin_path, bundled_python)
    stamp_stat = stamp.stat()
    rmtree = Mock(side_effect=AssertionError("venv must not be removed"))
    find_uv = Mock(side_effect=AssertionError("uv must not run"))
    monkeypatch.setattr(installer_module.shutil, "rmtree", rmtree)
    monkeypatch.setattr(installer, "_find_uv", find_uv)

    assert installer.ensure_venv() is True

    cfg = (venv_path / "pyvenv.cfg").read_text(encoding="utf-8")
    resolved_python = bundled_python.resolve()
    assert f"home = {resolved_python.parent}" in cfg
    assert f"executable = {resolved_python}" in cfg
    assert f"base-executable = {resolved_python}" in cfg
    assert "uv = 0.7.12" in cfg
    for name in ("python", "python3", "python3.12"):
        assert (venv_path / "bin" / name).resolve() == resolved_python
    assert stamp.read_text(encoding="utf-8") == "installed"
    assert stamp.stat().st_ino == stamp_stat.st_ino
    assert stamp.stat().st_mtime_ns == stamp_stat.st_mtime_ns
    assert installer._deps_already_installed() is True
    assert installer.install_dependencies() is True
    rmtree.assert_not_called()
    find_uv.assert_not_called()


def test_matching_config_with_stale_symlink_is_repaired(venv_case, monkeypatch):
    """A cfg-only match does not hide a stale POSIX interpreter symlink."""
    installer, plugin_path, bundled_python = venv_case
    venv_path, stamp = _fabricate_venv(
        plugin_path,
        bundled_python,
        config_matching=True,
    )
    stamp_stat = stamp.stat()
    old_python = (venv_path / "bin" / "python").resolve()
    repair_impl = installer._repair_venv_interpreter
    repair = Mock(wraps=repair_impl)
    rmtree = Mock(side_effect=AssertionError("venv must not be removed"))
    find_uv = Mock(side_effect=AssertionError("uv must not run"))
    monkeypatch.setattr(installer, "_repair_venv_interpreter", repair)
    monkeypatch.setattr(installer_module.shutil, "rmtree", rmtree)
    monkeypatch.setattr(installer, "_find_uv", find_uv)

    assert old_python != bundled_python.resolve()
    assert installer.ensure_venv() is True

    repair.assert_called_once_with(venv_path, bundled_python)
    assert (venv_path / "bin" / "python").resolve() == bundled_python.resolve()
    cfg = (venv_path / "pyvenv.cfg").read_text(encoding="utf-8")
    assert f"home = {bundled_python.resolve().parent}" in cfg
    assert stamp.stat().st_ino == stamp_stat.st_ino
    assert stamp.stat().st_mtime_ns == stamp_stat.st_mtime_ns
    rmtree.assert_not_called()
    find_uv.assert_not_called()


def test_dangling_python_symlink_same_minor_is_repaired(venv_case, monkeypatch):
    """A dangling venv Python link is redirected to the bundled interpreter."""
    installer, plugin_path, bundled_python = venv_case
    venv_path, stamp = _fabricate_venv(
        plugin_path,
        bundled_python,
        dangling=True,
        version_key="version",
        python_names=("python",),
    )
    rmtree = Mock(side_effect=AssertionError("venv must not be removed"))
    monkeypatch.setattr(installer_module.shutil, "rmtree", rmtree)

    assert not (venv_path / "bin" / "python").exists()
    assert installer.ensure_venv() is True

    assert (venv_path / "bin" / "python").resolve() == bundled_python.resolve()
    assert {path.name for path in (venv_path / "bin").iterdir()} == {"python"}
    assert stamp.exists()
    rmtree.assert_not_called()


def test_minor_mismatch_recreates_without_repair(venv_case, monkeypatch):
    """A venv from another CPython minor is recreated without repair."""
    installer, plugin_path, bundled_python = venv_case
    venv_path, _ = _fabricate_venv(
        plugin_path,
        bundled_python,
        version="3.11.9",
    )
    repair = Mock(side_effect=AssertionError("incompatible venv must not be repaired"))
    monkeypatch.setattr(installer, "_repair_venv_interpreter", repair)
    rmtree, run = _mock_recreation(monkeypatch, installer, plugin_path)

    assert installer.ensure_venv() is True

    repair.assert_not_called()
    rmtree.assert_called_once()
    assert rmtree.call_args.args[0] == installer_module.native_path(venv_path, force_extended=True)
    run.assert_called_once()


def test_regular_file_interpreter_falls_back_to_recreate(venv_case, monkeypatch, caplog):
    """Repair refuses to replace a regular-file venv interpreter."""
    installer, plugin_path, bundled_python = venv_case
    venv_path, _ = _fabricate_venv(plugin_path, bundled_python)
    venv_python = venv_path / "bin" / "python"
    venv_python.unlink()
    venv_python.write_bytes(b"launcher")
    rmtree, run = _mock_recreation(monkeypatch, installer, plugin_path)

    with caplog.at_level(logging.WARNING, logger="lfs_plugins.installer"):
        assert installer.ensure_venv() is True

    assert "is not a symlink" in caplog.text
    rmtree.assert_called_once()
    assert rmtree.call_args.args[0] == installer_module.native_path(venv_path, force_extended=True)
    run.assert_called_once()


@pytest.mark.parametrize("version_line", [None, "version_info = garbage"])
def test_invalid_venv_version_falls_back_to_recreate(
    venv_case, monkeypatch, caplog, version_line
):
    """Missing or malformed venv version metadata falls back to recreation."""
    installer, plugin_path, bundled_python = venv_case
    venv_path, _ = _fabricate_venv(plugin_path, bundled_python)
    cfg_path = venv_path / "pyvenv.cfg"
    lines = [
        line
        for line in cfg_path.read_text(encoding="utf-8").splitlines()
        if not line.startswith("version_info =")
    ]
    if version_line:
        lines.append(version_line)
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rmtree, run = _mock_recreation(monkeypatch, installer, plugin_path)

    with caplog.at_level(logging.WARNING, logger="lfs_plugins.installer"):
        assert installer.ensure_venv() is True

    assert "Failed to repair plugin venv interpreter" in caplog.text
    rmtree.assert_called_once()
    assert rmtree.call_args.args[0] == installer_module.native_path(venv_path, force_extended=True)
    run.assert_called_once()


def test_repair_failure_falls_back_to_recreate(venv_case, monkeypatch, caplog):
    """A filesystem failure during repair falls back to uv recreation."""
    installer, plugin_path, bundled_python = venv_case
    venv_path, _ = _fabricate_venv(plugin_path, bundled_python)
    cfg_path = venv_path / "pyvenv.cfg"
    original_write_text = Path.write_text

    def fail_cfg_write(path, *args, **kwargs):
        if path == cfg_path:
            raise PermissionError("read-only pyvenv.cfg")
        return original_write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_cfg_write)
    rmtree, run = _mock_recreation(monkeypatch, installer, plugin_path)

    with caplog.at_level(logging.WARNING, logger="lfs_plugins.installer"):
        assert installer.ensure_venv() is True

    assert "read-only pyvenv.cfg" in caplog.text
    rmtree.assert_called_once()
    assert rmtree.call_args.args[0] == installer_module.native_path(venv_path, force_extended=True)
    run.assert_called_once()


def test_matching_home_uses_existing_fast_path(venv_case, monkeypatch):
    """A matching venv returns immediately without repair or recreation."""
    installer, plugin_path, bundled_python = venv_case
    venv_path, stamp = _fabricate_venv(
        plugin_path,
        bundled_python,
        matching=True,
    )
    repair = Mock(side_effect=AssertionError("matching venv must not be repaired"))
    rmtree = Mock(side_effect=AssertionError("matching venv must not be removed"))
    find_uv = Mock(side_effect=AssertionError("uv must not run"))
    monkeypatch.setattr(installer, "_repair_venv_interpreter", repair)
    monkeypatch.setattr(installer_module.shutil, "rmtree", rmtree)
    monkeypatch.setattr(installer, "_find_uv", find_uv)

    assert installer.ensure_venv() is True

    assert venv_path.exists()
    assert stamp.exists()
    repair.assert_not_called()
    rmtree.assert_not_called()
    find_uv.assert_not_called()


def test_windows_stale_config_repairs_without_touching_launcher(
    windows_venv_case, monkeypatch
):
    """Windows repair rewrites only pyvenv.cfg and preserves the launcher."""
    installer, plugin_path, bundled_python = windows_venv_case
    venv_path, venv_python, stamp = _fabricate_windows_venv(
        plugin_path, bundled_python, executable_matching=True
    )
    launcher_stat = venv_python.stat()
    stamp_stat = stamp.stat()
    repair_impl = installer._repair_venv_interpreter
    repair = Mock(wraps=repair_impl)
    rmtree = Mock(side_effect=AssertionError("venv must not be removed"))
    find_uv = Mock(side_effect=AssertionError("uv must not run"))
    monkeypatch.setattr(installer, "_repair_venv_interpreter", repair)
    monkeypatch.setattr(installer_module.shutil, "rmtree", rmtree)
    monkeypatch.setattr(installer, "_find_uv", find_uv)

    assert installer.ensure_venv() is True

    repair.assert_called_once_with(venv_path, bundled_python)
    cfg = (venv_path / "pyvenv.cfg").read_text(encoding="utf-8")
    resolved_python = bundled_python.resolve()
    assert f"home = {resolved_python.parent}" in cfg
    assert f"executable = {resolved_python}" in cfg
    assert f"base-executable = {resolved_python}" in cfg
    assert "uv = 0.7.12" in cfg
    assert venv_python.read_bytes() == b"launcher"
    assert venv_python.stat().st_ino == launcher_stat.st_ino
    assert venv_python.stat().st_mtime_ns == launcher_stat.st_mtime_ns
    assert not (venv_path / "bin").exists()
    assert stamp.stat().st_ino == stamp_stat.st_ino
    assert stamp.stat().st_mtime_ns == stamp_stat.st_mtime_ns
    rmtree.assert_not_called()
    find_uv.assert_not_called()


def test_windows_missing_launcher_recreates(windows_venv_case, monkeypatch):
    """A missing Windows launcher recreates the venv even if bin/python exists."""
    installer, plugin_path, bundled_python = windows_venv_case
    venv_path, venv_python, _ = _fabricate_windows_venv(
        plugin_path, bundled_python, python_exists=False
    )
    bin_path = venv_path / "bin"
    bin_path.mkdir()
    (bin_path / "python").write_bytes(b"decoy")
    repair_impl = installer._repair_venv_interpreter
    repair = Mock(wraps=repair_impl)
    monkeypatch.setattr(installer, "_repair_venv_interpreter", repair)
    rmtree, run = _mock_recreation(monkeypatch, installer, plugin_path)

    assert not venv_python.exists()
    assert installer.ensure_venv() is True

    repair.assert_called_once_with(venv_path, bundled_python)
    rmtree.assert_called_once()
    assert rmtree.call_args.args[0] == installer_module.native_path(venv_path, force_extended=True)
    run.assert_called_once()


def test_windows_matching_config_uses_existing_fast_path(
    windows_venv_case, monkeypatch
):
    """A matching Windows cfg accepts its regular-file launcher unchanged."""
    installer, plugin_path, bundled_python = windows_venv_case
    venv_path, venv_python, stamp = _fabricate_windows_venv(
        plugin_path, bundled_python, matching=True
    )
    old_python = plugin_path.parent / "old-windows" / "python.exe"
    bin_path = venv_path / "bin"
    bin_path.mkdir()
    (bin_path / "python").symlink_to(old_python)
    launcher_stat = venv_python.stat()
    repair = Mock(side_effect=AssertionError("matching venv must not be repaired"))
    rmtree = Mock(side_effect=AssertionError("matching venv must not be removed"))
    find_uv = Mock(side_effect=AssertionError("uv must not run"))
    monkeypatch.setattr(installer, "_repair_venv_interpreter", repair)
    monkeypatch.setattr(installer_module.shutil, "rmtree", rmtree)
    monkeypatch.setattr(installer, "_find_uv", find_uv)

    assert installer.ensure_venv() is True

    assert venv_python.read_bytes() == b"launcher"
    assert venv_python.stat().st_ino == launcher_stat.st_ino
    assert venv_python.stat().st_mtime_ns == launcher_stat.st_mtime_ns
    assert stamp.exists()
    repair.assert_not_called()
    rmtree.assert_not_called()
    find_uv.assert_not_called()


def test_interrupted_uv_sync_triggers_reinstall_on_next_load(venv_case, monkeypatch):
    """A leftover .deps_syncing sentinel forces uv sync --reinstall and cleans up on success."""
    installer, plugin_path, bundled_python = venv_case
    venv_path, _venv_python = _fabricate_venv(
        plugin_path, bundled_python, matching=True, config_matching=True
    )
    stamp = venv_path / PluginInstaller.DEPS_STAMP
    stamp.touch()
    installer.plugin.venv_path = venv_path
    syncing_stamp = venv_path / PluginInstaller.SYNC_IN_PROGRESS_STAMP
    syncing_stamp.touch()

    fake_uv = plugin_path.parent / "bin" / "uv"
    fake_uv.parent.mkdir(parents=True, exist_ok=True)
    fake_uv.touch()
    monkeypatch.setattr(installer, "_find_uv", lambda: fake_uv)

    captured_cmds: list[list[str]] = []

    def fake_run(cmd, env=None, on_output=None, should_cancel=None):
        captured_cmds.append(list(cmd))
        assert syncing_stamp.exists()
        assert not stamp.exists()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(installer_module, "_run_cancellable_process", fake_run)

    assert installer._deps_already_installed() is False
    assert installer.install_dependencies() is True
    assert len(captured_cmds) == 1
    assert "--reinstall" in captured_cmds[0]
    assert stamp.exists()
    assert not syncing_stamp.exists()


def test_locked_venv_removal_raises_instead_of_half_recreating(windows_venv_case, monkeypatch):
    """If .venv cannot be deleted during recreation, ensure_venv raises instead of running uv over it."""
    from lfs_plugins.errors import PluginDependencyError

    installer, plugin_path, bundled_python = windows_venv_case
    venv_path, _venv_python, _ = _fabricate_windows_venv(
        plugin_path, bundled_python, python_exists=False
    )
    monkeypatch.setattr(
        installer_module.shutil,
        "rmtree",
        Mock(side_effect=PermissionError("locked .pyd")),
    )
    find_uv = Mock(side_effect=AssertionError("uv must not run on a half-deleted venv"))
    monkeypatch.setattr(installer, "_find_uv", find_uv)

    with pytest.raises(PluginDependencyError, match="Failed to remove existing plugin environment"):
        installer.ensure_venv()
    assert venv_path.exists()
    find_uv.assert_not_called()


@pytest.mark.parametrize("phase", ["import", "activation", "still_broken", "intact", "plugin_error"])
def test_corrupted_venv_package_auto_repairs_and_retries_once(tmp_path, monkeypatch, caplog, phase):
    """Missing PIL/_version.py (circular-import ImportError) triggers --reinstall-package and loads."""
    import sys
    from lfs_plugins.manager import PluginManager
    from lfs_plugins.plugin import PluginState

    plugins_dir = tmp_path / "plugins"
    plugin_path = plugins_dir / "corrupt_pil_plugin"
    plugin_path.mkdir(parents=True)
    (plugin_path / "pyproject.toml").write_text(
        '[project]\nname = "corrupt_pil_plugin"\nversion = "1.0.0"\n'
        'description = "Corrupt PIL recovery test"\n'
        'dependencies = ["pillow"]\n'
        '[tool.lichtfeld]\nauto_start = false\nhot_reload = false\n'
        'plugin_api = ">=1,<2"\nlichtfeld_version = ">=0.1.0"\nrequired_features = []\n',
        encoding="utf-8",
    )
    source = "import fake_corrupt_pil\nLOADED_VERSION = fake_corrupt_pil.__version__\n"
    if phase != "import":
        source = """
def on_load():
    global LOADED_VERSION
    from . import panel
    LOADED_VERSION = panel.version

def on_unload():
    from . import panel
"""
        (plugin_path / "panel.py").write_text(
            "import fake_corrupt_pil\nversion = fake_corrupt_pil.__version__\n", encoding="utf-8"
        )
    (plugin_path / "__init__.py").write_text(source, encoding="utf-8")

    venv_path = plugin_path / ".venv"
    site_packages = venv_path / "Lib" / "site-packages"
    pkg_dir = site_packages / "fake_corrupt_pil"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text(
        "from . import _version\n__version__ = _version.__version__\n",
        encoding="utf-8",
    )
    dist_info = site_packages / "pillow-12.0.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: pillow\nVersion: 12.0.0\n", encoding="utf-8")
    (dist_info / "RECORD").write_text(
        "fake_corrupt_pil/__init__.py,,\n"
        "fake_corrupt_pil/_version.py,,\n"
        "pillow-12.0.0.dist-info/METADATA,,\n"
        "pillow-12.0.0.dist-info/RECORD,,\n",
        encoding="utf-8",
    )
    (venv_path / PluginInstaller.DEPS_STAMP).touch()

    if phase in ("intact", "plugin_error"):
        (pkg_dir / "_version.py").write_text('__version__ = "12.0.0"\n', encoding="utf-8")
        # Neither an environmental failure inside the venv nor a user error in
        # on_load warrants reinstalling every dependency on each startup.
        failing_module = pkg_dir / "__init__.py" if phase == "intact" else plugin_path / "panel.py"
        failing_module.write_text('raise ImportError("unavailable driver")\n', encoding="utf-8")

    reinstall_calls: list[tuple[bool, list[str] | None]] = []

    def fake_ensure_venv(self, on_progress=None, should_cancel=None):
        self.plugin.venv_path = venv_path
        return True

    def fake_install_deps(
        self,
        on_progress=None,
        should_cancel=None,
        *,
        force_reinstall=False,
        reinstall_packages=None,
    ):
        reinstall_calls.append((force_reinstall, list(reinstall_packages) if reinstall_packages else None))
        if (force_reinstall or reinstall_packages) and phase != "still_broken":
            (pkg_dir / "_version.py").write_text('__version__ = "12.0.0"\n', encoding="utf-8")
        return True

    monkeypatch.setattr(PluginInstaller, "ensure_venv", fake_ensure_venv)
    monkeypatch.setattr(PluginInstaller, "install_dependencies", fake_install_deps)

    mgr = PluginManager()
    monkeypatch.setattr(mgr, "_plugins_dir", plugins_dir)
    monkeypatch.setattr(mgr, "_plugins", {})
    monkeypatch.setattr(mgr, "_on_plugin_loaded", [])
    monkeypatch.setattr(mgr, "_on_plugin_unloaded", [])

    try:
        stages = []
        loaded = mgr.load("corrupt_pil_plugin", on_stage=lambda stage, _: stages.append(stage))
        plugin = mgr._plugins["corrupt_pil_plugin"]
        if phase in ("intact", "plugin_error"):
            assert not loaded and plugin.state == PluginState.ERROR
            assert not mgr.load("corrupt_pil_plugin", on_stage=lambda stage, _: stages.append(stage))
            assert reinstall_calls == [(False, None)] * 2
            assert stages.count("activation") == 2
            assert "unavailable driver" in plugin.error
            assert plugin.module is None and not plugin.sys_paths
            return
        assert reinstall_calls == [(False, None), (False, ["pillow"])]
        assert stages.count("import") == 2
        assert stages.count("activation") == (1 if phase == "import" else 2)
        assert "Failed to run on_unload" not in caplog.text
        if phase == "still_broken":
            assert not loaded and plugin.state == PluginState.ERROR
            assert "_version" in plugin.error
            assert plugin.module is None and not plugin.sys_paths
            assert "lfs_plugins.corrupt_pil_plugin" not in sys.modules
            assert "lfs_plugins.corrupt_pil_plugin.panel" not in sys.modules
            return
        assert loaded and plugin.state == PluginState.ACTIVE
        assert plugin.module is not None
        assert plugin.module.LOADED_VERSION == "12.0.0"
    finally:
        for mod_name in [m for m in list(sys.modules) if m == "fake_corrupt_pil" or m.startswith("fake_corrupt_pil.") or m.startswith("lfs_plugins.corrupt_pil_plugin")]:
            sys.modules.pop(mod_name, None)
        sp_str = str(site_packages)
        while sp_str in sys.path:
            sys.path.remove(sp_str)
        pp_str = str(plugin_path)
        while pp_str in sys.path:
            sys.path.remove(pp_str)
