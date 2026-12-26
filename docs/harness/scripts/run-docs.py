#!/usr/bin/env python3
"""Tier 2 Live Executable Docs Runner (`pnpm docs:run`).

Self-contained Python 3.12 stdlib-only runner (syncs 1:1 between
`LichtFeld-Studio/docs/harness/scripts/run-docs.py` and
`lichtfeld-studio-web/docs-harness/scripts/run-docs.py`).

Executes backed executable snippets from `docs-snippets/` (or `docs/snippets/`)
in a strictly isolated temporary workspace (`HOME`, `TMPDIR`, `XDG_*`,
`LFS_ASSET_MANAGER_DIR`, `LFS_ASSET_MANAGER_ASSETS_DIR`, `LFS_PLUGIN_DIR`)
so the user's `~/.lichtfeld` directory is NEVER touched.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

EXPECTED_VERSION = "0.5.5"

FENCE_OPEN_RE = re.compile(r"^[ \t]*(?:>[ \t]?)*(`{3,}|~{3,})([^\n]*)$")
ATTR_RE = re.compile(r'([a-zA-Z_][\w-]*)(?:=(?:"((?:[^"\\]|\\.)*)"|\'([^\']*)\'|([^\s"\']+)))?')


# =============================================================================
# Runtime & Path Discovery
# =============================================================================


def detect_repo_root() -> Path:
    """Resolve repo root whether running inside lichtfeld-studio-web or LichtFeld-Studio."""
    script_dir = Path(__file__).resolve().parent
    # Expected layout: <repo>/docs-harness/scripts/run-docs.py OR <repo>/docs/harness/scripts/run-docs.py
    if script_dir.parent.name == "docs-harness":
        return script_dir.parents[1]
    if script_dir.parent.name == "harness" and script_dir.parents[1].name == "docs":
        return script_dir.parents[2]
    return Path.cwd()


def default_snippets_dir(repo_root: Path) -> Path:
    for candidate in (repo_root / "docs-snippets", repo_root / "docs" / "snippets"):
        if candidate.is_dir():
            return candidate
    return repo_root / "docs-snippets"


def default_docs_dir(repo_root: Path) -> Path:
    for candidate in (repo_root / "src" / "content" / "docs", repo_root / "docs" / "site"):
        if candidate.is_dir():
            return candidate
    return repo_root / "src" / "content" / "docs"


def default_report_path(repo_root: Path) -> Path:
    if (repo_root / "docs-harness").is_dir():
        return repo_root / "docs-harness" / "reports" / "tier2-report.json"
    return repo_root / "docs" / "harness" / "reports" / "tier2-report.json"


def discover_lfs_root(repo_root: Path) -> Path | None:
    env_build = os.environ.get("LFS_BUILD_DIR")
    if env_build:
        p = Path(env_build).resolve()
        if p.name == "build":
            return p.parent
        return p

    candidates = [
        repo_root / ".." / "gaussian-splatting-cuda",
        repo_root,
    ]
    for cand in candidates:
        c = cand.resolve()
        if (c / "build" / "LichtFeld-Studio").is_file() or (c / "build" / "src" / "python").is_dir():
            return c
    return None


def discover_lfs_bin(repo_root: Path, lfs_root: Path | None) -> Path | None:
    env_bin = os.environ.get("LFS_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p.resolve()
        found = shutil.which(env_bin)
        if found:
            return Path(found).resolve()

    candidates: list[Path] = []
    if lfs_root:
        candidates.append(lfs_root / "build" / "LichtFeld-Studio")
    candidates.append((repo_root / ".." / "gaussian-splatting-cuda" / "build" / "LichtFeld-Studio").resolve())
    candidates.append((repo_root / "build" / "LichtFeld-Studio").resolve())

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    for name in ("LichtFeld-Studio", "lichtfeld-studio"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    return None


def discover_lfs_python(repo_root: Path, lfs_root: Path | None) -> Path:
    env_py = os.environ.get("LFS_PYTHON")
    if env_py:
        p = Path(env_py)
        if p.is_file():
            return p.resolve()
        found = shutil.which(env_py)
        if found:
            return Path(found).resolve()

    candidates: list[Path] = []
    if lfs_root:
        candidates.append(
            lfs_root / "build" / "vcpkg_installed" / "x64-linux" / "tools" / "python3" / "python3.12"
        )
    candidates.append(
        (repo_root / ".." / "gaussian-splatting-cuda" / "build" / "vcpkg_installed" / "x64-linux" / "tools" / "python3" / "python3.12").resolve()
    )
    candidates.append(Path.home() / ".local" / "bin" / "python3.12")

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    py312 = shutil.which("python3.12")
    if py312:
        return Path(py312).resolve()
    return Path(sys.executable).resolve()


def discover_pythonpath(repo_root: Path, lfs_root: Path | None, lfs_python: Path | None = None) -> str:
    entries: list[str] = []
    search_roots: list[Path] = []
    if lfs_root:
        search_roots.append(lfs_root)
    sibling = (repo_root / ".." / "gaussian-splatting-cuda").resolve()
    if sibling not in search_roots:
        search_roots.append(sibling)
    if repo_root not in search_roots:
        search_roots.append(repo_root)

    for root in search_roots:
        for sub in (root / "src" / "python", root / "build" / "src" / "python"):
            if sub.is_dir():
                s = str(sub.resolve())
                if s not in entries:
                    entries.append(s)

    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        for part in existing.split(os.pathsep):
            if part and part not in entries:
                entries.append(part)

    # Preserve read-only access to the host Python 3.12 user site-packages (e.g. numpy)
    # even when HOME has already been isolated by a parent test harness (e.g. pytest).
    home_candidates: list[Path] = [Path.home()]
    try:
        import pwd

        pw_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        if pw_home not in home_candidates:
            home_candidates.append(pw_home)
    except Exception:
        pass

    user_site_candidates = [
        h / ".local" / "lib" / "python3.12" / "site-packages" for h in home_candidates
    ]
    if lfs_python:
        # Also include sibling lib/python3.12/site-packages of the selected interpreter
        user_site_candidates.append(
            lfs_python.resolve().parents[1] / "lib" / "python3.12" / "site-packages"
        )
    for cand in user_site_candidates:
        if cand.is_dir():
            s = str(cand.resolve())
            if s not in entries:
                entries.append(s)

    return os.pathsep.join(entries)


def probe_gpu_name() -> str:
    if not shutil.which("nvidia-smi"):
        return "none (CPU-only)"
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return "unknown"


def probe_runtime_version(lfs_bin: Path | None, isolated_env: dict[str, str]) -> str:
    if not lfs_bin:
        return "binary-unavailable"
    try:
        proc = subprocess.run(
            [str(lfs_bin), "--version"],
            capture_output=True,
            text=True,
            env=isolated_env,
            timeout=15,
            check=False,
        )
        combined = f"{proc.stdout}\n{proc.stderr}"
        for line in combined.splitlines():
            s = line.strip()
            if s.startswith("LichtFeld Studio"):
                return s
        return combined.strip().splitlines()[-1] if combined.strip() else str(lfs_bin.name)
    except Exception as exc:
        return f"error: {exc}"


# =============================================================================
# Docs Metadata Cross-Check & Snippet Discovery
# =============================================================================


def parse_docs_snippet_modes(docs_dir: Path) -> dict[str, set[str]]:
    """Scan Markdown fences in docs_dir and map snippet relpath -> set of exec modes."""
    mapping: dict[str, set[str]] = {}
    if not docs_dir.is_dir():
        return mapping

    for md_path in sorted(docs_dir.rglob("*.md")):
        text = md_path.read_text(encoding="utf-8", errors="replace")
        in_fence = False
        fence_char = ""
        fence_len = 0
        for line in text.splitlines():
            if not in_fence:
                m = FENCE_OPEN_RE.match(line)
                if m:
                    marker, info = m.group(1), m.group(2).strip()
                    if marker[0] == "`" and "`" in info:
                        continue
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                    attrs: dict[str, str] = {}
                    for am in ATTR_RE.finditer(info):
                        k = am.group(1)
                        val = am.group(2) or am.group(3) or am.group(4) or ""
                        attrs[k] = val
                    snip = attrs.get("snippet")
                    mode = attrs.get("exec") or attrs.get("check")
                    if snip and mode:
                        mapping.setdefault(snip, set()).add(mode)
            else:
                stripped = re.sub(r"^[ \t]*(?:>[ \t]?)*", "", line).strip()
                if stripped and all(c == fence_char for c in stripped) and len(stripped) >= fence_len:
                    in_fence = False
    return mapping


def discover_tasks(snippets_dir: Path, docs_modes: dict[str, set[str]]) -> list[dict[str, Any]]:
    """Discover all executable Tier 2 tasks under snippets_dir."""
    tasks: list[dict[str, Any]] = []
    if not snippets_dir.is_dir():
        return tasks

    # 1. CLI shell scripts (cli/*.sh)
    cli_dir = snippets_dir / "cli"
    if cli_dir.is_dir():
        for sh_file in sorted(cli_dir.glob("*.sh")):
            rel = sh_file.relative_to(snippets_dir).as_posix()
            modes = docs_modes.get(rel, set())
            is_gpu_smoke = "cli-smoke-gpu" in modes or (
                not modes and ("smoke" in sh_file.stem.lower() or "train" in sh_file.stem.lower())
            )
            tasks.append(
                {
                    "id": rel,
                    "kind": "cli",
                    "mode": "cli-smoke-gpu" if is_gpu_smoke else "cli",
                    "path": sh_file,
                }
            )

    # 2. Python scripts (python/*.py)
    py_dir = snippets_dir / "python"
    if py_dir.is_dir():
        for py_file in sorted(py_dir.glob("*.py")):
            rel = py_file.relative_to(snippets_dir).as_posix()
            modes = docs_modes.get(rel, set())
            is_headless = "headless-python" in modes or (
                not modes and py_file.stem.startswith("headless")
            )
            tasks.append(
                {
                    "id": rel,
                    "kind": "python",
                    "mode": "headless-python" if is_headless else "python",
                    "path": py_file,
                }
            )

    # 3. Plugins (plugins/<name>/)
    plugins_dir = snippets_dir / "plugins"
    if plugins_dir.is_dir():
        for entry in sorted(plugins_dir.iterdir()):
            if entry.is_dir() and not entry.name.startswith((".", "__")):
                if (entry / "pyproject.toml").is_file() or (entry / "__init__.py").is_file():
                    rel = entry.relative_to(snippets_dir).as_posix()
                    tasks.append(
                        {
                            "id": rel,
                            "kind": "plugin",
                            "mode": "plugin",
                            "name": entry.name,
                            "path": entry,
                        }
                    )

    # 4. Runtime-verifiable configs (configs/training-*.json & configs/batch-manifest.json)
    configs_dir = snippets_dir / "configs"
    if configs_dir.is_dir():
        for cfg_file in sorted(configs_dir.glob("*.json")):
            rel = cfg_file.relative_to(snippets_dir).as_posix()
            modes = docs_modes.get(rel, set())
            if "config-opt" in modes or cfg_file.name.startswith("training-"):
                tasks.append(
                    {
                        "id": rel,
                        "kind": "config-opt",
                        "mode": "config-opt",
                        "path": cfg_file,
                    }
                )
            elif "config-batch" in modes or cfg_file.name == "batch-manifest.json":
                tasks.append(
                    {
                        "id": rel,
                        "kind": "config-batch",
                        "mode": "config-batch",
                        "path": cfg_file,
                    }
                )

    return tasks


# =============================================================================
# Isolated Execution Environment & Task Runners
# =============================================================================


def make_isolated_env(
    workspace: Path,
    task_out_dir: Path,
    snippets_dir: Path,
    lfs_bin: Path | None,
    pythonpath: str,
) -> dict[str, str]:
    home_dir = workspace / "home"
    tmp_dir = workspace / "tmp"
    xdg_config = workspace / "xdg-config"
    xdg_data = workspace / "xdg-data"
    xdg_cache = workspace / "xdg-cache"
    asset_dir = workspace / "asset-manager"
    asset_assets_dir = asset_dir / "assets"
    plugin_dir = home_dir / ".lichtfeld" / "plugins"

    for d in (
        home_dir,
        tmp_dir,
        xdg_config,
        xdg_data,
        xdg_cache,
        asset_dir,
        asset_assets_dir,
        plugin_dir,
        task_out_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "HOME": str(home_dir),
            "TMPDIR": str(tmp_dir),
            "XDG_CONFIG_HOME": str(xdg_config),
            "XDG_DATA_HOME": str(xdg_data),
            "XDG_CACHE_HOME": str(xdg_cache),
            "LFS_ASSET_MANAGER_DIR": str(asset_dir),
            "LFS_ASSET_MANAGER_ASSETS_DIR": str(asset_assets_dir),
            "LFS_PLUGIN_DIR": str(plugin_dir),
            "LFS_FIXTURES": str((snippets_dir / "fixtures").resolve()),
            "LFS_OUT_DIR": str(task_out_dir.resolve()),
            "PYTHONUSERBASE": str((home_dir / ".local").resolve()),
        }
    )
    if lfs_bin:
        env["LFS_BIN"] = str(lfs_bin)
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    return env


def truncate_output(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def run_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    timeout: int,
) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return 124, out, f"{err}\nTimed out after {timeout}s".strip()


def execute_task(
    task: dict[str, Any],
    *,
    workspace: Path,
    snippets_dir: Path,
    lfs_bin: Path | None,
    lfs_python: Path,
    pythonpath: str,
    no_gpu_smoke: bool,
    timeout: int,
) -> dict[str, Any]:
    task_id = task["id"]
    kind = task["kind"]
    mode = task["mode"]
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id)
    task_workspace = workspace / f"task_{safe_name}"
    task_out_dir = task_workspace / "out"
    env = make_isolated_env(task_workspace, task_out_dir, snippets_dir, lfs_bin, pythonpath)

    started = time.monotonic()

    def finish(
        status: str,
        *,
        command: str = "",
        exit_code: int = 0,
        stdout: str = "",
        stderr: str = "",
        reason: str = "",
    ) -> dict[str, Any]:
        duration_ms = int((time.monotonic() - started) * 1000)
        return {
            "id": task_id,
            "kind": kind,
            "mode": mode,
            "status": status,
            "durationMs": duration_ms,
            "command": command,
            "exitCode": exit_code,
            "stdout": truncate_output(stdout),
            "stderr": truncate_output(stderr),
            "reason": reason,
        }

    # --- CLI ---
    if kind == "cli":
        if mode == "cli-smoke-gpu" and no_gpu_smoke:
            return finish("skipped", reason="--no-gpu-smoke specified")
        if not lfs_bin:
            return finish("skipped", reason="LichtFeld-Studio binary not found")
        cmd = ["bash", str(task["path"].resolve())]
        rc, out, err = run_subprocess(
            cmd,
            env=env,
            cwd=task_workspace,
            timeout=max(timeout, 180) if mode == "cli-smoke-gpu" else timeout,
        )
        return finish(
            "pass" if rc == 0 else "fail",
            command=" ".join(cmd),
            exit_code=rc,
            stdout=out,
            stderr=err,
            reason="" if rc == 0 else f"CLI script exited with code {rc}",
        )

    # --- Python ---
    if kind == "python":
        py_path = task["path"].resolve()
        if mode == "headless-python":
            if not lfs_bin:
                return finish("skipped", reason="LichtFeld-Studio binary not found")
            cmd = [str(lfs_bin), "--headless", "--python-script", str(py_path)]
            rc, out, err = run_subprocess(cmd, env=env, cwd=task_workspace, timeout=timeout)
            return finish(
                "pass" if rc == 0 else "fail",
                command=" ".join(cmd),
                exit_code=rc,
                stdout=out,
                stderr=err,
                reason="" if rc == 0 else f"Headless Python script exited with code {rc}",
            )

        if not pythonpath:
            return finish("skipped", reason="PYTHONPATH for lichtfeld module not found")
        cmd = [str(lfs_python), str(py_path)]
        rc, out, err = run_subprocess(cmd, env=env, cwd=task_workspace, timeout=timeout)
        return finish(
            "pass" if rc == 0 else "fail",
            command=" ".join(cmd),
            exit_code=rc,
            stdout=out,
            stderr=err,
            reason="" if rc == 0 else f"Python snippet exited with code {rc}",
        )

    # --- Plugin ---
    if kind == "plugin":
        plugin_src: Path = task["path"].resolve()
        plugin_name: str = task["name"]
        plugin_dest = Path(env["LFS_PLUGIN_DIR"]) / plugin_name
        shutil.copytree(plugin_src, plugin_dest, dirs_exist_ok=True)

        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        cmds: list[str] = []

        # 1) Run `$LFS_BIN plugin check <name>` if binary available
        if lfs_bin:
            check_cmd = [str(lfs_bin), "plugin", "check", plugin_name]
            cmds.append(" ".join(check_cmd))
            rc, out, err = run_subprocess(check_cmd, env=env, cwd=task_workspace, timeout=timeout)
            stdout_parts.append(out)
            stderr_parts.append(err)
            if rc != 0:
                return finish(
                    "fail",
                    command=" && ".join(cmds),
                    exit_code=rc,
                    stdout="\n".join(stdout_parts),
                    stderr="\n".join(stderr_parts),
                    reason=f"plugin check failed with exit code {rc}",
                )

        # 2) Load plugin module in Python 3.12 exactly as lfs_plugins.manager does
        #    and assert on_load / on_unload callables are exported.
        if pythonpath:
            py_probe = """
import importlib.machinery, importlib.util, pathlib, sys, types

plugin_dir = pathlib.Path(sys.argv[1]).resolve()
plugin_name = sys.argv[2]
safe_pkg = "lfs_doc_plugins." + plugin_name.replace("-", "_")

parent = types.ModuleType("lfs_doc_plugins")
parent.__path__ = [str(plugin_dir.parent)]
sys.modules["lfs_doc_plugins"] = parent

init_file = plugin_dir / "__init__.py"
loader = importlib.machinery.SourceFileLoader(safe_pkg, str(init_file))
spec = importlib.util.spec_from_file_location(
    safe_pkg, init_file, loader=loader, submodule_search_locations=[str(plugin_dir)]
)
mod = importlib.util.module_from_spec(spec)
mod.__package__ = safe_pkg
mod.__path__ = [str(plugin_dir)]
sys.modules[safe_pkg] = mod
loader.exec_module(mod)

assert callable(getattr(mod, "on_load", None)), "Plugin missing callable on_load()"
assert callable(getattr(mod, "on_unload", None)), "Plugin missing callable on_unload()"
print(f"PLUGIN_IMPORT_OK {plugin_name}")
"""
            py_cmd = [str(lfs_python), "-c", py_probe, str(plugin_dest), plugin_name]
            cmds.append(f"{lfs_python.name} <plugin-import-check:{plugin_name}>")
            rc, out, err = run_subprocess(py_cmd, env=env, cwd=task_workspace, timeout=timeout)
            stdout_parts.append(out)
            stderr_parts.append(err)
            if rc != 0:
                return finish(
                    "fail",
                    command=" && ".join(cmds),
                    exit_code=rc,
                    stdout="\n".join(stdout_parts),
                    stderr="\n".join(stderr_parts),
                    reason=f"Plugin Python import/hooks check failed with exit code {rc}",
                )
        elif not lfs_bin:
            return finish("skipped", reason="Neither LichtFeld-Studio binary nor PYTHONPATH available")

        return finish(
            "pass",
            command=" && ".join(cmds),
            exit_code=0,
            stdout="\n".join(stdout_parts),
            stderr="\n".join(stderr_parts),
        )

    # --- Optimization config JSON ---
    if kind == "config-opt":
        cfg_path = task["path"].resolve()
        if not lfs_bin:
            return finish("skipped", reason="LichtFeld-Studio binary not found")
        noop_py = task_workspace / "noop_config_check.py"
        noop_py.write_text('print("CONFIG_LOAD_OK")\n', encoding="utf-8")
        cmd = [str(lfs_bin), "--headless", "--config", str(cfg_path), "--python-script", str(noop_py)]
        rc, out, err = run_subprocess(cmd, env=env, cwd=task_workspace, timeout=timeout)
        return finish(
            "pass" if rc == 0 else "fail",
            command=" ".join(cmd),
            exit_code=rc,
            stdout=out,
            stderr=err,
            reason="" if rc == 0 else f"--config rejected optimization config (exit {rc})",
        )

    # --- Batch manifest JSON ---
    if kind == "config-batch":
        manifest_path = task["path"].resolve()
        if not lfs_bin:
            return finish("skipped", reason="LichtFeld-Studio binary not found")
        # Rewrite relative dataset/config paths inside a temp copy if needed so
        # fixtures resolve cleanly from the isolated workspace.
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fixtures_dir = (snippets_dir / "fixtures").resolve()
        configs_dir = (snippets_dir / "configs").resolve()

        def resolve_job_paths(job: dict[str, Any]) -> None:
            ds = job.get("dataset")
            if isinstance(ds, str) and not os.path.isabs(ds):
                for base in (snippets_dir, snippets_dir.parent, manifest_path.parent):
                    cand = (base / ds).resolve()
                    if cand.exists():
                        job["dataset"] = str(cand)
                        break
                else:
                    # Fallback to mini-dataset fixture if doc uses an illustrative relative path
                    mini_ds = fixtures_dir / "mini-dataset"
                    if mini_ds.is_dir():
                        job["dataset"] = str(mini_ds)
            cfg = job.get("config")
            if isinstance(cfg, str) and not os.path.isabs(cfg):
                for base in (snippets_dir, configs_dir, snippets_dir.parent, manifest_path.parent):
                    cand = (base / cfg).resolve()
                    if cand.is_file():
                        job["config"] = str(cand)
                        break
            if "output" in job and isinstance(job["output"], str) and not os.path.isabs(job["output"]):
                job["output"] = str(task_out_dir / job["output"])

        if isinstance(raw_manifest, list):
            for j in raw_manifest:
                if isinstance(j, dict):
                    resolve_job_paths(j)
        elif isinstance(raw_manifest, dict):
            if isinstance(raw_manifest.get("output_dir"), str) and not os.path.isabs(raw_manifest["output_dir"]):
                raw_manifest["output_dir"] = str(task_out_dir / raw_manifest["output_dir"])
            if isinstance(raw_manifest.get("jobs"), list):
                for j in raw_manifest["jobs"]:
                    if isinstance(j, dict):
                        resolve_job_paths(j)

        tmp_manifest = task_workspace / "batch-manifest.resolved.json"
        tmp_manifest.write_text(json.dumps(raw_manifest, indent=2), encoding="utf-8")

        cmd = [str(lfs_bin), "batch-train", "--manifest", str(tmp_manifest), "--dry-run"]
        rc, out, err = run_subprocess(cmd, env=env, cwd=task_workspace, timeout=timeout)
        return finish(
            "pass" if rc == 0 else "fail",
            command=" ".join(cmd),
            exit_code=rc,
            stdout=out,
            stderr=err,
            reason="" if rc == 0 else f"batch-train --dry-run exited with code {rc}",
        )

    return finish("skipped", reason=f"Unhandled task kind: {kind}")


# =============================================================================
# CLI Main
# =============================================================================


def update_verification_status(status_path: Path, tier2_block: dict[str, Any]) -> None:
    existing: dict[str, Any] = {}
    if status_path.is_file():
        try:
            existing = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    updated = {
        "version": existing.get("version", EXPECTED_VERSION),
        "tier1": existing.get(
            "tier1",
            {
                "status": "pending",
                "checkedAt": None,
                "pages": 0,
                "backedSnippets": 0,
                "inlineValidated": 0,
                "nonRunnable": 0,
                "linksChecked": 0,
                "errors": 0,
            },
        ),
        "tier2": tier2_block,
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    repo_root = detect_repo_root()
    parser = argparse.ArgumentParser(
        description="Tier 2 live executable documentation snippet runner for LichtFeld Studio v0.5.5"
    )
    parser.add_argument("--snippets-dir", type=Path, default=default_snippets_dir(repo_root))
    parser.add_argument("--docs-dir", type=Path, default=default_docs_dir(repo_root))
    parser.add_argument("--only", type=str, default="", help="Substring filter on snippet ID")
    parser.add_argument("--no-gpu-smoke", action="store_true", help="Skip cli-smoke-gpu snippets")
    parser.add_argument("--timeout", type=int, default=120, help="Per-snippet timeout in seconds")
    parser.add_argument(
        "--report",
        type=Path,
        default=default_report_path(repo_root),
        help="Path to write tier2-report.json",
    )
    parser.add_argument(
        "--write-status",
        nargs="?",
        const=str(repo_root / "src" / "data" / "docs-verification.json"),
        default=None,
        help="Update tier2 block in docs-verification.json (preserving tier1)",
    )
    parser.add_argument("--list", action="store_true", help="List discovered runnable snippets and exit")
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "--":
        raw_argv = raw_argv[1:]
    args = parser.parse_args(raw_argv)

    snippets_dir = args.snippets_dir.resolve()
    docs_dir = args.docs_dir.resolve()
    docs_modes = parse_docs_snippet_modes(docs_dir)
    tasks = discover_tasks(snippets_dir, docs_modes)

    if args.only:
        needle = args.only.lower()
        tasks = [t for t in tasks if needle in t["id"].lower()]

    if args.list:
        for t in tasks:
            print(f"{t['id']}\t{t['kind']}\t{t['mode']}")
        return 0

    lfs_root = discover_lfs_root(repo_root)
    lfs_bin = discover_lfs_bin(repo_root, lfs_root)
    lfs_python = discover_lfs_python(repo_root, lfs_root)
    pythonpath = discover_pythonpath(repo_root, lfs_root, lfs_python)
    gpu_name = probe_gpu_name()

    t0 = time.monotonic()
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="lfs-docs-run-") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        probe_env = make_isolated_env(
            tmp_root / "probe", tmp_root / "probe" / "out", snippets_dir, lfs_bin, pythonpath
        )
        runtime_version = probe_runtime_version(lfs_bin, probe_env)

        for task in tasks:
            res = execute_task(
                task,
                workspace=tmp_root,
                snippets_dir=snippets_dir,
                lfs_bin=lfs_bin,
                lfs_python=lfs_python,
                pythonpath=pythonpath,
                no_gpu_smoke=args.no_gpu_smoke,
                timeout=args.timeout,
            )
            results.append(res)
            if not args.json:
                tag = res["status"].upper()
                detail = f" ({res['reason']})" if res["reason"] else ""
                print(f"[docs:run] {tag:7s} {res['id']} [{res['mode']}] {res['durationMs']}ms{detail}")
                if res["status"] == "fail":
                    if res["stderr"]:
                        print(f"  stderr: {res['stderr'][:600]}")
                    elif res["stdout"]:
                        print(f"  stdout: {res['stdout'][:600]}")

    total_ms = int((time.monotonic() - t0) * 1000)
    passed = sum(1 for r in results if r["status"] == "pass")
    failed = sum(1 for r in results if r["status"] == "fail")
    skipped = sum(1 for r in results if r["status"] == "skipped")
    checked_at = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    overall_status = "fail" if failed > 0 else ("pass" if passed > 0 else "pending")

    report = {
        "version": EXPECTED_VERSION,
        "status": overall_status,
        "checkedAt": checked_at,
        "runtime": runtime_version,
        "gpu": gpu_name,
        "lfsBin": str(lfs_bin) if lfs_bin else None,
        "pythonBin": str(lfs_python),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "durationMs": total_ms,
        "results": results,
    }

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.write_status:
        tier2_block = {
            "status": overall_status,
            "checkedAt": checked_at,
            "runtime": runtime_version,
            "gpu": gpu_name,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "durationMs": total_ms,
        }
        update_verification_status(Path(args.write_status).resolve(), tier2_block)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[docs:run] Summary: status={overall_status} passed={passed} failed={failed} "
            f"skipped={skipped} durationMs={total_ms} gpu={gpu_name!r} runtime={runtime_version!r}"
        )

    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
