# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Native pytest suite for LichtFeld Studio v0.5.5 executable documentation."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = REPO_ROOT / "docs"
SITE_DIR = DOCS_ROOT / "site"
SNIPPETS_DIR = DOCS_ROOT / "snippets"
FIXTURES_DIR = SNIPPETS_DIR / "fixtures"
HARNESS_DIR = DOCS_ROOT / "harness"
V055_DIR = HARNESS_DIR / "v0.5.5"
STUBS_DIR = V055_DIR / "stubs"
RUN_DOCS_SCRIPT = HARNESS_DIR / "scripts" / "run-docs.py"

EXPECTED_VERSION = "0.5.5"
EXPECTED_TAG = "v0.5.5"
EXPECTED_COMMIT = "b496983141dc5beb77ebf3143259c94273f949df"


def _resolve_build_dir() -> Path | None:
    """Locate a compiled LichtFeld-Studio build directory (supports git worktrees)."""
    candidates: list[Path] = []
    for env_key in ("LFS_TEST_BUILD_DIR", "LFS_BUILD_DIR"):
        raw = os.environ.get(env_key)
        if raw:
            candidates.append(Path(raw))
    candidates.append(REPO_ROOT / "build")
    # Support sibling main checkout when running inside a git worktree
    candidates.append(REPO_ROOT.parent / "gaussian-splatting-cuda" / "build")
    for cand in candidates:
        if cand.is_dir() and (cand / "LichtFeld-Studio").exists():
            return cand
    return None


def _resolve_lfs_binary() -> Path | None:
    env_bin = os.environ.get("LFS_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    build_dir = _resolve_build_dir()
    if build_dir is not None:
        candidate = build_dir / "LichtFeld-Studio"
        if candidate.is_file():
            return candidate
    found = shutil.which("LichtFeld-Studio")
    return Path(found) if found else None


def _has_cuda_device() -> bool:
    if os.environ.get("LFS_DOCS_NO_GPU") == "1":
        return False
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False
    proc = subprocess.run(
        [nvidia_smi, "-L"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "GPU " in proc.stdout


def _discover_runnable_snippets() -> list[str]:
    """Return relative paths under docs/snippets/ for runnable files/plugins."""
    if not SNIPPETS_DIR.is_dir():
        return []
    found: list[str] = []
    for subdir, pattern in (
        ("cli", "*.sh"),
        ("python", "*.py"),
        ("configs", "*.json"),
    ):
        base = SNIPPETS_DIR / subdir
        if base.is_dir():
            for path in sorted(base.rglob(pattern)):
                found.append(path.relative_to(SNIPPETS_DIR).as_posix())
    plugins_dir = SNIPPETS_DIR / "plugins"
    if plugins_dir.is_dir():
        for entry in sorted(plugins_dir.iterdir()):
            if entry.is_dir() and (entry / "pyproject.toml").is_file():
                found.append(entry.relative_to(SNIPPETS_DIR).as_posix())
    return found


def _isolated_env(tmp_path: Path, build_dir: Path | None, lfs_bin: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    home_dir = tmp_path / "home"
    tmp_dir = tmp_path / "tmp"
    asset_lib = tmp_path / "asset_library"
    assets_dir = tmp_path / "assets"
    plugin_dir = home_dir / ".lichtfeld" / "plugins"
    for d in (home_dir, tmp_dir, asset_lib, assets_dir, plugin_dir):
        d.mkdir(parents=True, exist_ok=True)

    env["HOME"] = str(home_dir)
    env["TMPDIR"] = str(tmp_dir)
    env["LFS_ASSET_MANAGER_DIR"] = str(asset_lib)
    env["LFS_ASSET_MANAGER_ASSETS_DIR"] = str(assets_dir)
    env["LFS_PLUGIN_DIR"] = str(plugin_dir)
    if lfs_bin is not None:
        env["LFS_BIN"] = str(lfs_bin)
    env.setdefault("LFS_PYTHON", sys.executable)
    if build_dir is not None:
        py_build = build_dir / "src" / "python"
        py_src = REPO_ROOT / "src" / "python"
        parts = [str(p) for p in (py_src, py_build) if p.is_dir()]
        if env.get("PYTHONPATH"):
            parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


# ---------------------------------------------------------------------------
# CPU-safe structural, purity, stub, and fixture checks (always run in CI)
# ---------------------------------------------------------------------------


def test_v055_manifest_meta_and_purity() -> None:
    meta_path = V055_DIR / "manifest-meta.json"
    assert meta_path.is_file(), f"Missing {meta_path}"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["version"] == EXPECTED_VERSION
    assert meta["tag"] == EXPECTED_TAG
    assert meta["commit"] == EXPECTED_COMMIT

    cli = json.loads((V055_DIR / "cli-manifest.json").read_text(encoding="utf-8"))
    mcp = json.loads((V055_DIR / "mcp-manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads((V055_DIR / "config-schemas.json").read_text(encoding="utf-8"))

    assert len(cli["top_level_flags"]) == meta["counts"]["cli_top_level_flags"]
    assert len(cli["subcommands"]) == 10
    assert mcp["tool_count"] == meta["counts"]["mcp_tools"]
    assert mcp["resource_count"] == meta["counts"]["mcp_resources"]
    assert cfg["optimization_config"]["key_count"] == meta["counts"]["optimization_config_keys"]

    forbidden = [
        *meta["excluded_post_055"]["cli_flags"],
        *meta["excluded_post_055"]["python_symbols"],
        *meta["excluded_post_055"]["config_keys"],
    ]
    for artifact in ("cli-manifest.json", "mcp-manifest.json", "config-schemas.json"):
        text = (V055_DIR / artifact).read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden post-0.5.5 token {token!r} leaked into {artifact}"


def test_v055_python_stubs_parse_and_pure() -> None:
    meta = json.loads((V055_DIR / "manifest-meta.json").read_text(encoding="utf-8"))
    forbidden_syms = meta["excluded_post_055"]["python_symbols"]

    pyi_files = sorted(STUBS_DIR.rglob("*.pyi"))
    assert len(pyi_files) >= 180, f"Expected >= 180 .pyi stubs, found {len(pyi_files)}"
    for pyi in pyi_files:
        src = pyi.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pyi))
        for sym in forbidden_syms:
            assert sym not in src, f"Post-0.5.5 symbol {sym!r} leaked into stub {pyi}"


def test_docs_fixtures_present_and_compact() -> None:
    required = [
        FIXTURES_DIR / "mini.ply",
        FIXTURES_DIR / "mini.obj",
        FIXTURES_DIR / "mini.licht",
        FIXTURES_DIR / "mini-dataset" / "sparse" / "0" / "cameras.txt",
        FIXTURES_DIR / "mini-dataset" / "sparse" / "0" / "images.txt",
        FIXTURES_DIR / "mini-dataset" / "sparse" / "0" / "points3D.txt",
        FIXTURES_DIR / "mini-dataset" / "images" / "00.jpg",
    ]
    for path in required:
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty fixture: {path}"

    total_bytes = sum(p.stat().st_size for p in FIXTURES_DIR.rglob("*") if p.is_file())
    assert total_bytes < 200 * 1024, f"Fixtures exceed 200 KiB budget ({total_bytes} bytes)"


def test_python_snippets_parse_cleanly() -> None:
    meta = json.loads((V055_DIR / "manifest-meta.json").read_text(encoding="utf-8"))
    forbidden_syms = meta["excluded_post_055"]["python_symbols"]
    py_snippets = sorted(
        p for p in SNIPPETS_DIR.rglob("*.py") if "fixtures" not in p.parts
    )
    for py_file in py_snippets:
        src = py_file.read_text(encoding="utf-8")
        ast.parse(src, filename=str(py_file))
        for sym in forbidden_syms:
            assert sym not in src, f"Post-0.5.5 symbol {sym!r} found in snippet {py_file}"


# ---------------------------------------------------------------------------
# Tier 2 live execution tests via docs/harness/scripts/run-docs.py (GPU-gated)
# ---------------------------------------------------------------------------


_RUNNABLE_SNIPPETS = _discover_runnable_snippets()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "snippet_rel",
    _RUNNABLE_SNIPPETS if _RUNNABLE_SNIPPETS else [pytest.param("", marks=pytest.mark.skip(reason="No runnable snippets populated yet under docs/snippets/"))],
)
def test_docs_snippet_live_execution(snippet_rel: str, tmp_path: Path) -> None:
    if not RUN_DOCS_SCRIPT.is_file():
        pytest.skip(f"Tier 2 runner not yet synced at {RUN_DOCS_SCRIPT}")

    lfs_bin = _resolve_lfs_binary()
    if lfs_bin is None:
        pytest.skip("LichtFeld-Studio binary not available (set LFS_BIN or LFS_BUILD_DIR)")
    if not _has_cuda_device():
        pytest.skip("No CUDA GPU available for live snippet execution")

    build_dir = _resolve_build_dir()
    env = _isolated_env(tmp_path, build_dir, lfs_bin)
    report_path = tmp_path / "tier2-snippet-report.json"

    cmd = [
        env["LFS_PYTHON"],
        str(RUN_DOCS_SCRIPT),
        "--snippets-dir",
        str(SNIPPETS_DIR),
        "--docs-dir",
        str(SITE_DIR),
        "--only",
        snippet_rel,
        "--report",
        str(report_path),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"Live doc snippet failed: {snippet_rel}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
