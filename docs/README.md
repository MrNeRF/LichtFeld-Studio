# LichtFeld Studio Documentation (v0.5.5)

This repository is the **canonical source of truth** for LichtFeld Studio `v0.5.5` documentation, runnable snippets, pinned surface manifests, and Python type stubs. The public website ([lichtfeld.io/docs](https://lichtfeld.io/docs/)) syncs directly from this repository on release tags via `pnpm docs:sync`.

## Directory Layout

| Path | Purpose |
| --- | --- |
| `docs/site/` | Canonical Markdown documentation pages (13 pages across 4 sections: Getting Started, Core Workflows, Reference, Python & Plugins) |
| `docs/snippets/` | Single-source-of-truth runnable code snippets (`cli/`, `python/`, `plugins/`, `configs/`, `mcp/`, `shaders/`) and tiny test fixtures (`fixtures/`, <200 KiB total) |
| `docs/harness/v0.5.5/` | Strictly pinned `v0.5.5` (`b496983141`) manifests (`manifest-meta.json`, `cli-manifest.json`, `mcp-manifest.json`, `config-schemas.json`) and Python stubs (`stubs/lichtfeld/`, `stubs/lfs_plugins/`) |
| `docs/harness/scripts/` | `extract-v055-manifests.py` (reproducible extractor reading strictly from `git tag v0.5.5`) and `run-docs.py` (Tier 2 live GPU/CLI/plugin snippet runner) |
| `tests/python/test_docs_snippets.py` | Native `pytest` suite that validates manifests/stubs/fixtures (CPU-safe) and runs executable snippets against `LichtFeld-Studio` + `lichtfeld` (GPU-gated) |

## Executable Docs Contract

- **Backed snippets** live as real files in `docs/snippets/` and are transcluded into `docs/site/**/*.md` via fenced code block metadata:
  ````markdown
  ```python snippet="python/tensor_basics.py" exec="python" title="Create and inspect CUDA tensors"
  ```
  ````
  Snippet paths are always relative to the snippets root (never prefixed with `docs/snippets/` or `docs-snippets/`) so the exact same Markdown works in both `LichtFeld-Studio` and `lichtfeld-studio-web`.
- **Inline code fences** in executable languages (`bash`, `sh`, `shell`, `python`, `py`, `json`, `toml`, `glsl`, `xml`, `rml`, `css`, `rcss`) must explicitly declare either `snippet="..."` or `check="..."` (`cli`, `typecheck`, `syntax`, `mcp`, `config-*`, `plugin-toml`, `shader`, `rml`, `rcss`, or `none reason="..."`).
- **Strict `v0.5.5` purity**: Post-0.5.5 flags and symbols listed in `docs/harness/v0.5.5/manifest-meta.json` (`excluded_post_055`) are rejected by automated verification.

## Running Doc Verification & Snippet Tests

### 1. Native `pytest` suite (CPU or GPU)

```bash
# CPU-only checks (manifests, stubs, fixtures, snippet AST & purity):
build/vcpkg_installed/x64-linux/tools/python3/python3.12 -m pytest \
  tests/python/test_docs_snippets.py -m "not gpu" -v

# Full GPU + CLI + embedded-Python snippet execution:
build/vcpkg_installed/x64-linux/tools/python3/python3.12 -m pytest \
  tests/python/test_docs_snippets.py -v
```

When running from a git worktree whose build directory lives in the main checkout, point `LFS_BUILD_DIR` (or `LFS_BIN` + `LFS_PYTHON`) at the compiled build:

```bash
LFS_BUILD_DIR=/path/to/gaussian-splatting-cuda/build \
  /path/to/python3.12 -m pytest tests/python/test_docs_snippets.py -v
```

### 2. Tier 2 snippet runner directly

```bash
python3.12 docs/harness/scripts/run-docs.py \
  --snippets-dir docs/snippets \
  --docs-dir docs/site
```

All runs execute inside an isolated temporary `HOME`, `TMPDIR`, `LFS_ASSET_MANAGER_DIR`, `LFS_ASSET_MANAGER_ASSETS_DIR`, and `LFS_PLUGIN_DIR` and never write to `~/.lichtfeld`.

### 3. Re-extracting pinned `v0.5.5` manifests & stubs

```bash
python3.12 docs/harness/scripts/extract-v055-manifests.py \
  --lfs-repo . \
  --tag v0.5.5 \
  --out-dir docs/harness/v0.5.5
```

## Syncing to `lichtfeld-studio-web`

- **Automated on release**: Publishing a GitHub Release or pushing a `v*` tag triggers `.github/workflows/docs-publish-dispatch.yml`, which sends a `docs-release-published` `repository_dispatch` event to `MrNeRF/lichtfeld-studio-web`.
- **Manual / local sync** (from `lichtfeld-studio-web`):
  ```bash
  pnpm docs:sync --source /path/to/LichtFeld-Studio
  pnpm docs:verify
  pnpm docs:run
  ```

## Legacy In-Tree Guides

- Upstream Python/plugin reference archive: [docs/plugins/README.md](plugins/README.md)
- Legacy Docusaurus site source remains under `docs/docs/` and `docs/docusaurus.config.ts` (`pnpm install && pnpm build` inside `docs/`).
