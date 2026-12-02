# PopSift provenance

- Upstream: `https://github.com/alicevision/popsift`
- Release: `v0.10.0`
- Commit: `034a3398840d5a92ef2025be664d4442509c115a`
- License: Mozilla Public License 2.0 (`COPYING.md`)
- Imported: 2026-07-12

Only the core library under upstream `src/popsift/` is vendored. Examples,
documentation build machinery, installation rules, and test datasets are not
part of the product dependency. Trailing whitespace and redundant blank lines
at end of file were normalized mechanically during import.

LichtFeld changes are deliberately narrow and remain in the vendored files:

- device-resident image input for the guarded GPU atlas path, including a
  caller-owned readiness event and direct pitched-texture binding without an
  intermediate device-to-device atlas copy;
- stream-scoped completion barriers for extraction stages so PopSift does not
  serialize unrelated nvJPEG and atlas-preparation streams;
- split integer/subpixel localization coordinates through orientation and the
  active descriptor path, preventing large atlas origins from discarding
  fractional precision;
- detector overflow reporting so capacity loss is never silent;
- an explicit detector-capacity setter used by batched extraction;
- fixed-order orientation-histogram reduction instead of floating-point
  atomics, making descriptor generation repeatable across runs;
- COLMAP-compatible RootSIFT normalization, including conventional SIFT L2
  normalization and 0.2 component clipping before the L1-root transform;
- exclude padding warps before in-place descriptor normalization, preventing
  concurrent repeated normalization of the last descriptor in a partial block;
- requested orientation-count propagation, avoiding discarded descriptor
  work and sizing descriptor storage to its hard upper bound;
- worker-thread exception propagation to the caller instead of terminating
  the process on a recoverable CUDA or allocation error;
- discrete octave/level metadata in downloaded features for deterministic,
  COLMAP-style scale-level clamping.


2026-09-10 descriptor transfer update: reuse the pyramid's existing pinned
host descriptor buffer for D2H, then copy completed descriptors into the final
FeaturesHost allocation. Feature descriptor pointers still address that final
allocation. This removes per-extraction host registration/unregistration while
preserving bit-identical canonical SIFT features and reducing host transfer
overhead.
