# CUDA SIFT provenance

LichtFeld Studio's GPU SIFT extraction and matching pipeline consists of:

- `external/popsift`: LichtFeld-modified PopSift core, including device-input,
  deterministic orientation, RootSIFT, capacity, and exception handling fixes.
- `cuda/sift_preprocess.*`: Tensor grayscale and Lanczos preprocessing.
- `cuda/sift_match.*`: quantized RootSIFT Tensor-Core matching with ratio and mutual checks.

PopSift retains its MPL-2.0 notices and `COPYING.md`. LichtFeld preprocessing
and matching retain GPL-3.0-or-later notices. No OpenCV dependency is required.
