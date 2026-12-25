#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reject tensor implementation details in backend-neutral source.

New-backend checklist:
* Register the backend in kGpuBackends and implement every GpuBackendOps entry.
* Implement allocation, copies, synchronization, memory accounting and services.
* Provide the expression emitter and launcher, including dtype and bounds rules.
* Supply the SPIR-V/PTX-style code-generation hook and cache identity.
* Run the tensor contract, parity and application suites with that backend selected.

Private tensor includes and symbols are forbidden throughout consumers. Native
GPU APIs and backend branches are checked in the viewer and trainer. Trainer
exceptions are path rules for native ops implementations, kernels and rasterizers.
The header-only tensor implementation lives in src/core/include/core/detail and
may be included only from core/tensor.hpp. Headers under src/core/tensor are
private: they compile only where LFS_TENSOR_PRIVATE_ACCESS is set (lfs_core, the
trainer seam, and tensor tests). This is a lexical source gate, not C++ data-flow analysis.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cuh", ".cu", ".m", ".mm"}
# Native API rules apply to the viewer, trainer and their tensor consumers.
VIEWER_ROOTS = (
    "src/visualizer/", "src/app/", "src/python/", "src/mcp/",
    "src/io/formats/", "src/io/project/", "src/rendering/", "src/slam/",
)
TRAINER_ROOTS = ("src/training/",)
TRAINER_CUDA_ROOTS = (
    "src/training/kernels/", "src/training/rasterization/fastgs/",
    "src/training/rasterization/gsplat/",
)
# Backend implementation declarations follow the same boundary as their definitions.
TRAINER_CUDA_FILE = re.compile(
    r'src/training/(?:ops/[^/]+_cuda\.cpp|'
    r'include/lfs/training/ops/[^/]+_cuda\.hpp|'
    r'ops/[^/]+_vulkan\.cpp|'
    r'include/lfs/training/ops/[^/]+_vulkan\.hpp|'
    r'ops/[^/]+_hip\.cpp|'
    r'include/lfs/training/ops/[^/]+_hip\.hpp|'
    r'vulkan/.*|'
    r'rasterization/[^/]+_cuda\.(?:cpp|hpp)|perf_bench_cuda\.cpp)$')
# Neutral trainer sources dispatch through the ops table. Kernel and CUDA
# headers stay on the implementation side of that boundary.
TRAINER_KERNEL_INCLUDE = re.compile(
    r'(?:^|/)kernels/|_(?:cuda|hip)\.hpp$|^(?:cuda(?:_runtime(?:_api)?)?\.h)$')
CUDA_IMPLEMENTATION_ROOTS = ("src/rendering/rasterizer/cuda/", "src/slam/cuda/")
# File-specific native interoperability and backend selection seams.
SEAMS = {
    "src/app/main.cpp": "Process startup selects and initializes the execution backend.",
    "src/app/application.cpp": "Application startup coordinates the viewer and CUDA trainer devices.",
    "src/app/ptx_worker.cpp": "The kernel cache worker compiles CUDA modules through the CUDA driver; only CUDA builds compile it.",
    "src/python/lfs/py_tensor.cpp": "DLPack exposes CUDA device and stream interoperability.",
    "src/visualizer/rendering/vksplat_viewport_renderer.cpp": "Viewport interop connects Vulkan rendering to the CUDA trainer.",
    "src/visualizer/rendering/vksplat_viewport_renderer.hpp": "Viewport interop owns the CUDA trainer handshake handles.",
    "src/visualizer/gui/gpu_memory_query.cpp": "Device telemetry queries native GPU identity and memory.",
    "src/visualizer/gui/assisted_masking.cpp": "SAM2.1 runs on CUDA streams; builds without CUDA compile assisted_masking_unsupported.cpp.",
    "src/rendering/raster_rendering_engine.cpp": "Raster engine dispatches the native CUDA point-cloud renderer.",
    "src/visualizer/project/project_lifecycle.cpp": "Project loading binds the CUDA trainer thread to its device.",
    "src/visualizer/gui/gui_manager.cpp": "The GUI reports failure of the selected CUDA runtime.",
    "src/visualizer/preferences.cpp": "Preferences select a backend before tensor initialization.",
    "src/visualizer/gpu_preferences_state.hpp": "Preference policy compares requested and active backend/device identities without dispatching tensor operations.",
    "src/visualizer/window/vulkan_context.cpp": "Native Vulkan device selection negotiates physical GPU compatibility with the selected CUDA device.",
    "src/visualizer/window/vulkan_graphics_context.cpp": "The Vulkan presenter adopts a compatible tensor device or retains an independent device for staged transfers.",
    "src/visualizer/window/metal_graphics_context.mm": "The platform presenter owns the final Metal image tensor and selects Metal allocation explicitly.",
    # lfs_slam_gpu: only CUDA builds compile these; others compile slam_gpu_unsupported.cpp.
    "src/slam/depth.cpp": "Depth inference waits on its CUDA stream and recognizes fatal CUDA errors.",
    "src/slam/depth.hpp": "The scale fit takes float2 pairs, the type of the CUDA depth kernels.",
    "src/slam/gpu_service.cpp": "The SLAM GPU service owns the CUDA streams of feature extraction and matching.",
    "src/slam/operator_mask.cpp": "SAM2.1 operator masks run on a CUDA stream.",
    "src/slam/session.cpp": "The capture session creates the CUDA streams its GPU workers share.",
    "src/slam/sift_matcher.cpp": "The SIFT matcher is built for the current CUDA device.",
    "src/slam/video.cpp": "Hardware decoding delivers its frames on a CUDA stream.",
    # lfs_slam_core: CUDA shortcuts behind LFS_HAS_CUDA, with a CPU path in every build.
    "src/slam/capture_source.cpp": "Mask tracking runs on its own CUDA stream; other builds use the default queue.",
    "src/slam/colmap_export.cpp": "Sharpness of a CUDA frame is measured on the device, of any other frame on the CPU.",
    "src/slam/lidar/colorized_cloud.cpp": "The coloured cloud grows in CUDA memory when there is a device, else in host memory.",
}
# Exact private-interface exceptions pending ownership changes in other lanes.
PRIVATE_SEAMS = {
    "src/core/cuda/memory_arena.cu": {
        ("private-header", "core/tensor/backend/cuda/runtime/memory_pool.hpp"):
            "The CUDA rasterizer arena trims the live CUDA pool before releasing its cache.",
    },
    "src/core/memory_pressure.cpp": {
        ("private-header", "core/tensor/backend/cuda/runtime/memory_pool.hpp"):
            "Core-owned CUDA pressure client and allocator use the CUDA pool.",
    },
    "src/core/cuda/diagnostics_compile_check.cpp": {
        ("*", "*"): "Compile-only probe checks the private tensor/CUDA contract.",
    },
    "src/core/cuda/diagnostics_compile_check.cu": {
        ("*", "*"): "Compile-only probe checks the private tensor/CUDA contract.",
    },
    "src/core/collision_voxelization_metal.mm": {
        ("private-header", "tensor/backend/metal/metal_context.hpp"):
            "The Metal collision voxelizer encodes its own passes on lfs_core's Metal queue and tensor storage.",
        ("private-symbol", "internal::StorageRef"):
            "The Metal collision voxelizer encodes its own passes on lfs_core's Metal queue and tensor storage.",
        ("private-symbol", "internal::storage_ref"):
            "The Metal collision voxelizer encodes its own passes on lfs_core's Metal queue and tensor storage.",
        ("private-symbol", "internal::metal"):
            "The Metal collision voxelizer encodes its own passes on lfs_core's Metal queue and tensor storage.",
        ("private-symbol", "internal::metal_backend_available"):
            "The Metal collision voxelizer encodes its own passes on lfs_core's Metal queue and tensor storage.",
    },
    "tests/cuda_template_stub_fixture.cu": {
        ("*", "*"): "Fixture instantiates a private CUDA broadcast kernel to check per-TU template stubs.",
    },
    "src/core/cuda/lanczos_resize/lanczos_resize.cu": {
        ("private-header", "core/tensor/backend/cuda/runtime/cuda_memory_guard.hpp"):
            "converted by lane F2b",
        ("private-symbol", "internal::resize_image_prior_tensor"):
            "converted by lane F2b",
    },
}
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"\n]+)[>"]', re.M)
CUDA_HEADER = re.compile(r'^(?:cuda(?:_runtime(?:_api)?|_fp16|_bf16)?\.h|driver_types\.h|vector_types\.h|cublas.*\.h|curand.*\.h|cub/.*)$')
HIP_HEADER = re.compile(r'^(?:hip/.*|hip(?:_runtime(?:_api)?|rtc)\.h)$')
HIP_NATIVE = re.compile(r'\bhip(?:rtc)?[A-Z]\w*\b')
NATIVE_CALL = re.compile(r'\b(cuda[A-Z]\w*|cu[A-Z]\w*)\s*\(')
CUDA_STREAM = re.compile(r'\bcudaStream_t\b')
TRAINER_NATIVE = re.compile(
    r'\b(?:cuda[A-Z]\w*|cu[A-Z]\w*|nvtx\w*|getCurrentCUDAStream|setCurrentCUDAStream|'
    r'waitForCUDAStream|bridgeStreams|prepare_inputs_for_stream|CUDAStreamGuard|TensorCudaStream|'
    r'GlobalArenaManager|RasterizerMemoryArena|CudaMemoryPool|SizeBucketedPool|'
    r'LFS_[A-Z_]*CUDA[A-Z_]*|native_handle|cuda_stream)\b')
TRAINER_CUDA_HEADER = re.compile(r'^(?:core/(?:cuda/.*|cuda_[^/]+\.hpp|tensor_cuda_interop\.hpp)|io/cuda/.*|nvtx3/.*)$')
BACKEND_BRANCH = re.compile(
    r'\bcase\s+(?:(?:lfs::)?core::)?GpuBackend::\w+|'
    r'(?:==|!=)\s*(?:(?:lfs::)?core::)?GpuBackend::\w+|'
    r'(?:(?:lfs::)?core::)?GpuBackend::\w+\s*(?:==|!=)')
INTERNAL_SYMBOL = re.compile(r'(?<![\w:])(?:(?:lfs::)?core::)?internal::\w+')
CORE_SCOPE = re.compile(r'\b(?:namespace|using\s+namespace)\s+lfs::core(?:\s*[;{]|::nn\b)')
INTERNAL_NAMESPACE = re.compile(r'\b(?:using\s+namespace|namespace\s+\w+\s*=)\s+(?:(?:lfs::)?core::)internal\b')
# Numbers come before character literals so digit separators (1'000) do not open one.
TOKEN = re.compile(r'/\*[\s\S]*?\*/|//[^\n]*|R"([^ ()\\\t\r\n]{0,16})\([\s\S]*?\)\1"|"(?:\\.|[^"\\])*"|'
                   r'(?<![\w.])\.?\d(?:[eEpP][+-]|\'?[\w.])*|\'(?:\\.|[^\'\\])*\'')


def mask_tokens(source: str, *, strings: bool = True) -> str:
    def replace(match: re.Match) -> str:
        text = match.group()
        if text[0].isdigit() or text[0] == ".":
            return text
        if not strings and not text.startswith(("//", "/*")):
            return text
        return re.sub(r'[^\n]', ' ', text)
    return TOKEN.sub(replace, source)


def neutral_trainer_file(relative: str) -> bool:
    return (relative.startswith(TRAINER_ROOTS) and
            not relative.startswith(TRAINER_CUDA_ROOTS) and
            TRAINER_CUDA_FILE.fullmatch(relative) is None)


def private_header(path: Path, header: str) -> bool:
    if re.search(r'(?:^|/)core/tensor/', header):
        return True
    resolved = (path.parent / header).resolve()
    tensor_root = PROJECT_ROOT / "src/core/tensor"
    if resolved.is_file():
        return resolved.is_relative_to(tensor_root)
    return (resolved.is_relative_to(tensor_root) or
            (tensor_root / header).is_file() or
            (tensor_root / "internal" / header).is_file())


# This PR owns these shared dispatch seams; unrelated Core cleanup stays outside
# this gate until those files have adopted the same native-service contract.
SHARED_TENSOR_DISPATCH = {
    "src/core/tensor/tensor.cpp", "src/core/tensor/tensor_backend.cpp",
    "src/core/tensor/tensor_factory.cpp", "src/core/tensor/tensor_unified_ops.cpp",
    "src/core/tensor/tensor_masking_ops.cpp", "src/core/tensor/tensor_random_ops.cpp",
    "src/core/tensor/tensor_readback.cpp", "src/core/tensor/expression_program.cpp",
    "src/core/tensor/backend/deferred_target.hpp",
    "src/core/tensor/backend/tensor_upload.cpp", "src/core/tensor/tensor_fused.cpp",
}


def scan_shared_tensor_dispatch(source: str) -> list[tuple[int, str, str]]:
    comments_removed = mask_tokens(source, strings=False)
    code = mask_tokens(source)
    findings = []

    def add(position: int, kind: str, text: str) -> None:
        findings.append((source.count('\n', 0, position) + 1, kind, text))

    for match in re.finditer(r'^\s*#\s*(?:if|ifdef|ifndef|elif)\b[^\n]*(?:LFS_HAS_CUDA|LFS_TENSOR_(?:METAL|VULKAN|HIP)|LFS_GRAPHICS_(?:METAL|VULKAN))', code, re.M):
        add(match.start(), "shared-backend-guard", match.group().strip())
    for match in BACKEND_BRANCH.finditer(code):
        add(match.start(), "shared-backend-branch", match.group())
    for match in re.finditer(r'\bgpu_backend_compiled\s*\(\s*(?:\w+::)*GpuBackend::(?:CUDA|Vulkan|Metal|HIP)\s*\)', code):
        add(match.start(), "shared-backend-branch", match.group())
    for match in INCLUDE.finditer(comments_removed):
        header = match[1].replace("\\", "/")
        if (CUDA_HEADER.fullmatch(header) or HIP_HEADER.fullmatch(header) or
                re.search(r'(?:^|/)(?:backend/)?(?:cuda|vulkan|metal|hip)/', header, re.I) or
                re.fullmatch(r'(?:curand|cublas|cusolver|cufft)(?:_[a-z0-9]+)?\.h', header)):
            add(match.start(), "shared-native-include", header)
    for match in NATIVE_CALL.finditer(code):
        add(match.start(), "shared-native-api", match[1])
    for match in HIP_NATIVE.finditer(code):
        add(match.start(), "shared-native-api", match.group())
    return findings


def scan(path: Path) -> list[tuple[int, str, str]]:
    relative = path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else str(path)
    if relative in SHARED_TENSOR_DISPATCH:
        return scan_shared_tensor_dispatch(path.read_text(encoding="utf-8"))
    if (relative.startswith(("src/core/tensor/", "src/core/include/core/detail/",
                             "src/visualizer/training/", *TRAINER_CUDA_ROOTS)) or
            TRAINER_CUDA_FILE.fullmatch(relative)):
        return []
    # Tensor tests verify the backend contract and may inspect implementation state.
    if relative.startswith("tests/") and path.name.startswith(("test_tensor_", "tensor_", "bench_tensor_", "test_allocator_",
                                                               "test_cuda_", "test_stale_stream_", "test_zero_stride_",
                                                               "test_strided_reduce_", "expression_reference",
                                                               "cuda_backend_test", "test_alloc_counter", "test_zip_gather")):
        return []
    source = path.read_text(encoding="utf-8")
    comments_removed = mask_tokens(source, strings=False)
    code = mask_tokens(source)
    core_scope = CORE_SCOPE.search(code) is not None
    native_checked = ((not path.is_relative_to(PROJECT_ROOT) or relative.startswith((*VIEWER_ROOTS, *TRAINER_ROOTS))) and
                      not relative.startswith(CUDA_IMPLEMENTATION_ROOTS) and relative not in SEAMS)
    findings = []

    def add(position: int, kind: str, text: str) -> None:
        findings.append((source.count('\n', 0, position) + 1, kind, text))

    for match in INCLUDE.finditer(comments_removed):
        header = match[1]
        normalized = header.replace("\\", "/")
        if normalized.startswith("core/detail/") or "/core/detail/" in normalized:
            if relative != "src/core/include/core/tensor.hpp":
                add(match.start(), "private-header", header)
        elif private_header(path, header):
            add(match.start(), "private-header", header)
        if native_checked and (CUDA_HEADER.fullmatch(header) or
                               (relative.startswith(TRAINER_ROOTS) and TRAINER_CUDA_HEADER.fullmatch(header))):
            add(match.start(), "cuda-header", header)
        if native_checked and HIP_HEADER.fullmatch(normalized):
            add(match.start(), "hip-header", header)
        if neutral_trainer_file(relative) and TRAINER_KERNEL_INCLUDE.search(normalized):
            add(match.start(), "trainer-cuda-include", header)
    if native_checked:
        if relative.startswith(TRAINER_ROOTS):
            for match in TRAINER_NATIVE.finditer(code):
                add(match.start(), "trainer-native-api", match.group())
        for match in NATIVE_CALL.finditer(code):
            add(match.start(), "native-api", match[1])
        for match in HIP_NATIVE.finditer(code):
            add(match.start(), "native-api", match.group())
        for match in CUDA_STREAM.finditer(code):
            add(match.start(), "cuda-stream", match.group())
        for match in BACKEND_BRANCH.finditer(code):
            add(match.start(), "backend-branch", match.group())
    for match in INTERNAL_NAMESPACE.finditer(code):
        add(match.start(), "private-symbol", match.group())
    for match in INTERNAL_SYMBOL.finditer(code):
        if match.group().startswith("internal") and not core_scope:
            continue
        add(match.start(), "private-symbol", match.group())
    exceptions = PRIVATE_SEAMS.get(relative, {})
    return sorted({finding for finding in findings
                   if (finding[1], finding[2]) not in exceptions and
                   ("*", "*") not in exceptions})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", help="File or directory to scan; repeatable (default: src and tests).")
    args = parser.parse_args()
    files = set()
    for root in args.root or [PROJECT_ROOT / "src", PROJECT_ROOT / "tests"]:
        root = root.resolve()
        if not root.exists():
            parser.error(f"scan root does not exist: {root}")
        files.update([root] if root.is_file() else (p for p in root.rglob("*") if p.is_file() and p.suffix in SUFFIXES))
    count = 0
    for path in sorted(files):
        for line, kind, text in scan(path):
            label = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
            print(f"{label}:{line}: [{kind}] {text}")
            count += 1
    print(f"Backend neutrality: {count} violation(s).")
    return bool(count)


if __name__ == "__main__":
    raise SystemExit(main())
