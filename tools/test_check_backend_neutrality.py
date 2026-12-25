#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Neutral trainer sources must not include kernel or CUDA headers."""

from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import check_backend_neutrality as gate


class NeutralTrainerIncludeTest(unittest.TestCase):
    def test_neutral_trainer_file_rejects_kernel_and_cuda_headers(self) -> None:
        relative = "src/training/trainer.cpp"
        self.assertTrue(gate.neutral_trainer_file(relative))
        for header in (
            "kernels/depth_loss.hpp",
            "training/kernels/mrnf_kernels.hpp",
            "lfs/kernels/ssim.cuh",
            "lfs/training/ops/geometry_cuda.hpp",
            "lfs/training/ops/extra_loss_hip.hpp",
            "cuda_runtime.h",
            "cuda.h",
        ):
            self.assertIsNotNone(gate.TRAINER_KERNEL_INCLUDE.search(header), header)

    def test_cuda_implementation_files_are_not_neutral(self) -> None:
        for relative in (
            "src/training/kernels/depth_loss.cu",
            "src/training/ops/geometry_cuda.cpp",
            "src/training/include/lfs/training/ops/geometry_cuda.hpp",
            "src/training/rasterization/fast_rasterizer_cuda.cpp",
            "src/training/rasterization/fastgs/rasterization/src/forward.cu",
            "src/training/rasterization/gsplat/Rasterization.cpp",
        ):
            self.assertFalse(gate.neutral_trainer_file(relative), relative)

    def test_vulkan_implementation_files_are_not_neutral(self) -> None:
        for relative in (
            "src/training/ops/session_vulkan.cpp",
            "src/training/ops/table_vulkan.cpp",
            "src/training/include/lfs/training/ops/session_vulkan.hpp",
            "src/training/vulkan/pair_sort.cpp",
            "src/training/vulkan/shaders/pair_sort.slang",
        ):
            self.assertFalse(gate.neutral_trainer_file(relative), relative)

    def test_hip_implementation_files_are_not_neutral(self) -> None:
        for relative in (
            "src/training/ops/extra_loss_hip.cpp",
            "src/training/ops/table_hip.cpp",
            "src/training/include/lfs/training/ops/extra_loss_hip.hpp",
        ):
            self.assertFalse(gate.neutral_trainer_file(relative), relative)
        for relative in ("src/training/trainer.cpp", "src/training/ops/extra_loss.cpp"):
            self.assertTrue(gate.neutral_trainer_file(relative), relative)

    def test_scan_reports_a_neutral_include(self) -> None:
        path = Path(__file__).resolve().parent.parent / "src/training/trainer.hpp"
        # The live header is part of the gate. A synthetic copy proves the rule
        # fires even when the tree is clean.
        source = path.read_text(encoding="utf-8")
        self.assertNotIn("kernels/depth_loss.hpp", source)
        forbidden = path.with_name("trainer_cuda_include_probe.hpp")
        forbidden.write_text('#include "kernels/depth_loss.hpp"\n', encoding="utf-8")
        try:
            findings = gate.scan(forbidden)
        finally:
            forbidden.unlink()
        self.assertIn((1, "trainer-cuda-include", "kernels/depth_loss.hpp"), findings)

    def test_neutral_trainer_rejects_hip_sdk_headers_types_and_calls(self) -> None:
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory(dir=root / "src/training") as directory:
            probe = Path(directory) / "probe.cpp"
            probe.write_text('#include <hip/hip_runtime.h>\n#include <hiprtc.h>\n'
                             'hipStream_t stream; void f() { hipMalloc(nullptr, 4); hiprtcCompileProgram(nullptr, 0, nullptr); }\n',
                             encoding="utf-8")
            findings = gate.scan(probe)
        self.assertEqual(sum(kind == "hip-header" for _, kind, _ in findings), 2)
        symbols = {text for _, kind, text in findings if kind == "native-api"}
        self.assertEqual(symbols, {"hipStream_t", "hipMalloc", "hiprtcCompileProgram"})

    def test_directory_scan_includes_objective_cpp(self) -> None:
        # Metal viewer code is Objective-C++; a directory scan must not skip it.
        probe = Path(__file__).resolve().parent.parent / "src/visualizer/rendering/neutrality_probe"
        probe.mkdir()
        try:
            (probe / "probe.mm").write_text("bool f(B b) { return b == core::GpuBackend::Metal; }\n", encoding="utf-8")
            argv, sys.argv = sys.argv, ["check_backend_neutrality.py", "--root", str(probe)]
            output = io.StringIO()
            try:
                with contextlib.redirect_stdout(output):
                    failed = gate.main()
            finally:
                sys.argv = argv
        finally:
            shutil.rmtree(probe)
        self.assertTrue(failed, output.getvalue())
        self.assertIn("probe.mm:1: [backend-branch]", output.getvalue())


class SeamTest(unittest.TestCase):
    def test_every_seam_is_still_needed(self) -> None:
        root = Path(__file__).resolve().parent.parent
        for relative, reason in gate.SEAMS.items():
            with self.subTest(relative):
                self.assertTrue(reason)
                self.assertTrue((root / relative).is_file(), "the file is gone; drop its entry")
                with mock.patch.dict(gate.SEAMS):
                    del gate.SEAMS[relative]
                    self.assertTrue(gate.scan(root / relative), "the file is neutral now; drop its entry")

    def test_slam_is_checked_outside_its_cuda_kernels(self) -> None:
        root = Path(__file__).resolve().parent.parent / "src/slam"
        for directory, expected in ((root, 1), (root / "cuda", 0)):
            probe = directory / "neutrality_probe.cpp"
            probe.write_text("void f() { cudaDeviceSynchronize(); }\n", encoding="utf-8")
            try:
                findings = gate.scan(probe)
            finally:
                probe.unlink()
            self.assertEqual(len(findings), expected, directory)


class SharedTensorDispatchTest(unittest.TestCase):
    def test_rejects_hip_sdk_and_backend_guards(self) -> None:
        source = ('#ifdef LFS_TENSOR_HIP\n#endif\n'
                  'if constexpr (gpu_backend_compiled(GpuBackend::HIP)) {}\n'
                  '#include <hip/hip_runtime.h>\n#include <hiprtc.h>\n'
                  '#include "backend/hip/hip_backend_ops.hpp"\n'
                  'hipStream_t stream; void f() { hipMalloc(nullptr, 4); hiprtcCompileProgram(nullptr, 0, nullptr); }\n')
        findings = gate.scan_shared_tensor_dispatch(source)
        kinds = [kind for _, kind, _ in findings]
        self.assertIn("shared-backend-guard", kinds)
        self.assertIn("shared-backend-branch", kinds)
        self.assertEqual(kinds.count("shared-native-include"), 3)
        self.assertEqual(kinds.count("shared-native-api"), 3)
        control = ('auto identity = GpuBackend::HIP;\n'
                   '// hipMalloc(nullptr, 4);\nconst char* text = "hiprtcCompileProgram()";\n')
        self.assertEqual(gate.scan_shared_tensor_dispatch(control), [])

    def test_rejects_compile_time_and_runtime_backend_choices(self) -> None:
        source = "#if LFS_HAS_CUDA\nif (b == core::GpuBackend::Vulkan) {}\n#endif\nif constexpr (gpu_backend_compiled(GpuBackend::Metal)) {}\n"
        kinds = [kind for _, kind, _ in gate.scan_shared_tensor_dispatch(source)]
        self.assertIn("shared-backend-guard", kinds)
        self.assertGreaterEqual(kinds.count("shared-backend-branch"), 2)

    def test_rejects_native_headers_and_calls(self) -> None:
        source = '#include "backend/cuda/runtime/memory_pool.hpp"\n#include <curand.h>\nvoid f() { cudaDeviceSynchronize(); }\n'
        kinds = [kind for _, kind, _ in gate.scan_shared_tensor_dispatch(source)]
        self.assertEqual(kinds.count("shared-native-include"), 2)
        self.assertIn("shared-native-api", kinds)

    def test_preserves_cpu_gpu_branches_and_explicit_api_identities(self) -> None:
        source = '#include "core/tensor_cuda_interop.hpp"\nif (device == Device::GPU) backend_driver(GpuBackend::CUDA).selected_device();\n// if (b == GpuBackend::Vulkan) {}\nconst char* text = "cudaDeviceSynchronize()";\n'
        self.assertEqual(gate.scan_shared_tensor_dispatch(source), [])


if __name__ == "__main__":
    unittest.main()
