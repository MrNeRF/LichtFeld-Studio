/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <core/tensor.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace lfs::slam::engine {

    // Persistent GPU workspace for Block-6x6 FP64 CSR Preconditioned Conjugate Gradient
    // in Global Bundle Adjustment. The CSR sparsity topology is uploaded once per BA pass
    // and reused across all LM iterations and trials while block values and RHS update in place.
    struct GpuBlockPcgWorkspace {
        int n_var = 0;
        int intr_dim = 0;
        size_t num_blocks = 0;
        size_t num_csr_entries = 0;
        uint64_t topology_generation = 0;

        // Device buffers backed by lfs::core::Tensor (allocated from CudaMemoryPool).
        core::Tensor d_row_ptr;    // Int32 [n_var + 1]
        core::Tensor d_col_idx;    // Int32 [nnz]
        core::Tensor d_blk_idx;    // Int32 [nnz]
        core::Tensor d_blk_trans;  // UInt8 [nnz]
        core::Tensor d_blocks;     // UInt8 [num_blocks * 36 * sizeof(double)] (lazy FP64 fallback)
        core::Tensor d_blocks_f32; // UInt8 [num_blocks * 36 * sizeof(float)] (fast FP32 SpMV)
        core::Tensor h_blocks_f32; // Pinned CPU staging [num_blocks * 36 * sizeof(float)]
        core::Tensor d_precond;    // UInt8 [n_var * 36 * sizeof(double)]
        core::Tensor d_rhs;        // UInt8 [6 * n_var * sizeof(double)]
        core::Tensor d_x;          // UInt8 [6 * n_var * sizeof(double)]
        core::Tensor d_r;          // UInt8 [6 * n_var * sizeof(double)]
        core::Tensor d_z;          // UInt8 [6 * n_var * sizeof(double)]
        core::Tensor d_p;          // UInt8 [6 * n_var * sizeof(double)]
        core::Tensor d_Ap;         // UInt8 [6 * n_var * sizeof(double)]
        core::Tensor d_S_ci;       // UInt8 [6 * n_var * intr_dim * sizeof(double)] (col-major)
        core::Tensor d_S_ii;       // UInt8 [intr_dim * intr_dim * sizeof(double)] (col-major)
        core::Tensor d_intr_pre;   // UInt8 [intr_dim * intr_dim * sizeof(double)] (col-major)
        core::Tensor d_rhs_i;      // UInt8 [intr_dim * sizeof(double)]
        core::Tensor d_xi;         // UInt8 [intr_dim * sizeof(double)]
        core::Tensor d_ri;         // UInt8 [intr_dim * sizeof(double)]
        core::Tensor d_zi;         // UInt8 [intr_dim * sizeof(double)]
        core::Tensor d_pi;         // UInt8 [intr_dim * sizeof(double)]
        core::Tensor d_Api;        // UInt8 [intr_dim * sizeof(double)]
        core::Tensor d_scalars;    // UInt8 [4 * sizeof(double)] device reduction scratch
        core::Tensor h_scalars;    // Pinned CPU [4 * sizeof(double)]
        core::Tensor d_state;      // UInt8 [sizeof(DevicePcgState)]
        core::Tensor h_state;      // Pinned CPU [sizeof(DevicePcgState)]
        bool topology_ready = false;

        void reset() {
            *this = GpuBlockPcgWorkspace{};
        }
    };

    struct GpuBlockPcgResult {
        bool used_gpu = false;
        bool converged = false;
        bool reject_indefinite = false;
        bool partial_ok = false;
        int iterations = 0;
        double rz = 0.0;
        double r_norm = 0.0;
        double x_dot_rhs = 0.0;
    };

    // Solves the symmetric Block-6x6 (plus optional intr_dim coupled intrinsics) linear system
    // via Block-Jacobi PCG in FP64 on CUDA. Returns used_gpu=false if CUDA memory is tight or
    // the problem is too small to benefit from GPU execution, allowing transparent CPU fallback.
    // All matrices (`sparse_blocks_colmajor`, `precond_colmajor`, `S_ci_colmajor`, `S_ii_colmajor`,
    // `intr_precond_colmajor`) use Eigen's default column-major FP64 layout.
    GpuBlockPcgResult solveBlock6x6PcgCuda(
        GpuBlockPcgWorkspace& ws,
        int n_var,
        int intr_dim,
        const int32_t* csr_row_ptr,
        const int32_t* csr_col_idx,
        const int32_t* csr_blk_idx,
        const uint8_t* csr_blk_trans,
        size_t num_csr_entries,
        const double* sparse_blocks_colmajor,
        size_t num_blocks,
        const double* precond_colmajor,
        const double* rhs_c,
        const double* S_ci_colmajor,
        const double* S_ii_colmajor,
        const double* intr_precond_colmajor,
        const double* rhs_i,
        double rhs_norm,
        double tol,
        int max_pcg,
        const std::function<bool()>& over_budget,
        double* out_x_c,
        double* out_x_i,
        int min_gpu_n_var = 64,
        uint64_t topology_generation = 0);

} // namespace lfs::slam::engine
