// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "lfs/training/ops/types.hpp"
namespace lfs::gpu_ops {
    struct PoseStep {
        int row, draw, first_draw, draw_count;
        float lr_rotation, lr_translation;
    };
    struct PoseTensors {
        Tensor start, rotations, offsets, moment1, moment2, steps, poses, centre;
    };
    // Rigs of two lenses that share one row. The second lens follows the first through a measured transform, which
    // elastic lenses refine by a rotation and a translation shared by all rigs and a small translation per rig.
    struct PoseRigTensors {
        Tensor lens_to_owner;                                                     // [draws, 9]
        Tensor draw_offset;                                                       // [draws, 3], in the first lens's axes
        Tensor draw_lens_slot;                                                    // UInt8 [draws]: 0 first lens, 1 elastic second lens, 2 fixed second lens
        Tensor rotation, rotation_moment1, rotation_moment2;                      // [3], shared, radians
        Tensor translation, translation_moment1, translation_moment2;             // [3], shared
        Tensor rotation_step, translation_step;                                   // [1]
        Tensor row_translation, row_translation_moment1, row_translation_moment2; // [rows, 3]
        Tensor row_translation_step;                                              // [rows]
    };
    // Learning rates of 0 leave the part unchanged. The limits clamp its length.
    struct PoseRigStep {
        float lr_rotation = 0.f, max_rotation = 0.f;
        float lr_translation = 0.f, max_translation = 0.f;
        float lr_row_translation = 0.f, max_row_translation = 0.f;
        float row_translation_decay = 0.f;
    };
    struct PoseOps {
        // Writes poses [draws of the row, 16] and centre: [3] is enough for one draw, else [draws of the row, 3].
        void (*step)(PoseTensors&, In matrix_gradient, In centre_gradient, const PoseStep&);
        // step for a row that may be a rig; the centre then differs between draws. Null where rigs cannot be coupled.
        void (*step_rig)(PoseTensors&, PoseRigTensors&, In matrix_gradient, In centre_gradient, const PoseStep&,
                         const PoseRigStep&) = nullptr;
    };
} // namespace lfs::gpu_ops
namespace lfs::training {
    const gpu_ops::PoseOps& cuda_pose_ops();
    const gpu_ops::PoseOps& vulkan_pose_ops();
} // namespace lfs::training
