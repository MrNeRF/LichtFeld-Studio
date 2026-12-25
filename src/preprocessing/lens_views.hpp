/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "preprocessing/lens_priors.hpp"

namespace lfs::preprocessing {

    // [size, size, 3] face pixels resampled bilinearly from the [height, width, 3] lens image; mid-grey where
    // the lens holds no ray.
    void sample_lens_face(const core::Tensor& lens_rgb, const LensCamera& camera, const LensFace& face,
                          core::Tensor& face_rgb);

    // The same as three planes [3, size, size], the layout networks take.
    void sample_lens_face_planar(const core::Tensor& lens_rgb, const LensCamera& camera, const LensFace& face,
                                 core::Tensor& face_planes);

    // The same for decoded 8-bit RGB and, optionally, its [height, width] validity mask: face_mask receives the
    // nearest mask value (255 without valid_mask) and 0 where the lens holds no ray. Either mask may be null.
    void sample_lens_face_u8(const core::Tensor& lens_rgb, const core::Tensor* valid_mask,
                             const LensCamera& camera, const LensFace& face,
                             core::Tensor& face_rgb, core::Tensor* face_mask);

    // For every lens pixel: the face's distance along the ray, its normal rotated into the camera frame and a
    // weight fading to 0 at the face border; distance is NaN where the face does not see the pixel or its
    // mask is off. face_points/face_normals are [size, size, 3] in the face frame, face_mask [size, size].
    void project_face_to_lens(const LensCamera& camera, const LensFace& face,
                              const core::Tensor& face_points, const core::Tensor& face_normals, const core::Tensor& face_mask,
                              core::Tensor& distance, core::Tensor& normal, core::Tensor& weight);

    // The same projection from the face's Z depth [size, size]. Without `face_normals` the normal stays zero, and
    // `normal` may be null.
    void project_face_depth_to_lens(const LensCamera& camera, const LensFace& face,
                                    const core::Tensor& face_depth, const core::Tensor* face_normals, const core::Tensor& face_mask,
                                    core::Tensor& distance, core::Tensor* normal, core::Tensor& weight);

    // Weighted blend of `faces` planes ([faces, pixels] distance/weight, [faces, pixels, 3] normal) with one
    // scale per face, or every face at its own scale without `scales`; pixels no face reaches get distance 0 and
    // a zero normal. `out_distance` may be null, and `normal` with `out_normal`.
    void blend_lens_faces(const core::Tensor& distance, const core::Tensor* normal, const core::Tensor& weight,
                          const core::Tensor* scales, int faces, int pixels,
                          core::Tensor* out_distance, core::Tensor* out_normal);

} // namespace lfs::preprocessing
