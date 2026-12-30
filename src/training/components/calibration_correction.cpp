// SPDX-License-Identifier: GPL-3.0-or-later
#include "calibration_correction.hpp"
#include "core/camera_distortion_layout.hpp"
#include "core/distortion_model.hpp"
#include "core/logger.hpp"
#include "core/native_lens.hpp"
#include "core/nn/ops.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

namespace lfs::training {
    using namespace core;

    CalibrationCorrection::CalibrationCorrection(int slots)
        : CalibrationCorrection(slots, training_step) {}

    CalibrationCorrection::CalibrationCorrection(int lens_slots, std::vector<int> slot_map, int batch_size)
        : step_(shared_training_step),
          slot_map_(std::move(slot_map)),
          shared_batch_size_(std::max(1, batch_size)),
          shared_accum_count_(static_cast<size_t>(std::max(0, lens_slots)), 0),
          shared_slot_zero_(static_cast<size_t>(std::max(0, lens_slots)), 1u),
          field_(Tensor::zeros({static_cast<size_t>(lens_slots), size_t(grid), size_t(grid), 2}, Device::CUDA)) {}

    CalibrationCorrection::CalibrationCorrection(int slots, float step)
        : step_(step),
          field_(Tensor::zeros({static_cast<size_t>(slots), size_t(grid), size_t(grid), 2}, Device::CUDA)) {}

    int CalibrationCorrection::slot_for(const int photo_slot) const noexcept {
        if (slot_map_.empty())
            return photo_slot;
        if (photo_slot < 0 || static_cast<size_t>(photo_slot) >= slot_map_.size())
            return -1;
        return slot_map_[static_cast<size_t>(photo_slot)];
    }

    void CalibrationCorrection::set_loaded_field_cpu(Tensor field_cpu) {
        if (!field_cpu.is_valid() || field_cpu.numel() == 0) {
            loaded_field_cpu_ = {};
            return;
        }
        if (field_cpu.device() != Device::CPU)
            field_cpu = field_cpu.cpu();
        if (field_cpu.dtype() != DataType::Float32)
            field_cpu = field_cpu.to(DataType::Float32);
        loaded_field_cpu_ = field_cpu.contiguous();
    }

    float CalibrationCorrection::loaded_max_displacement_px_for_photo(const int photo_slot,
                                                                      const float fx_render,
                                                                      const float fy_render) const noexcept {
        if (!std::isfinite(fx_render) || !std::isfinite(fy_render))
            return std::numeric_limits<float>::infinity();
        if (!loaded_field_cpu_.is_valid() || loaded_field_cpu_.numel() == 0)
            return 0.0f;
        if (loaded_field_cpu_.device() != Device::CPU ||
            loaded_field_cpu_.dtype() != DataType::Float32 ||
            !loaded_field_cpu_.is_contiguous() ||
            loaded_field_cpu_.ndim() < 1) {
            return std::numeric_limits<float>::infinity();
        }
        const int slot = slot_for(photo_slot);
        const size_t num_slots = loaded_field_cpu_.shape()[0];
        if (slot < 0 || static_cast<size_t>(slot) >= num_slots || num_slots == 0)
            return std::numeric_limits<float>::infinity();
        const size_t floats_per_slot = loaded_field_cpu_.numel() / num_slots;
        const float sx = std::abs(fx_render) * 0.001f;
        const float sy = std::abs(fy_render) * 0.001f;
        const float* slot_ptr = loaded_field_cpu_.ptr<float>() + static_cast<size_t>(slot) * floats_per_slot;
        float max_px = 0.0f;
        for (size_t i = 0; i + 1 < floats_per_slot; i += 2) {
            const float dx = slot_ptr[i];
            const float dy = slot_ptr[i + 1];
            if (!std::isfinite(dx) || !std::isfinite(dy))
                return std::numeric_limits<float>::infinity();
            max_px = std::max(max_px, std::hypot(dx * sx, dy * sy));
        }
        return max_px;
    }

    void CalibrationCorrection::reset_shared_accumulators() {
        std::fill(shared_accum_count_.begin(), shared_accum_count_.end(), 0);
        last_updated_shared_slot_ = -1;
    }

    bool CalibrationCorrection::shared_slot_is_zero(const int slot) const noexcept {
        if (!is_shared() || slot < 0 || static_cast<size_t>(slot) >= shared_slot_zero_.size())
            return false;
        return shared_slot_zero_[static_cast<size_t>(slot)] != 0u;
    }

    void CalibrationCorrection::refresh_shared_slot_zero_flags() {
        if (!is_shared() || !field_.is_valid() || field_.ndim() < 1)
            return;
        const size_t num_slots = field_.shape()[0];
        shared_slot_zero_.assign(num_slots, 0u);
        if (num_slots == 0)
            return;
        const auto host = (field_.device() == Device::CPU ? field_ : field_.cpu()).contiguous();
        const float* ptr = host.ptr<float>();
        const size_t stride = host.numel() / num_slots;
        for (size_t s = 0; s < num_slots; ++s) {
            bool all_zero = true;
            for (size_t i = 0; i < stride; ++i) {
                if (ptr[s * stride + i] != 0.0f) {
                    all_zero = false;
                    break;
                }
            }
            shared_slot_zero_[s] = all_zero ? 1u : 0u;
        }
    }

    void CalibrationCorrection::serialize_physical_lens_slots(std::ostream& os) const {
        const uint32_t version = 1u;
        const uint32_t count = static_cast<uint32_t>(physical_lens_slots_.size());
        os.write(reinterpret_cast<const char*>(&version), sizeof(version));
        os.write(reinterpret_cast<const char*>(&count), sizeof(count));
        const auto write_params = [&](const PhysicalLensParams& p) {
            const uint32_t model = static_cast<uint32_t>(p.model);
            const int32_t w = p.width;
            const int32_t h = p.height;
            const uint32_t nr = static_cast<uint32_t>(p.radial.size());
            const uint32_t nt = static_cast<uint32_t>(p.tangential.size());
            os.write(reinterpret_cast<const char*>(&model), sizeof(model));
            os.write(reinterpret_cast<const char*>(&w), sizeof(w));
            os.write(reinterpret_cast<const char*>(&h), sizeof(h));
            os.write(reinterpret_cast<const char*>(&p.fx), sizeof(p.fx));
            os.write(reinterpret_cast<const char*>(&p.fy), sizeof(p.fy));
            os.write(reinterpret_cast<const char*>(&p.cx), sizeof(p.cx));
            os.write(reinterpret_cast<const char*>(&p.cy), sizeof(p.cy));
            os.write(reinterpret_cast<const char*>(&nr), sizeof(nr));
            os.write(reinterpret_cast<const char*>(&nt), sizeof(nt));
            if (nr > 0)
                os.write(reinterpret_cast<const char*>(p.radial.data()), static_cast<std::streamsize>(nr * sizeof(float)));
            if (nt > 0)
                os.write(reinterpret_cast<const char*>(p.tangential.data()), static_cast<std::streamsize>(nt * sizeof(float)));
        };
        for (const auto& s : physical_lens_slots_) {
            const uint8_t active = s.active ? 1u : 0u;
            os.write(reinterpret_cast<const char*>(&active), sizeof(active));
            os.write(reinterpret_cast<const char*>(&s.last_max_total_px), sizeof(s.last_max_total_px));
            os.write(reinterpret_cast<const char*>(&s.updates), sizeof(s.updates));
            write_params(s.nominal);
            write_params(s.current);
        }
    }

    bool CalibrationCorrection::deserialize_physical_lens_slots(std::istream& is) {
        uint32_t version = 0;
        uint32_t count = 0;
        if (!is.read(reinterpret_cast<char*>(&version), sizeof(version)) ||
            !is.read(reinterpret_cast<char*>(&count), sizeof(count)) ||
            version != 1u || count > 1024u) {
            return false;
        }
        const auto read_params = [&](PhysicalLensParams& p) -> bool {
            uint32_t model = 0, nr = 0, nt = 0;
            int32_t w = 0, h = 0;
            if (!is.read(reinterpret_cast<char*>(&model), sizeof(model)) ||
                !is.read(reinterpret_cast<char*>(&w), sizeof(w)) ||
                !is.read(reinterpret_cast<char*>(&h), sizeof(h)) ||
                !is.read(reinterpret_cast<char*>(&p.fx), sizeof(p.fx)) ||
                !is.read(reinterpret_cast<char*>(&p.fy), sizeof(p.fy)) ||
                !is.read(reinterpret_cast<char*>(&p.cx), sizeof(p.cx)) ||
                !is.read(reinterpret_cast<char*>(&p.cy), sizeof(p.cy)) ||
                !is.read(reinterpret_cast<char*>(&nr), sizeof(nr)) ||
                !is.read(reinterpret_cast<char*>(&nt), sizeof(nt)) ||
                nr > 16u || nt > 16u) {
                return false;
            }
            p.model = static_cast<core::CameraModelType>(model);
            p.width = w;
            p.height = h;
            p.radial.resize(nr);
            p.tangential.resize(nt);
            if (nr > 0 && !is.read(reinterpret_cast<char*>(p.radial.data()), static_cast<std::streamsize>(nr * sizeof(float))))
                return false;
            if (nt > 0 && !is.read(reinterpret_cast<char*>(p.tangential.data()), static_cast<std::streamsize>(nt * sizeof(float))))
                return false;
            return true;
        };
        std::vector<PhysicalLensSlotState> loaded(count);
        for (uint32_t i = 0; i < count; ++i) {
            uint8_t active = 0;
            if (!is.read(reinterpret_cast<char*>(&active), sizeof(active)) ||
                !is.read(reinterpret_cast<char*>(&loaded[i].last_max_total_px), sizeof(loaded[i].last_max_total_px)) ||
                !is.read(reinterpret_cast<char*>(&loaded[i].updates), sizeof(loaded[i].updates)) ||
                !read_params(loaded[i].nominal) ||
                !read_params(loaded[i].current)) {
                return false;
            }
            loaded[i].active = (active != 0u);
        }
        physical_lens_slots_ = std::move(loaded);
        return true;
    }

    namespace {
        constexpr int kMaxPhysParams = 12;

        struct PackedLensModel {
            core::CameraModelType model = core::CameraModelType::PINHOLE;
            core::ProjectionKind kind = core::ProjectionKind::Pinhole;
            bool rational = false;
            bool has_tangential = false;
            int radial_count = 0;
            int tangential_count = 0;
            double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
            std::array<double, 12> k{}; // Packed in NativeLens layout
            double domain_limit = 0.0;
        };

        bool pack_physical_lens(const CalibrationCorrection::PhysicalLensParams& p, PackedLensModel& out) {
            if (!(p.fx > 0.0) || !(p.fy > 0.0) || !std::isfinite(p.fx) || !std::isfinite(p.fy) ||
                !std::isfinite(p.cx) || !std::isfinite(p.cy) || p.width <= 0 || p.height <= 0) {
                return false;
            }
            if (!CalibrationCorrection::supports_physical_intrinsics(p.model))
                return false;
            if (core::undistortion_layout_error(p.model, p.radial, p.tangential) != nullptr)
                return false;
            out = {};
            out.model = p.model;
            out.fx = p.fx;
            out.fy = p.fy;
            out.cx = p.cx;
            out.cy = p.cy;
            out.radial_count = static_cast<int>(p.radial.size());
            out.tangential_count = static_cast<int>(p.tangential.size());
            std::array<float, 12> kf{};
            if (p.model == core::CameraModelType::PINHOLE) {
                const bool all_zero =
                    std::ranges::all_of(p.radial, [](const float v) { return v == 0.0f; }) &&
                    std::ranges::all_of(p.tangential, [](const float v) { return v == 0.0f; });
                out.kind = all_zero ? core::ProjectionKind::Pinhole : core::ProjectionKind::DistortedPerspective;
                out.rational = p.radial.size() == 6;
                for (size_t i = 0; i < std::min<size_t>(6, p.radial.size()); ++i)
                    kf[i] = p.radial[i];
                for (size_t i = 0; i < std::min<size_t>(2, p.tangential.size()); ++i)
                    kf[6 + i] = p.tangential[i];
                out.has_tangential = kf[6] != 0.0f || kf[7] != 0.0f;
            } else {
                out.kind = core::ProjectionKind::Fisheye;
                core::packCameraDistortion(p.model, p.radial, p.tangential, std::span<float, 12>(kf));
                out.has_tangential = std::any_of(kf.begin() + 4, kf.end(), [](const float v) { return v != 0.0f; });
            }
            for (int i = 0; i < 12; ++i) {
                if (!std::isfinite(kf[i]))
                    return false;
                out.k[static_cast<size_t>(i)] = static_cast<double>(kf[i]);
            }
            if (out.kind == core::ProjectionKind::Pinhole) {
                out.domain_limit = core::detail::kPerspectiveRadiusCap;
            } else {
                double lim = core::detail::native_lens_fold(out.kind, kf, out.has_tangential);
                if (out.kind == core::ProjectionKind::Fisheye)
                    lim = std::min(lim, 0.999 * std::numbers::pi);
                if (!(lim > 0.0) || !std::isfinite(lim))
                    return false;
                out.domain_limit = lim;
            }
            return true;
        }

        // Projects ray coordinates (u, v): for Fisheye, (a, b) = (theta/r)*(X, Y); for Pinhole/Distorted, (X/Z, Y/Z).
        void project_physical(const PackedLensModel& m, const double a, const double b, double& px, double& py) {
            if (m.kind == core::ProjectionKind::Pinhole) {
                px = m.fx * a + m.cx;
                py = m.fy * b + m.cy;
                return;
            }
            if (m.kind == core::ProjectionKind::DistortedPerspective) {
                const double r2 = a * a + b * b;
                const double r4 = r2 * r2;
                const double r6 = r4 * r2;
                const double num = 1.0 + m.k[0] * r2 + m.k[1] * r4 + m.k[2] * r6;
                const double den = 1.0 + m.k[3] * r2 + m.k[4] * r4 + m.k[5] * r6;
                const double rad = num / den;
                const double p1 = m.k[6];
                const double p2 = m.k[7];
                const double xd = a * rad + 2.0 * p1 * a * b + p2 * (r2 + 2.0 * a * a);
                const double yd = b * rad + p1 * (r2 + 2.0 * b * b) + 2.0 * p2 * a * b;
                px = m.fx * xd + m.cx;
                py = m.fy * yd + m.cy;
                return;
            }
            // Fisheye / Thin-prism fisheye (exact match to core::distortion_model.hpp)
            const double s = a * a + b * b;
            const double s2 = s * s;
            const double s3 = s2 * s;
            const double s4 = s2 * s2;
            const double h = 1.0 + m.k[0] * s + m.k[1] * s2 + m.k[2] * s3 + m.k[3] * s4;
            const double p1 = m.k[4], p2 = m.k[5];
            const double sx1 = m.k[6], sx2 = m.k[7], sy1 = m.k[8], sy2 = m.k[9];
            const double dx = a * h + 2.0 * p1 * a * b + p2 * (s + 2.0 * a * a) + sx1 * s + sx2 * s2;
            const double dy = b * h + 2.0 * p2 * a * b + p1 * (s + 2.0 * b * b) + sy1 * s + sy2 * s2;
            px = m.fx * dx + m.cx;
            py = m.fy * dy + m.cy;
        }

        double distortion_jacobian_det(const PackedLensModel& m, const double a, const double b) {
            if (m.kind == core::ProjectionKind::Pinhole)
                return 1.0;
            if (m.kind == core::ProjectionKind::Fisheye) {
                double xx = 1.0, xy = 0.0, yx = 0.0, yy = 1.0;
                core::detail::thin_prism_fisheye_jacobian(m.k.data(), a, b, xx, xy, yx, yy);
                return xx * yy - xy * yx;
            }
            // DistortedPerspective numerical/analytic Jacobian of (xd, yd) w.r.t. (a, b)
            constexpr double eps = 1e-6;
            double x0, y0, x1, y1, x2, y2;
            project_physical(m, a + eps, b, x1, y1);
            project_physical(m, a - eps, b, x0, y0);
            const double jxx = (x1 - x0) / (2.0 * eps * m.fx);
            const double jyx = (y1 - y0) / (2.0 * eps * m.fy);
            project_physical(m, a, b + eps, x2, y2);
            project_physical(m, a, b - eps, x0, y0);
            const double jxy = (x2 - x0) / (2.0 * eps * m.fx);
            const double jyy = (y2 - y0) / (2.0 * eps * m.fy);
            return jxx * jyy - jxy * jyx;
        }

        bool unproject_physical(const PackedLensModel& m, const double px, const double py,
                                double& out_a, double& out_b) {
            const double target_x = (px - m.cx) / m.fx;
            const double target_y = (py - m.cy) / m.fy;
            if (m.kind == core::ProjectionKind::Pinhole) {
                out_a = target_x;
                out_b = target_y;
                return std::hypot(out_a, out_b) < 0.96 * m.domain_limit;
            }
            double a = target_x;
            double b = target_y;
            const double max_r = 0.96 * m.domain_limit;
            if (const double r0 = std::hypot(a, b); r0 > 0.85 * max_r) {
                const double s = (0.85 * max_r) / r0;
                a *= s;
                b *= s;
            }
            for (int iter = 0; iter < 15; ++iter) {
                double rx = 0.0, ry = 0.0;
                project_physical(m, a, b, rx, ry);
                const double ex = (rx - px) / m.fx;
                const double ey = (ry - py) / m.fy;
                if (std::hypot(ex * m.fx, ey * m.fy) < 1e-6) {
                    const double det = distortion_jacobian_det(m, a, b);
                    if (det > 0.25 && std::hypot(a, b) < max_r) {
                        out_a = a;
                        out_b = b;
                        return true;
                    }
                    return false;
                }
                double xx = 1.0, xy = 0.0, yx = 0.0, yy = 1.0;
                if (m.kind == core::ProjectionKind::Fisheye) {
                    core::detail::thin_prism_fisheye_jacobian(m.k.data(), a, b, xx, xy, yx, yy);
                } else {
                    constexpr double eps = 1e-6;
                    double p1x, p1y, p0x, p0y;
                    project_physical(m, a + eps, b, p1x, p1y);
                    project_physical(m, a - eps, b, p0x, p0y);
                    xx = (p1x - p0x) / (2.0 * eps * m.fx);
                    yx = (p1y - p0y) / (2.0 * eps * m.fy);
                    project_physical(m, a, b + eps, p1x, p1y);
                    project_physical(m, a, b - eps, p0x, p0y);
                    xy = (p1x - p0x) / (2.0 * eps * m.fx);
                    yy = (p1y - p0y) / (2.0 * eps * m.fy);
                }
                const double det = xx * yy - xy * yx;
                if (!(det > 0.1) || !std::isfinite(det))
                    return false;
                double da = (yy * ex - xy * ey) / det;
                double db = (-yx * ex + xx * ey) / det;
                const double step = std::hypot(da, db);
                if (step > 0.25) {
                    da *= 0.25 / step;
                    db *= 0.25 / step;
                }
                a -= da;
                b -= db;
                if (const double r = std::hypot(a, b); !std::isfinite(r) || r >= m.domain_limit)
                    return false;
            }
            double rx = 0.0, ry = 0.0;
            project_physical(m, a, b, rx, ry);
            if (std::hypot(rx - px, ry - py) < 1e-3 &&
                distortion_jacobian_det(m, a, b) > 0.25 &&
                std::hypot(a, b) < max_r) {
                out_a = a;
                out_b = b;
                return true;
            }
            return false;
        }

        bool solve_linear_system(int n, std::array<std::array<double, kMaxPhysParams>, kMaxPhysParams> A,
                                 std::array<double, kMaxPhysParams> b, std::array<double, kMaxPhysParams>& x) {
            x.fill(0.0);
            for (int col = 0; col < n; ++col) {
                int pivot = col;
                double best = std::abs(A[static_cast<size_t>(col)][static_cast<size_t>(col)]);
                for (int r = col + 1; r < n; ++r) {
                    const double v = std::abs(A[static_cast<size_t>(r)][static_cast<size_t>(col)]);
                    if (v > best) {
                        best = v;
                        pivot = r;
                    }
                }
                if (!(best > 1e-12) || !std::isfinite(best))
                    return false;
                if (pivot != col) {
                    std::swap(A[static_cast<size_t>(col)], A[static_cast<size_t>(pivot)]);
                    std::swap(b[static_cast<size_t>(col)], b[static_cast<size_t>(pivot)]);
                }
                const double diag = A[static_cast<size_t>(col)][static_cast<size_t>(col)];
                for (int r = col + 1; r < n; ++r) {
                    const double factor = A[static_cast<size_t>(r)][static_cast<size_t>(col)] / diag;
                    A[static_cast<size_t>(r)][static_cast<size_t>(col)] = 0.0;
                    for (int c = col + 1; c < n; ++c)
                        A[static_cast<size_t>(r)][static_cast<size_t>(c)] -=
                            factor * A[static_cast<size_t>(col)][static_cast<size_t>(c)];
                    b[static_cast<size_t>(r)] -= factor * b[static_cast<size_t>(col)];
                }
            }
            for (int r = n - 1; r >= 0; --r) {
                double sum = b[static_cast<size_t>(r)];
                for (int c = r + 1; c < n; ++c)
                    sum -= A[static_cast<size_t>(r)][static_cast<size_t>(c)] * x[static_cast<size_t>(c)];
                const double val = sum / A[static_cast<size_t>(r)][static_cast<size_t>(r)];
                if (!std::isfinite(val))
                    return false;
                x[static_cast<size_t>(r)] = val;
            }
            return true;
        }
    } // namespace

    bool CalibrationCorrection::fit_physical_intrinsics_step(
        const PhysicalLensParams& nominal,
        PhysicalLensParams& current,
        const std::array<float, 2 * grid * grid>& delta_u_mrad,
        const std::array<float, grid * grid>& control_weights,
        float* const out_max_step_px,
        float* const out_max_total_px) {
        if (out_max_step_px)
            *out_max_step_px = 0.0f;
        if (out_max_total_px)
            *out_max_total_px = 0.0f;

        PackedLensModel nom_m{}, cur_m{};
        if (!pack_physical_lens(nominal, nom_m) || !pack_physical_lens(current, cur_m))
            return false;
        if (nominal.model != current.model || nominal.width != current.width || nominal.height != current.height)
            return false;

        // Parameter layout for this camera model:
        //  PINHOLE (no distortion): [fx, fy, cx, cy] (4)
        //  DistortedPerspective:    [fx, fy, cx, cy, k1..kR (3 or 6), p1, p2 (if tangential==2)] (<= 12)
        //  FISHEYE:                 [fx, fy, cx, cy, k1, k2, k3, k4] (8)
        //  THIN_PRISM_FISHEYE:      [fx, fy, cx, cy, k1, k2, k3, k4, p1, p2, sx1, sy1] (12)
        int num_params = 4;
        int n_rad_opt = 0;
        int n_tan_opt = 0;
        if (current.model == core::CameraModelType::PINHOLE) {
            n_rad_opt = static_cast<int>(current.radial.size());
            n_tan_opt = static_cast<int>(current.tangential.size());
            num_params = 4 + n_rad_opt + n_tan_opt;
        } else if (current.model == core::CameraModelType::FISHEYE) {
            n_rad_opt = 4;
            num_params = 8;
        } else if (current.model == core::CameraModelType::THIN_PRISM_FISHEYE) {
            n_rad_opt = 4;
            n_tan_opt = 4; // p1, p2, sx1, sy1
            num_params = 12;
        }
        if (num_params > kMaxPhysParams)
            return false;

        auto extract_theta = [&](const PhysicalLensParams& p) {
            std::array<double, kMaxPhysParams> th{};
            th[0] = p.fx;
            th[1] = p.fy;
            th[2] = p.cx;
            th[3] = p.cy;
            for (int i = 0; i < n_rad_opt; ++i)
                th[static_cast<size_t>(4 + i)] = i < static_cast<int>(p.radial.size()) ? static_cast<double>(p.radial[static_cast<size_t>(i)]) : 0.0;
            for (int i = 0; i < n_tan_opt; ++i)
                th[static_cast<size_t>(4 + n_rad_opt + i)] = i < static_cast<int>(p.tangential.size()) ? static_cast<double>(p.tangential[static_cast<size_t>(i)]) : 0.0;
            return th;
        };
        auto apply_theta = [&](const PhysicalLensParams& base, const std::array<double, kMaxPhysParams>& th) {
            PhysicalLensParams out = base;
            out.fx = th[0];
            out.fy = th[1];
            out.cx = th[2];
            out.cy = th[3];
            if (n_rad_opt > 0 && static_cast<int>(out.radial.size()) < n_rad_opt)
                out.radial.resize(static_cast<size_t>(n_rad_opt), 0.0f);
            for (int i = 0; i < n_rad_opt; ++i)
                out.radial[static_cast<size_t>(i)] = static_cast<float>(th[static_cast<size_t>(4 + i)]);
            if (n_tan_opt > 0 && static_cast<int>(out.tangential.size()) < n_tan_opt)
                out.tangential.resize(static_cast<size_t>(n_tan_opt), 0.0f);
            for (int i = 0; i < n_tan_opt; ++i)
                out.tangential[static_cast<size_t>(i)] = static_cast<float>(th[static_cast<size_t>(4 + n_rad_opt + i)]);
            return out;
        };

        float max_ctrl_w = 0.0f;
        for (const float w : control_weights) {
            if (std::isfinite(w) && w > max_ctrl_w)
                max_ctrl_w = w;
        }
        if (!(max_ctrl_w > 0.0f))
            return false;

        struct Sample {
            double a, b;
            double w;
            double dux, duy;
            std::array<double, kMaxPhysParams> jx{};
            std::array<double, kMaxPhysParams> jy{};
        };
        constexpr int kSamples = 17;
        std::vector<Sample> samples;
        samples.reserve(kSamples * kSamples);

        const int cells = grid - 1;
        const double sx_px = 0.001 * cur_m.fx;
        const double sy_px = 0.001 * cur_m.fy;
        std::array<double, kMaxPhysParams> col_energy{};
        double sum_w = 0.0;

        for (int sy_idx = 0; sy_idx < kSamples; ++sy_idx) {
            const double py = (static_cast<double>(sy_idx) + 0.5) * static_cast<double>(current.height) / kSamples;
            const double gy = std::clamp((py * cells) / static_cast<double>(current.height), 0.0, static_cast<double>(cells) - 1e-6);
            const int cy_i = std::min(static_cast<int>(gy), cells - 1);
            const double fv = gy - cy_i;
            for (int sx_idx = 0; sx_idx < kSamples; ++sx_idx) {
                const double px = (static_cast<double>(sx_idx) + 0.5) * static_cast<double>(current.width) / kSamples;
                const double gx = std::clamp((px * cells) / static_cast<double>(current.width), 0.0, static_cast<double>(cells) - 1e-6);
                const int cx_i = std::min(static_cast<int>(gx), cells - 1);
                const double fu = gx - cx_i;

                const double w00 = (1.0 - fu) * (1.0 - fv);
                const double w10 = fu * (1.0 - fv);
                const double w01 = (1.0 - fu) * fv;
                const double w11 = fu * fv;
                const int idx00 = cy_i * grid + cx_i;
                const int idx10 = idx00 + 1;
                const int idx01 = idx00 + grid;
                const int idx11 = idx01 + 1;

                const double w =
                    w00 * control_weights[static_cast<size_t>(idx00)] +
                    w10 * control_weights[static_cast<size_t>(idx10)] +
                    w01 * control_weights[static_cast<size_t>(idx01)] +
                    w11 * control_weights[static_cast<size_t>(idx11)];
                if (!(w > 1e-3 * static_cast<double>(max_ctrl_w)))
                    continue;

                double a = 0.0, b = 0.0;
                if (!unproject_physical(cur_m, px, py, a, b))
                    continue;

                const double dx_mrad =
                    w00 * delta_u_mrad[static_cast<size_t>(2 * idx00)] +
                    w10 * delta_u_mrad[static_cast<size_t>(2 * idx10)] +
                    w01 * delta_u_mrad[static_cast<size_t>(2 * idx01)] +
                    w11 * delta_u_mrad[static_cast<size_t>(2 * idx11)];
                const double dy_mrad =
                    w00 * delta_u_mrad[static_cast<size_t>(2 * idx00 + 1)] +
                    w10 * delta_u_mrad[static_cast<size_t>(2 * idx10 + 1)] +
                    w01 * delta_u_mrad[static_cast<size_t>(2 * idx01 + 1)] +
                    w11 * delta_u_mrad[static_cast<size_t>(2 * idx11 + 1)];
                if (!std::isfinite(dx_mrad) || !std::isfinite(dy_mrad))
                    continue;

                Sample s{};
                s.a = a;
                s.b = b;
                s.w = w;
                s.dux = dx_mrad * sx_px;
                s.duy = dy_mrad * sy_px;

                double cur_px = 0.0, cur_py = 0.0;
                project_physical(cur_m, a, b, cur_px, cur_py);
                const double dx_norm = (cur_px - cur_m.cx) / cur_m.fx;
                const double dy_norm = (cur_py - cur_m.cy) / cur_m.fy;
                s.jx[0] = dx_norm;
                s.jy[1] = dy_norm;
                s.jx[2] = 1.0;
                s.jy[3] = 1.0;

                if (current.model == core::CameraModelType::PINHOLE) {
                    const double r2 = a * a + b * b;
                    const double r4 = r2 * r2;
                    const double r6 = r4 * r2;
                    const double num = 1.0 + cur_m.k[0] * r2 + cur_m.k[1] * r4 + cur_m.k[2] * r6;
                    const double den = 1.0 + cur_m.k[3] * r2 + cur_m.k[4] * r4 + cur_m.k[5] * r6;
                    const double rad = num / den;
                    const double rpow[3] = {r2, r4, r6};
                    for (int i = 0; i < std::min(3, n_rad_opt); ++i) {
                        s.jx[static_cast<size_t>(4 + i)] = cur_m.fx * a * rpow[i] / den;
                        s.jy[static_cast<size_t>(4 + i)] = cur_m.fy * b * rpow[i] / den;
                    }
                    for (int i = 3; i < n_rad_opt; ++i) {
                        s.jx[static_cast<size_t>(4 + i)] = -cur_m.fx * a * rad * rpow[i - 3] / den;
                        s.jy[static_cast<size_t>(4 + i)] = -cur_m.fy * b * rad * rpow[i - 3] / den;
                    }
                    if (n_tan_opt == 2) {
                        const size_t p_base = static_cast<size_t>(4 + n_rad_opt);
                        s.jx[p_base] = cur_m.fx * 2.0 * a * b;
                        s.jy[p_base] = cur_m.fy * (r2 + 2.0 * b * b);
                        s.jx[p_base + 1] = cur_m.fx * (r2 + 2.0 * a * a);
                        s.jy[p_base + 1] = cur_m.fy * 2.0 * a * b;
                    }
                } else {
                    const double r2 = a * a + b * b;
                    double rp = r2;
                    for (int i = 0; i < 4; ++i) {
                        s.jx[static_cast<size_t>(4 + i)] = cur_m.fx * a * rp;
                        s.jy[static_cast<size_t>(4 + i)] = cur_m.fy * b * rp;
                        rp *= r2;
                    }
                    if (current.model == core::CameraModelType::THIN_PRISM_FISHEYE) {
                        s.jx[8] = cur_m.fx * 2.0 * a * b;
                        s.jy[8] = cur_m.fy * (r2 + 2.0 * b * b);
                        s.jx[9] = cur_m.fx * (r2 + 2.0 * a * a);
                        s.jy[9] = cur_m.fy * 2.0 * a * b;
                        s.jx[10] = cur_m.fx * r2;
                        s.jy[10] = 0.0;
                        s.jx[11] = 0.0;
                        s.jy[11] = cur_m.fy * r2;
                    }
                }

                for (int j = 0; j < num_params; ++j) {
                    col_energy[static_cast<size_t>(j)] +=
                        w * (s.jx[static_cast<size_t>(j)] * s.jx[static_cast<size_t>(j)] +
                             s.jy[static_cast<size_t>(j)] * s.jy[static_cast<size_t>(j)]);
                }
                sum_w += w;
                samples.push_back(s);
            }
        }

        if (samples.size() < static_cast<size_t>(num_params + 4) || !(sum_w > 0.0))
            return false;

        std::array<double, kMaxPhysParams> scale{};
        std::array<double, kMaxPhysParams> lambda_step{};
        std::array<double, kMaxPhysParams> lambda_prior{};
        for (int j = 0; j < num_params; ++j) {
            scale[static_cast<size_t>(j)] = std::sqrt(col_energy[static_cast<size_t>(j)] / sum_w);
            if (j < 2) {
                lambda_step[static_cast<size_t>(j)] = 0.05;
                lambda_prior[static_cast<size_t>(j)] = 0.0001;
            } else if (j < 4) {
                // Keep principal point tightly regularized so it stays orthogonal to rigid rotation.
                lambda_step[static_cast<size_t>(j)] = 0.25;
                lambda_prior[static_cast<size_t>(j)] = 0.002;
            } else if (j < 6 || (current.model == core::CameraModelType::THIN_PRISM_FISHEYE && (j == 8 || j == 9)) ||
                       (current.model == core::CameraModelType::PINHOLE && j >= 4 + n_rad_opt)) {
                lambda_step[static_cast<size_t>(j)] = 0.10;
                lambda_prior[static_cast<size_t>(j)] = 0.0002;
            } else {
                lambda_step[static_cast<size_t>(j)] = 0.25;
                lambda_prior[static_cast<size_t>(j)] = 0.001;
            }
        }

        const auto th_nom = extract_theta(nominal);
        const auto th_cur = extract_theta(current);

        std::array<std::array<double, kMaxPhysParams>, kMaxPhysParams> H{};
        std::array<double, kMaxPhysParams> rhs{};
        for (const auto& s : samples) {
            const double wn = s.w / sum_w;
            for (int j = 0; j < num_params; ++j) {
                const double sj = scale[static_cast<size_t>(j)];
                if (!(sj > 1e-8))
                    continue;
                const double jx_j = s.jx[static_cast<size_t>(j)] / sj;
                const double jy_j = s.jy[static_cast<size_t>(j)] / sj;
                rhs[static_cast<size_t>(j)] += wn * (jx_j * s.dux + jy_j * s.duy);
                for (int k = j; k < num_params; ++k) {
                    const double sk = scale[static_cast<size_t>(k)];
                    if (!(sk > 1e-8))
                        continue;
                    H[static_cast<size_t>(j)][static_cast<size_t>(k)] +=
                        wn * (jx_j * (s.jx[static_cast<size_t>(k)] / sk) +
                              jy_j * (s.jy[static_cast<size_t>(k)] / sk));
                }
            }
        }
        for (int j = 0; j < num_params; ++j) {
            for (int k = 0; k < j; ++k)
                H[static_cast<size_t>(j)][static_cast<size_t>(k)] = H[static_cast<size_t>(k)][static_cast<size_t>(j)];
            const double sj = scale[static_cast<size_t>(j)];
            if (!(sj > 1e-8)) {
                H[static_cast<size_t>(j)][static_cast<size_t>(j)] = 1.0;
                rhs[static_cast<size_t>(j)] = 0.0;
            } else {
                H[static_cast<size_t>(j)][static_cast<size_t>(j)] +=
                    lambda_step[static_cast<size_t>(j)] + lambda_prior[static_cast<size_t>(j)];
                rhs[static_cast<size_t>(j)] -=
                    lambda_prior[static_cast<size_t>(j)] * (th_cur[static_cast<size_t>(j)] - th_nom[static_cast<size_t>(j)]) * sj;
            }
        }

        std::array<double, kMaxPhysParams> dz{};
        if (!solve_linear_system(num_params, H, rhs, dz))
            return false;

        std::array<double, kMaxPhysParams> dth{};
        for (int j = 0; j < num_params; ++j) {
            const double sj = scale[static_cast<size_t>(j)];
            dth[static_cast<size_t>(j)] = (sj > 1e-8) ? (dz[static_cast<size_t>(j)] / sj) : 0.0;
            if (!std::isfinite(dth[static_cast<size_t>(j)]))
                return false;
        }

        const double short_side = static_cast<double>(std::min(current.width, current.height));
        const double max_total_limit = static_cast<double>(kSharedReach) * short_side;
        constexpr double kMaxStepPx = 0.35;

        // Build a weight-independent validation ray set spanning the entire valid sensor domain
        // (up to 200 deg FoV for fisheye lenses, covering all physical pixels including corners
        // of equidistant/wide lenses while excluding unphysical >200 deg black corners outside
        // inscribed 360 fisheye circles) so high-order distortion terms cannot extrapolate
        // beyond step or cumulative trust bounds outside observed regions.
        std::vector<std::array<double, 2>> domain_rays;
        constexpr int kValGrid = 17;
        const double max_val_r =
            (cur_m.kind == core::ProjectionKind::Fisheye) ? std::min(0.96 * cur_m.domain_limit, 1.75) : (0.96 * cur_m.domain_limit);
        domain_rays.reserve(static_cast<size_t>(kValGrid * kValGrid) + samples.size());
        for (int vy = 0; vy < kValGrid; ++vy) {
            const double py = (static_cast<double>(vy) * (static_cast<double>(current.height) - 1.0)) / (kValGrid - 1);
            for (int vx = 0; vx < kValGrid; ++vx) {
                const double px = (static_cast<double>(vx) * (static_cast<double>(current.width) - 1.0)) / (kValGrid - 1);
                double a = 0.0, b = 0.0;
                if (unproject_physical(cur_m, px, py, a, b) && std::hypot(a, b) <= max_val_r) {
                    domain_rays.push_back({a, b});
                }
            }
        }
        for (const auto& s : samples) {
            domain_rays.push_back({s.a, s.b});
        }
        if (domain_rays.empty())
            return false;

        double step_scale = 1.0;
        for (int attempt = 0; attempt < 8; ++attempt) {
            std::array<double, kMaxPhysParams> th_cand = th_cur;
            for (int j = 0; j < num_params; ++j)
                th_cand[static_cast<size_t>(j)] += step_scale * dth[static_cast<size_t>(j)];

            // Sanity bounds relative to nominal calibration
            const bool bounds_ok =
                std::abs(th_cand[0] / nom_m.fx - 1.0) <= 0.04 &&
                std::abs(th_cand[1] / nom_m.fy - 1.0) <= 0.04 &&
                std::abs(th_cand[2] - nom_m.cx) <= 0.015 * short_side &&
                std::abs(th_cand[3] - nom_m.cy) <= 0.015 * short_side;
            if (!bounds_ok) {
                step_scale *= 0.5;
                continue;
            }
            const PhysicalLensParams cand_params = apply_theta(current, th_cand);
            PackedLensModel cand_m{};
            if (!pack_physical_lens(cand_params, cand_m) ||
                cand_m.domain_limit < 0.90 * nom_m.domain_limit) {
                step_scale *= 0.5;
                continue;
            }

            double max_step = 0.0;
            double max_total = 0.0;
            bool geom_ok = true;
            for (const auto& ray : domain_rays) {
                const double ra = ray[0];
                const double rb = ray[1];
                if (distortion_jacobian_det(cand_m, ra, rb) <= 0.25) {
                    geom_ok = false;
                    break;
                }
                double c_px, c_py, cur_px, cur_py, n_px, n_py;
                project_physical(cand_m, ra, rb, c_px, c_py);
                project_physical(cur_m, ra, rb, cur_px, cur_py);
                project_physical(nom_m, ra, rb, n_px, n_py);
                if (!std::isfinite(c_px) || !std::isfinite(c_py)) {
                    geom_ok = false;
                    break;
                }
                max_step = std::max(max_step, std::hypot(c_px - cur_px, c_py - cur_py));
                max_total = std::max(max_total, std::hypot(c_px - n_px, c_py - n_py));
            }
            if (!geom_ok) {
                step_scale *= 0.5;
                continue;
            }
            if (max_step > kMaxStepPx) {
                step_scale *= 0.90 * (kMaxStepPx / max_step);
                continue;
            }
            if (max_total > max_total_limit) {
                step_scale *= 0.5;
                continue;
            }
            current = cand_params;
            if (out_max_step_px)
                *out_max_step_px = static_cast<float>(max_step);
            if (out_max_total_px)
                *out_max_total_px = static_cast<float>(max_total);
            return true;
        }
        return false;
    }

    CalibrationCorrection::Lens CalibrationCorrection::lens(CameraModelType model, float fx, float fy, int width, int height) {
        // An equirectangular camera carries only a placeholder focal length.
        if (model == CameraModelType::EQUIRECTANGULAR)
            return {static_cast<float>(width / (2 * std::numbers::pi)), static_cast<float>(height / std::numbers::pi), true};
        return {fx, fy, false};
    }

    float CalibrationCorrection::update_scale(const int iteration, const int iterations) {
        if (iterations <= 0)
            return 0.f;
        // Smoothstep from full updates at halfway to fixed targets for the last quarter.
        const double t = std::clamp(3.0 - 4.0 * iteration / iterations, 0.0, 1.0);
        return static_cast<float>(t * t * (3.0 - 2.0 * t));
    }

    float CalibrationCorrection::shared_update_scale(const int iteration, const int iterations) {
        if (iterations <= 0)
            return 0.f;
        // Full updates through 40%, smoothstep taper to zero at 60%, frozen for the last 40%.
        const double t = std::clamp(3.0 - 5.0 * iteration / iterations, 0.0, 1.0);
        return static_cast<float>(t * t * (3.0 - 2.0 * t));
    }

    bool CalibrationCorrection::report_due(int iteration, int total_iterations, int start_iteration) {
        return iteration >= start_iteration &&
               (iteration == total_iterations || iteration % std::max(1, total_iterations / 15) == 0);
    }

    Tensor CalibrationCorrection::align_for_scoring(const Tensor& render, const Tensor& photo, const Tensor& mask,
                                                    Tensor& displacement, Tensor* raw) {
        struct Level {
            Tensor render, photo, mask;
        };
        // A brightness difference must not be explained by a shift along a weak gradient,
        // so the fit registers against the photograph lifted to the render's mean level.
        Tensor offset = render - photo;
        if (mask.is_valid()) {
            const Tensor included = mask.gt(0.f).to(DataType::Float32);
            const float share = included.mean().item();
            offset = share > 0.f ? (offset * included.unsqueeze(0)).mean({1, 2}, true) / share : Tensor{};
        } else {
            offset = offset.mean({1, 2}, true);
        }
        std::vector<Level> levels{{render.contiguous(), (offset.is_valid() ? photo + offset : photo).contiguous(),
                                   mask.is_valid() ? mask.contiguous() : Tensor{}}};
        const auto half = [](const Tensor& image) {
            return nn::avg_pool2d(image.unsqueeze(0), 2, 2, 2, 2, 0, 0).squeeze(0);
        };
        while (levels.size() < 4) {
            const auto& level = levels.back();
            if (std::min(level.render.shape()[1], level.render.shape()[2]) / 2 < 48)
                break;
            // Only fully included boxes can contribute a coarse registration residual.
            Tensor included;
            if (level.mask.is_valid())
                included = half(level.mask.gt(0.f).to(DataType::Float32).unsqueeze(0)).squeeze(0).ge(1.f);
            levels.push_back({half(level.render), half(level.photo), std::move(included)});
        }

        CalibrationCorrection fit(1, scoring_step);
        Tensor unused_mask, structure, edge, no_gradient;
        auto sample = [&](const Tensor& source, float scale) {
            return fit.sample_image(0, scale, scale, 0, 0, source, source, unused_mask, structure, edge, true);
        };
        for (int level = static_cast<int>(levels.size()) - 1; level >= 0; --level) {
            const auto& images = levels[level];
            images.photo.sync_to_stream(getCurrentCUDAStream());
            if (images.mask.is_valid())
                images.mask.sync_to_stream(getCurrentCUDAStream());
            // The field stays in full-resolution pixels across all pyramid levels.
            for (int iteration = 0; iteration < 10; ++iteration) {
                sample(images.render, std::ldexp(1.f, -level));
                fit.accumulate(images.photo, no_gradient, images.mask, 0.f);
                fit.update();
            }
        }
        displacement = fit.field_;
        if (raw && raw->is_valid()) {
            sample(raw->contiguous(), 1.f);
            *raw = std::move(fit.image_);
        }
        return sample(levels.front().render, 1.f);
    }

    void CalibrationCorrection::report(int iteration) const {
        const auto field = field_.to_vector();
        std::vector<float> lengths;
        size_t moved = 0;
        constexpr int stride = 2 * grid * grid;
        for (size_t row = 0; row < field.size(); row += stride) {
            if (std::all_of(field.begin() + row, field.begin() + row + stride, [](float v) { return v == 0; }))
                continue;
            ++moved;
            for (size_t i = row; i < row + stride; i += 2)
                lengths.push_back(std::hypot(field[i], field[i + 1]));
        }
        if (lengths.empty())
            lengths.push_back(0);
        std::sort(lengths.begin(), lengths.end());
        if (is_shared()) {
            LOG_INFO("Calibration correction (shared per-lens) at {}: {} of {} lens rows moved (batch={}), |u| median {:.4f}, p95 {:.4f}, max {:.4f} mrad",
                     iteration, moved, field_.shape()[0], shared_batch_size_,
                     lengths[(lengths.size() - 1) / 2], lengths[(lengths.size() - 1) * 95 / 100], lengths.back());
        } else {
            LOG_INFO("Calibration correction at {}: {} rows moved, |u| median {:.4f}, p95 {:.4f}, max {:.4f} mrad",
                     iteration, moved, lengths[(lengths.size() - 1) / 2], lengths[(lengths.size() - 1) * 95 / 100], lengths.back());
        }
    }
} // namespace lfs::training
