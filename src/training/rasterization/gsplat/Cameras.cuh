// Some of the code are referenced from 3DGRUT codebase.
// https://github.com/nv-tlabs/3dgrut
#pragma once

#include <array>
#include <cmath>
#include <limits>

// cuda.h defines CUDA_VERSION which GLM needs to detect CUDA version properly
// Must be included before any GLM headers. Host builds of this header compile without it.
#ifdef __CUDACC__
#include <cuda.h>
#endif

// Silence warnings / errors of the form
//
// __device__ / __host__ annotation is ignored on a function("XXX") that is
// explicitly defaulted on its first declaration
//
// in GLM
#define GLM_ENABLE_EXPERIMENTAL
#pragma nv_diag_suppress = esa_on_defaulted_function_ignored
#include <glm/gtx/matrix_operation.hpp> // needs define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/quaternion.hpp>       // glm rotate
#pragma nv_diag_default = esa_on_defaulted_function_ignored

#include "Cameras.h"

template <typename T, std::size_t N>
__device__ std::array<T, N> make_array(const T* ptr) {
    std::array<T, N> arr;
#pragma unroll
    for (std::size_t i = 0; i < N; ++i) {
        arr[i] = ptr[i];
    }
    return arr;
}

struct RollingShutterParameters {
    glm::fvec3 t_start;
    glm::fquat q_start;
    glm::fvec3 t_end;
    glm::fquat q_end;

    __device__
    RollingShutterParameters(const float* se3_start, const float* se3_end) {
        // input is row-major, but glm is column-major
        q_start = glm::quat_cast(glm::mat3(
            se3_start[0],
            se3_start[4],
            se3_start[8],
            se3_start[1],
            se3_start[5],
            se3_start[9],
            se3_start[2],
            se3_start[6],
            se3_start[10]));
        t_start = glm::fvec3(se3_start[3], se3_start[7], se3_start[11]);

        if (se3_end == nullptr) {
            q_end = q_start;
            t_end = t_start;
        } else {
            q_end = glm::quat_cast(glm::mat3(
                se3_end[0],
                se3_end[4],
                se3_end[8],
                se3_end[1],
                se3_end[5],
                se3_end[9],
                se3_end[2],
                se3_end[6],
                se3_end[10]));
            t_end = glm::fvec3(se3_end[3], se3_end[7], se3_end[11]);
        }
    }
};

// ---------------------------------------------------------------------------------------------

// Math helpers (polynomial evaluation / stable norms)

inline __device__ float numerically_stable_norm2(float x, float y) {
    // Computes 2-norm of a [x,y] vector in a numerically stable way
    auto const abs_x = std::fabs(x);
    auto const abs_y = std::fabs(y);
    auto const min = std::fmin(abs_x, abs_y);
    auto const max = std::fmax(abs_x, abs_y);

    if (max <= 0.f)
        return 0.f;

    auto const min_max_ratio = min / max;
    return max * std::sqrt(1.f + min_max_ratio * min_max_ratio);
}

template <size_t N_COEFFS>
inline __host__ __device__ float
eval_poly_horner(std::array<float, N_COEFFS> const& poly, float x) {
    // Evaluates a polynomial y=f(x) with
    //
    // f(x) = c_0*x^0 + c_1*x^1 + c_2*x^2 + c_3*x^3 + c_4*x^4 ...
    //
    // given by poly_coefficients c_i at points x using numerically stable
    // Horner scheme.
    //
    // The degree of the polynomial is N_COEFFS - 1

    auto y = float{0};
    for (auto cit = poly.rbegin(); cit != poly.rend(); ++cit)
        y = x * y + (*cit);
    return y;
}

template <size_t N_COEFFS>
inline __host__ __device__ float
eval_poly_odd_horner(std::array<float, N_COEFFS> const& poly_odd, float x) {
    // Evaluates an odd-only polynomial y=f(x) with
    //
    // f(x) = c_0*x^1 + c_1*x^3 + c_2*x^5 + c_3*x^7 + c_4*x^9 ...
    //
    // given by poly_coefficients c_i at points x using numerically stable
    // Horner scheme.
    //
    // The degree of the polynomial is 2*N_COEFFS - 1

    return x * eval_poly_horner(
                   poly_odd, x * x); // evaluate x^2-based "regular" polynomial after facting out
                                     // one x term
}

template <size_t N_COEFFS>
inline __host__ __device__ float
eval_poly_even_horner(std::array<float, N_COEFFS> const& poly_even, float x) {
    // Evaluates an even-only polynomial y=f(x) with
    //
    // f(x) = c_0 + c_1*x^2 + c_2*x^4 + c_3*x^6 + c_4*x^8 ...
    //
    // given by poly_coefficients c_i at points x using numerically stable
    // Horner scheme.
    //
    // The degree of the polynomial is 2*(N_COEFFS - 1)

    return eval_poly_horner(
        poly_even, x * x); // evaluate x^2-substituted "regular" polynomial
}

// Enum to represent the type of polynomial
enum class PolynomialType {
    FULL, // Represents a full polynomial with all terms
    EVEN, // Represents an even-only polynomial
    ODD   // Represents an odd-only polynomial
};

template <PolynomialType POLYNOMIAL_TYPE, size_t N_COEFFS>
struct PolynomialProxy {
    std::array<float, N_COEFFS> const& coeffs;

    // Evaluate the polynomial using Horner's method based on the polynomial
    // type
    inline __host__ __device__ float eval_horner(float x) const {
        if constexpr (POLYNOMIAL_TYPE == PolynomialType::FULL) {
            // Evaluate a full polynomial
            return eval_poly_horner(coeffs, x);
        } else if constexpr (POLYNOMIAL_TYPE == PolynomialType::EVEN) {
            // Evaluate an even-only polynomial
            return eval_poly_even_horner(coeffs, x);
        } else if constexpr (POLYNOMIAL_TYPE == PolynomialType::ODD) {
            // Evaluate an odd-only polynomial
            return eval_poly_odd_horner(coeffs, x);
        }
    }
};

template <
    size_t N_NEWTON_ITERATIONS,
    class PolyProxy,
    class DPolyProxy,
    class TInvPolyApproxProxy>
inline __host__ __device__ float eval_poly_inverse_horner_newton(
    PolyProxy const& poly,
    DPolyProxy const& dpoly,
    TInvPolyApproxProxy const& inv_poly_approx,
    float y,
    bool& converged) {
    // Evaluates the inverse x = f^{-1}(y) of a reference polynomial y=f(x)
    // (given by poly_coefficients) at points y using numerically stable Horner
    // scheme and Newton iterations starting from an approximate solution
    // \\hat{x} = \\hat{f}^{-1}(y) (given by inv_poly_approx) and the
    // polynomials derivative df/dx (given by poly_derivative_coefficients)

    static_assert(
        N_NEWTON_ITERATIONS >= 0, "Require at least a single Newton iteration");

    // approximation / starting points - also returned for zero iterations
    auto x = inv_poly_approx.eval_horner(y);

#pragma unroll
    for (auto j = 0; j < N_NEWTON_ITERATIONS; ++j) {
        auto const dfdx = dpoly.eval_horner(x);
        auto const residual = poly.eval_horner(x) - y;
        auto const dx = residual / dfdx;
        x -= dx;
        if (std::fabs(dx) < 1e-6f) {
            // Convergence check: if the change is small enough, we can stop
            converged = true;
            break;
        }
    }

    return x;
}

// ---------------------------------------------------------------------------------------------

// Camera models

/**
 * @brief Checks if a given image point is within the image bounds considering a
 * margin.
 *
 * This function determines whether a specified point in image coordinates lies
 * within the bounds of the image, taking into account a margin factor. The
 * margin is calculated as a fraction of the image resolution.
 *
 * @param image_point The point in image coordinates to check.
 * @param resolution The resolution of the image as an array where resolution[0]
 * is the width and resolution[1] is the height.
 * @param margin_factor The factor by which the margin is calculated. The margin
 * is computed as margin_factor * resolution.
 * @return true if the image point is within the image bounds considering the
 * margin, false otherwise.
 */
__forceinline__ __device__ bool image_point_in_image_bounds_margin(
    glm::vec2 const& image_point,
    std::array<uint32_t, 2> const& resolution,
    float margin_factor) {
    const float MARGIN_X = resolution[0] * margin_factor;
    const float MARGIN_Y = resolution[1] * margin_factor;
    bool valid = true;
    valid &= (-MARGIN_X) <= image_point.x &&
             image_point.x < (resolution[0] + MARGIN_X);
    valid &= (-MARGIN_Y) <= image_point.y &&
             image_point.y < (resolution[1] + MARGIN_Y);
    return valid;
}

struct WorldRay {
    glm::fvec3 ray_org;
    glm::fvec3 ray_dir;
    bool valid_flag;
};

struct CameraRay {
    glm::fvec3 ray_dir;
    bool valid_flag;
};

struct ShutterPose {
    glm::fvec3 t;
    glm::fquat q;

    inline __device__ auto camera_world_position() const -> glm::fvec3 {
        return glm::rotate(glm::inverse(q), -t);
    }

    inline __device__ auto camera_ray_to_world_ray(glm::fvec3 const& camera_ray) const -> WorldRay {
        auto const R_inv = glm::mat3_cast(glm::inverse(q));

        return {-R_inv * t, R_inv * camera_ray, true};
    }
};

inline __device__ auto interpolate_shutter_pose(
    float relative_frame_time,
    RollingShutterParameters const& rolling_shutter_parameters) -> ShutterPose {
    auto const t_start = rolling_shutter_parameters.t_start;
    auto const q_start = rolling_shutter_parameters.q_start;
    if (relative_frame_time == 0.f)
        return ShutterPose{t_start, q_start};
    auto const t_end = rolling_shutter_parameters.t_end;
    auto const q_end = rolling_shutter_parameters.q_end;
    // Interpolate a pose linearly for a relative frame time
    auto const t_rs =
        (1.f - relative_frame_time) * t_start + relative_frame_time * t_end;
    auto const q_rs = glm::slerp(q_start, q_end, relative_frame_time);
    return ShutterPose{t_rs, q_rs};
}

template <class DerivedCameraModel>
struct BaseCameraModel {
    // CRTP base class for all camera model types

    struct Parameters {
        std::array<uint32_t, 2> resolution;
        ShutterType shutter_type;
    };

    // Function to compute the relative frame time for a given image point based
    // on the shutter type
    inline __device__ auto
    shutter_relative_frame_time(glm::fvec2 const& image_point) const -> float {
        auto derived = static_cast<DerivedCameraModel const*>(this);

        auto t = 0.f;
        auto const& resolution = derived->parameters.resolution;
        switch (derived->parameters.shutter_type) {
        case ShutterType::ROLLING_TOP_TO_BOTTOM:
            t = std::floor(image_point.y) / (resolution[1] - 1);
            break;

        case ShutterType::ROLLING_LEFT_TO_RIGHT:
            t = std::floor(image_point.x) / (resolution[0] - 1);
            break;

        case ShutterType::ROLLING_BOTTOM_TO_TOP:
            t = (resolution[1] - std::ceil(image_point.y)) /
                (resolution[1] - 1);
            break;

        case ShutterType::ROLLING_RIGHT_TO_LEFT:
            t = (resolution[0] - std::ceil(image_point.x)) /
                (resolution[0] - 1);
            break;
        }

        return t;
    };

    inline __device__ auto image_point_to_world_ray_shutter_pose(
        glm::fvec2 const& image_point,
        RollingShutterParameters const& rolling_shutter_parameters) const -> WorldRay {
        // Unproject ray and transform to world using shutter pose

        auto derived = static_cast<DerivedCameraModel const*>(this);

        auto const camera_ray = derived->image_point_to_camera_ray(image_point);
        // If the camera ray is invalid, return an invalid world ray
        if (!camera_ray.valid_flag) {
            return {glm::fvec3{}, glm::fvec3{}, false};
        }

        return interpolate_shutter_pose(
                   shutter_relative_frame_time(image_point),
                   rolling_shutter_parameters)
            .camera_ray_to_world_ray(camera_ray.ray_dir);
    };

    struct ImagePointReturn {
        glm::fvec2 imagePoint;
        bool valid_flag;
    };

    template <size_t N_ROLLING_SHUTTER_ITERATIONS = 10>
    inline __device__ auto world_point_to_image_point_shutter_pose(
        glm::fvec3 const& world_point,
        RollingShutterParameters const& rolling_shutter_parameters,
        float margin_factor) const -> ImagePointReturn {
        // Perform rolling-shutter-based world point to image point projection /
        // optimization

        auto derived = static_cast<DerivedCameraModel const*>(this);

        auto const t_start = rolling_shutter_parameters.t_start;
        auto const q_start = rolling_shutter_parameters.q_start;
        auto const t_end = rolling_shutter_parameters.t_end;
        auto const q_end = rolling_shutter_parameters.q_end;

        // Always perform transformation using start pose
        auto const projection_start = derived->camera_ray_to_image_point(
            glm::rotate(q_start, world_point) + t_start, margin_factor);
        auto const& image_point_start = projection_start.imagePoint;
        auto const valid_start = projection_start.valid_flag;

        if (derived->parameters.shutter_type == ShutterType::GLOBAL) {
            // Exit early if we have a global shutter sensor
            return {{image_point_start.x, image_point_start.y}, valid_start};
        }

        // Do initial transformations using both start and end poses to
        // determine all candidate points and take union of valid projections as
        // iteration starting points
        auto const projection_end = derived->camera_ray_to_image_point(
            glm::rotate(q_end, world_point) + t_end, margin_factor);
        auto const& image_point_end = projection_end.imagePoint;
        auto const valid_end = projection_end.valid_flag;

        // This selection prefers points at the start-of-frame pose over
        // end-of-frame points
        auto init_image_point = glm::fvec2{};
        if (valid_start) {
            init_image_point = image_point_start;
        } else if (valid_end) {
            init_image_point = image_point_end;
        } else {
            // No valid projection at start or finish -> mark point as invalid.
            // Still return projection result at end of frame
            return {{image_point_end.x, image_point_end.y}, false};
        }

        // Compute the new timestamp and project again
        auto image_points_rs_prev = init_image_point;
        auto relative_frame_time = float{};
        auto t_rs = glm::fvec3{};
        auto q_rs = glm::fquat{};
#pragma unroll
        for (auto j = 0; j < N_ROLLING_SHUTTER_ITERATIONS; ++j) {
            relative_frame_time =
                shutter_relative_frame_time(image_points_rs_prev);

            t_rs = (1.f - relative_frame_time) * t_start +
                   relative_frame_time * t_end;
            q_rs = glm::slerp(q_start, q_end, relative_frame_time);

            auto const projection_rs = derived->camera_ray_to_image_point(
                glm::rotate(q_rs, world_point) + t_rs, margin_factor);
            image_points_rs_prev = projection_rs.imagePoint;
        }

        return {{image_points_rs_prev.x, image_points_rs_prev.y}, true};
    }
};

struct PerfectPinholeCameraModel : BaseCameraModel<PerfectPinholeCameraModel> {
    // OpenCV-like pinhole camera model without any distortion

    using Base = BaseCameraModel<PerfectPinholeCameraModel>;

    struct Parameters : Base::Parameters {
        std::array<float, 2> principal_point;
        std::array<float, 2> focal_length;
    };

    __device__ PerfectPinholeCameraModel(Parameters const& parameters)
        : parameters(parameters) {}

    Parameters parameters;

    inline __device__ auto camera_ray_to_image_point(
        glm::fvec3 const& cam_ray, float margin_factor) const -> typename Base::ImagePointReturn {
        auto image_point = glm::fvec2{0.f, 0.f};

        // Treat all the points behind the camera plane to invalid / projecting
        // to origin
        if (cam_ray.z <= 0.f)
            return {image_point, false};

        // Project using ideal pinhole model
        image_point =
            (glm::fvec2(cam_ray.x, cam_ray.y) / cam_ray.z) *
                glm::fvec2(
                    parameters.focal_length[0], parameters.focal_length[1]) +
            glm::fvec2(
                parameters.principal_point[0], parameters.principal_point[1]);

        // Check if the image points fall within the image, set points that have
        // too large distortion or fall outside the image sensor to invalid
        auto valid = true;
        valid &= image_point_in_image_bounds_margin(
            image_point, parameters.resolution, margin_factor);

        return {image_point, valid};
    }

    inline __device__ CameraRay image_point_to_camera_ray(glm::fvec2 image_point) const {
        // Transform the image point to uv coordinate
        auto const uv =
            (image_point -
             glm::fvec2{
                 parameters.principal_point[0], parameters.principal_point[1]}) /
            glm::fvec2{parameters.focal_length[0], parameters.focal_length[1]};

        // Unproject the image point to camera ray
        auto const camera_ray = glm::fvec3{uv.x, uv.y, 1.f};

        // Make sure ray is normalized
        return {camera_ray / length(camera_ray), true};
    }
};

template <size_t N_MAX_UNDISTORTION_ITERATIONS = 5>
struct OpenCVPinholeCameraModel
    : BaseCameraModel<OpenCVPinholeCameraModel<N_MAX_UNDISTORTION_ITERATIONS>> {
    // OpenCV-compatible pinhole camera model

    using Base = BaseCameraModel<
        OpenCVPinholeCameraModel<N_MAX_UNDISTORTION_ITERATIONS>>;

    struct Parameters : Base::Parameters {
        std::array<float, 2> principal_point;
        std::array<float, 2> focal_length;
        std::array<float, 6> radial_coeffs = {0.f};
        std::array<float, 2> tangential_coeffs = {0.f};
        std::array<float, 4> thin_prism_coeffs = {0.f};
    };

    __device__ OpenCVPinholeCameraModel(
        Parameters const& parameters,
        float stop_undistortion_square_error_px2 = 1e-12)
        : parameters(parameters),
          undistortion_stop_square_error_px2(stop_undistortion_square_error_px2) {}

    Parameters parameters;
    float undistortion_stop_square_error_px2;

    struct DistortionReturn {
        float icD;
        glm::fvec2 delta;
        float r2;
    };

    inline __device__ auto compute_distortion(glm::fvec2 const& uv) const -> DistortionReturn {
        // Computes the radial, tangential, and thin-prism distortion given the
        // camera ray
        auto const uv_squared = glm::fvec2(uv[0] * uv[0], uv[1] * uv[1]);
        auto const r2 = uv_squared.x + uv_squared.y;
        auto const a1 = 2.f * uv[0] * uv[1];
        auto const a2 = r2 + 2.f * uv_squared.x;
        auto const a3 = r2 + 2.f * uv_squared.y;

        auto const icD_numerator =
            1.f + r2 * (parameters.radial_coeffs[0] +
                        r2 * (parameters.radial_coeffs[1] +
                              r2 * parameters.radial_coeffs[2]));
        auto const icD_denominator =
            1.f + r2 * (parameters.radial_coeffs[3] +
                        r2 * (parameters.radial_coeffs[4] +
                              r2 * parameters.radial_coeffs[5]));
        auto const icD = icD_numerator / icD_denominator;

        auto const delta_x = parameters.tangential_coeffs[0] * a1 +
                             parameters.tangential_coeffs[1] * a2 +
                             r2 * (parameters.thin_prism_coeffs[0] +
                                   r2 * parameters.thin_prism_coeffs[1]);
        auto const delta_y = parameters.tangential_coeffs[0] * a3 +
                             parameters.tangential_coeffs[1] * a1 +
                             r2 * (parameters.thin_prism_coeffs[2] +
                                   r2 * parameters.thin_prism_coeffs[3]);

        return {icD, glm::fvec2{delta_x, delta_y}, r2};
    }

    inline __device__ auto camera_ray_to_image_point(
        glm::fvec3 const& cam_ray, float margin_factor) const -> typename Base::ImagePointReturn {
        auto image_point = glm::fvec2{0.f, 0.f};

        // Treat all the points behind the camera plane to invalid / projecting
        // to origin
        if (cam_ray.z <= 0.f)
            return {image_point, false};

        // Evalutate distortion
        auto const uv_normalized = glm::fvec2(cam_ray.x, cam_ray.y) / cam_ray.z;
        auto const distortion = compute_distortion(uv_normalized);
        auto const icD = distortion.icD;
        auto const& delta = distortion.delta;
        auto const r2 = distortion.r2;

        // auto constexpr k_min_radial_dist = 0.8f, k_max_radial_dist = 1.2f;
        // auto const valid_radial;
        //     (icD > k_min_radial_dist) && (icD < k_max_radial_dist);

        // Note(ruilong): Negative icD means the distortion makes point flipped
        // across the image center. This cannot be produced by real lenses. We
        // use a threshold larger than zero here because we want to skip those
        // rays that are **close** to be flipped. This is important for
        // unscented transform on Gaussians as part of the Gaussian might across
        // the flip boundary. Unbounded mip-Jacobian queries (margin_factor >= 1e5f)
        // evaluate the physical lens directly so valid distorted rays with
        // 0 < icD <= 0.8 retain accurate mip dilation.
        auto const valid_radial =
            (margin_factor >= 1e5f) ? (icD > 0.0f && isfinite(icD)) : (icD > 0.8f);

        // Project using ideal pinhole model (apply radial / tangential /
        // thin-prism distortions) in case radial distortion is within limits
        auto const uvND = icD * uv_normalized + delta;
        // if (valid_radial) {
        image_point =
            uvND * glm::fvec2(
                       parameters.focal_length[0], parameters.focal_length[1]) +
            glm::fvec2(
                parameters.principal_point[0], parameters.principal_point[1]);
        // } else {
        //     // If the radial distortion is out-of-limits, the computed
        //     // coordinates will be unreasonable (might even flip signs) -
        //     check
        //     // on which side of the image we overshoot, and set the
        //     coordinates
        //     // out of the image bounds accordingly. The coordinates will be
        //     // clipped to viable range and direction but the exact values
        //     cannot
        //     // be trusted / are still invalid
        //     auto const roi_clipping_radius =
        //         std::hypotf(parameters.resolution[0],
        //         parameters.resolution[1]);
        //     image_point =
        //         (roi_clipping_radius / std::sqrt(r2)) * uv_normalized +
        //         glm::fvec2(
        //             parameters.principal_point[0],
        //             parameters.principal_point[1]
        //         );
        // }

        // Check if the image points fall within the image, set points that have
        // too large distortion or fall outside the image sensor to invalid
        auto valid = valid_radial;
        valid &= image_point_in_image_bounds_margin(
            image_point, parameters.resolution, margin_factor);

        return {image_point, valid};
    }

    inline __device__ glm::fvec2
    compute_undistortion_iterative(glm::fvec2 const& image_point) const {
        // Iteratively undistorts the image point using the inverse distortion
        // model

        // Initial guess for the undistorted point
        auto const uv_0 =
            (image_point -
             glm::fvec2{
                 parameters.principal_point[0], parameters.principal_point[1]}) /
            glm::fvec2{parameters.focal_length[0], parameters.focal_length[1]};

        auto uv = uv_0;
        for (auto j = 0; j < N_MAX_UNDISTORTION_ITERATIONS; ++j) {
            // Compute the distortion for the current estimate
            auto const distortion = compute_distortion(uv);
            auto const icD = distortion.icD;
            auto const& delta = distortion.delta;

            // Update the estimate using the inverse distortion model
            auto const uv_next = (uv_0 - delta) / icD;

            // Check for convergence
            if (auto const residual_vec = uv - uv_next;
                glm::dot(residual_vec, residual_vec) <
                undistortion_stop_square_error_px2)
                break;

            uv = uv_next;
        }

        return uv;
    }

    struct JacobianReturn {
        float fx, fy, fx_x, fx_y, fy_x, fy_y, valid_flag;
    };

    inline __device__ auto compute_residual_and_jacobian(
        float x, float y, float xd, float yd) const -> JacobianReturn {
        auto const& radial = parameters.radial_coeffs;
        auto const k1 = radial[0];
        auto const k2 = radial[1];
        auto const k3 = radial[2];
        auto const k4 = radial[3];
        auto const k5 = radial[4];
        auto const k6 = radial[5];
        auto const& tangential = parameters.tangential_coeffs;
        auto const p1 = tangential[0];
        auto const p2 = tangential[1];
        auto const& thin_prism = parameters.thin_prism_coeffs;
        auto const s1 = thin_prism[0];
        auto const s2 = thin_prism[1];
        auto const s3 = thin_prism[2];
        auto const s4 = thin_prism[3];

        // let r(x, y) = x^2 + y^2;
        //     alpha(x, y) = 1 + k1 * r(x, y) + k2 * r(x, y) ^2 + k3 * r(x,
        //     y)^3; beta(x, y) = 1 + k4 * r(x, y) + k5 * r(x, y) ^2 + k6 * r(x,
        //     y)^3; d(x, y) = alpha(x, y) / beta(x, y);
        const float r = x * x + y * y;
        const float r2 = r * r;
        const float alpha = 1.0f + r * (k1 + r * (k2 + r * k3));
        const float beta = 1.0f + r * (k4 + r * (k5 + r * k6));
        const float d = alpha / beta; // icD

        // Negative icD means the distortion makes point flipped across the
        // image center. This cannot be produced by real lenses.
        if (d <= 0.f) {
            return {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, false};
        }

        // The perfect projection is:
        // xd = x * d(x, y) + 2 * p1 * x * y + p2 * (r(x, y) + 2 * x^2) + s1 * r
        // + s2 * r2; yd = y * d(x, y) + 2 * p2 * x * y + p1 * (r(x, y) + 2 *
        // y^2) + s3 * r + s4 * r2;

        // Let's define
        // fx(x, y) = x * d(x, y) + 2 * p1 * x * y + p2 * (r(x, y) + 2 * x^2) +
        // s1 * r + s2 * r2 - xd; fy(x, y) = y * d(x, y) + 2 * p2 * x * y + p1 *
        // (r(x, y) + 2 * y^2) + s3 * r + s4 * r2 - yd;

        // We are looking for a solution that satisfies
        // fx(x, y) = fy(x, y) = 0;
        float fx = d * x + 2 * p1 * x * y + p2 * (r + 2 * x * x) + s1 * r +
                   s2 * r2 - xd;
        float fy = d * y + 2 * p2 * x * y + p1 * (r + 2 * y * y) + s3 * r +
                   s4 * r2 - yd;

        // Compute derivative of alpha, beta over r.
        const float alpha_r = k1 + r * (2.0 * k2 + r * (3.0 * k3));
        const float beta_r = k4 + r * (2.0 * k5 + r * (3.0 * k6));

        // Compute derivative of d over [x, y]
        const float d_r = (alpha_r * beta - alpha * beta_r) / (beta * beta);
        const float d_x = 2.0 * x * d_r;
        const float d_y = 2.0 * y * d_r;

        // Compute derivative of fx over x and y.
        float fx_x = d + d_x * x + 2.0 * p1 * y + 6.0 * p2 * x;
        fx_x += 2.0 * x * (s1 + 2.0 * s2 * r);
        float fx_y = d_y * x + 2.0 * p1 * x + 2.0 * p2 * y;
        fx_y += 2.0 * y * (s1 + 2.0 * s2 * r);

        // Compute derivative of fy over x and y.
        float fy_x = d_x * y + 2.0 * p2 * y + 2.0 * p1 * x;
        fy_x += 2.0 * x * (s3 + 2.0 * s4 * r);
        float fy_y = d + d_y * y + 2.0 * p2 * x + 6.0 * p1 * y;
        fy_y += 2.0 * y * (s3 + 2.0 * s4 * r);

        return {fx, fy, fx_x, fx_y, fy_x, fy_y, true};
    }

    inline __device__ glm::fvec2 compute_undistortion_newton(
        glm::fvec2 const& image_point, bool& converged) const {
        // Iteratively undistorts the image point using the newton method

        // Initial guess for the undistorted point
        auto const uv_0 =
            (image_point -
             glm::fvec2{
                 parameters.principal_point[0], parameters.principal_point[1]}) /
            glm::fvec2{parameters.focal_length[0], parameters.focal_length[1]};

        auto xd = uv_0.x, yd = uv_0.y;
        auto x = xd, y = yd;
        constexpr auto eps = 1e-6f;
        converged = false;
        int iter = 0;
        while (iter < N_MAX_UNDISTORTION_ITERATIONS) {
            iter++;
            auto const residual = compute_residual_and_jacobian(x, y, xd, yd);
            if (!residual.valid_flag) {
                break;
            }

            // Compute the Jacobian.
            auto const det = residual.fx_y * residual.fy_x -
                             residual.fx_x * residual.fy_y;
            if (fabsf(det) < eps)
                break;

            // Update
            auto const dx = (residual.fx * residual.fy_y -
                             residual.fy * residual.fx_y) /
                            det;
            auto const dy = (residual.fy * residual.fx_x -
                             residual.fx * residual.fy_x) /
                            det;
            x += dx;
            y += dy;

            // Check for convergence.
            if (fabs(dx) < eps && fabs(dy) < eps) {
                converged = true;
                break;
            }
        }
        return {x, y};
    }

    inline __device__ CameraRay image_point_to_camera_ray(glm::fvec2 image_point) const {
        // Undistort the image point to uv coordinate. Newton method is more
        // accurate than iterative method, but slower.
        // auto uv = compute_undistortion_iterative(image_point);
        bool valid;
        auto uv = compute_undistortion_newton(image_point, valid);

        // Unproject the undistorted image point to camera ray
        auto const camera_ray = glm::fvec3{uv.x, uv.y, 1.f};

        // Make sure ray is normalized
        return {camera_ray / length(camera_ray), valid};
    }
};

#define PI 3.14159265358979323846f

// solve 1 + ax + bx^2 + cx^3 = 0
inline __host__ __device__ float
compute_opencv_fisheye_max_angle(float a, float b, float c) {
    const float INF = std::numeric_limits<float>::max();

    if (c == 0.0f) {
        if (b == 0.0f) {
            if (a >= 0.0f) {
                return INF;
            } else {
                return -1.0f / a;
            }
        }
        float delta = a * a - 4.0f * b;
        if (delta >= 0.0f) {
            delta = std::sqrt(delta) - a;
            if (delta > 0.0f) {
                return 2.0f / delta;
            }
        }
    } else {
        float boc = b / c;
        float boc2 = boc * boc;

        float t1 = (9.0f * a * boc - 2.0f * b * boc2 - 27.0f) / c;
        float t2 = 3.0f * a / c - boc2;
        float delta = t1 * t1 + 4.0f * t2 * t2 * t2;

        if (delta >= 0.0f) {
            float d2 = std::sqrt(delta);
            float cube_root = std::cbrt((d2 + t1) / 2.0f);
            if (cube_root != 0.0f) {
                float soln = (cube_root - (t2 / cube_root) - boc) / 3.0f;
                if (soln > 0.0f) {
                    return soln;
                }
            }
        } else {
            // Complex root case (delta < 0): 3 real roots
            float theta = std::atan2(std::sqrt(-delta), t1) / 3.0f;
            constexpr float two_third_pi = 2.0f * PI / 3.0f;

            float t3 = 2.0f * std::sqrt(-t2);
            float soln = INF;
            for (int i : {-1, 0, 1}) {
                float angle = theta + i * two_third_pi;
                float s = (t3 * std::cos(angle) - boc) / 3.0f;
                if (s > 0.0f) {
                    soln = std::min(soln, s);
                }
            }
            return soln;
        }
    }

    return INF;
}

// Exact smallest positive angle in [0, pi] where the fisheye radial slope
// p(s) = 1 + 3*k1*s + 5*k2*s^2 + 7*k3*s^3 + 9*k4*s^4 (s = theta^2) stops being strictly positive.
// Isolates all real roots of p'' (quadratic) and p' (cubic) in double precision so no earlier
// turning point or tangential root is ever missed for nonzero k4. Matches lfs::core::fisheye_radial_limit.
inline __host__ __device__ double
compute_fisheye_first_fold_angle_d(float k1, float k2, float k3, float k4) {
    constexpr double kPiD = 3.14159265358979323846;
    const double hi = kPiD * kPiD;
    const double p0 = 1.0;
    const double p1 = 3.0 * static_cast<double>(k1);
    const double p2 = 5.0 * static_cast<double>(k2);
    const double p3 = 7.0 * static_cast<double>(k3);
    const double p4 = 9.0 * static_cast<double>(k4);

    auto eval_p = [&](const double s) -> double {
        return (((p4 * s + p3) * s + p2) * s + p1) * s + p0;
    };
    auto eval_p_scale = [&](const double s) -> double {
        const double s2 = s * s;
        const double s3 = s2 * s;
        const double s4 = s2 * s2;
        return fmax(fmax(fabs(p0), fabs(p1) * s),
                    fmax(fmax(fabs(p2) * s2, fabs(p3) * s3), fabs(p4) * s4));
    };
    auto eval_dp = [&](const double s) -> double {
        return ((4.0 * p4 * s + 3.0 * p3) * s + 2.0 * p2) * s + p1;
    };

    // 1) Roots of p''(s) = 12*p4*s^2 + 6*p3*s + 2*p2 in (0, hi).
    double dd_pts[4] = {0.0, hi, 0.0, 0.0};
    int n_dd = 1;
    const double qa = 12.0 * p4;
    const double qb = 6.0 * p3;
    const double qc = 2.0 * p2;
    double cands[2] = {-1.0, -1.0};
    int n_cand = 0;
    if (fabs(qa) > 0.0) {
        const double disc = qb * qb - 4.0 * qa * qc;
        if (disc >= 0.0) {
            const double sd = sqrt(disc);
            double r0 = -1.0;
            double r1 = -1.0;
            if (qb == 0.0) {
                r0 = -sd / (2.0 * qa);
                r1 = sd / (2.0 * qa);
            } else {
                const double q = -0.5 * (qb + copysign(sd, qb));
                r0 = q / qa;
                r1 = (q != 0.0) ? (qc / q) : 0.0;
            }
            if (isfinite(r0) && isfinite(r1)) {
                cands[0] = r0 < r1 ? r0 : r1;
                cands[1] = r0 < r1 ? r1 : r0;
                n_cand = 2;
            } else if (isfinite(r0)) {
                cands[0] = r0;
                n_cand = 1;
            } else if (isfinite(r1)) {
                cands[0] = r1;
                n_cand = 1;
            }
        }
    } else if (fabs(qb) > 0.0) {
        cands[0] = -qc / qb;
        n_cand = 1;
    }
    for (int i = 0; i < n_cand; ++i) {
        if (cands[i] > 0.0 && cands[i] < hi)
            dd_pts[n_dd++] = cands[i];
    }
    dd_pts[n_dd++] = hi;

    // 2) Roots of p'(s) in (0, hi) on each monotonic sub-interval of p''.
    double d_pts[5];
    int n_d = 0;
    d_pts[n_d++] = 0.0;
    for (int i = 0; i + 1 < n_dd; ++i) {
        const double a = dd_pts[i];
        const double b = dd_pts[i + 1];
        const double va = eval_dp(a);
        const double vb = eval_dp(b);
        if (va == 0.0) {
            if (a > 0.0 && d_pts[n_d - 1] < a)
                d_pts[n_d++] = a;
        } else if ((va > 0.0) != (vb > 0.0)) {
            double la = a, lb = b;
            const bool pos = va > 0.0;
            for (int it = 0; it < 60; ++it) {
                const double mid = 0.5 * (la + lb);
                if (mid <= la || mid >= lb)
                    break;
                if ((eval_dp(mid) > 0.0) == pos)
                    la = mid;
                else
                    lb = mid;
            }
            const double r = 0.5 * (la + lb);
            if (r > 0.0 && r < hi && d_pts[n_d - 1] < r)
                d_pts[n_d++] = r;
        }
    }
    d_pts[n_d++] = hi;

    // 3) First point in [0, hi] where p(s) <= 1e-12 * term_scale(s).
    auto above = [&](const double s) -> bool {
        return eval_p(s) > 1e-12 * eval_p_scale(s);
    };
    for (int i = 0; i + 1 < n_d; ++i) {
        double la = d_pts[i];
        double lb = d_pts[i + 1];
        if (!above(la))
            return sqrt(la);
        if (!above(lb)) {
            for (int it = 0; it < 60; ++it) {
                const double mid = 0.5 * (la + lb);
                if (mid <= la || mid >= lb)
                    break;
                if (above(mid))
                    la = mid;
                else
                    lb = mid;
            }
            return sqrt(la);
        }
    }
    return kPiD;
}

inline __host__ __device__ float
compute_fisheye_first_fold_angle(float k1, float k2, float k3, float k4) {
    return static_cast<float>(compute_fisheye_first_fold_angle_d(k1, k2, k3, k4));
}

struct FisheyeDD {
    double hi;
    double lo;
};

inline __host__ __device__ double fisheye_dadd(const double a, const double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}

inline __host__ __device__ double fisheye_dmul(const double a, const double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

inline __host__ __device__ double fisheye_ddiv(const double a, const double b) {
#ifdef __CUDA_ARCH__
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}

inline __host__ __device__ FisheyeDD fisheye_dd_quick_two_sum(const double a, const double b) {
    const double s = fisheye_dadd(a, b);
    const double e = fisheye_dadd(b, -fisheye_dadd(s, -a));
    return {s, e};
}

inline __host__ __device__ FisheyeDD fisheye_dd_two_sum(const double a, const double b) {
    const double s = fisheye_dadd(a, b);
    const double v = fisheye_dadd(s, -a);
    const double e = fisheye_dadd(fisheye_dadd(a, -fisheye_dadd(s, -v)), fisheye_dadd(b, -v));
    return {s, e};
}

inline __host__ __device__ FisheyeDD fisheye_dd_two_prod(const double a, const double b) {
    const double p = fisheye_dmul(a, b);
    const double e = fma(a, b, -p);
    return {p, e};
}

inline __host__ __device__ FisheyeDD fisheye_dd_add(const FisheyeDD a, const FisheyeDD b) {
    FisheyeDD s = fisheye_dd_two_sum(a.hi, b.hi);
    const FisheyeDD t = fisheye_dd_two_sum(a.lo, b.lo);
    s.lo = fisheye_dadd(s.lo, t.hi);
    s = fisheye_dd_quick_two_sum(s.hi, s.lo);
    s.lo = fisheye_dadd(s.lo, t.lo);
    return fisheye_dd_quick_two_sum(s.hi, s.lo);
}

inline __host__ __device__ FisheyeDD fisheye_dd_sub(const FisheyeDD a, const FisheyeDD b) {
    return fisheye_dd_add(a, {-b.hi, -b.lo});
}

inline __host__ __device__ FisheyeDD fisheye_dd_mul(const FisheyeDD a, const FisheyeDD b) {
    FisheyeDD p = fisheye_dd_two_prod(a.hi, b.hi);
    p.lo = fisheye_dadd(p.lo, fisheye_dadd(fisheye_dmul(a.hi, b.lo), fisheye_dmul(a.lo, b.hi)));
    return fisheye_dd_quick_two_sum(p.hi, p.lo);
}

inline __host__ __device__ FisheyeDD fisheye_dd_mul_d(const FisheyeDD a, const double b) {
    FisheyeDD p = fisheye_dd_two_prod(a.hi, b);
    p.lo = fisheye_dadd(p.lo, fisheye_dmul(a.lo, b));
    return fisheye_dd_quick_two_sum(p.hi, p.lo);
}

inline __host__ __device__ FisheyeDD fisheye_dd_div_d(const FisheyeDD a, const double b) {
    const double q1 = fisheye_ddiv(a.hi, b);
    FisheyeDD r = fisheye_dd_sub(a, fisheye_dd_two_prod(q1, b));
    const double q2 = fisheye_ddiv(r.hi, b);
    r = fisheye_dd_sub(r, fisheye_dd_two_prod(q2, b));
    const double q3 = fisheye_ddiv(r.hi, b);
    return fisheye_dd_add(fisheye_dd_quick_two_sum(q1, q2), {q3, 0.0});
}

inline __host__ __device__ double eval_fisheye_odd_d(
    const double k1, const double k2, const double k3, const double k4, const double x) {
    const double x2 = x * x;
    return x * (1.0 + x2 * (k1 + x2 * (k2 + x2 * (k3 + x2 * k4))));
}

inline __host__ __device__ double eval_fisheye_even_deriv_d(
    const double k1, const double k2, const double k3, const double k4, const double x) {
    const double x2 = x * x;
    return 1.0 + x2 * (3.0 * k1 + x2 * (5.0 * k2 + x2 * (7.0 * k3 + x2 * (9.0 * k4))));
}

// Safeguarded double-precision bracketed Newton-bisection inverse for strictly monotonic odd
// fisheye radial polynomials on [0, max_angle]. Double precision eliminates FP32 rounding
// of the pre-fold ceiling while keeping strict rejection of genuinely unreachable rays.
inline __host__ __device__ double eval_fisheye_radial_inverse_bracketed_d(
    const double k1,
    const double k2,
    const double k3,
    const double k4,
    const double max_angle,
    const double init_slope,
    const double y,
    bool& converged) {
    converged = false;
    if (!(y >= 0.0) || !isfinite(y) || !(max_angle > 0.0))
        return 0.0;
    if (y == 0.0) {
        converged = true;
        return 0.0;
    }
    double lo = 0.0;
    double hi = max_angle;
    double x = fmin(fmax(init_slope * y, lo), hi);
    for (int j = 0; j < 60; ++j) {
        const double fx = eval_fisheye_odd_d(k1, k2, k3, k4, x) - y;
        if (!isfinite(fx))
            return x;
        if (fx < 0.0)
            lo = x;
        else if (fx > 0.0)
            hi = x;
        else {
            converged = true;
            return x;
        }
        if (hi - lo <= 1e-13 * fmax(1.0, x)) {
            converged = true;
            return 0.5 * (lo + hi);
        }
        const double dfdx = eval_fisheye_even_deriv_d(k1, k2, k3, k4, x);
        double next = 0.5 * (lo + hi);
        if (dfdx > 0.0 && isfinite(dfdx)) {
            const double cand = x - fx / dfdx;
            if (cand > lo && cand < hi) {
                if (fabs(cand - x) <= 1e-13 * fmax(1.0, x) &&
                    fabs(eval_fisheye_odd_d(k1, k2, k3, k4, cand) - y) <= 1e-12 * fmax(1.0, y)) {
                    converged = true;
                    return cand;
                }
                next = cand;
            }
        }
        x = next;
    }
    converged = (hi - lo <= 1e-12 * fmax(1.0, x));
    return 0.5 * (lo + hi);
}

template <size_t N_NEWTON_ITERATIONS = 20>
struct OpenCVFisheyeCameraModel
    : BaseCameraModel<OpenCVFisheyeCameraModel<N_NEWTON_ITERATIONS>> {
    // OpenCV-compatible fisheye camera model

    using Base = BaseCameraModel<OpenCVFisheyeCameraModel<N_NEWTON_ITERATIONS>>;

    struct Parameters : Base::Parameters {
        std::array<float, 2> principal_point;
        std::array<float, 2> focal_length;
        std::array<float, 4> radial_coeffs = {0.f};
    };

    __host__ __device__ OpenCVFisheyeCameraModel(
        Parameters const& parameters, float min_2d_norm = 1e-6f)
        : parameters(parameters),
          min_2d_norm(min_2d_norm) {
        // initialize ninth-degree odd-only forward polynomial (mapping angles
        // to normalized distances) theta + k1*theta^3 + k2*theta^5 + k3*theta^7
        // + k4*theta^9
        auto const& radial = parameters.radial_coeffs;
        auto const k1 = radial[0];
        auto const k2 = radial[1];
        auto const k3 = radial[2];
        auto const k4 = radial[3];
        forward_poly_odd = {1.f, k1, k2, k3, k4};

        // eighth-degree differential of forward polynomial 1 + 3*k1*theta^2 +
        // 5*k2*theta^4 + 7*k3*theta^6 + 9*k4*theta^8
        dforward_poly_even = {1, 3 * k1, 5 * k2, 7 * k3, 9 * k4};

        const double max_diag_x_d =
            fmax(static_cast<double>(parameters.resolution[0]) - static_cast<double>(parameters.principal_point[0]),
                 static_cast<double>(parameters.principal_point[0]));
        const double max_diag_y_d =
            fmax(static_cast<double>(parameters.resolution[1]) - static_cast<double>(parameters.principal_point[1]),
                 static_cast<double>(parameters.principal_point[1]));
        const double max_radius_pixels_d = hypot(max_diag_x_d, max_diag_y_d);

        // Preserve exact double-precision radial fold limit so FP32 rounding never admits
        // post-fold roots (matched bit-for-bit by BackgroundSH).
        lens_max_angle_d = compute_fisheye_first_fold_angle_d(k1, k2, k3, k4);
        max_angle_d = fmin(
            lens_max_angle_d,
            fmax(max_radius_pixels_d / static_cast<double>(parameters.focal_length[0]),
                 max_radius_pixels_d / static_cast<double>(parameters.focal_length[1])));
        lens_max_angle = static_cast<float>(lens_max_angle_d);
        max_angle = static_cast<float>(max_angle_d);

        // approximate backward poly (mapping normalized distances to angles)
        // *very crudely* by the line through the origin and the radius the
        // lens reaches at max_angle, so that Newton starts below the turning
        // point for every radius up to it.
        max_normalized_dist = eval_poly_odd_horner(forward_poly_odd, max_angle);
        const float init_slope = max_normalized_dist > 0.f ? (max_angle / max_normalized_dist) : 1.f;
        approx_backward_poly = {0.f, init_slope};
    }

    Parameters parameters;
    float min_2d_norm;
    std::array<float, 5> forward_poly_odd;
    std::array<float, 5> dforward_poly_even;
    std::array<float, 2> approx_backward_poly;
    float max_normalized_dist;
    float lens_max_angle;
    float max_angle;
    double lens_max_angle_d;
    double max_angle_d;

    inline __device__ auto camera_ray_to_image_point(
        glm::fvec3 const& cam_ray, float margin_factor) const -> typename Base::ImagePointReturn {
        // A fisheye ray may lie behind the camera plane. Only the rear
        // optical axis has no unique image azimuth.
        if (cam_ray.z <= 0.f && cam_ray.x == 0.f && cam_ray.y == 0.f)
            return {{0.f, 0.f}, false};

        // Make sure norm is non-vanishing (norm vanishes for points along the
        // principal-axis)
        auto cam_ray_xy_norm = numerically_stable_norm2(cam_ray.x, cam_ray.y);
        if (cam_ray_xy_norm <= 0.f)
            cam_ray_xy_norm = std::numeric_limits<float>::epsilon();

        auto const theta_full = std::atan2(cam_ray_xy_norm, cam_ray.z);

        // Limit angles to max_angle to prevent projected points to leave valid
        // cone around max_angle; unbounded queries (e.g. mip Jacobian) use lens_max_angle.
        auto const angle_limit = margin_factor >= 1e5f ? lens_max_angle : max_angle;
        auto const theta = theta_full < angle_limit ? theta_full : angle_limit;

        // Evaluate forward polynomial (correspond to the radial distances to
        // the principal point in the normalized image domain (up to focal
        // length scales))
        auto const delta =
            eval_poly_odd_horner(forward_poly_odd, theta) / cam_ray_xy_norm;

        // Negative delta means the distortion makes point flipped across the
        // image center. This cannot be produced by real lenses.
        if (delta <= 0.f) {
            return {{0.f, 0.f}, false};
        }

        auto const image_point = glm::fvec2{
            parameters.focal_length[0] * delta * cam_ray.x +
                parameters.principal_point[0],
            parameters.focal_length[1] * delta * cam_ray.y +
                parameters.principal_point[1]};

        auto valid = true;
        valid &= image_point_in_image_bounds_margin(
            image_point, parameters.resolution, margin_factor);
        const double angle_limit_d = margin_factor >= 1e5f ? lens_max_angle_d : max_angle_d;
        valid &=
            static_cast<double>(theta_full) < angle_limit_d; // explicitly check for strictly smaller angles
                                                             // to classify FOV-clamped points as invalid

        return {image_point, valid};
    }

    inline __device__ CameraRay image_point_to_camera_ray(glm::fvec2 image_point) const {
        // Normalize image coordinates in double precision so FP32 rounding does not push
        // reachable pre-fold rays past the radial ceiling.
        const double ud =
            (static_cast<double>(image_point.x) - static_cast<double>(parameters.principal_point[0])) /
            static_cast<double>(parameters.focal_length[0]);
        const double vd =
            (static_cast<double>(image_point.y) - static_cast<double>(parameters.principal_point[1])) /
            static_cast<double>(parameters.focal_length[1]);
        if (!isfinite(ud) || !isfinite(vd)) {
            return {glm::fvec3{0.f, 0.f, 1.f}, false};
        }
        const double delta_d = hypot(ud, vd);
        constexpr double kPiD = 3.14159265358979323846;
        const double ma = fmin(max_angle_d, kPiD);
        const auto& rad = parameters.radial_coeffs;
        const double k1 = static_cast<double>(rad[0]);
        const double k2 = static_cast<double>(rad[1]);
        const double k3 = static_cast<double>(rad[2]);
        const double k4 = static_cast<double>(rad[3]);
        const double max_norm_d = eval_fisheye_odd_d(k1, k2, k3, k4, ma);
        if (!(max_norm_d > 0.0) || !isfinite(max_norm_d) || !(delta_d < max_norm_d)) {
            return {glm::fvec3{0.f, 0.f, 1.f}, false};
        }

        // Evaluate the inverse polynomial in double precision so pre-fold boundary rays are not lost to FP32 rounding.
        bool converged = false;
        const double theta_d = eval_fisheye_radial_inverse_bracketed_d(
            k1, k2, k3, k4, ma, ma / max_norm_d, delta_d, converged);

        // Flipped points are not physically meaningful.
        if (!(theta_d >= 0.0) || !(theta_d < ma) || !converged) {
            return {glm::fvec3{0.f, 0.f, 1.f}, false};
        }

        // Compute the camera ray and set the ones at the image center to [0,0,1]
        if (delta_d >= static_cast<double>(min_2d_norm)) {
            const double scale_factor = sin(theta_d) / delta_d;
            return {
                glm::fvec3{
                    static_cast<float>(scale_factor * ud),
                    static_cast<float>(scale_factor * vd),
                    static_cast<float>(cos(theta_d))},
                true};
        } else {
            return {glm::fvec3{0.f, 0.f, 1.f}, true};
        }
    }
};

struct EquirectangularCameraModel : BaseCameraModel<EquirectangularCameraModel> {

    using Base = BaseCameraModel<EquirectangularCameraModel>;

    __host__ __device__ EquirectangularCameraModel(Parameters const& parameters)
        : parameters(parameters) {}

    Parameters parameters;

    inline __device__ auto camera_ray_to_image_point(glm::fvec3 const& cam_ray, float margin_factor) const -> typename Base::ImagePointReturn {
        auto const xz = numerically_stable_norm2(cam_ray.x, cam_ray.z);
        auto const azimuth = std::atan2(cam_ray.x, cam_ray.z);
        auto const px = (azimuth / (2.0f * PI) + 0.5f) * parameters.resolution[0];
        auto const py = cam_ray.y < 0.0f
                            ? (std::atan2(xz, -cam_ray.y) / PI) * parameters.resolution[1]
                            : static_cast<float>(parameters.resolution[1]) -
                                  (std::atan2(xz, cam_ray.y) / PI) * parameters.resolution[1];
        auto p = glm::fvec2(px, py);
        auto valid = true;
        valid &= image_point_in_image_bounds_margin(
            p, parameters.resolution, margin_factor);

        return {p, true};
    }

    inline __device__ CameraRay image_point_to_camera_ray(glm::fvec2 image_point) const {
        auto azimuth = 2.0 * PI * (image_point.x / static_cast<float>(parameters.resolution[0]) - 0.5);
        auto elevation = PI * (image_point.y / static_cast<float>(parameters.resolution[1]) - 0.5);

        auto dx = cos(elevation) * sin(azimuth);
        auto dy = sin(elevation);
        auto dz = cos(azimuth) * cos(elevation);
        auto ray = glm::fvec3(dx, dy, dz);
        return {ray / length(ray), true};
    }
};

// COLMAP THIN_PRISM_FISHEYE: fisheye + tangential + thin prism distortion
template <size_t N_NEWTON_ITERATIONS = 20, size_t N_UNDISTORT_ITERATIONS = 20>
struct ThinPrismFisheyeCameraModel
    : BaseCameraModel<ThinPrismFisheyeCameraModel<N_NEWTON_ITERATIONS, N_UNDISTORT_ITERATIONS>> {

    using Base = BaseCameraModel<ThinPrismFisheyeCameraModel<N_NEWTON_ITERATIONS, N_UNDISTORT_ITERATIONS>>;

    struct Parameters : Base::Parameters {
        std::array<float, 2> principal_point;
        std::array<float, 2> focal_length;
        std::array<float, 4> radial_coeffs = {0.f};     // k1, k2, k3, k4
        std::array<float, 4> thin_prism_coeffs = {0.f}; // p1, p2, sx1, sy1
    };

    __host__ __device__ ThinPrismFisheyeCameraModel(
        Parameters const& parameters, float min_2d_norm = 1e-6f)
        : parameters(parameters),
          min_2d_norm(min_2d_norm) {
        auto const& radial = parameters.radial_coeffs;
        auto const k1 = radial[0];
        auto const k2 = radial[1];
        auto const k3 = radial[2];
        auto const k4 = radial[3];
        forward_poly_odd = {1.f, k1, k2, k3, k4};
        dforward_poly_even = {1, 3 * k1, 5 * k2, 7 * k3, 9 * k4};

        const double max_diag_x_d =
            fmax(static_cast<double>(parameters.resolution[0]) - static_cast<double>(parameters.principal_point[0]),
                 static_cast<double>(parameters.principal_point[0]));
        const double max_diag_y_d =
            fmax(static_cast<double>(parameters.resolution[1]) - static_cast<double>(parameters.principal_point[1]),
                 static_cast<double>(parameters.principal_point[1]));
        const double max_radius_pixels_d = hypot(max_diag_x_d, max_diag_y_d);

        lens_max_angle_d = compute_fisheye_first_fold_angle_d(k1, k2, k3, k4);
        max_angle_d = fmin(
            lens_max_angle_d,
            fmax(max_radius_pixels_d / static_cast<double>(parameters.focal_length[0]),
                 max_radius_pixels_d / static_cast<double>(parameters.focal_length[1])));
        lens_max_angle = static_cast<float>(lens_max_angle_d);
        max_angle = static_cast<float>(max_angle_d);
        max_normalized_dist = eval_poly_odd_horner(forward_poly_odd, max_angle);
        const float init_slope = max_normalized_dist > 0.f ? (max_angle / max_normalized_dist) : 1.f;
        approx_backward_poly = {0.f, init_slope};
    }

    Parameters parameters;
    float min_2d_norm;
    std::array<float, 5> forward_poly_odd;
    std::array<float, 5> dforward_poly_even;
    std::array<float, 2> approx_backward_poly;
    float max_normalized_dist;
    float lens_max_angle;
    float max_angle;
    double lens_max_angle_d;
    double max_angle_d;

    inline __device__ auto camera_ray_to_image_point(
        glm::fvec3 const& cam_ray, float margin_factor) const -> typename Base::ImagePointReturn {
        // A fisheye ray may lie behind the camera plane. Only the rear
        // optical axis has no unique image azimuth.
        if (cam_ray.z <= 0.f && cam_ray.x == 0.f && cam_ray.y == 0.f)
            return {{0.f, 0.f}, false};

        auto cam_ray_xy_norm = numerically_stable_norm2(cam_ray.x, cam_ray.y);
        if (cam_ray_xy_norm <= 0.f)
            cam_ray_xy_norm = std::numeric_limits<float>::epsilon();

        auto const theta_full = std::atan2(cam_ray_xy_norm, cam_ray.z);
        auto const angle_limit = margin_factor >= 1e5f ? lens_max_angle : max_angle;
        auto const theta = theta_full < angle_limit ? theta_full : angle_limit;

        // Fisheye radial distortion
        auto const thetad = eval_poly_odd_horner(forward_poly_odd, theta);
        if (thetad <= 0.f)
            return {{0.f, 0.f}, false};

        // As in COLMAP, the tangential and prism terms act on the theta-scaled point, not on the
        // radially distorted one.
        auto const theta_point = glm::fvec2{cam_ray.x, cam_ray.y} * (theta / cam_ray_xy_norm);
        auto const prism = thin_prism_terms(theta_point);
        auto const radial_scale = thetad / cam_ray_xy_norm;
        auto const x_dist = radial_scale * cam_ray.x + prism.x;
        auto const y_dist = radial_scale * cam_ray.y + prism.y;

        auto const image_point = glm::fvec2{
            parameters.focal_length[0] * x_dist + parameters.principal_point[0],
            parameters.focal_length[1] * y_dist + parameters.principal_point[1]};

        auto valid = true;
        valid &= image_point_in_image_bounds_margin(
            image_point, parameters.resolution, margin_factor);
        const double angle_limit_d = margin_factor >= 1e5f ? lens_max_angle_d : max_angle_d;
        valid &= static_cast<double>(theta_full) < angle_limit_d;

        return {image_point, valid};
    }

    inline __device__ CameraRay image_point_to_camera_ray(glm::fvec2 image_point) const {
        return image_point_to_camera_ray_precomp(image_point, parameters, max_angle_d, min_2d_norm);
    }

    // Full solver for callers that already hold max_angle_d, which skips the constructor's
    // fold-angle search.
    static inline __device__ CameraRay image_point_to_camera_ray_precomp(
        const glm::fvec2 image_point,
        Parameters const& parameters,
        const double max_angle_d,
        const float min_2d_norm) {
        const FisheyeDD ud_dd = fisheye_dd_div_d(
            fisheye_dd_two_sum(static_cast<double>(image_point.x), -static_cast<double>(parameters.principal_point[0])),
            static_cast<double>(parameters.focal_length[0]));
        const FisheyeDD vd_dd = fisheye_dd_div_d(
            fisheye_dd_two_sum(static_cast<double>(image_point.y), -static_cast<double>(parameters.principal_point[1])),
            static_cast<double>(parameters.focal_length[1]));
        const double ud = ud_dd.hi;
        const double vd = vd_dd.hi;
        if (!isfinite(ud) || !isfinite(vd)) {
            return {glm::fvec3{0.f, 0.f, 1.f}, false};
        }
        constexpr double kPiD = 3.14159265358979323846;
        const double ma = fmin(max_angle_d, kPiD);
        const auto& rad_c = parameters.radial_coeffs;
        const double k1 = static_cast<double>(rad_c[0]);
        const double k2 = static_cast<double>(rad_c[1]);
        const double k3 = static_cast<double>(rad_c[2]);
        const double k4 = static_cast<double>(rad_c[3]);
        const auto& tp = parameters.thin_prism_coeffs;
        const double p1 = static_cast<double>(tp[0]);
        const double p2 = static_cast<double>(tp[1]);
        const double sx1 = static_cast<double>(tp[2]);
        const double sy1 = static_cast<double>(tp[3]);
        const bool has_prism = (p1 != 0.0 || p2 != 0.0 || sx1 != 0.0 || sy1 != 0.0);
        const double max_norm_d = eval_fisheye_odd_d(k1, k2, k3, k4, ma);
        if (!(max_norm_d > 0.0) || !isfinite(max_norm_d)) {
            return {glm::fvec3{0.f, 0.f, 1.f}, false};
        }
        const double init_slope_d = ma / max_norm_d;

        if (!has_prism) {
            const double delta_d = hypot(ud, vd);
            if (!(delta_d < max_norm_d)) {
                return {glm::fvec3{0.f, 0.f, 1.f}, false};
            }
            bool converged = false;
            const double theta_d = eval_fisheye_radial_inverse_bracketed_d(
                k1, k2, k3, k4, ma, init_slope_d, delta_d, converged);
            if (!(theta_d >= 0.0) || !(theta_d < ma) || !converged) {
                return {glm::fvec3{0.f, 0.f, 1.f}, false};
            }
            if (delta_d >= static_cast<double>(min_2d_norm)) {
                const double scale_factor = sin(theta_d) / delta_d;
                return {glm::fvec3{static_cast<float>(scale_factor * ud),
                                   static_cast<float>(scale_factor * vd),
                                   static_cast<float>(cos(theta_d))},
                        true};
            }
            return {glm::fvec3{0.f, 0.f, 1.f}, true};
        }

        auto eval_err_target = [&](const double px, const double py, const double tu, const double tv,
                                   double& ex_out, double& ey_out) {
            const double r2 = px * px + py * py;
            const double s = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)));
            const double px_t = 2.0 * p1 * px * py + p2 * (r2 + 2.0 * px * px) + sx1 * r2;
            const double py_t = p1 * (r2 + 2.0 * py * py) + 2.0 * p2 * px * py + sy1 * r2;
            ex_out = px * s + px_t - tu;
            ey_out = py * s + py_t - tv;
        };
        auto eval_jac = [&](const double px, const double py, double& j00, double& j01, double& j10, double& j11) {
            const double r2 = px * px + py * py;
            const double s = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)));
            const double c = 2.0 * k1 + r2 * (4.0 * k2 + r2 * (6.0 * k3 + r2 * (8.0 * k4)));
            j00 = s + c * px * px + 2.0 * p1 * py + (6.0 * p2 + 2.0 * sx1) * px;
            j01 = c * px * py + 2.0 * p1 * px + (2.0 * p2 + 2.0 * sx1) * py;
            j10 = c * px * py + (2.0 * p1 + 2.0 * sy1) * px + 2.0 * p2 * py;
            j11 = s + c * py * py + (6.0 * p1 + 2.0 * sy1) * py + 2.0 * p2 * px;
            return j00 * j11 - j01 * j10;
        };
        auto jac_pos = [&](const double px, const double py, double& j00, double& j01, double& j10, double& j11,
                           double& det) {
            det = eval_jac(px, py, j00, j01, j10, j11);
            return (det > 0.0) && ((j00 + j11) > 0.0) && isfinite(det);
        };
        const double hx00 = 6.0 * p2 + 2.0 * sx1;
        const double hx11 = 2.0 * p2 + 2.0 * sx1;
        const double hy00 = 2.0 * p1 + 2.0 * sy1;
        const double hy11 = 6.0 * p1 + 2.0 * sy1;
        const double m_prism =
            sqrt(hx00 * hx00 + 8.0 * p1 * p1 + hx11 * hx11 + hy00 * hy00 + 8.0 * p2 * p2 + hy11 * hy11);
        auto lipschitz_bound = [&](const double R) {
            const double r2 = R * R;
            const double sp = fabs(k1) + r2 * (2.0 * fabs(k2) + r2 * (3.0 * fabs(k3) + 4.0 * fabs(k4) * r2));
            const double spp = 2.0 * fabs(k2) + r2 * (6.0 * fabs(k3) + 12.0 * fabs(k4) * r2);
            return 6.0 * R * sp + 4.0 * R * r2 * spp + m_prism;
        };
        auto jac_inv_norm = [&](const double j00, const double j01, const double j10, const double j11,
                                const double det) {
            return sqrt(j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11) / det;
        };
        auto eval_err_dd = [&](const FisheyeDD px, const FisheyeDD py, double& ex_out, double& ey_out) {
            const FisheyeDD x2 = fisheye_dd_mul(px, px);
            const FisheyeDD y2 = fisheye_dd_mul(py, py);
            const FisheyeDD r2 = fisheye_dd_add(x2, y2);
            const FisheyeDD xy = fisheye_dd_mul(px, py);
            FisheyeDD s = {k4, 0.0};
            s = fisheye_dd_add(fisheye_dd_mul(s, r2), {k3, 0.0});
            s = fisheye_dd_add(fisheye_dd_mul(s, r2), {k2, 0.0});
            s = fisheye_dd_add(fisheye_dd_mul(s, r2), {k1, 0.0});
            s = fisheye_dd_add(fisheye_dd_mul(s, r2), {1.0, 0.0});
            const FisheyeDD pxt = fisheye_dd_add(
                fisheye_dd_add(fisheye_dd_mul_d(xy, 2.0 * p1),
                               fisheye_dd_mul_d(fisheye_dd_add(r2, fisheye_dd_mul_d(x2, 2.0)), p2)),
                fisheye_dd_mul_d(r2, sx1));
            const FisheyeDD pyt = fisheye_dd_add(
                fisheye_dd_add(fisheye_dd_mul_d(fisheye_dd_add(r2, fisheye_dd_mul_d(y2, 2.0)), p1),
                               fisheye_dd_mul_d(xy, 2.0 * p2)),
                fisheye_dd_mul_d(r2, sy1));
            const FisheyeDD ex = fisheye_dd_sub(fisheye_dd_add(fisheye_dd_mul(px, s), pxt), ud_dd);
            const FisheyeDD ey = fisheye_dd_sub(fisheye_dd_add(fisheye_dd_mul(py, s), pyt), vd_dd);
            ex_out = ex.hi + ex.lo;
            ey_out = ey.hi + ey.lo;
        };
        // Newton-Kantorovich existence certificate with 106-bit double-double secondary check:
        // guarantees a unique unfolded root inside |q| < ma independently of any fixed residual
        // threshold, rejecting arbitrarily close unreachable folds while accepting reachable ones.
        auto certify_root = [&](double& px, double& py) -> bool {
            const double r = hypot(px, py);
            if (!(r < ma) || !isfinite(r))
                return false;
            double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
            if (!jac_pos(px, py, j00, j01, j10, j11, det))
                return false;
            double ex = 0.0, ey = 0.0;
            eval_err_target(px, py, ud, vd, ex, ey);
            const double dx = (j11 * ex - j01 * ey) / det;
            const double dy = (-j10 * ex + j00 * ey) / det;
            const double eta = hypot(dx, dy);
            const double beta = jac_inv_norm(j00, j01, j10, j11, det);
            const double r2 = px * px + py * py;
            const double abs_s = 1.0 + r2 * (fabs(k1) + r2 * (fabs(k2) + r2 * (fabs(k3) + r2 * fabs(k4))));
            const double mag =
                r * abs_s + (3.0 * (fabs(p1) + fabs(p2)) + fabs(sx1) + fabs(sy1)) * r2 + hypot(ud, vd);
            const double eps_f = 1e-14 * fmax(1.0, mag);
            const double eta_cert = eta + beta * eps_f;
            if (isfinite(eta_cert) && (r + 2.0 * eta_cert < ma) &&
                (eta_cert < 1e-7 * fmax(1.0, r)) &&
                (lipschitz_bound(r + 2.0 * eta_cert) * beta * eta_cert < 0.45))
                return true;
            if (hypot(ex, ey) <= 1e-9 * fmax(1.0, mag)) {
                FisheyeDD qx = {px, 0.0};
                FisheyeDD qy = {py, 0.0};
                double dex = 0.0, dey = 0.0;
                eval_err_dd(qx, qy, dex, dey);
                double derr2 = dex * dex + dey * dey;
                for (int it = 0; it < 64; ++it) {
                    const double qr = hypot(qx.hi, qy.hi);
                    if (!(qr < ma) || !jac_pos(qx.hi, qy.hi, j00, j01, j10, j11, det))
                        return false;
                    const double ddx = (j11 * dex - j01 * dey) / det;
                    const double ddy = (-j10 * dex + j00 * dey) / det;
                    const double deta = hypot(ddx, ddy);
                    const double dbeta = jac_inv_norm(j00, j01, j10, j11, det);
                    const double eps_dd = 1e-29 * fmax(1.0, mag);
                    const double deta_cert = deta + dbeta * eps_dd;
                    const double r_bound = qr + fabs(qx.lo) + fabs(qy.lo) + 2.0 * deta_cert;
                    if (isfinite(deta_cert) && (r_bound < ma) &&
                        (deta_cert < 1e-7 * fmax(1.0, qr)) &&
                        (lipschitz_bound(r_bound) * dbeta * deta_cert < 0.45)) {
                        px = qx.hi;
                        py = qy.hi;
                        return true;
                    }
                    if (!isfinite(deta) || deta == 0.0)
                        break;
                    double sc = fmin(1.0, 0.25 / fmax(deta, 1e-12));
                    bool accepted = false;
                    for (int ls = 0; ls < 16; ++ls) {
                        const FisheyeDD nx = fisheye_dd_add(qx, {-sc * ddx, 0.0});
                        const FisheyeDD ny = fisheye_dd_add(qy, {-sc * ddy, 0.0});
                        double cj00 = 0.0, cj01 = 0.0, cj10 = 0.0, cj11 = 0.0, cdet = 0.0;
                        if (hypot(nx.hi, ny.hi) < ma && jac_pos(nx.hi, ny.hi, cj00, cj01, cj10, cj11, cdet)) {
                            double nex = 0.0, ney = 0.0;
                            eval_err_dd(nx, ny, nex, ney);
                            const double nerr2 = nex * nex + ney * ney;
                            if (isfinite(nerr2) && nerr2 < derr2) {
                                qx = nx;
                                qy = ny;
                                dex = nex;
                                dey = ney;
                                derr2 = nerr2;
                                accepted = true;
                                break;
                            }
                        }
                        sc *= 0.5;
                    }
                    if (!accepted)
                        break;
                }
            }
            return false;
        };
        auto segment_pos = [&](const double x0, const double y0, const double x1, const double y1,
                               const int samples) -> bool {
            for (int k = 1; k <= samples; ++k) {
                const double s = static_cast<double>(k) / static_cast<double>(samples);
                const double x = x0 + s * (x1 - x0);
                const double y = y0 + s * (y1 - y0);
                double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
                if (!(hypot(x, y) < ma) || !jac_pos(x, y, j00, j01, j10, j11, det))
                    return false;
            }
            return true;
        };
        auto segment_certified = [&](const double x0, const double y0, const double x1, const double y1) -> bool {
            const double seg_len = hypot(x1 - x0, y1 - y0);
            const double r_max = fmax(hypot(x0, y0), hypot(x1, y1));
            if (!(r_max < ma))
                return false;
            double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
            if (seg_len == 0.0)
                return jac_pos(x0, y0, j00, j01, j10, j11, det);
            const double m_lip = lipschitz_bound(r_max);
            double s = 0.0;
            for (int it = 0; it < 32 && s < 1.0; ++it) {
                const double x = x0 + s * (x1 - x0);
                const double y = y0 + s * (y1 - y0);
                if (!jac_pos(x, y, j00, j01, j10, j11, det))
                    return false;
                const double beta = jac_inv_norm(j00, j01, j10, j11, det);
                const double ds = (m_lip > 0.0) ? (0.8 / (m_lip * beta * seg_len)) : 1.0;
                if (!(ds > 1e-4))
                    return false;
                s = fmin(1.0, s + ds);
            }
            return (s >= 1.0) && jac_pos(x1, y1, j00, j01, j10, j11, det);
        };
        auto polar_connected = [&](const double px, const double py) -> bool {
            const double r = hypot(px, py);
            if (!(r < ma))
                return false;
            if (r == 0.0 || segment_certified(0.0, 0.0, px, py))
                return true;
            const double phi0 = atan2(py, px);
            const double offsets[7] = {
                0.25 * kPiD, -0.25 * kPiD, 0.5 * kPiD, -0.5 * kPiD, 0.75 * kPiD, -0.75 * kPiD, kPiD};
            for (int oi = 0; oi < 7; ++oi) {
                const double dphi = offsets[oi];
                const double phi_spoke = phi0 + dphi;
                const double sx = r * cos(phi_spoke);
                const double sy = r * sin(phi_spoke);
                if (!segment_pos(0.0, 0.0, sx, sy, 24))
                    continue;
                bool arc_ok = true;
                for (int k = 1; k <= 24; ++k) {
                    const double phi = phi_spoke - dphi * (static_cast<double>(k) / 24.0);
                    const double ax = r * cos(phi);
                    const double ay = r * sin(phi);
                    double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
                    if (!jac_pos(ax, ay, j00, j01, j10, j11, det)) {
                        arc_ok = false;
                        break;
                    }
                }
                if (arc_ok)
                    return true;
            }
            return false;
        };
        auto damped_newton = [&](double& qx, double& qy, const double tu, const double tv,
                                 const int max_iters, const double stop_tol, const bool check_seg) -> bool {
            double ex = 0.0, ey = 0.0;
            eval_err_target(qx, qy, tu, tv, ex, ey);
            double err2 = ex * ex + ey * ey;
            const double stop2 = stop_tol * stop_tol;
            for (int it = 0; it < max_iters; ++it) {
                if (!isfinite(err2))
                    return false;
                if (err2 <= stop2)
                    return true;
                double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
                if (!jac_pos(qx, qy, j00, j01, j10, j11, det))
                    return false;
                const double dx = (j11 * ex - j01 * ey) / det;
                const double dy = (-j10 * ex + j00 * ey) / det;
                const double step_len = hypot(dx, dy);
                if (!isfinite(step_len))
                    return false;
                if (step_len == 0.0)
                    break;
                double step_scale = fmin(1.0, 0.35 / fmax(step_len, 1e-12));
                bool accepted = false;
                for (int ls = 0; ls < 16; ++ls) {
                    const double cand_x = qx - step_scale * dx;
                    const double cand_y = qy - step_scale * dy;
                    double cj00 = 0.0, cj01 = 0.0, cj10 = 0.0, cj11 = 0.0, cdet = 0.0;
                    if (hypot(cand_x, cand_y) < ma && jac_pos(cand_x, cand_y, cj00, cj01, cj10, cj11, cdet) &&
                        (!check_seg || segment_pos(qx, qy, cand_x, cand_y, 4))) {
                        double cex = 0.0, cey = 0.0;
                        eval_err_target(cand_x, cand_y, tu, tv, cex, cey);
                        const double cand_err2 = cex * cex + cey * cey;
                        if (isfinite(cand_err2) && cand_err2 < err2) {
                            qx = cand_x;
                            qy = cand_y;
                            ex = cex;
                            ey = cey;
                            err2 = cand_err2;
                            accepted = true;
                            break;
                        }
                    }
                    step_scale *= 0.5;
                }
                if (!accepted)
                    break;
            }
            return isfinite(err2) && err2 <= stop2;
        };
        auto make_ray = [&](const double px, const double py) -> CameraRay {
            const double th = hypot(px, py);
            if (th >= static_cast<double>(min_2d_norm)) {
                const double scale_factor = sin(th) / th;
                return {glm::fvec3{static_cast<float>(scale_factor * px),
                                   static_cast<float>(scale_factor * py),
                                   static_cast<float>(cos(th))},
                        true};
            }
            return {glm::fvec3{0.f, 0.f, 1.f}, true};
        };

        // Fast path: fixed-point on uv = radial(p) + prism(p), verified on the unfolded branch from (0, 0).
        const double uv_norm = hypot(ud, vd);
        const double polish_tol = 1e-15 * fmax(1.0, uv_norm);
        double rx = ud;
        double ry = vd;
        double tx = 0.0;
        double ty = 0.0;
        bool fixed_point_ok = true;
        for (size_t i = 0; i <= N_UNDISTORT_ITERATIONS; ++i) {
            if (i > 0) {
                const double r2 = tx * tx + ty * ty;
                const double px_t = 2.0 * p1 * tx * ty + p2 * (r2 + 2.0 * tx * tx) + sx1 * r2;
                const double py_t = p1 * (r2 + 2.0 * ty * ty) + 2.0 * p2 * tx * ty + sy1 * r2;
                rx = ud - px_t;
                ry = vd - py_t;
            }
            const double thetad = hypot(rx, ry);
            if (!(thetad < max_norm_d)) {
                fixed_point_ok = false;
                break;
            }
            bool converged = false;
            const double theta_d = eval_fisheye_radial_inverse_bracketed_d(
                k1, k2, k3, k4, ma, init_slope_d, thetad, converged);
            if (!(theta_d >= 0.0) || !(theta_d < ma) || !converged) {
                fixed_point_ok = false;
                break;
            }
            double next_tx = 0.0;
            double next_ty = 0.0;
            if (thetad >= static_cast<double>(min_2d_norm)) {
                const double scale = theta_d / thetad;
                next_tx = rx * scale;
                next_ty = ry * scale;
            }
            const double step_x = next_tx - tx;
            const double step_y = next_ty - ty;
            tx = next_tx;
            ty = next_ty;
            if (i > 0 && fabs(step_x) < 1e-12 && fabs(step_y) < 1e-12)
                break;
        }
        if (fixed_point_ok && segment_certified(0.0, 0.0, tx, ty)) {
            damped_newton(tx, ty, ud, vd, 8, polish_tol, true);
            if (certify_root(tx, ty))
                return make_ray(tx, ty);
        }

        // Homotopy continuation from the optical axis (0, 0) along t*(ud, vd), staying strictly
        // on the unfolded positive-orientation branch connected to the origin.
        {
            double t = 0.0;
            double px_c = 0.0;
            double py_c = 0.0;
            double dt = 1.0;
            for (int step = 0; step < 64 && t < 1.0; ++step) {
                const double t_try = fmin(1.0, t + dt);
                double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
                if (!jac_pos(px_c, py_c, j00, j01, j10, j11, det))
                    break;
                const double pdx = (j11 * (t_try - t) * ud - j01 * (t_try - t) * vd) / det;
                const double pdy = (-j10 * (t_try - t) * ud + j00 * (t_try - t) * vd) / det;
                double qx = px_c;
                double qy = py_c;
                if (isfinite(pdx) && isfinite(pdy) && hypot(pdx, pdy) <= 0.25 &&
                    segment_pos(px_c, py_c, px_c + pdx, py_c + pdy, 4)) {
                    qx = px_c + pdx;
                    qy = py_c + pdy;
                }
                const double tol =
                    (t_try == 1.0) ? (1e-13 * fmax(1.0, uv_norm)) : (1e-6 * fmax(1.0, uv_norm));
                if (damped_newton(qx, qy, t_try * ud, t_try * vd, t_try == 1.0 ? 48 : 16, tol, true)) {
                    t = t_try;
                    px_c = qx;
                    py_c = qy;
                    dt = fmin(1.0 - t, dt * 2.0);
                } else {
                    dt *= 0.5;
                    if (dt < 1e-6)
                        break;
                }
            }
            if (t >= 1.0) {
                damped_newton(px_c, py_c, ud, vd, 24, polish_tol, true);
                if (certify_root(px_c, py_c))
                    return make_ray(px_c, py_c);
            }
        }

        // Fallback for localized 1D near-inflection blisters blocking the straight ray t*(ud, vd):
        // reduce the 2D ThinPrismFisheye system F(x, y) = (ud, vd) algebraically to 1D in radius r
        // via x*lambda = A(r), y*lambda = B(r), with lambda = s(r^2) + 2*p2*x + 2*p1*y, so
        // (x, y) = sigma*r*(A, B)/D and h_sigma(r) = sigma*r*s(r^2)*D + 2*r^2*(p2*A + p1*B) - D^2 = 0.
        // Selecting the innermost Kantorovich-certified 2D polar-connected root covers arbitrary
        // off-axis tangential/prism azimuth shifts without azimuth guessing.
        bool found_polar = false;
        double best_r = ma + 1.0;
        double best_x = 0.0;
        double best_y = 0.0;
        auto try_polar_seed = [&](const double sx, const double sy) {
            double qx = sx;
            double qy = sy;
            double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
            if (!(hypot(qx, qy) < ma) || !jac_pos(qx, qy, j00, j01, j10, j11, det))
                return;
            damped_newton(qx, qy, ud, vd, 32, polish_tol, false);
            if (certify_root(qx, qy) && polar_connected(qx, qy)) {
                const double r = hypot(qx, qy);
                if (!found_polar || r < best_r) {
                    found_polar = true;
                    best_r = r;
                    best_x = qx;
                    best_y = qy;
                }
            }
        };
        if (fixed_point_ok)
            try_polar_seed(tx, ty);
        {
            const double cx_p = p2 + sx1;
            const double cy_p = p1 + sy1;
            const double c2 = cx_p * cx_p + cy_p * cy_p;
            const double r_max = ma * (1.0 - 1e-9);
            double r_cusp = -1.0;
            if (c2 > 0.0) {
                const double r0_sq = (ud * cx_p + vd * cy_p) / c2;
                if (r0_sq > 0.0 && r0_sq < r_max * r_max) {
                    r_cusp = sqrt(r0_sq);
                    const double p_norm = hypot(p2, p1);
                    const double s0 = 1.0 + r0_sq * (k1 + r0_sq * (k2 + r0_sq * (k3 + r0_sq * k4)));
                    if (p_norm > 0.0) {
                        const double q_proj = -s0 / (2.0 * p_norm);
                        if (fabs(q_proj) <= r_cusp) {
                            const double perp = sqrt(fmax(0.0, r0_sq - q_proj * q_proj));
                            const double ux = p2 / p_norm;
                            const double uy = p1 / p_norm;
                            try_polar_seed(q_proj * ux - perp * uy, q_proj * uy + perp * ux);
                            try_polar_seed(q_proj * ux + perp * uy, q_proj * uy - perp * ux);
                        }
                    }
                }
            }
            constexpr int kRadialSteps = 128;
            for (int si = 0; si < 2; ++si) {
                const double sigma = (si == 0) ? 1.0 : -1.0;
                auto eval_h = [&](const double r, double& h_out, double& dh_out) {
                    const double r2 = r * r;
                    const double A = ud - cx_p * r2;
                    const double B = vd - cy_p * r2;
                    const double D2 = A * A + B * B;
                    const double D = hypot(A, B);
                    const double s = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)));
                    const double q = r * s;
                    const double dq = 1.0 + r2 * (3.0 * k1 + r2 * (5.0 * k2 + r2 * (7.0 * k3 + r2 * 9.0 * k4)));
                    const double T = p2 * A + p1 * B;
                    h_out = sigma * q * D + 2.0 * r2 * T - D2;
                    const double dA = -2.0 * cx_p * r;
                    const double dB = -2.0 * cy_p * r;
                    const double AdA_BdB = A * dA + B * dB;
                    const double dD = (D > 1e-15) ? (AdA_BdB / D) : 0.0;
                    const double dT = p2 * dA + p1 * dB;
                    dh_out = sigma * (dq * D + q * dD) + 4.0 * r * T + 2.0 * r2 * dT - 2.0 * AdA_BdB;
                };
                auto try_radius = [&](const double r) {
                    if (!(r > 0.0 && r < ma))
                        return;
                    const double r2 = r * r;
                    const double A = ud - cx_p * r2;
                    const double B = vd - cy_p * r2;
                    const double D = hypot(A, B);
                    if (D > 1e-15)
                        try_polar_seed(sigma * r * (A / D), sigma * r * (B / D));
                };
                auto bisect_h = [&](const double ra, const double rb, const double ha) {
                    double la = ra;
                    double lb = rb;
                    double hla = ha;
                    for (int it = 0; it < 24; ++it) {
                        const double mid = 0.5 * (la + lb);
                        double hm = 0.0, dhm = 0.0;
                        eval_h(mid, hm, dhm);
                        if ((hla <= 0.0) == (hm <= 0.0)) {
                            la = mid;
                            hla = hm;
                        } else {
                            lb = mid;
                        }
                    }
                    try_radius(0.5 * (la + lb));
                    try_radius(la);
                    try_radius(lb);
                };
                auto process_interval = [&](const double ra, const double ha, const double dha,
                                            const double rb, const double hb, const double dhb) {
                    if ((dha < 0.0 && dhb > 0.0) || (dha > 0.0 && dhb < 0.0)) {
                        double la = ra;
                        double lb = rb;
                        double dla = dha;
                        for (int it = 0; it < 24; ++it) {
                            const double mid = 0.5 * (la + lb);
                            double hm = 0.0, dhm = 0.0;
                            eval_h(mid, hm, dhm);
                            if ((dla <= 0.0) == (dhm <= 0.0)) {
                                la = mid;
                                dla = dhm;
                            } else {
                                lb = mid;
                            }
                        }
                        const double rext = 0.5 * (la + lb);
                        double he = 0.0, dhe = 0.0;
                        eval_h(rext, he, dhe);
                        if ((ha <= 0.0 && he >= 0.0) || (ha >= 0.0 && he <= 0.0))
                            bisect_h(ra, rext, ha);
                        if ((he <= 0.0 && hb >= 0.0) || (he >= 0.0 && hb <= 0.0))
                            bisect_h(rext, rb, he);
                        try_radius(rext);
                        try_radius(la);
                        try_radius(lb);
                    } else if ((ha <= 0.0 && hb >= 0.0) || (ha >= 0.0 && hb <= 0.0)) {
                        bisect_h(ra, rb, ha);
                    }
                };
                const double scan_max = found_polar ? fmin(r_max, best_r) : r_max;
                double prev_r = 0.0, prev_h = 0.0, prev_dh = 0.0;
                eval_h(0.0, prev_h, prev_dh);
                double prev_prev_abs_h = fabs(prev_h);
                for (int i = 1; i <= kRadialSteps; ++i) {
                    const double cur_r = scan_max * (static_cast<double>(i) / static_cast<double>(kRadialSteps));
                    if (r_cusp > prev_r && r_cusp < cur_r) {
                        double ch = 0.0, cdh = 0.0;
                        eval_h(r_cusp, ch, cdh);
                        process_interval(prev_r, prev_h, prev_dh, r_cusp, ch, cdh);
                        prev_prev_abs_h = fabs(prev_h);
                        prev_r = r_cusp;
                        prev_h = ch;
                        prev_dh = cdh;
                    }
                    double cur_h = 0.0, cur_dh = 0.0;
                    eval_h(cur_r, cur_h, cur_dh);
                    process_interval(prev_r, prev_h, prev_dh, cur_r, cur_h, cur_dh);
                    const double prev_abs_h = fabs(prev_h);
                    const double cur_abs_h = fabs(cur_h);
                    if (i >= 2 && prev_abs_h <= prev_prev_abs_h && prev_abs_h <= cur_abs_h)
                        try_radius(prev_r);
                    prev_prev_abs_h = prev_abs_h;
                    prev_r = cur_r;
                    prev_h = cur_h;
                    prev_dh = cur_dh;
                    if (found_polar && prev_r >= best_r)
                        break;
                }
            }
        }
        if (found_polar)
            return make_ray(best_x, best_y);
        return {glm::fvec3{0.f, 0.f, 1.f}, false};
    }

    // COLMAP ThinPrismFisheyeCameraModel tangential and prism terms of a theta-scaled point.
    inline __device__ glm::fvec2 thin_prism_terms(glm::fvec2 const& point) const {
        auto const& thin_prism = parameters.thin_prism_coeffs;
        auto const p1 = thin_prism[0];
        auto const p2 = thin_prism[1];
        auto const sx1 = thin_prism[2];
        auto const sy1 = thin_prism[3];
        auto const r2 = point.x * point.x + point.y * point.y;
        return {2.f * p1 * point.x * point.y + p2 * (r2 + 2.f * point.x * point.x) + sx1 * r2,
                p1 * (r2 + 2.f * point.y * point.y) + 2.f * p2 * point.x * point.y + sy1 * r2};
    }
};

// ---------------------------------------------------------------------------------------------

// Gaussian projections

// The approximation of a transformed distribution is performed by an
// UnscentedTransform, which is based on the idea to approximate the transformed
// distribution's momements by mapping a set of sigma points, which are sampled
// according to the input distribution.
//
// In general, unscented transform are *derivative-free* and provide an
// attractive compromisse in terms of accuracy (better approximation quality
// than simple linearized distribution updates) and are faster to evaluate
// compared to more accurate estimations (like Monte Carlo simulations), as they
// provide a "guided" selection of the sample points to transform and require
// much less transformation function evaluations.

// See
//
// - "Some Relations Between Extended and Unscented Kalman Filters" - Gustafsson
// and Hendeby 2012
// - "On Unscented Kalman Filtering for State Estimation of Continuous-Time
// Nonlinear Systems" - Särkkä 2007
//
// for references

struct SigmaPoints {
    std::array<glm::fvec3, 2 * 3 + 1> points;
    std::array<float, 2 * 3 + 1> weights_mean;
    std::array<float, 2 * 3 + 1> weights_covariance;
};

inline __device__ auto world_gaussian_sigma_points(
    UnscentedTransformParameters const& unscented_transform_parameters,
    glm::fvec3 const& gaussian_world_mean,
    glm::fvec3 const& gaussian_world_scale,
    glm::fquat const& gaussian_world_rot) -> SigmaPoints {
    size_t constexpr static D = 3;
    auto const& alpha = unscented_transform_parameters.alpha;
    auto const& beta = unscented_transform_parameters.beta;
    auto const& kappa = unscented_transform_parameters.kappa;
    auto const lambda = alpha * alpha * (D + kappa) - D;

    // Compute rotation matrix R from quaternion (scaling matrix S is diag(s_i))
    glm::fmat3 R = glm::mat3_cast(gaussian_world_rot);

    // The _factored_ Gaussian covariance parametrization C = (S * R)^T * (S *
    // R) provides a closed form of it's SVD C = U * Σ * U^T with U = R^T and Σ
    // = S^T*S = diag((s_i)^2).

    // Use this closed form SVD to compute sigma points and weights from a (D +
    // lambda)-scaled covariance C (cf. "On Unscented Kalman Filtering for State
    // Estimation of Continuous-Time Nonlinear Systems" - Särkkä 2007). In
    // particular, this means that the singular values are given by σ_i = s_i
    // and the singular vectors u_i are the columns of R
    auto ret = SigmaPoints{};

    ret.points[0] = gaussian_world_mean;

#pragma unroll
    for (auto i = 0u; i < D; ++i) {
        auto const delta =
            std::sqrt(D + lambda) * gaussian_world_scale[i] * R[i];
        // "m + sqrt((n+lambda)*C)_i"
        ret.points[i + 1] = gaussian_world_mean + delta;
        // "m - sqrt((n+lambda)*C)_i"
        ret.points[i + 1 + D] = gaussian_world_mean - delta;
    }

    // Compute weights
    ret.weights_mean[0] = lambda / (D + lambda);
    ret.weights_covariance[0] =
        lambda / (D + lambda) + (1 - alpha * alpha + beta);

#pragma unroll
    for (auto i = 0u; i < 2 * D; ++i) {
        ret.weights_mean[i + 1] = 1 / (2 * (D + lambda));
        ret.weights_covariance[i + 1] = 1 / (2 * (D + lambda));
    }

    return ret;
}

struct ImageGaussianReturn {
    glm::fvec2 mean;
    glm::fmat2 covariance;
    bool valid;
};

template <class CameraModel>
inline __device__ auto
world_gaussian_to_image_gaussian_unscented_transform_shutter_pose(
    CameraModel const& camera_model,
    RollingShutterParameters const& rolling_shutter_parameters,
    UnscentedTransformParameters const& unscented_transform_parameters,
    glm::fvec3 const& gaussian_world_mean,
    glm::fvec3 const& gaussian_world_scale,
    glm::fquat const& gaussian_world_rot) -> ImageGaussianReturn {
    // Compute sigma points for input distribution
    auto const sigma_points = world_gaussian_sigma_points(
        unscented_transform_parameters,
        gaussian_world_mean,
        gaussian_world_scale,
        gaussian_world_rot);

    // Transform sigma points / compute approximation of output distribution via
    // sample mean / covariance
    bool valid = unscented_transform_parameters.require_all_sigma_points_valid;
    auto image_points = std::array<glm::fvec2, 2 * 3 + 1>{};
    auto image_mean = glm::fvec2{0};
    auto image_covariance = glm::fmat2{0};
#pragma unroll
    for (auto i = 0u; i < std::size(image_points); ++i) {
        // Annotate with 'template' to avoid warning #174-D: expression has no effect.
        auto const projection =
            camera_model.template world_point_to_image_point_shutter_pose<>(
                sigma_points.points[i], rolling_shutter_parameters,
                unscented_transform_parameters.in_image_margin_factor);
        auto const& image_point = projection.imagePoint;
        auto const point_valid = projection.valid_flag;

        if (unscented_transform_parameters.require_all_sigma_points_valid) {
            valid &= point_valid; // all have to be valid
            if (!point_valid) {
                // Early exit if invalid
                return {image_mean, image_covariance, false};
            }
        } else {
            valid |= point_valid; // any valid is sufficient
        }
        image_points[i] = {image_point.x, image_point.y};

        image_mean += sigma_points.weights_mean[i] * image_points[i];
    }

    if (!valid) {
        // Early exit if invalid
        return {image_mean, image_covariance, false};
    }

#pragma unroll
    for (auto i = 0u; i < std::size(image_points); ++i) {
        auto const image_mean_vec = image_points[i] - image_mean;
        image_covariance += sigma_points.weights_covariance[i] *
                            glm::outerProduct(image_mean_vec, image_mean_vec);
    }

    return {image_mean, image_covariance, valid};
}
