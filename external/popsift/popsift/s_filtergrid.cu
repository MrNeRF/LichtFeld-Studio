/*
 * Copyright 2016-2017, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include "common/debug_macros.h"
#include "sift_config.h"
#include "sift_extremum.h"
#include "sift_pyramid.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace popsift {
    namespace {
        struct RankedInitialExtremum {
            InitialExtremum extremum;
            int octave;
            int index;
        };

        struct DownloadStreamCompletion {
            cudaStream_t stream;
            ~DownloadStreamCompletion() {
                // If an allocation/copy/validation throws while work is
                // queued, complete it before pinned source/destination
                // buffers are released during stack unwinding.
                if (stream)
                    cudaStreamSynchronize(stream);
            }
        };

        bool deterministic_extremum_less(const RankedInitialExtremum& lhs,
                                         const RankedInitialExtremum& rhs) {
            const InitialExtremum& l = lhs.extremum;
            const InitialExtremum& r = rhs.extremum;
            const auto lhs_key = std::tie(lhs.octave,
                                          l.lpos,
                                          l.ybase,
                                          l.xbase,
                                          l.yfrac,
                                          l.xfrac,
                                          l.sigma,
                                          l.ypos,
                                          l.xpos,
                                          l.cell);
            const auto rhs_key = std::tie(rhs.octave,
                                          r.lpos,
                                          r.ybase,
                                          r.xbase,
                                          r.yfrac,
                                          r.xfrac,
                                          r.sigma,
                                          r.ypos,
                                          r.xpos,
                                          r.cell);
            if (lhs_key != rhs_key) {
                return lhs_key < rhs_key;
            }
            // Exact duplicate detections are semantically interchangeable.
            // Retain their input order only as the final strict-order key so
            // a capacity boundary can never turn a duplicate into a failure.
            return lhs.index < rhs.index;
        }

        bool ranked_extremum_less(const RankedInitialExtremum& lhs,
                                  const RankedInitialExtremum& rhs) {
            if (lhs.extremum.response != rhs.extremum.response) {
                return lhs.extremum.response > rhs.extremum.response;
            }
            return deterministic_extremum_less(lhs, rhs);
        }

    } // namespace

    __host__ int Pyramid::extrema_filter_response(const Config& conf, int ext_total) {
        // The extrema kernels publish one completion event per octave. Do
        // not drain unrelated CUDA work just to check the launch status;
        // stream waits below provide the exact producer dependencies.
        POP_CHK;
        const int keep_count = conf.getFilterMaxExtrema();
        if (keep_count <= 0) {
            throw std::logic_error("PopSift response-selection K must be positive");
        }
        if (ext_total <= keep_count) {
            throw std::logic_error(
                "PopSift response selection was called without exceeding its cap");
        }

        std::vector<RankedInitialExtremum> ranked;
        ranked.reserve(static_cast<std::size_t>(ext_total));
        int counted_extrema = 0;
        std::vector<std::vector<int>> host_offsets(
            static_cast<std::size_t>(_num_octaves));
        DownloadStreamCompletion stream_completion{_download_stream};
        for (int octave = 0; octave < _num_octaves; ++octave) {
            const int octave_count = hct.ext_ct[octave];
            if (octave_count < 0 || octave_count > h_consts.max_extrema) {
                throw std::runtime_error(
                    "PopSift response selection received an invalid octave count");
            }
            counted_extrema += octave_count;
            if (octave_count == 0)
                continue;

            const auto bytes = static_cast<std::size_t>(octave_count) *
                               sizeof(InitialExtremum);
            const std::size_t octave_offset =
                static_cast<std::size_t>(octave) *
                static_cast<std::size_t>(h_consts.max_extrema);
            if (!_response_host_extrema ||
                octave_offset + static_cast<std::size_t>(octave_count) >
                    _response_host_extrema_elements) {
                throw std::runtime_error(
                    "Persistent response-selection scratch is undersized");
            }
            InitialExtremum* buffer = _response_host_extrema + octave_offset;

            // extrema_done is recorded immediately after the detector kernel
            // on this octave's stream in find_extrema(). The download stream
            // therefore waits only for the producer it is about to read.
            cuda::event_wait(_octaves[octave].getEventExtremaDone(),
                             _download_stream, __FILE__, __LINE__);
            const cudaError_t copy_error = cudaMemcpyAsync(
                buffer,
                dobuf_shadow.i_ext_dat[octave],
                bytes,
                cudaMemcpyDeviceToHost,
                _download_stream);
            POP_CUDA_FATAL_TEST(copy_error,
                                "Could not enqueue response-selection download: ");
        }
        const cudaError_t download_error = cudaStreamSynchronize(_download_stream);
        POP_CUDA_FATAL_TEST(download_error,
                            "Could not complete response-selection download: ");
        POP_CHK;

        for (int octave = 0; octave < _num_octaves; ++octave) {
            const int octave_count = hct.ext_ct[octave];
            for (int index = 0; index < octave_count; ++index) {
                const InitialExtremum& extremum =
                    _response_host_extrema[static_cast<std::size_t>(octave) *
                                               static_cast<std::size_t>(h_consts.max_extrema) +
                                           static_cast<std::size_t>(index)];
                if (extremum.ignore || !std::isfinite(extremum.response) ||
                    extremum.response < 0.0f || !std::isfinite(extremum.xfrac) ||
                    !std::isfinite(extremum.yfrac) || !std::isfinite(extremum.sigma) ||
                    !std::isfinite(extremum.xpos) || !std::isfinite(extremum.ypos)) {
                    throw std::runtime_error(
                        "PopSift response selection received invalid extremum values");
                }
                ranked.push_back({extremum, octave, index});
            }
        }
        if (counted_extrema != ext_total || ranked.size() != static_cast<std::size_t>(ext_total)) {
            throw std::runtime_error(
                "PopSift response-selection count does not match the detector result");
        }

        const auto pivot = ranked.begin() + std::min<std::size_t>(ranked.size(), static_cast<std::size_t>(keep_count) + 1);
        std::partial_sort(ranked.begin(), pivot, ranked.end(), ranked_extremum_less);
        if (!std::is_sorted(ranked.begin(), pivot, ranked_extremum_less)) {
            throw std::logic_error(
                "PopSift response-selection output is not sorted by response");
        }
        if (ranked[static_cast<std::size_t>(keep_count - 1)].extremum.response <
            ranked[static_cast<std::size_t>(keep_count)].extremum.response) {
            throw std::logic_error(
                "PopSift response-selection cutoff violates descending response order");
        }

        std::vector<std::vector<RankedInitialExtremum>> selected(
            static_cast<std::size_t>(_num_octaves));
        for (int index = 0; index < keep_count; ++index) {
            const RankedInitialExtremum& extremum = ranked[static_cast<std::size_t>(index)];
            selected[static_cast<std::size_t>(extremum.octave)].push_back(extremum);
        }

        int selected_total = 0;
        // Keep every asynchronous H2D source alive until the download stream
        // has completed. The host vectors must not go out of scope at the end
        // of an octave iteration.
        for (int octave = 0; octave < _num_octaves; ++octave) {
            auto& octave_extrema = selected[static_cast<std::size_t>(octave)];
            std::sort(octave_extrema.begin(),
                      octave_extrema.end(),
                      deterministic_extremum_less);
            auto& offsets = host_offsets[static_cast<std::size_t>(octave)];
            offsets.reserve(octave_extrema.size());
            for (const RankedInitialExtremum& extremum : octave_extrema) {
                offsets.push_back(extremum.index);
            }
            if (!offsets.empty()) {
                const cudaError_t copy_error = cudaMemcpyAsync(
                    dobuf_shadow.i_ext_off[octave],
                    offsets.data(),
                    offsets.size() * sizeof(int),
                    cudaMemcpyHostToDevice,
                    _download_stream);
                POP_CUDA_FATAL_TEST(copy_error,
                                    "Could not enqueue response-selection offsets: ");
            }
            hct.ext_ct[octave] = static_cast<int>(offsets.size());
            selected_total += hct.ext_ct[octave];
        }
        const cudaError_t offset_error = cudaStreamSynchronize(_download_stream);
        POP_CUDA_FATAL_TEST(offset_error,
                            "Could not complete response-selection offsets: ");
        POP_CHK;
        if (selected_total != keep_count || selected_total > conf.getFilterMaxExtrema()) {
            throw std::logic_error(
                "PopSift response selection violated its output-cap postcondition");
        }
        hct.ext_filtered = ext_total - selected_total;
        writeDescCountersToDevice();
        return selected_total;
    }
} // namespace popsift

#if !POPSIFT_IS_DEFINED(POPSIFT_DISABLE_GRID_FILTER)

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_scan.h>
#include <thrust/tuple.h>
#include <thrust/version.h>

namespace popsift {

    struct FunctionSort_IncCell_DecScale {
        __device__ inline bool operator()(const thrust::tuple<int, float>& l, const thrust::tuple<int, float>& r) const {
            return ((thrust::get<0>(l) < thrust::get<0>(r)) ||
                    (thrust::get<0>(l) == thrust::get<0>(r) && thrust::get<1>(l) > thrust::get<1>(r)));
        }
    };

    struct FunctionSort_IncCell_IncScale {
        __device__ inline bool operator()(const thrust::tuple<int, float>& l, const thrust::tuple<int, float>& r) const {
            return ((thrust::get<0>(l) < thrust::get<0>(r)) ||
                    (thrust::get<0>(l) == thrust::get<0>(r) && thrust::get<1>(l) < thrust::get<1>(r)));
        }
    };

    struct FunctionExtractCell {
        __device__ inline thrust::tuple<int, float> operator()(const thrust::tuple<int, int>& val) const {
            /* During the filter stage, the i_ext_dat array is still compact (all intial
             * extrema do still have ignore==false), so that we can access every entry
             * directly).
             */
            const int octave = thrust::get<0>(val);
            const int idx = thrust::get<1>(val);
            InitialExtremum& e = dobuf.i_ext_dat[octave][idx];

            return thrust::make_tuple(e.cell, e.sigma * powf(2.0f, octave));
        }
    };

    struct FunctionIsAbove {
        int _limit;
        explicit FunctionIsAbove(int limit) : _limit(limit) {}

        __host__ __device__ inline bool operator()(int val) const {
            return val > _limit;
        }
    };

    struct FunctionDisableExtremum {
        __device__ inline void operator()(const thrust::tuple<int, int>& val) const {
            const int octave = thrust::get<0>(val);
            const int idx = thrust::get<1>(val);
            InitialExtremum& e = dobuf.i_ext_dat[octave][idx];
            e.ignore = true;
        }
    };

    struct FunctionExtractIgnored {
        __device__ inline int operator()(int idx, int octave) const {
            InitialExtremum& e = dobuf.i_ext_dat[octave][idx];
            if (e.ignore)
                return 0;
            else
                return 1;
        }
    };

    /* discard extrema that exceed a conf.getFilterMaxExtrema() */
    __host__ int Pyramid::extrema_filter_grid(const Config& conf, int ext_total) {
        /* At this time, we have host-side information about ext_ct[o], the number
         * of extrema we have found in octave o, and we have summed it up on the
         * host size. However, other values in the hct and dct data structures
         * have not been computed yet.
         * The extrema are only known in the InitialExtrema structure. We want to
         * perform grid filtering before their orientation is computed and they
         * are copied into the larger Extrema data structure.
         */
        if (conf.getFilterSorting() == Config::StrongestResponseFirst) {
            return extrema_filter_response(conf, ext_total);
        }

        const int slots = conf.getFilterGridSize();

        thrust::device_vector<int> octave_index(ext_total);
        thrust::device_vector<int> iext_index(ext_total);
        thrust::device_vector<int> cell_values(ext_total);
        thrust::device_vector<float> scale_values(ext_total);
        thrust::device_vector<int> cell_counts(slots * slots);
        thrust::device_vector<int> cell_offsets(slots * slots);

        int sum = 0;
        for (int o = 0; o < MAX_OCTAVES; o++) {
            const int ocount = hct.ext_ct[o];
            if (ocount > 0) {
                cudaStream_t oct_str = _octaves[o].getStream();

                // fill a continuous device array with octave of all initial extrema
                thrust::fill(thrust::cuda::par.on(oct_str),
                             octave_index.begin() + sum,
                             octave_index.begin() + sum + ocount,
                             o);
                // fill a continuous device array with index within octave of all initial extrema
                thrust::sequence(thrust::cuda::par.on(oct_str),
                                 iext_index.begin() + sum,
                                 iext_index.begin() + sum + ocount);
                sum += ocount;
            }
        }

        cudaDeviceSynchronize();

        // extract cell and scale value for all initial extrema
        FunctionExtractCell fun_extract_cell;

        thrust::transform(thrust::make_zip_iterator(thrust::make_tuple(octave_index.begin(),
                                                                       iext_index.begin())),
                          thrust::make_zip_iterator(thrust::make_tuple(octave_index.end(),
                                                                       iext_index.end())),
                          thrust::make_zip_iterator(thrust::make_tuple(cell_values.begin(),
                                                                       scale_values.begin())),
                          fun_extract_cell);
        if (conf.getFilterSorting() == Config::LargestScaleFirst) {
            FunctionSort_IncCell_DecScale fun_sort;
            thrust::sort_by_key(
                thrust::make_zip_iterator(thrust::make_tuple(cell_values.begin(),
                                                             scale_values.begin())),
                thrust::make_zip_iterator(thrust::make_tuple(cell_values.end(),
                                                             scale_values.end())),
                thrust::make_zip_iterator(thrust::make_tuple(octave_index.begin(),
                                                             iext_index.begin())),
                fun_sort);
        } else if (conf.getFilterSorting() == Config::SmallestScaleFirst) {
            FunctionSort_IncCell_IncScale fun_sort;
            thrust::sort_by_key(
                thrust::make_zip_iterator(thrust::make_tuple(cell_values.begin(),
                                                             scale_values.begin())),
                thrust::make_zip_iterator(thrust::make_tuple(cell_values.end(),
                                                             scale_values.end())),
                thrust::make_zip_iterator(thrust::make_tuple(octave_index.begin(),
                                                             iext_index.begin())),
                fun_sort);
        } else {
            // sort (octave,index,scale) tuples by their cell values (in which cell are they located)
            thrust::sort_by_key(
                cell_values.begin(),
                cell_values.end(),
                thrust::make_zip_iterator(thrust::make_tuple(octave_index.begin(),
                                                             iext_index.begin(),
                                                             scale_values.begin())));
        }

        // count the number of entries in all cells (in one operation instead of several reduce_if)
        thrust::reduce_by_key(cell_values.begin(), cell_values.end(),
                              thrust::make_constant_iterator(1),
                              thrust::make_discard_iterator(),
                              cell_counts.begin());

        // compute the offsets from cell_values start for each of the (pre-sorted) cell values
        thrust::exclusive_scan(cell_counts.begin(), cell_counts.end(), cell_offsets.begin());

        const int n = slots * slots;
        thrust::host_vector<int> h_cell_counts(n);
        thrust::host_vector<int> h_cell_permute(n);
        thrust::host_vector<int> h_cell_offsets(n);
        thrust::host_vector<int> h_cell_limits(n);
        thrust::host_vector<int> cell_count_prefix_sums(n);
        thrust::host_vector<int> cell_count_sumup(n);

        // move to host code - computing the limits on the GPU is too wasteful
        h_cell_counts = cell_counts;

        // offset to beginning of each cell value - recompute faster than copy
        thrust::exclusive_scan(h_cell_counts.begin(), h_cell_counts.end(), h_cell_offsets.begin());

        // offset to end indeces of each cell value - could shift h_cell_offsets and sum up counts
        thrust::inclusive_scan(h_cell_counts.begin(), h_cell_counts.end(), h_cell_limits.begin());

        // the cell filter algorithm requires the cell counts in increasing order, cell_permute
        // maps new position to original index
        thrust::sequence(h_cell_permute.begin(), h_cell_permute.end());
        thrust::sort_by_key(h_cell_counts.begin(), h_cell_counts.end(), h_cell_permute.begin());

        // several steps to find the cells that must loose extrema

        // inclusive prefix sum
        thrust::inclusive_scan(h_cell_counts.begin(), h_cell_counts.end(), cell_count_prefix_sums.begin());

        thrust::host_vector<int> h_reverse_index(n);
        thrust::sequence(h_reverse_index.begin(), h_reverse_index.end(),
                         n - 1,
                         -1);

        // sumup[i] = prefix sum[i] + sum( cell[i] copied into remaining cells )
        thrust::transform(h_cell_counts.begin(), h_cell_counts.end(),
                          h_reverse_index.begin(),
                          cell_count_sumup.begin(),
                          thrust::multiplies<int>());
        thrust::transform(cell_count_sumup.begin(), cell_count_sumup.end(),
                          cell_count_prefix_sums.begin(),
                          cell_count_sumup.begin(),
                          thrust::plus<int>());

        FunctionIsAbove function_is_above(conf.getFilterMaxExtrema());

        // count cells that are above the extrema limit after the summing. Those must share the
        // reduction of extrema
        int ct = thrust::count_if(cell_count_sumup.begin(), cell_count_sumup.end(),
                                  function_is_above);

        float tailaverage = float(thrust::reduce(&h_cell_counts[n - ct], &h_cell_counts[n])) / ct;

        int newlimit = ::ceilf(tailaverage - (ext_total - conf.getFilterMaxExtrema()) / ct);

        // clamp all cells to the computed limit - the total is now less than n extrema off
        thrust::transform(h_cell_counts.begin(), h_cell_counts.end(),
                          thrust::make_constant_iterator<int>(newlimit),
                          h_cell_counts.begin(),
                          thrust::minimum<int>());

        // back to original order
        thrust::sort_by_key(h_cell_permute.begin(), h_cell_permute.end(), h_cell_counts.begin());

        // transfer counts back to device
        cell_counts = h_cell_counts;

        for (int i = 0; i < h_cell_counts.size(); i++) {
            FunctionDisableExtremum fun_disable_extremum;

            int from = h_cell_offsets[i] + h_cell_counts[i];
            int to = h_cell_limits[i];

            thrust::for_each(
                thrust::make_zip_iterator(thrust::make_tuple(octave_index.begin() + from,
                                                             iext_index.begin() + from)),
                thrust::make_zip_iterator(thrust::make_tuple(octave_index.begin() + to,
                                                             iext_index.begin() + to)),
                fun_disable_extremum);
        }

        thrust::device_vector<int> grid(ext_total);

        int ret_ext_total = 0;

        for (int o = 0; o < MAX_OCTAVES; o++) {
            const int ocount = hct.ext_ct[o];

            if (ocount > 0) {
                FunctionExtractIgnored fun_extract_ignore;
#if THRUST_VERSION >= 300000
                ::cuda::std::identity fun_id;
#else
                thrust::identity<int> fun_id;
#endif

                grid.resize(ocount);

                thrust::transform(
                    thrust::make_counting_iterator(0),
                    thrust::make_counting_iterator(ocount),
                    thrust::make_constant_iterator(o),
                    grid.begin(),
                    fun_extract_ignore);

                thrust::device_ptr<int> off_ptr = thrust::device_pointer_cast(dobuf_shadow.i_ext_off[o]);

                thrust::copy_if(thrust::make_counting_iterator(0),
                                thrust::make_counting_iterator(ocount),
                                grid.begin(),
                                off_ptr,
                                fun_id);

                hct.ext_ct[o] = thrust::reduce(grid.begin(), grid.end());

                ret_ext_total += hct.ext_ct[o];
            }
        }

        writeDescCountersToDevice();

        return ret_ext_total;
    }
}; // namespace popsift

#else // not defined(DISABLE_GRID_FILTER)

namespace popsift {
    /* do nothing unless we have CUDA v 8 or newer */
    __host__ int Pyramid::extrema_filter_grid(const Config& conf, int ext_total) {
        if (conf.getFilterSorting() == Config::StrongestResponseFirst) {
            return extrema_filter_response(conf, ext_total);
        }
        return ext_total;
    }
}; // namespace popsift

#endif // not defined(DISABLE_GRID_FILTER)
