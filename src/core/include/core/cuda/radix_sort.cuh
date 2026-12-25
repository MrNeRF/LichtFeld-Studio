/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// cub::DeviceRadixSort with the policy chain cut at SM 7.0.
//
// CUB's default chain reaches back to SM 3.5. Its SM 3.5 and SM 5.0 policies
// sort with the classic upsweep/scan/downsweep passes, so every sort
// instantiates those five kernels next to the onesweep ones. From SM 6.0 on,
// every policy sorts 32- and 64-bit keys with onesweep; LichtFeld Studio
// requires SM 7.5, so for those keys the classic kernels are dead code that
// PTX-only builds still JIT-compile on every new GPU and driver.
//
// The policies below are CUB's own (same tuning, same selection by the
// device's PTX version); only the chain below SM 7.0 is gone. On SM 8.x,
// small keys (8- and 16-bit) with <=4-byte values also enable CUB's 8-bit
// Onesweep policy (Policy900's small-key tuning, ~35 KB static smem, pure
// SM 7.0+ instructions) so 16-bit tile sorts run in 2 Onesweep passes
// instead of classic upsweep/scan/downsweep.

#include <cub/device/device_radix_sort.cuh>
#include <cub/util_device.cuh>
#include <cub/version.cuh>
#include <type_traits>

namespace lfs::core::cuda {

// Policy700/800/900, DeviceRadixSortPolicy, and choose_offset_t live in CUB 2.4..2.7
// (CUDA 12.5..12.8). CUB 2.8+ (CUDA 12.9+) prunes ChainedPolicy by __CUDA_ARCH_LIST__
// via private invoke_static (making dual ChainedPolicy inheritance ambiguous) and adds
// Policy1000, so fall back to cub::DeviceRadixSort on CUB 2.8+ and older toolkits.
#if defined(CUB_VERSION) && CUB_VERSION >= 200400 && CUB_VERSION < 200800

    template <typename KeyT, typename ValueT, typename OffsetT>
    struct RadixSortPolicyHub {
        using Cub = cub::DeviceRadixSortPolicy<KeyT, ValueT, OffsetT>;

        struct Policy700 : Cub::Policy700, cub::ChainedPolicy<700, Policy700, Policy700> {
            using cub::ChainedPolicy<700, Policy700, Policy700>::ActivePolicy;
            using cub::ChainedPolicy<700, Policy700, Policy700>::Invoke;
        };
        struct Policy800 : Cub::Policy800, cub::ChainedPolicy<800, Policy800, Policy700> {
            using cub::ChainedPolicy<800, Policy800, Policy700>::ActivePolicy;
            using cub::ChainedPolicy<800, Policy800, Policy700>::Invoke;
            static constexpr bool kSmallKeyOnesweep = sizeof(KeyT) < 4 && sizeof(ValueT) <= 4;
            enum { ONESWEEP = sizeof(KeyT) >= sizeof(uint32_t) || kSmallKeyOnesweep };
            using OnesweepPolicy = std::conditional_t<
                kSmallKeyOnesweep,
                typename Cub::Policy900::OnesweepSmallKeyPolicy,
                typename Cub::Policy800::OnesweepPolicy>;
        };
        struct Policy900 : Cub::Policy900, cub::ChainedPolicy<900, Policy900, Policy800> {
            using cub::ChainedPolicy<900, Policy900, Policy800>::ActivePolicy;
            using cub::ChainedPolicy<900, Policy900, Policy800>::Invoke;
        };
        using MaxPolicy = Policy900;
    };

    // The subset of cub::DeviceRadixSort's interface this code base uses, with
    // the same semantics: pointer overloads leave the inputs untouched, the
    // DoubleBuffer overloads may overwrite both buffers and flip the selectors.
    struct DeviceRadixSort {
        template <typename KeyT, typename ValueT, typename NumItemsT>
        static cudaError_t SortPairs(void* d_temp_storage, size_t& temp_storage_bytes, const KeyT* d_keys_in,
                                     KeyT* d_keys_out, const ValueT* d_values_in, ValueT* d_values_out,
                                     NumItemsT num_items, int begin_bit = 0, int end_bit = sizeof(KeyT) * 8,
                                     cudaStream_t stream = 0) {
            cub::DoubleBuffer<KeyT> keys(const_cast<KeyT*>(d_keys_in), d_keys_out);
            cub::DoubleBuffer<ValueT> values(const_cast<ValueT*>(d_values_in), d_values_out);
            return dispatch<false>(d_temp_storage, temp_storage_bytes, keys, values, num_items, begin_bit, end_bit,
                                   false, stream);
        }

        template <typename KeyT, typename ValueT, typename NumItemsT>
        static cudaError_t SortPairs(void* d_temp_storage, size_t& temp_storage_bytes, cub::DoubleBuffer<KeyT>& d_keys,
                                     cub::DoubleBuffer<ValueT>& d_values, NumItemsT num_items, int begin_bit = 0,
                                     int end_bit = sizeof(KeyT) * 8, cudaStream_t stream = 0) {
            return dispatch<false>(d_temp_storage, temp_storage_bytes, d_keys, d_values, num_items, begin_bit, end_bit,
                                   true, stream);
        }

        template <typename KeyT, typename ValueT, typename NumItemsT>
        static cudaError_t SortPairsDescending(void* d_temp_storage, size_t& temp_storage_bytes,
                                               const KeyT* d_keys_in, KeyT* d_keys_out, const ValueT* d_values_in,
                                               ValueT* d_values_out, NumItemsT num_items, int begin_bit = 0,
                                               int end_bit = sizeof(KeyT) * 8, cudaStream_t stream = 0) {
            cub::DoubleBuffer<KeyT> keys(const_cast<KeyT*>(d_keys_in), d_keys_out);
            cub::DoubleBuffer<ValueT> values(const_cast<ValueT*>(d_values_in), d_values_out);
            return dispatch<true>(d_temp_storage, temp_storage_bytes, keys, values, num_items, begin_bit, end_bit,
                                  false, stream);
        }

        template <typename KeyT, typename ValueT, typename NumItemsT>
        static cudaError_t SortPairsDescending(void* d_temp_storage, size_t& temp_storage_bytes,
                                               cub::DoubleBuffer<KeyT>& d_keys, cub::DoubleBuffer<ValueT>& d_values,
                                               NumItemsT num_items, int begin_bit = 0, int end_bit = sizeof(KeyT) * 8,
                                               cudaStream_t stream = 0) {
            return dispatch<true>(d_temp_storage, temp_storage_bytes, d_keys, d_values, num_items, begin_bit, end_bit,
                                  true, stream);
        }

        template <typename KeyT, typename NumItemsT>
        static cudaError_t SortKeys(void* d_temp_storage, size_t& temp_storage_bytes, const KeyT* d_keys_in,
                                    KeyT* d_keys_out, NumItemsT num_items, int begin_bit = 0,
                                    int end_bit = sizeof(KeyT) * 8, cudaStream_t stream = 0) {
            cub::DoubleBuffer<KeyT> keys(const_cast<KeyT*>(d_keys_in), d_keys_out);
            cub::DoubleBuffer<cub::NullType> values;
            return dispatch<false>(d_temp_storage, temp_storage_bytes, keys, values, num_items, begin_bit, end_bit,
                                   false, stream);
        }

        template <typename KeyT, typename NumItemsT>
        static cudaError_t SortKeys(void* d_temp_storage, size_t& temp_storage_bytes, cub::DoubleBuffer<KeyT>& d_keys,
                                    NumItemsT num_items, int begin_bit = 0, int end_bit = sizeof(KeyT) * 8,
                                    cudaStream_t stream = 0) {
            cub::DoubleBuffer<cub::NullType> values;
            return dispatch<false>(d_temp_storage, temp_storage_bytes, d_keys, values, num_items, begin_bit, end_bit,
                                   true, stream);
        }

    private:
        template <bool Descending, typename KeyT, typename ValueT, typename NumItemsT>
        static cudaError_t dispatch(void* d_temp_storage, size_t& temp_storage_bytes, cub::DoubleBuffer<KeyT>& keys,
                                    cub::DoubleBuffer<ValueT>& values, NumItemsT num_items, int begin_bit,
                                    int end_bit, bool is_overwrite_okay, cudaStream_t stream) {
            using OffsetT = cub::detail::choose_offset_t<NumItemsT>;
            using Dispatch =
                cub::DispatchRadixSort<Descending, KeyT, ValueT, OffsetT, RadixSortPolicyHub<KeyT, ValueT, OffsetT>>;
            return Dispatch::Dispatch(d_temp_storage, temp_storage_bytes, keys, values,
                                      static_cast<OffsetT>(num_items), begin_bit, end_bit, is_overwrite_okay, stream);
        }
    };

#else
    using DeviceRadixSort = cub::DeviceRadixSort;
#endif

} // namespace lfs::core::cuda
