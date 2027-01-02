/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/cache_image_loader.hpp"

// Keep RAM queries independent of the image decoder. Static PLY consumers
// must be able to check for a CUDA device before loading the driver.
#ifdef __linux__
#include "core/native_fs.hpp"
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/sysinfo.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace lfs::io {

    std::size_t get_total_physical_memory() {
#ifdef __linux__
        struct sysinfo info;
        if (sysinfo(&info) == 0) {
            return info.totalram * info.mem_unit;
        }
#elif defined(_WIN32)
        MEMORYSTATUSEX mem_info;
        mem_info.dwLength = sizeof(MEMORYSTATUSEX);
        if (GlobalMemoryStatusEx(&mem_info)) {
            return mem_info.ullTotalPhys;
        }
#endif
        return DEFAULT_FALLBACK_MEMORY_GB * BYTES_PER_GB;
    }

    HostMemorySnapshot get_host_memory_snapshot() {
        HostMemorySnapshot snap;
#ifdef __linux__
        std::ifstream meminfo(lfs::core::native_fs::native_path("/proc/meminfo"), std::ios::binary);
        if (meminfo.is_open()) {
            bool got_total = false;
            bool got_avail = false;
            bool got_swap_total = false;
            bool got_swap_free = false;
            std::string line;
            while (std::getline(meminfo, line)) {
                auto parse_kb = [&](const char* prefix, std::size_t& out, bool& flag) {
                    const std::size_t len = std::strlen(prefix);
                    if (!flag && line.compare(0, len, prefix) == 0) {
                        std::istringstream iss(line.substr(len));
                        std::size_t value_kb = 0;
                        if (iss >> value_kb) {
                            out = value_kb * 1024;
                            flag = true;
                        }
                    }
                };
                parse_kb("MemTotal:", snap.total_ram, got_total);
                parse_kb("MemAvailable:", snap.available_ram, got_avail);
                parse_kb("SwapTotal:", snap.total_swap, got_swap_total);
                parse_kb("SwapFree:", snap.free_swap, got_swap_free);
                if (got_total && got_avail && got_swap_total && got_swap_free) {
                    break;
                }
            }
            if (got_total && got_avail) {
                return snap;
            }
        }
        struct sysinfo info;
        if (sysinfo(&info) == 0) {
            if (snap.total_ram == 0)
                snap.total_ram = info.totalram * info.mem_unit;
            if (snap.available_ram == 0)
                snap.available_ram = info.freeram * info.mem_unit;
            if (snap.total_swap == 0)
                snap.total_swap = info.totalswap * info.mem_unit;
            if (snap.free_swap == 0)
                snap.free_swap = info.freeswap * info.mem_unit;
            return snap;
        }
#elif defined(_WIN32)
        MEMORYSTATUSEX mem_info;
        mem_info.dwLength = sizeof(MEMORYSTATUSEX);
        if (GlobalMemoryStatusEx(&mem_info)) {
            snap.total_ram = static_cast<std::size_t>(mem_info.ullTotalPhys);
            snap.available_ram = static_cast<std::size_t>(mem_info.ullAvailPhys);
            if (mem_info.ullTotalPageFile > 0) {
                snap.total_swap = static_cast<std::size_t>(mem_info.ullTotalPageFile);
                snap.free_swap = static_cast<std::size_t>(mem_info.ullAvailPageFile);
            }
            return snap;
        }
#endif
        if (snap.total_ram == 0)
            snap.total_ram = DEFAULT_FALLBACK_MEMORY_GB * BYTES_PER_GB;
        if (snap.available_ram == 0)
            snap.available_ram = DEFAULT_FALLBACK_AVAILABLE_GB * BYTES_PER_GB;
        return snap;
    }

    std::size_t get_available_physical_memory() {
        return get_host_memory_snapshot().available_ram;
    }

    double get_memory_usage_ratio() {
        const std::size_t total = get_total_physical_memory();
        if (total == 0)
            return 1.0;
        const std::size_t available = get_available_physical_memory();
        return 1.0 - (static_cast<double>(available) / static_cast<double>(total));
    }

} // namespace lfs::io
