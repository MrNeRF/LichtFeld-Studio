/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Child side of the PTX precompiler: compiles every inventory container with
// context-free cuLibraryLoadData/cuLibraryUnload on a bounded thread pool, or
// (finalizer) initializes cudart under CUDA_MODULE_LOADING=EAGER so the driver
// links and caches the relocatable modules once. The pool also links each
// relocatable span with cuLink the way cudart does, so its PTX compiles in
// parallel with the rest and the finalizer finds it cached.

#include "app/ptx_precompile.hpp"

#include "core/executable_path.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/tensor_backend.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <fstream>
#include <functional>
#include <mutex>
#include <print>
#include <thread>
#include <unordered_set>

#ifdef _WIN32
#include <windows.h>

#include <werapi.h>
#else
#include <csignal>
#include <dlfcn.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lfs::app::ptx {

    namespace {

        constexpr int kRequiredDriverVersion = 12080;

        // Entry points resolved at run time: a static import of a newer symbol would make an
        // old driver fail in the loader, before preflight can explain the problem.
        struct DriverApi {
            void* module = nullptr;
            int version = 0;
            decltype(&cuInit) init = nullptr;
            decltype(&cuDeviceGetCount) device_count = nullptr;
            decltype(&cuDeviceGet) device_get = nullptr;
            decltype(&cuDeviceGetAttribute) attribute = nullptr;
            decltype(&cuDeviceGetUuid_v2) uuid = nullptr;       // MIG-aware
            decltype(&cuDeviceGetUuid) physical_uuid = nullptr; // optional
            decltype(&cuLibraryLoadData) library_load = nullptr;
            decltype(&cuLibraryUnload) library_unload = nullptr;
            // Relocatable prelinking (cuLink needs a current context).
            decltype(&cuDevicePrimaryCtxRetain) primary_retain = nullptr;
            decltype(&cuDevicePrimaryCtxRelease_v2) primary_release = nullptr;
            decltype(&cuCtxSetCurrent) set_current = nullptr;
            decltype(&cuLinkCreate_v2) link_create = nullptr;
            decltype(&cuLinkAddData_v2) link_add_data = nullptr;
            decltype(&cuLinkComplete) link_complete = nullptr;
            decltype(&cuLinkDestroy) link_destroy = nullptr;
        };

        template <typename Fn>
        bool resolve(void* const module, Fn& out, const char* const name) {
#ifdef _WIN32
            out = reinterpret_cast<Fn>(GetProcAddress(static_cast<HMODULE>(module), name));
#else
            out = reinterpret_cast<Fn>(dlsym(module, name));
#endif
            return out != nullptr;
        }

        std::optional<DriverApi> load_driver(const bool need_library, std::string& error) {
            DriverApi api;
#ifdef _WIN32
            api.module = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
            api.module = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
            decltype(&cuDriverGetVersion) driver_version = nullptr;
            if (!api.module) {
                error = "the CUDA driver library is not available";
            } else if (!resolve(api.module, driver_version, "cuDriverGetVersion") ||
                       driver_version(&api.version) != CUDA_SUCCESS || api.version < kRequiredDriverVersion) {
                error = std::format("CUDA driver API {} is older than {}", api.version, kRequiredDriverVersion);
            } else if (!resolve(api.module, api.init, "cuInit") ||
                       !resolve(api.module, api.device_count, "cuDeviceGetCount") ||
                       !resolve(api.module, api.device_get, "cuDeviceGet") ||
                       !resolve(api.module, api.attribute, "cuDeviceGetAttribute") ||
                       !resolve(api.module, api.uuid, "cuDeviceGetUuid_v2") ||
                       (need_library && (!resolve(api.module, api.library_load, "cuLibraryLoadData") ||
                                         !resolve(api.module, api.library_unload, "cuLibraryUnload") ||
                                         !resolve(api.module, api.primary_retain, "cuDevicePrimaryCtxRetain") ||
                                         !resolve(api.module, api.primary_release, "cuDevicePrimaryCtxRelease_v2") ||
                                         !resolve(api.module, api.set_current, "cuCtxSetCurrent") ||
                                         !resolve(api.module, api.link_create, "cuLinkCreate_v2") ||
                                         !resolve(api.module, api.link_add_data, "cuLinkAddData_v2") ||
                                         !resolve(api.module, api.link_complete, "cuLinkComplete") ||
                                         !resolve(api.module, api.link_destroy, "cuLinkDestroy")))) {
                error = "the CUDA driver lacks a required entry point";
            } else if (api.init(0) != CUDA_SUCCESS) {
                error = "cuInit failed";
            } else {
                resolve(api.module, api.physical_uuid, "cuDeviceGetUuid");
                return api;
            }
            return std::nullopt;
        }

        // The driver field stays empty.
        std::optional<GpuIdentity> read_gpu(const DriverApi& api, const int ordinal, std::string& error) {
            CUdevice device = 0;
            CUuuid uuid{};
            CUuuid physical{};
            int major = 0;
            int minor = 0;
            if (api.device_get(&device, ordinal) != CUDA_SUCCESS || api.uuid(&uuid, device) != CUDA_SUCCESS ||
                api.attribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
                api.attribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS) {
                error = "cannot read the CUDA device identity";
                return std::nullopt;
            }
            GpuIdentity gpu{.sm = major * 10 + minor};
            std::memcpy(gpu.uuid.data(), uuid.bytes, gpu.uuid.size());
            // A MIG instance reports its own UUID through _v2 only.
            gpu.mig = api.physical_uuid && api.physical_uuid(&physical, device) == CUDA_SUCCESS &&
                      std::memcmp(physical.bytes, uuid.bytes, sizeof(uuid.bytes)) != 0;
            return gpu;
        }

        // The single, serialized writer of the progress channel. A vanished parent ends the worker at once.
        struct Channel {
            std::uintptr_t value = 0;
            std::mutex mutex;

            [[nodiscard]] bool valid() const {
#ifdef _WIN32
                const auto handle = reinterpret_cast<HANDLE>(value);
                return handle && handle != INVALID_HANDLE_VALUE && GetFileType(handle) == FILE_TYPE_PIPE;
#else
                struct stat info {};
                return value > 2 && fstat(static_cast<int>(value), &info) == 0 && S_ISFIFO(info.st_mode);
#endif
            }

            void write(const std::string_view text) {
                std::lock_guard lock(mutex);
                for (std::size_t offset = 0; offset < text.size();) {
#ifdef _WIN32
                    DWORD written = 0;
                    if (!WriteFile(reinterpret_cast<HANDLE>(value), text.data() + offset,
                                   static_cast<DWORD>(text.size() - offset), &written, nullptr) ||
                        written == 0)
                        TerminateProcess(GetCurrentProcess(), 1);
#else
                    const auto written = ::write(static_cast<int>(value), text.data() + offset, text.size() - offset);
                    if (written < 0 && errno == EINTR)
                        continue;
                    if (written <= 0)
                        _exit(1);
#endif
                    offset += static_cast<std::size_t>(written);
                }
            }
        };

        struct WorkerArgs {
            bool finalize = false;
            unsigned threads = 1;
            std::string uuid_hex;
            int sm = 0;
            std::uintptr_t channel = 0;
            std::uint64_t parent = 0;
        };

        // Exactly the arguments run_child passes, in order.
        std::optional<WorkerArgs> parse_args(const int argc, const char* const* argv) {
            WorkerArgs args{.finalize = std::string_view(argv[1]) == kFinalizeFlag};
            if (argc != (args.finalize ? 7 : 8))
                return std::nullopt;
            int index = 2;
            const auto number = [&](const std::string_view key, auto& out) {
                const std::string_view argument = argv[index++];
                if (!argument.starts_with(key) || argument.size() == key.size())
                    return false;
                const auto [end, ec] = std::from_chars(argument.data() + key.size(), argument.data() + argument.size(), out);
                return ec == std::errc{} && end == argument.data() + argument.size();
            };
            int version = 0;
            if (!number("v=", version) || version != kProtocolVersion ||
                (!args.finalize && (!number("threads=", args.threads) || args.threads == 0 || args.threads > 64)))
                return std::nullopt;
            const std::string_view uuid = argv[index++];
            if (!uuid.starts_with("uuid=") || uuid.size() != 5 + 32)
                return std::nullopt;
            args.uuid_hex = uuid.substr(5);
            if (!number("sm=", args.sm) || !number("channel=", args.channel) || !number("parent=", args.parent))
                return std::nullopt;
            return args;
        }

        void harden_process([[maybe_unused]] const std::uint64_t parent) {
#ifdef _WIN32
            // A killed or crashing compiler must never raise a dialog.
            SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
            WerSetFlags(WER_FAULT_REPORTING_NO_UI);
#else
            // The parent's supervising thread lives as long as this process; if the
            // parent died before the signal was armed, stop now.
            prctl(PR_SET_PDEATHSIG, SIGKILL);
            if (static_cast<std::uint64_t>(getppid()) != parent)
                _exit(WorkerUsage);
#endif
        }

        [[noreturn]] void exit_worker(const int code) {
            std::fflush(nullptr);
            std::_Exit(code);
        }

        struct Job {
            std::string bytes;
            std::uint64_t weight = 0;
            std::string origin;
            bool relocatable = false; // a relocatable span, linked rather than loaded
        };

        // Every unique container, verified against the inventory, descending by weight (LPT).
        std::optional<std::vector<Job>> read_jobs(const Inventory& inventory, const std::filesystem::path& base,
                                                  std::string& error) {
            std::vector<Job> jobs;
            std::unordered_set<std::string> seen;
            for (const auto& artifact : inventory.artifacts) {
                const auto path = resolve_artifact(base, artifact.rel_path);
                std::error_code ec;
                std::ifstream file;
                if (path)
                    file.open(lfs::core::native_fs::native_path(*path), std::ios::binary);
                if (!path || !file || lfs::core::native_fs::file_size(*path, ec) != artifact.file_size || ec) {
                    error = std::format("{} is missing or differs from the inventory", artifact.rel_path);
                    return std::nullopt;
                }
                const auto add = [&](const Inventory::Container& container, const bool relocatable) {
                    if (!seen.insert(container.sha256).second)
                        return true;
                    Job job{std::string(container.length, '\0'), container.ptx_weight,
                            std::format("{}@{}", artifact.rel_path, container.offset), relocatable};
                    if (!file.seekg(static_cast<std::streamoff>(container.offset)) ||
                        !file.read(job.bytes.data(), static_cast<std::streamsize>(job.bytes.size())) ||
                        sha256_hex(job.bytes) != container.sha256) {
                        error = std::format("{} does not match its inventory digest", job.origin);
                        return false;
                    }
                    jobs.push_back(std::move(job));
                    return true;
                };
                for (const auto& container : artifact.containers)
                    if (!add(container, false))
                        return std::nullopt;
                if (artifact.relocatable && !add(*artifact.relocatable, true))
                    return std::nullopt;
            }
            std::ranges::stable_sort(jobs, std::ranges::greater{}, &Job::weight);
            return jobs;
        }

        // The fatbin containers of a relocatable span, in order, past linker zero padding.
        std::optional<std::vector<std::string_view>> split_containers(const std::string_view span) {
            constexpr std::uint32_t kMagic = 0xBA55ED50u;
            constexpr std::size_t kHeader = 16;
            std::vector<std::string_view> containers;
            for (std::size_t cursor = 0; cursor < span.size();) {
                if (span[cursor] == '\0') {
                    ++cursor;
                    continue;
                }
                std::uint32_t magic = 0;
                std::uint16_t header = 0;
                std::uint64_t fat = 0;
                if (span.size() - cursor < kHeader)
                    return std::nullopt;
                std::memcpy(&magic, span.data() + cursor, sizeof(magic));
                std::memcpy(&header, span.data() + cursor + 6, sizeof(header));
                std::memcpy(&fat, span.data() + cursor + 8, sizeof(fat));
                if (magic != kMagic || header < kHeader || header > span.size() - cursor ||
                    fat > span.size() - cursor - header)
                    return std::nullopt;
                if (fat != 0) // empty containers carry nothing to link
                    containers.push_back(span.substr(cursor, header + fat));
                cursor += header + fat;
            }
            return containers;
        }

        // Links every container of the span as cudart does (no JIT options, the device
        // runtime included), which caches each object's PTX under the key the finalizer uses.
        CUresult link_relocatable(const DriverApi& api, const std::string_view span) {
            const auto containers = split_containers(span);
            if (!containers || containers->empty())
                return CUDA_ERROR_INVALID_IMAGE;
            CUlinkState state = nullptr;
            CUresult status = api.link_create(0, nullptr, nullptr, &state);
            std::vector<std::uint64_t> aligned; // fatbin data must be 8-byte aligned
            for (const auto container : *containers) {
                if (status != CUDA_SUCCESS)
                    break;
                aligned.assign((container.size() + 7) / 8, 0);
                std::memcpy(aligned.data(), container.data(), container.size());
                status = api.link_add_data(state, CU_JIT_INPUT_FATBINARY, aligned.data(), container.size(),
                                           "lfs-relocatable", 0, nullptr, nullptr);
            }
            void* image = nullptr;
            std::size_t image_size = 0;
            if (status == CUDA_SUCCESS)
                status = api.link_complete(state, &image, &image_size);
            if (state)
                api.link_destroy(state);
            return status;
        }

        int compile_jobs(const DriverApi& api, std::vector<Job>& jobs, const unsigned requested_threads, Channel& channel) {
            const auto count = static_cast<std::uint32_t>(jobs.size());
            std::uint64_t total_weight = 0;
            for (const auto& job : jobs)
                total_weight += job.weight;
            channel.write(record("BEGIN {} {}", count, total_weight));

            // Largest-Processing-Time-first (LPT) across every worker keeps heavy modules off
            // the tail of the run and minimizes makespan.
            std::atomic<std::uint32_t> next_job{0};
            std::atomic<std::uint32_t> failed{0};
            std::atomic<std::uint64_t> completed_weight{0};
            // Only relocatable jobs need a context: the primary one, retained on first use.
            CUdevice device = 0;
            CUcontext context = nullptr;
            CUresult context_status = CUDA_ERROR_NOT_INITIALIZED;
            std::once_flag context_once;
            // Prelinking only warms the cache; the RDC finalizer links authoritatively,
            // so a failure here is reported but never fails the run.
            const auto prelink = [&](const Job& job) {
                std::call_once(context_once, [&] {
                    context_status = api.device_get(&device, 0);
                    if (context_status == CUDA_SUCCESS)
                        context_status = api.primary_retain(&context, device);
                });
                CUresult status = context_status;
                if (status == CUDA_SUCCESS)
                    status = api.set_current(context);
                if (status == CUDA_SUCCESS)
                    status = link_relocatable(api, job.bytes);
                if (status != CUDA_SUCCESS)
                    std::println(stderr, "PTX worker: prelinking {} failed with CUresult {}; the finalizer links it",
                                 job.origin, static_cast<int>(status));
            };
            const auto run = [&] {
                while (true) {
                    const std::uint32_t id = next_job.fetch_add(1u, std::memory_order_relaxed);
                    if (id >= count)
                        return;
                    auto& job = jobs[id];
                    channel.write(record("START {} {}", id, job.weight));
                    CUresult status = CUDA_SUCCESS;
                    if (job.relocatable) {
                        prelink(job);
                    } else {
                        CUlibrary library = nullptr;
                        // No options: they would change the driver's cache key.
                        status = api.library_load(&library, job.bytes.data(), nullptr, nullptr, 0, nullptr, nullptr, 0);
                        if (status == CUDA_SUCCESS)
                            status = api.library_unload(library);
                    }
                    if (status != CUDA_SUCCESS) {
                        ++failed;
                        std::println(stderr, "PTX worker: {} failed with CUresult {}", job.origin, static_cast<int>(status));
                    }
                    completed_weight += job.weight;
                    std::string().swap(job.bytes);
                    channel.write(record("DONE {} {}", id, static_cast<int>(status)));
                }
            };
            {
                std::vector<std::jthread> pool;
                for (unsigned i = 1; i < std::min(requested_threads, count); ++i)
                    pool.emplace_back(run);
                run();
            }
            if (context)
                api.primary_release(device);
            channel.write(record("END {} {} {}", count - failed.load(), failed.load(), completed_weight.load()));
            return failed == 0 ? WorkerSuccess : WorkerJobsFailed;
        }

        // cudart registers every module of this process; EAGER loading makes context
        // creation JIT-link the relocatable ones into the cache.
        int finalize_rdc(Channel& channel) {
            channel.write(record("BEGIN 1 1") + record("START 0 1"));
            cudaError_t status = cudaFree(nullptr);
            if (status == cudaSuccess)
                status = cudaDeviceSynchronize();
            if (status != cudaSuccess)
                std::println(stderr, "PTX finalizer: {}", cudaGetErrorString(status));
            const bool ok = status == cudaSuccess;
            channel.write(record("DONE 0 {}", static_cast<int>(status)) + record("END {} {} 1", ok ? 1 : 0, ok ? 0 : 1));
            return ok ? WorkerSuccess : WorkerJobsFailed;
        }

    } // namespace

    bool is_worker_invocation(const std::string_view first_argument) {
        return first_argument == kWorkerFlag || first_argument == kFinalizeFlag;
    }

    int run_worker(const int argc, const char* const* argv) {
        const auto args = parse_args(argc, argv);
        if (!args) {
            std::println(stderr, "PTX worker: invalid internal invocation");
            exit_worker(WorkerUsage);
        }
        harden_process(args->parent);
        Channel channel{.value = args->channel};
        // Without EAGER loading the finalizer would link nothing; it refuses to pretend.
        const char* const loading = std::getenv("CUDA_MODULE_LOADING");
        if (!channel.valid() || (args->finalize && (!loading || std::string_view(loading) != "EAGER")))
            exit_worker(WorkerUsage);

        const auto base = core::getExecutableDir();
        const auto inventory = load_inventory(base / kInventoryFileName);
        if (!inventory) {
            std::println(stderr, "PTX worker: {}", inventory.error().detail());
            exit_worker(WorkerInventoryInvalid);
        }
        std::string error;
        const auto api = load_driver(!args->finalize, error);
        if (!api) {
            std::println(stderr, "PTX worker: {}", error);
            exit_worker(WorkerDriverUnsupported);
        }
        // The parent restricted visibility to its own GPU; anything else is a mismatch.
        int devices = 0;
        const auto gpu = api->device_count(&devices) == CUDA_SUCCESS && devices == 1 ? read_gpu(*api, 0, error) : std::nullopt;
        if (!gpu || gpu->uuid_hex() != args->uuid_hex || gpu->sm != args->sm) {
            std::println(stderr, "PTX worker: the visible CUDA device is not the application's GPU");
            exit_worker(WorkerDeviceMismatch);
        }
        channel.write(record("HELLO {} {} {} {}", kProtocolVersion, inventory->digest, gpu->uuid_hex(), gpu->sm));
        if (args->finalize)
            exit_worker(finalize_rdc(channel));

        auto jobs = read_jobs(*inventory, base, error);
        if (!jobs) {
            std::println(stderr, "PTX worker: {}", error);
            exit_worker(WorkerInventoryInvalid);
        }
        exit_worker(compile_jobs(*api, *jobs, args->threads, channel));
    }

    std::optional<GpuIdentity> query_gpu(std::string& error) {
        const auto api = load_driver(false, error);
        auto gpu = api ? read_gpu(*api, core::selected_cuda_device(), error) : std::nullopt;
        if (!gpu)
            return std::nullopt;
            // The driver file itself: an in-place driver update changes the JIT, not always the API version.
#ifdef _WIN32
        std::wstring path(MAX_PATH, L'\0');
        DWORD length = 0;
        while ((length = GetModuleFileNameW(static_cast<HMODULE>(api->module), path.data(),
                                            static_cast<DWORD>(path.size()))) == path.size())
            path.resize(path.size() * 2);
        path.resize(length);
        WIN32_FILE_ATTRIBUTE_DATA attributes{};
        if (length == 0 || !GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes)) {
            error = "cannot read the CUDA driver library";
            return std::nullopt;
        }
        const auto size = (static_cast<std::uint64_t>(attributes.nFileSizeHigh) << 32) | attributes.nFileSizeLow;
        const auto mtime = (static_cast<std::uint64_t>(attributes.ftLastWriteTime.dwHighDateTime) << 32) |
                           attributes.ftLastWriteTime.dwLowDateTime;
        gpu->driver = std::format("{}|{}|{}|{}", core::path_to_utf8(std::filesystem::path(path)), size, mtime, api->version);
#else
        Dl_info info{};
        std::error_code ec;
        const auto path = dladdr(reinterpret_cast<void*>(api->init), &info) && info.dli_fname
                              ? lfs::core::native_fs::canonical(info.dli_fname, ec)
                              : std::filesystem::path{};
        struct stat status {};
        if (path.empty() || stat(path.c_str(), &status) != 0) {
            error = "cannot read the CUDA driver library";
            return std::nullopt;
        }
        gpu->driver = std::format("{}|{}|{}.{:09}|{}", path.string(), status.st_size, status.st_mtim.tv_sec,
                                  status.st_mtim.tv_nsec, api->version);
#endif
        return gpu;
    }

} // namespace lfs::app::ptx
