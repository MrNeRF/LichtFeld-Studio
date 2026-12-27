/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace lfs::vis::gui {

    inline constexpr const char* kLichtThumbnailClsidUtf8 = "{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}";
    inline constexpr const char* kThumbnailProviderShellExIidUtf8 = "{E357FCCD-A995-4576-B01F-234630154E96}";

    enum class NativeThumbnailerState : std::uint8_t {
        Unsupported,
        Disabled,
        Pending,
        Enabled,
        SystemInstallRequired,
        Outdated,
        ExternallyManaged,
        Failed,
    };

    struct NativeThumbnailerStatus {
        bool supported = false;
        bool safe_mode = false;
        bool licht_enabled = true;
        bool installed = false;
        bool working = false;
        bool pending = false;
        bool binary_available = false;
        bool system_installed = false;
        bool system_install_required = false;
        bool outdated = false;
        bool externally_managed = false;
        NativeThumbnailerState state = NativeThumbnailerState::Unsupported;
        std::string status_key;
        std::string install_path;
        std::string admin_install_command;
        std::string detail;
    };

    [[nodiscard]] LFS_VIS_API std::string_view nativeThumbnailerStateName(NativeThumbnailerState state) noexcept;
    [[nodiscard]] LFS_VIS_API std::string_view nativeThumbnailerStatusKey(NativeThumbnailerState state) noexcept;

    struct NativeThumbnailerRequest {
        bool licht_enabled = true;
        bool force_reinstall = false;
        bool is_startup = false;
    };

    class LFS_VIS_API NativeThumbnailerController {
    public:
        using ReconcileFn = std::function<NativeThumbnailerStatus(const NativeThumbnailerRequest&, std::stop_token)>;

        NativeThumbnailerController();
        explicit NativeThumbnailerController(ReconcileFn reconcile_fn, NativeThumbnailerStatus initial_status = {});
        ~NativeThumbnailerController();

        NativeThumbnailerController(const NativeThumbnailerController&) = delete;
        NativeThumbnailerController& operator=(const NativeThumbnailerController&) = delete;

        // Zero-I/O on the calling (UI) thread: enqueues startup persistence + reconciliation on the background worker.
        void scheduleStartupSync();
        bool scheduleReconcile(bool licht_enabled, bool force_reinstall = false);
        [[nodiscard]] NativeThumbnailerStatus status() const;
        [[nodiscard]] std::uint64_t appliedGeneration() const;
        [[nodiscard]] bool isShuttingDown() const;
        void waitForIdle();
        void shutdown();

    private:
        void ensureWorkerStartedLocked();
        void workerLoop(std::stop_token stop);

        ReconcileFn reconcile_fn_;
        mutable std::mutex mutex_;
        std::condition_variable_any cv_;
        std::jthread worker_;
        bool shutdown_requested_ = false;
        bool has_pending_ = false;
        std::uint64_t desired_generation_ = 0;
        std::uint64_t applied_generation_ = 0;
        NativeThumbnailerRequest pending_request_{};
        NativeThumbnailerStatus status_{};
    };

    // Active GUI-owned controller registration (cleared on GuiManager::shutdown before Python teardown).
    LFS_VIS_API void setActiveNativeThumbnailerController(NativeThumbnailerController* controller);

    // UI/Python facade: reads cached immutable snapshot; serializes preference persistence + worker scheduling.
    [[nodiscard]] LFS_VIS_API NativeThumbnailerStatus queryNativeThumbnailerStatus();
    [[nodiscard]] LFS_VIS_API bool setLichtThumbnailsEnabled(bool enabled);
    [[nodiscard]] LFS_VIS_API bool refreshNativeThumbnailer();

    namespace detail {
        struct LinuxReconcileEnv {
            std::filesystem::path packaged_binary;
            std::filesystem::path user_bin_dir;
            std::filesystem::path xdg_data_home;
            std::vector<std::filesystem::path> system_bin_candidates;
            std::vector<std::filesystem::path> system_data_dirs;
            std::string xdg_current_desktop;
            std::string xdg_session_desktop;
            bool has_bwrap = false;
            std::string mime_xml_content;
            // Returns {exit_code, diagnostic}; exit_code == -1 means updater executable not found.
            std::function<std::pair<int, std::string>(const std::filesystem::path& mime_dir, std::stop_token stop)>
                run_mime_updater;
        };

        [[nodiscard]] LFS_VIS_API std::string sha256Hex(std::span<const std::uint8_t> data);
        [[nodiscard]] LFS_VIS_API std::optional<std::string> sha256File(const std::filesystem::path& path,
                                                                        std::stop_token stop = {});
        [[nodiscard]] LFS_VIS_API std::string sanitizeVersionToken(std::string_view version);
        [[nodiscard]] LFS_VIS_API std::string windowsVersionTag(std::string_view version, std::string_view sha256_hex);
        [[nodiscard]] LFS_VIS_API bool isRecognizedVersionDirName(std::string_view name);

        [[nodiscard]] LFS_VIS_API bool stageAndPublishVersionedBinary(
            const std::filesystem::path& source_binary,
            const std::filesystem::path& provider_root,
            std::string_view version,
            std::string_view binary_filename,
            std::filesystem::path& out_published_path,
            std::string& out_sha256,
            std::string& out_error,
            std::stop_token stop = {});

        LFS_VIS_API void pruneInactiveVersionDirs(const std::filesystem::path& provider_root,
                                                  std::string_view active_dir_name,
                                                  std::stop_token stop = {});

        [[nodiscard]] LFS_VIS_API bool isSafeDescriptorPath(std::string_view path_utf8);
        [[nodiscard]] LFS_VIS_API std::optional<std::string>
        formatLinuxThumbnailerDescriptor(std::string_view exec_path_utf8, bool include_ply = false);
        [[nodiscard]] LFS_VIS_API std::string shellQuoteSingle(std::string_view value);
        [[nodiscard]] LFS_VIS_API std::string formatLinuxAdminInstallCommand(const std::filesystem::path& source_binary);
        [[nodiscard]] LFS_VIS_API bool desktopRequiresSystemBinaryForSandbox(
            std::string_view xdg_current_desktop,
            std::string_view xdg_session_desktop,
            bool has_bwrap);
        [[nodiscard]] LFS_VIS_API bool autoSyncAllowed(bool safe_mode,
                                                       bool headless,
                                                       bool prefs_writable,
                                                       bool isolated_profile_without_override);
        [[nodiscard]] LFS_VIS_API bool isNativeLinuxElfFile(const std::filesystem::path& path);
        [[nodiscard]] LFS_VIS_API std::string canonicalLichtMimeXml();
        [[nodiscard]] LFS_VIS_API NativeThumbnailerStatus reconcileLinuxUserLayout(
            const LinuxReconcileEnv& env,
            bool licht_enabled,
            bool force_reinstall,
            std::stop_token stop = {});
    } // namespace detail

} // namespace lfs::vis::gui
