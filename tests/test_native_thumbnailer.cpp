/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/utils/native_thumbnailer.hpp"
#include "preferences.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <mutex>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

    namespace detail = lfs::vis::gui::detail;
    using lfs::vis::gui::NativeThumbnailerController;
    using lfs::vis::gui::NativeThumbnailerRequest;
    using lfs::vis::gui::NativeThumbnailerState;
    using lfs::vis::gui::NativeThumbnailerStatus;

    std::filesystem::path makeTempDir(const std::string& name) {
        const auto root = std::filesystem::path(testing::TempDir()) /
                          ("lfs_native_thumb_test_" + name + "_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
        return root;
    }

    std::string makeFakeElfPayload(const std::string& tag) {
        return std::string("\x7F"
                           "ELF",
                           4) +
               tag;
    }

    void writeBinaryFile(const std::filesystem::path& path, const std::string& data, const bool executable = false) {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
        out.close();
#ifdef __linux__
        if (executable) {
            ASSERT_EQ(::chmod(path.c_str(), 0755), 0);
        }
#else
        (void)executable;
#endif
    }

    class ScopedEnvVar {
    public:
        ScopedEnvVar(std::string name, std::optional<std::string> value) : name_(std::move(name)) {
            if (const char* current = std::getenv(name_.c_str()))
                previous_ = std::string(current);
            apply(value);
        }

        ~ScopedEnvVar() { apply(previous_); }

        ScopedEnvVar(const ScopedEnvVar&) = delete;
        ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

    private:
        void apply(const std::optional<std::string>& value) {
#ifdef _WIN32
            if (value)
                _putenv_s(name_.c_str(), value->c_str());
            else
                _putenv_s(name_.c_str(), "");
#else
            if (value)
                ::setenv(name_.c_str(), value->c_str(), 1);
            else
                ::unsetenv(name_.c_str());
#endif
        }

        std::string name_;
        std::optional<std::string> previous_;
    };

    TEST(NativeThumbnailerTest, Sha256MatchesNistTestVectors) {
        const auto hash_str = [](const std::string& s) {
            return detail::sha256Hex(
                std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(s.data()), s.size()));
        };

        EXPECT_EQ(hash_str(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        EXPECT_EQ(hash_str("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        EXPECT_EQ(hash_str("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
                  "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

        const auto tmp = makeTempDir("sha256");
        const auto file = tmp / "sample.bin";
        writeBinaryFile(file, "abc");
        const auto file_hash = detail::sha256File(file);
        ASSERT_TRUE(file_hash.has_value());
        EXPECT_EQ(*file_hash, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        EXPECT_FALSE(detail::sha256File(tmp / "missing.bin").has_value());
        std::filesystem::remove_all(tmp);
    }

    TEST(NativeThumbnailerTest, VersionTagSanitizationAndRecognition) {
        EXPECT_EQ(detail::windowsVersionTag("0.5.6", "ABCDEF0123456789fedcba"), "0.5.6-abcdef0123456789");
        EXPECT_EQ(detail::windowsVersionTag("v1.2.3-rc/1", "0123"), "v1.2.3rc1-0123000000000000");

        EXPECT_TRUE(detail::isRecognizedVersionDirName("0.5.6-abcdef0123456789"));
        EXPECT_FALSE(detail::isRecognizedVersionDirName("0.5.6-short"));
        EXPECT_FALSE(detail::isRecognizedVersionDirName("random_folder"));
        EXPECT_FALSE(detail::isRecognizedVersionDirName("-abcdef0123456789"));
        EXPECT_FALSE(detail::isRecognizedVersionDirName("0.5.6-zzzzzzzzzzzzzzzz"));
    }

    TEST(NativeThumbnailerTest, StagedVersionedPublicationAndSafePruning) {
        const auto tmp = makeTempDir("stage_publish");
        const auto source_v1 = tmp / "src" / "v1.dll";
        const auto source_v2 = tmp / "src" / "v2.dll";
        const auto root = tmp / "provider";
        writeBinaryFile(source_v1, "payload-version-1");
        writeBinaryFile(source_v2, "payload-version-2");

        std::filesystem::path pub1;
        std::string sha1;
        std::string err;
        ASSERT_TRUE(
            detail::stageAndPublishVersionedBinary(source_v1, root, "0.5.6", "LichtFeldThumbnail.dll", pub1, sha1, err))
            << err;
        EXPECT_TRUE(std::filesystem::is_regular_file(pub1));
        EXPECT_EQ(detail::sha256File(pub1), sha1);

        // Second call with same content reuses existing versioned file cleanly.
        std::filesystem::path pub1_again;
        std::string sha1_again;
        ASSERT_TRUE(detail::stageAndPublishVersionedBinary(
            source_v1, root, "0.5.6", "LichtFeldThumbnail.dll", pub1_again, sha1_again, err))
            << err;
        EXPECT_EQ(pub1_again, pub1);
        EXPECT_EQ(sha1_again, sha1);

        // Publishing v2 creates a separate sibling directory without touching v1.
        std::filesystem::path pub2;
        std::string sha2;
        ASSERT_TRUE(
            detail::stageAndPublishVersionedBinary(source_v2, root, "0.5.6", "LichtFeldThumbnail.dll", pub2, sha2, err))
            << err;
        EXPECT_NE(pub2.parent_path(), pub1.parent_path());
        EXPECT_TRUE(std::filesystem::is_regular_file(pub1));
        EXPECT_TRUE(std::filesystem::is_regular_file(pub2));

        // Create an unrelated directory that prune must preserve.
        const auto unrelated = root / "user_notes";
        std::filesystem::create_directories(unrelated);

#ifndef _WIN32
        // Create a symlink-bearing recognized version directory that prune must refuse to follow/delete.
        const auto symlink_target = tmp / "outside_keep";
        std::filesystem::create_directories(symlink_target);
        writeBinaryFile(symlink_target / "important.txt", "keep");
        const auto linked_version = root / "0.5.5-0123456789abcdef";
        std::filesystem::create_directory_symlink(symlink_target, linked_version);
#endif

        detail::pruneInactiveVersionDirs(root, pub2.parent_path().filename().string());
        EXPECT_FALSE(std::filesystem::exists(pub1.parent_path()));
        EXPECT_TRUE(std::filesystem::is_regular_file(pub2));
        EXPECT_TRUE(std::filesystem::is_directory(unrelated));

#ifndef _WIN32
        EXPECT_TRUE(std::filesystem::exists(symlink_target / "important.txt"));
        EXPECT_TRUE(std::filesystem::is_symlink(linked_version));
        std::filesystem::remove(linked_version);
#endif

        std::filesystem::remove_all(tmp);
    }

    TEST(NativeThumbnailerTest, LinuxDescriptorFormattingAndInjectionGuards) {
        const auto ok = detail::formatLinuxThumbnailerDescriptor("/usr/local/bin/lichtfeld-thumbnailer");
        ASSERT_TRUE(ok.has_value());
        EXPECT_EQ(*ok,
                  "[Thumbnailer Entry]\n"
                  "TryExec=/usr/local/bin/lichtfeld-thumbnailer\n"
                  "Exec=/usr/local/bin/lichtfeld-thumbnailer %i %o %s\n"
                  "MimeType=application/x-lichtfeld-project;\n");

        const auto spaced = detail::formatLinuxThumbnailerDescriptor("/home/jane doe/.local/bin/lichtfeld-thumbnailer");
        ASSERT_TRUE(spaced.has_value());
        EXPECT_NE(spaced->find("TryExec=/home/jane doe/.local/bin/lichtfeld-thumbnailer\n"), std::string::npos);
        EXPECT_NE(spaced->find("Exec=\"/home/jane doe/.local/bin/lichtfeld-thumbnailer\" %i %o %s\n"),
                  std::string::npos);

        EXPECT_FALSE(detail::formatLinuxThumbnailerDescriptor("relative/lichtfeld-thumbnailer").has_value());
        EXPECT_FALSE(detail::formatLinuxThumbnailerDescriptor("/usr/bin/bad\nExec=/bin/sh").has_value());
        EXPECT_FALSE(detail::formatLinuxThumbnailerDescriptor("/usr/bin/bad%i").has_value());
        EXPECT_FALSE(detail::formatLinuxThumbnailerDescriptor("/usr/bin/bad\"quote").has_value());
        EXPECT_FALSE(detail::formatLinuxThumbnailerDescriptor("/usr/bin/bad$(id)").has_value());

        EXPECT_EQ(detail::shellQuoteSingle("/opt/a'b/lichtfeld-thumbnailer"), "'/opt/a'\\''b/lichtfeld-thumbnailer'");
        EXPECT_EQ(detail::formatLinuxAdminInstallCommand("/opt/my build/lichtfeld-thumbnailer"),
                  "sudo install -Dm755 '/opt/my build/lichtfeld-thumbnailer' /usr/local/bin/lichtfeld-thumbnailer");
    }

    TEST(NativeThumbnailerTest, DesktopSandboxAndAutoSyncGuards) {
        EXPECT_TRUE(detail::desktopRequiresSystemBinaryForSandbox("pop:GNOME", "pop", true));
        EXPECT_TRUE(detail::desktopRequiresSystemBinaryForSandbox("ubuntu:GNOME", "", true));
        EXPECT_TRUE(detail::desktopRequiresSystemBinaryForSandbox("", "gnome", true));
        EXPECT_FALSE(detail::desktopRequiresSystemBinaryForSandbox("pop:GNOME", "pop", false));
        EXPECT_FALSE(detail::desktopRequiresSystemBinaryForSandbox("KDE", "plasma", true));
        EXPECT_FALSE(detail::desktopRequiresSystemBinaryForSandbox("XFCE", "xfce", true));

        EXPECT_TRUE(detail::autoSyncAllowed(false, false, true, false));
        EXPECT_FALSE(detail::autoSyncAllowed(true, false, true, false));   // safe mode
        EXPECT_FALSE(detail::autoSyncAllowed(false, true, true, false));   // headless
        EXPECT_FALSE(detail::autoSyncAllowed(false, false, false, false)); // unwritable prefs
        EXPECT_FALSE(detail::autoSyncAllowed(false, false, true, true));   // isolated LFS_HOME without override
    }

#ifdef __linux__
    TEST(NativeThumbnailerTest, ReconcileLinuxGnomeSandboxStatesRetryMimeAndSystemSelection) {
        const auto tmp = makeTempDir("linux_gnome");
        const auto packaged = tmp / "dist" / "lichtfeld-thumbnailer";
        const auto user_bin = tmp / "home" / ".local" / "bin";
        const auto xdg_home = tmp / "home" / ".local" / "share";
        const auto sys_local_bin = tmp / "sys" / "usr" / "local" / "bin" / "lichtfeld-thumbnailer";
        const auto sys_usr_bin = tmp / "sys" / "usr" / "bin" / "lichtfeld-thumbnailer";
        const auto sys_share = tmp / "sys" / "usr" / "local" / "share";
        writeBinaryFile(packaged, makeFakeElfPayload("binary-v2"), true);

        // Pre-populate a stale mime.cache and simulate first updater failure: must NOT report Enabled and MUST retry.
        writeBinaryFile(xdg_home / "mime" / "mime.cache", "old-cache");

        int mime_updates = 0;
        bool fail_mime = true;
        detail::LinuxReconcileEnv env;
        env.packaged_binary = packaged;
        env.user_bin_dir = user_bin;
        env.xdg_data_home = xdg_home;
        env.system_bin_candidates = {sys_local_bin, sys_usr_bin};
        env.system_data_dirs = {sys_share};
        env.xdg_current_desktop = "pop:GNOME";
        env.xdg_session_desktop = "pop";
        env.has_bwrap = true;
        env.mime_xml_content = detail::canonicalLichtMimeXml();
        env.run_mime_updater = [&](const std::filesystem::path& mime_dir,
                                   std::stop_token) -> std::pair<int, std::string> {
            ++mime_updates;
            if (fail_mime)
                return {1, "transient mime failure"};
            writeBinaryFile(mime_dir / "mime.cache", "fresh-cache");
            return {0, ""};
        };

        const auto failed_mime = detail::reconcileLinuxUserLayout(env, true, false);
        EXPECT_EQ(failed_mime.state, NativeThumbnailerState::Failed);
        EXPECT_EQ(mime_updates, 1);

        // Next startup MUST retry update-mime-database because sync marker was not persisted on failure.
        fail_mime = false;
        const auto s1 = detail::reconcileLinuxUserLayout(env, true, false);
        EXPECT_EQ(s1.state, NativeThumbnailerState::SystemInstallRequired);
        EXPECT_TRUE(s1.system_install_required);
        EXPECT_FALSE(s1.working);
        EXPECT_FALSE(s1.installed);
        EXPECT_FALSE(s1.admin_install_command.empty());
        EXPECT_EQ(mime_updates, 2);
        EXPECT_TRUE(std::filesystem::is_regular_file(user_bin / "lichtfeld-thumbnailer"));
        EXPECT_FALSE(std::filesystem::exists(xdg_home / "thumbnailers" / "lichtfeld-studio.thumbnailer"));

        // Legacy Python script in /usr/local/bin must NOT be accepted as a working native ELF binary.
        writeBinaryFile(sys_local_bin, "#!/usr/bin/env python3\nprint('legacy')\n", true);
        const auto s_legacy = detail::reconcileLinuxUserLayout(env, true, false);
        EXPECT_EQ(s_legacy.state, NativeThumbnailerState::SystemInstallRequired);
        EXPECT_FALSE(s_legacy.working);
        EXPECT_EQ(mime_updates, 2);

        // Outdated native ELF in /usr/local/bin reports Outdated (still working).
        writeBinaryFile(sys_local_bin, makeFakeElfPayload("binary-v1-older"), true);
        const auto s2 = detail::reconcileLinuxUserLayout(env, true, false);
        EXPECT_EQ(s2.state, NativeThumbnailerState::Outdated);
        EXPECT_TRUE(s2.working);
        EXPECT_TRUE(s2.installed);
        EXPECT_TRUE(s2.system_installed);
        EXPECT_TRUE(s2.outdated);
        EXPECT_FALSE(s2.admin_install_command.empty());
        EXPECT_EQ(mime_updates, 2);

        // Matching native ELF in second candidate (/usr/bin) MUST be preferred over stale /usr/local/bin!
        writeBinaryFile(sys_usr_bin, makeFakeElfPayload("binary-v2"), true);
        const auto s3 = detail::reconcileLinuxUserLayout(env, true, false);
        EXPECT_EQ(s3.state, NativeThumbnailerState::Enabled);
        EXPECT_TRUE(s3.working);
        EXPECT_TRUE(s3.system_installed);
        EXPECT_FALSE(s3.outdated);
        EXPECT_EQ(s3.install_path, sys_usr_bin.string());
        EXPECT_TRUE(s3.admin_install_command.empty());
        EXPECT_EQ(mime_updates, 2);

        // Cache-only failure after prior success MUST invalidate the marker so next run retries even if cache is recreated!
        std::filesystem::remove(xdg_home / "mime" / "mime.cache");
        env.run_mime_updater = [&](const std::filesystem::path& mime_dir,
                                   std::stop_token) -> std::pair<int, std::string> {
            ++mime_updates;
            writeBinaryFile(mime_dir / "mime.cache", "partial-cache");
            return {1, "failed after writing partial cache"};
        };
        const auto s_cache_fail = detail::reconcileLinuxUserLayout(env, true, false);
        EXPECT_EQ(s_cache_fail.state, NativeThumbnailerState::Failed);
        EXPECT_EQ(mime_updates, 3);
        EXPECT_FALSE(std::filesystem::exists(xdg_home / "mime" / ".lichtfeld-mime-synced"));

        // Next run MUST retry even though XML matches and mime.cache exists.
        env.run_mime_updater = [&](const std::filesystem::path& mime_dir,
                                   std::stop_token) -> std::pair<int, std::string> {
            ++mime_updates;
            writeBinaryFile(mime_dir / "mime.cache", "recovered-cache");
            return {0, ""};
        };
        const auto s_cache_recover = detail::reconcileLinuxUserLayout(env, true, false);
        EXPECT_EQ(s_cache_recover.state, NativeThumbnailerState::Enabled);
        EXPECT_EQ(mime_updates, 4);

        // Symlinked system binary must be rejected by lstat.
        std::filesystem::remove(sys_usr_bin);
        std::filesystem::remove(sys_local_bin);
        std::filesystem::create_symlink(packaged, sys_local_bin);
        const auto s_symlink_sys = detail::reconcileLinuxUserLayout(env, true, false);
        EXPECT_EQ(s_symlink_sys.state, NativeThumbnailerState::SystemInstallRequired);
        EXPECT_FALSE(s_symlink_sys.working);
        std::filesystem::remove(sys_local_bin);

        // Disable removes per-user descriptor cleanly.
        const auto s4 = detail::reconcileLinuxUserLayout(env, false, false);
        EXPECT_EQ(s4.state, NativeThumbnailerState::Disabled);
        EXPECT_FALSE(std::filesystem::exists(xdg_home / "thumbnailers" / "lichtfeld-studio.thumbnailer"));

        // External system descriptor present while disabled reports ExternallyManaged.
        writeBinaryFile(sys_share / "thumbnailers" / "lichtfeld-studio.thumbnailer", "[Thumbnailer Entry]\n");
        const auto s5 = detail::reconcileLinuxUserLayout(env, false, false);
        EXPECT_EQ(s5.state, NativeThumbnailerState::ExternallyManaged);
        EXPECT_TRUE(s5.externally_managed);

        std::filesystem::remove_all(tmp);
    }

    TEST(NativeThumbnailerTest, ReconcileLinuxNonSandboxDesktopRepairsExecPermAndHandlesMissingUpdater) {
        const auto tmp = makeTempDir("linux_kde");
        const auto packaged = tmp / "dist" / "lichtfeld-thumbnailer";
        const auto user_bin = tmp / "home" / ".local" / "bin";
        const auto xdg_home = tmp / "home" / ".local" / "share";
        writeBinaryFile(packaged, makeFakeElfPayload("binary-kde"), true);

        detail::LinuxReconcileEnv env;
        env.packaged_binary = packaged;
        env.user_bin_dir = user_bin;
        env.xdg_data_home = xdg_home;
        env.xdg_current_desktop = "KDE";
        env.has_bwrap = true;
        env.run_mime_updater = [](const std::filesystem::path& mime_dir,
                                  std::stop_token) -> std::pair<int, std::string> {
            writeBinaryFile(mime_dir / "mime.cache", "cache");
            return {0, ""};
        };

        const auto status = detail::reconcileLinuxUserLayout(env, true, false);
        EXPECT_EQ(status.state, NativeThumbnailerState::Enabled);
        EXPECT_TRUE(status.working);
        EXPECT_TRUE(status.installed);
        EXPECT_FALSE(status.system_installed);
        EXPECT_EQ(status.install_path, (user_bin / "lichtfeld-thumbnailer").string());

        // Strip +x on reused user binary and confirm reconciliation repairs executable permission.
        ASSERT_EQ(::chmod((user_bin / "lichtfeld-thumbnailer").c_str(), 0644), 0);
        const auto repaired = detail::reconcileLinuxUserLayout(env, true, false);
        EXPECT_EQ(repaired.state, NativeThumbnailerState::Enabled);
        EXPECT_EQ(::access((user_bin / "lichtfeld-thumbnailer").c_str(), X_OK), 0);

        const auto desc_path = xdg_home / "thumbnailers" / "lichtfeld-studio.thumbnailer";
        ASSERT_TRUE(std::filesystem::is_regular_file(desc_path));
        std::ifstream desc(desc_path);
        const std::string content((std::istreambuf_iterator<char>(desc)), {});
        EXPECT_NE(content.find("Exec=" + (user_bin / "lichtfeld-thumbnailer").string() + " %i %o %s"),
                  std::string::npos);

        // Missing MIME updater reports Failed explicitly.
        env.run_mime_updater = [](const std::filesystem::path&, std::stop_token) -> std::pair<int, std::string> {
            return {-1, "update-mime-database not found"};
        };
        const auto failed = detail::reconcileLinuxUserLayout(env, true, true);
        EXPECT_EQ(failed.state, NativeThumbnailerState::Failed);
        EXPECT_FALSE(failed.detail.empty());

        std::filesystem::remove_all(tmp);
    }
#endif

    TEST(NativeThumbnailerTest, ControllerCoalescesRapidTogglesAndShutdownCancelsPromptly) {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool first_started = false;
        bool allow_first_finish = false;
        std::vector<bool> observed_enabled;

        NativeThumbnailerController controller([&](const NativeThumbnailerRequest& req, std::stop_token stop) {
            {
                std::unique_lock lock(gate_mu);
                observed_enabled.push_back(req.licht_enabled);
                if (!first_started) {
                    first_started = true;
                    gate_cv.notify_all();
                    gate_cv.wait(lock, [&] { return allow_first_finish || stop.stop_requested(); });
                }
            }
            NativeThumbnailerStatus out;
            out.supported = true;
            out.licht_enabled = req.licht_enabled;
            out.state = req.licht_enabled ? NativeThumbnailerState::Enabled : NativeThumbnailerState::Disabled;
            out.status_key = std::string(lfs::vis::gui::nativeThumbnailerStatusKey(out.state));
            return out;
        });

        ASSERT_TRUE(controller.scheduleReconcile(true));
        {
            std::unique_lock lock(gate_mu);
            ASSERT_TRUE(gate_cv.wait_for(lock, std::chrono::seconds(2), [&] { return first_started; }));
        }

        // Rapid toggles while first request is blocked must coalesce to the final desired state (false).
        ASSERT_TRUE(controller.scheduleReconcile(false));
        ASSERT_TRUE(controller.scheduleReconcile(true));
        ASSERT_TRUE(controller.scheduleReconcile(false));

        {
            std::scoped_lock lock(gate_mu);
            allow_first_finish = true;
        }
        gate_cv.notify_all();
        controller.waitForIdle();

        const auto final_status = controller.status();
        EXPECT_FALSE(final_status.pending);
        EXPECT_FALSE(final_status.licht_enabled);
        EXPECT_EQ(final_status.state, NativeThumbnailerState::Disabled);
        EXPECT_EQ(observed_enabled.front(), true);
        EXPECT_EQ(observed_enabled.back(), false);
        EXPECT_LE(observed_enabled.size(), 2u);

        controller.shutdown();
        EXPECT_TRUE(controller.isShuttingDown());
        EXPECT_FALSE(controller.scheduleReconcile(true));
    }

    TEST(NativeThumbnailerTest, ShutdownCancelsActiveInFlightReconcileWithoutWaitingForIdle) {
        std::mutex mu;
        std::condition_variable cv;
        bool in_flight = false;
        std::atomic<bool> saw_stop{false};
        std::atomic<bool> performed_trailing_mutation{false};

        NativeThumbnailerController controller([&](const NativeThumbnailerRequest& req, std::stop_token stop) {
            {
                std::scoped_lock lock(mu);
                in_flight = true;
            }
            cv.notify_all();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!stop.stop_requested() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (stop.stop_requested()) {
                saw_stop.store(true, std::memory_order_release);
            } else {
                performed_trailing_mutation.store(true, std::memory_order_release);
            }
            NativeThumbnailerStatus out;
            out.supported = true;
            out.licht_enabled = req.licht_enabled;
            out.state = NativeThumbnailerState::Pending;
            return out;
        });

        ASSERT_TRUE(controller.scheduleReconcile(true));
        {
            std::unique_lock lock(mu);
            ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(2), [&] { return in_flight; }));
        }

        const auto t0 = std::chrono::steady_clock::now();
        controller.shutdown(); // Must cancel active in-flight work promptly WITHOUT calling waitForIdle().
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        EXPECT_LT(elapsed_ms, 500);
        EXPECT_TRUE(saw_stop.load(std::memory_order_acquire));
        EXPECT_FALSE(performed_trailing_mutation.load(std::memory_order_acquire));
    }

    TEST(NativeThumbnailerTest, PreCancelledStopTokenPerformsZeroFileMutations) {
        const auto tmp = makeTempDir("precancel");
        const auto src = tmp / "src.bin";
        const auto root = tmp / "provider";
        writeBinaryFile(src, makeFakeElfPayload("cancel-check"), true);

        std::stop_source ss;
        ss.request_stop();

        EXPECT_FALSE(detail::sha256File(src, ss.get_token()).has_value());

        std::filesystem::path published;
        std::string sha;
        std::string err;
        EXPECT_FALSE(detail::stageAndPublishVersionedBinary(src, root, "0.5.6", "LichtFeldThumbnail.dll", published,
                                                            sha, err, ss.get_token()));
        EXPECT_FALSE(std::filesystem::exists(root));

#ifdef __linux__
        detail::LinuxReconcileEnv env;
        env.packaged_binary = src;
        env.user_bin_dir = tmp / "bin";
        env.xdg_data_home = tmp / "share";
        env.xdg_current_desktop = "KDE";
        int updater_calls = 0;
        env.run_mime_updater = [&](const std::filesystem::path&, std::stop_token) -> std::pair<int, std::string> {
            ++updater_calls;
            return {0, ""};
        };
        (void)detail::reconcileLinuxUserLayout(env, true, true, ss.get_token());
        EXPECT_EQ(updater_calls, 0);
        EXPECT_FALSE(std::filesystem::exists(env.user_bin_dir));
        EXPECT_FALSE(std::filesystem::exists(env.xdg_data_home));

        // FIFO at a metadata path must not block readAllTextFile / sha256File / isNativeLinuxElfFile.
        const auto fifo = tmp / "blocked.fifo";
        ASSERT_EQ(::mkfifo(fifo.c_str(), 0600), 0);
        EXPECT_FALSE(detail::sha256File(fifo).has_value());
        EXPECT_FALSE(detail::isNativeLinuxElfFile(fifo));
#endif

        std::filesystem::remove_all(tmp);
    }

    TEST(NativeThumbnailerTest, FacadeRejectsMutationsWithoutActiveControllerAndHonorsSafeMode) {
        lfs::vis::gui::setActiveNativeThumbnailerController(nullptr);
        EXPECT_FALSE(lfs::vis::gui::setLichtThumbnailsEnabled(true));
        EXPECT_FALSE(lfs::vis::gui::refreshNativeThumbnailer());

        const auto tmp = makeTempDir("prefs_persistence");
        {
            ScopedEnvVar home_guard("LFS_HOME", tmp.string());
            ScopedEnvVar safe_guard("LFS_SAFE_MODE", std::nullopt);

            EXPECT_TRUE(lfs::vis::canPersistPreferences());
            EXPECT_TRUE(lfs::vis::loadThumbnailPreferences().licht_enabled);
            ASSERT_TRUE(static_cast<bool>(lfs::vis::ensureThumbnailPreferencesPersisted()));

            const auto prefs_file = tmp / "config" / "preferences.json";
            ASSERT_TRUE(std::filesystem::is_regular_file(prefs_file));
            {
                std::ifstream in(prefs_file);
                const auto parsed = nlohmann::json::parse(in);
                ASSERT_TRUE(parsed.contains("thumbnails"));
                EXPECT_TRUE(parsed["thumbnails"]["licht_enabled"].get<bool>());
            }

            ASSERT_TRUE(static_cast<bool>(lfs::vis::saveThumbnailPreferences({.licht_enabled = false})));
            EXPECT_FALSE(lfs::vis::loadThumbnailPreferences().licht_enabled);
        }

        {
            ScopedEnvVar home_guard("LFS_HOME", tmp.string());
            ScopedEnvVar safe_guard("LFS_SAFE_MODE", std::string("1"));

            EXPECT_FALSE(lfs::vis::canPersistPreferences());
            const auto failed = lfs::vis::saveThumbnailPreferences({.licht_enabled = true});
            EXPECT_FALSE(static_cast<bool>(failed));

            std::ifstream in(tmp / "config" / "preferences.json");
            const auto parsed = nlohmann::json::parse(in);
            EXPECT_FALSE(parsed["thumbnails"]["licht_enabled"].get<bool>());
        }

        std::filesystem::remove_all(tmp);
    }

} // namespace
