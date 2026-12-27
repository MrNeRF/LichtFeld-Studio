/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/utils/native_thumbnailer.hpp"
#include "preferences.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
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
        EXPECT_FALSE(
            detail::formatLinuxThumbnailerDescriptor("/usr/local/bin/lichtfeld-thumbnailer", false, false).has_value());

        const auto ok = detail::formatLinuxThumbnailerDescriptor("/usr/local/bin/lichtfeld-thumbnailer", true, false);
        ASSERT_TRUE(ok.has_value());
        EXPECT_EQ(*ok,
                  "[Thumbnailer Entry]\n"
                  "TryExec=/usr/local/bin/lichtfeld-thumbnailer\n"
                  "Exec=/usr/local/bin/lichtfeld-thumbnailer %i %o %s\n"
                  "MimeType=application/x-lichtfeld-project;\n");

        const auto both = detail::formatLinuxThumbnailerDescriptor("/usr/local/bin/lichtfeld-thumbnailer", true, true);
        ASSERT_TRUE(both.has_value());
        EXPECT_EQ(*both,
                  "[Thumbnailer Entry]\n"
                  "TryExec=/usr/local/bin/lichtfeld-thumbnailer\n"
                  "Exec=/usr/local/bin/lichtfeld-thumbnailer %i %o %s\n"
                  "MimeType=application/x-lichtfeld-project;model/x-ply;\n");

        const auto ply_only =
            detail::formatLinuxThumbnailerDescriptor("/usr/local/bin/lichtfeld-thumbnailer", false, true);
        ASSERT_TRUE(ply_only.has_value());
        EXPECT_EQ(*ply_only,
                  "[Thumbnailer Entry]\n"
                  "TryExec=/usr/local/bin/lichtfeld-thumbnailer\n"
                  "Exec=/usr/local/bin/lichtfeld-thumbnailer %i %o %s\n"
                  "MimeType=model/x-ply;\n");

        const auto spaced =
            detail::formatLinuxThumbnailerDescriptor("/home/jane doe/.local/bin/lichtfeld-thumbnailer", true, false);
        ASSERT_TRUE(spaced.has_value());
        EXPECT_NE(spaced->find("TryExec=/home/jane doe/.local/bin/lichtfeld-thumbnailer\n"), std::string::npos);
        EXPECT_NE(spaced->find("Exec=\"/home/jane doe/.local/bin/lichtfeld-thumbnailer\" %i %o %s\n"),
                  std::string::npos);

        EXPECT_FALSE(detail::formatLinuxThumbnailerDescriptor("relative/lichtfeld-thumbnailer", true, false).has_value());
        EXPECT_FALSE(detail::formatLinuxThumbnailerDescriptor("/usr/bin/bad\nExec=/bin/sh", true, false).has_value());
        EXPECT_FALSE(detail::formatLinuxThumbnailerDescriptor("/usr/bin/bad%i", true, false).has_value());
        EXPECT_FALSE(detail::formatLinuxThumbnailerDescriptor("/usr/bin/bad\"quote", true, false).has_value());
        EXPECT_FALSE(detail::formatLinuxThumbnailerDescriptor("/usr/bin/bad$(id)", true, false).has_value());

        EXPECT_EQ(detail::shellQuoteSingle("/opt/a'b/lichtfeld-thumbnailer"), "'/opt/a'\\''b/lichtfeld-thumbnailer'");
        EXPECT_EQ(detail::formatLinuxAdminInstallCommand("/opt/my build/lichtfeld-thumbnailer"),
                  "sudo install -Dm755 '/opt/my build/lichtfeld-thumbnailer' /usr/local/bin/lichtfeld-thumbnailer");

        // MIME XML toggling & exact MIME token matching.
        const auto xml_no_ply = detail::buildLinuxMimeXml("", false);
        EXPECT_NE(xml_no_ply.find("application/x-lichtfeld-project"), std::string::npos);
        EXPECT_EQ(xml_no_ply.find("model/x-ply"), std::string::npos);
        EXPECT_EQ(xml_no_ply.find("application/octet-stream"), std::string::npos);
        EXPECT_EQ(xml_no_ply.find("text/plain"), std::string::npos);

        const auto xml_with_ply = detail::buildLinuxMimeXml("", true);
        EXPECT_NE(xml_with_ply.find("application/x-lichtfeld-project"), std::string::npos);
        EXPECT_NE(xml_with_ply.find("type=\"model/x-ply\""), std::string::npos);
        EXPECT_NE(xml_with_ply.find("pattern=\"*.ply\""), std::string::npos);
        EXPECT_EQ(xml_with_ply.find("application/octet-stream"), std::string::npos);
        EXPECT_EQ(xml_with_ply.find("text/plain"), std::string::npos);
        EXPECT_EQ(detail::buildLinuxMimeXml(xml_with_ply, true), xml_with_ply);

        EXPECT_TRUE(detail::descriptorContainsMimeType(*both, "model/x-ply"));
        EXPECT_TRUE(detail::descriptorContainsMimeType(*both, "application/x-lichtfeld-project"));
        EXPECT_FALSE(detail::descriptorContainsMimeType(*ok, "model/x-ply"));
        EXPECT_FALSE(detail::descriptorContainsMimeType("MimeType=model/x-ply-custom;\n", "model/x-ply"));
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

        const auto failed_mime = detail::reconcileLinuxUserLayout(env, true, false, false);
        EXPECT_EQ(failed_mime.state, NativeThumbnailerState::Failed);
        EXPECT_EQ(mime_updates, 1);

        // Next startup MUST retry update-mime-database because sync marker was not persisted on failure.
        fail_mime = false;
        const auto s1 = detail::reconcileLinuxUserLayout(env, true, false, false);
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
        const auto s_legacy = detail::reconcileLinuxUserLayout(env, true, false, false);
        EXPECT_EQ(s_legacy.state, NativeThumbnailerState::SystemInstallRequired);
        EXPECT_FALSE(s_legacy.working);
        EXPECT_EQ(mime_updates, 2);

        // Outdated native ELF in /usr/local/bin reports Outdated (still working).
        writeBinaryFile(sys_local_bin, makeFakeElfPayload("binary-v1-older"), true);
        const auto s2 = detail::reconcileLinuxUserLayout(env, true, false, false);
        EXPECT_EQ(s2.state, NativeThumbnailerState::Outdated);
        EXPECT_TRUE(s2.working);
        EXPECT_TRUE(s2.installed);
        EXPECT_TRUE(s2.system_installed);
        EXPECT_TRUE(s2.outdated);
        EXPECT_FALSE(s2.admin_install_command.empty());
        EXPECT_EQ(mime_updates, 2);

        // Matching native ELF in second candidate (/usr/bin) MUST be preferred over stale /usr/local/bin!
        writeBinaryFile(sys_usr_bin, makeFakeElfPayload("binary-v2"), true);
        const auto s3 = detail::reconcileLinuxUserLayout(env, true, false, false);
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
        const auto s_cache_fail = detail::reconcileLinuxUserLayout(env, true, false, false);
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
        const auto s_cache_recover = detail::reconcileLinuxUserLayout(env, true, false, false);
        EXPECT_EQ(s_cache_recover.state, NativeThumbnailerState::Enabled);
        EXPECT_EQ(mime_updates, 4);

        // Symlinked system binary must be rejected by lstat.
        std::filesystem::remove(sys_usr_bin);
        std::filesystem::remove(sys_local_bin);
        std::filesystem::create_symlink(packaged, sys_local_bin);
        const auto s_symlink_sys = detail::reconcileLinuxUserLayout(env, true, false, false);
        EXPECT_EQ(s_symlink_sys.state, NativeThumbnailerState::SystemInstallRequired);
        EXPECT_FALSE(s_symlink_sys.working);
        std::filesystem::remove(sys_local_bin);

        // Disable removes per-user descriptor cleanly.
        const auto s4 = detail::reconcileLinuxUserLayout(env, false, false, false);
        EXPECT_EQ(s4.state, NativeThumbnailerState::Disabled);
        EXPECT_FALSE(std::filesystem::exists(xdg_home / "thumbnailers" / "lichtfeld-studio.thumbnailer"));

        // External system descriptor present while disabled reports ExternallyManaged.
        writeBinaryFile(sys_share / "thumbnailers" / "lichtfeld-studio.thumbnailer", "[Thumbnailer Entry]\n");
        const auto s5 = detail::reconcileLinuxUserLayout(env, false, false, false);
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

        const auto status = detail::reconcileLinuxUserLayout(env, true, false, false);
        EXPECT_EQ(status.state, NativeThumbnailerState::Enabled);
        EXPECT_TRUE(status.working);
        EXPECT_TRUE(status.installed);
        EXPECT_FALSE(status.system_installed);
        EXPECT_EQ(status.install_path, (user_bin / "lichtfeld-thumbnailer").string());

        // Strip +x on reused user binary and confirm reconciliation repairs executable permission.
        ASSERT_EQ(::chmod((user_bin / "lichtfeld-thumbnailer").c_str(), 0644), 0);
        const auto repaired = detail::reconcileLinuxUserLayout(env, true, false, false);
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
        const auto failed = detail::reconcileLinuxUserLayout(env, true, false, true);
        EXPECT_EQ(failed.state, NativeThumbnailerState::Failed);
        EXPECT_FALSE(failed.detail.empty());

        std::filesystem::remove_all(tmp);
    }

    TEST(NativeThumbnailerTest, ReconcileLinuxPlyOptInExternalDetectionAndCleanup) {
        const auto tmp = makeTempDir("linux_ply");
        const auto packaged = tmp / "dist" / "lichtfeld-thumbnailer";
        const auto user_bin = tmp / "home" / ".local" / "bin";
        const auto xdg_home = tmp / "home" / ".local" / "share";
        const auto sys_share = tmp / "sys" / "usr" / "share";
        writeBinaryFile(packaged, makeFakeElfPayload("binary-ply"), true);

        int mime_updates = 0;
        detail::LinuxReconcileEnv env;
        env.packaged_binary = packaged;
        env.user_bin_dir = user_bin;
        env.xdg_data_home = xdg_home;
        env.system_data_dirs = {sys_share};
        env.xdg_current_desktop = "KDE";
        env.has_bwrap = false;
        env.run_mime_updater = [&](const std::filesystem::path& mime_dir,
                                   std::stop_token) -> std::pair<int, std::string> {
            ++mime_updates;
            writeBinaryFile(mime_dir / "mime.cache", "cache-" + std::to_string(mime_updates));
            return {0, ""};
        };

        auto readFile = [](const std::filesystem::path& p) {
            std::ifstream in(p);
            return std::string((std::istreambuf_iterator<char>(in)), {});
        };

        // 1. Default (licht=true, ply=false): no model/x-ply in MIME XML or descriptor.
        const auto s_default = detail::reconcileLinuxUserLayout(env, true, false, false);
        EXPECT_EQ(s_default.state, NativeThumbnailerState::Enabled);
        EXPECT_FALSE(s_default.ply_enabled);
        EXPECT_FALSE(s_default.ply_externally_managed);
        EXPECT_EQ(mime_updates, 1);
        const auto desc_path = xdg_home / "thumbnailers" / "lichtfeld-studio.thumbnailer";
        const auto xml_path = xdg_home / "mime" / "packages" / "lichtfeld-studio.xml";
        EXPECT_FALSE(detail::descriptorContainsMimeType(readFile(desc_path), "model/x-ply"));
        EXPECT_EQ(readFile(xml_path).find("model/x-ply"), std::string::npos);

        // 2. Opt-in PLY (licht=true, ply=true): adds model/x-ply to XML & descriptor and updates MIME DB.
        const auto s_both = detail::reconcileLinuxUserLayout(env, true, true, false);
        EXPECT_EQ(s_both.state, NativeThumbnailerState::Enabled);
        EXPECT_TRUE(s_both.ply_enabled);
        EXPECT_EQ(mime_updates, 2);
        EXPECT_TRUE(detail::descriptorContainsMimeType(readFile(desc_path), "application/x-lichtfeld-project"));
        EXPECT_TRUE(detail::descriptorContainsMimeType(readFile(desc_path), "model/x-ply"));
        EXPECT_NE(readFile(xml_path).find("type=\"model/x-ply\""), std::string::npos);

        // 3. PLY-only (licht=false, ply=true): descriptor lists ONLY model/x-ply.
        const auto s_ply_only = detail::reconcileLinuxUserLayout(env, false, true, false);
        EXPECT_EQ(s_ply_only.state, NativeThumbnailerState::Enabled);
        EXPECT_FALSE(s_ply_only.licht_enabled);
        EXPECT_TRUE(s_ply_only.ply_enabled);
        EXPECT_FALSE(detail::descriptorContainsMimeType(readFile(desc_path), "application/x-lichtfeld-project"));
        EXPECT_TRUE(detail::descriptorContainsMimeType(readFile(desc_path), "model/x-ply"));

        // 4. External non-matching MIME (model/x-ply-custom) must NOT trigger ply_externally_managed.
        writeBinaryFile(sys_share / "thumbnailers" / "custom.thumbnailer",
                        "[Thumbnailer Entry]\nExec=/usr/bin/custom %i %o %s\nMimeType=model/x-ply-custom;\n");
        const auto s_nonmatch = detail::reconcileLinuxUserLayout(env, true, true, false);
        EXPECT_FALSE(s_nonmatch.ply_externally_managed);

        // 5. Real external model/x-ply thumbnailer sets ply_externally_managed=true.
        writeBinaryFile(sys_share / "thumbnailers" / "other-ply.thumbnailer",
                        "[Thumbnailer Entry]\nExec=/usr/bin/other-ply %i %o %s\nMimeType=model/x-ply;\n");
        const auto s_ext = detail::reconcileLinuxUserLayout(env, true, true, false);
        EXPECT_TRUE(s_ext.ply_externally_managed);

        // 6. Disabling both removes user descriptor AND strips model/x-ply from MIME XML,
        // and recovers cleanly if update-mime-database fails on the first (F, F) attempt!
        std::filesystem::remove(sys_share / "thumbnailers" / "other-ply.thumbnailer");
        bool fail_cleanup_mime = true;
        env.run_mime_updater = [&](const std::filesystem::path& mime_dir,
                                   std::stop_token) -> std::pair<int, std::string> {
            ++mime_updates;
            if (fail_cleanup_mime)
                return {1, "transient cleanup updater failure"};
            writeBinaryFile(mime_dir / "mime.cache", "cache-" + std::to_string(mime_updates));
            return {0, ""};
        };
        const auto s_off_fail = detail::reconcileLinuxUserLayout(env, false, false, false);
        EXPECT_EQ(s_off_fail.state, NativeThumbnailerState::Failed);
        EXPECT_FALSE(std::filesystem::exists(desc_path));
        EXPECT_EQ(readFile(xml_path).find("model/x-ply"), std::string::npos);
        EXPECT_EQ(mime_updates, 3);

        // Retry (F, F): XML already lacks model/x-ply, but missing sync marker MUST force updater retry!
        fail_cleanup_mime = false;
        const auto s_off = detail::reconcileLinuxUserLayout(env, false, false, false);
        EXPECT_EQ(s_off.state, NativeThumbnailerState::Disabled);
        EXPECT_FALSE(std::filesystem::exists(desc_path));
        EXPECT_EQ(readFile(xml_path).find("model/x-ply"), std::string::npos);
        EXPECT_EQ(mime_updates, 4);

        // 7. Transitioning (T, T) -> (T, F) MUST strip model/x-ply from owned .thumbnailer BEFORE fallible MIME sync!
        ASSERT_EQ(detail::reconcileLinuxUserLayout(env, true, true, false).state, NativeThumbnailerState::Enabled);
        ASSERT_TRUE(detail::descriptorContainsMimeType(readFile(desc_path), "model/x-ply"));
        env.run_mime_updater = [&](const std::filesystem::path&, std::stop_token) -> std::pair<int, std::string> {
            ++mime_updates;
            return {1, "mime updater failed during opt-out"};
        };
        const auto s_optout_fail = detail::reconcileLinuxUserLayout(env, true, false, false);
        EXPECT_EQ(s_optout_fail.state, NativeThumbnailerState::Failed);
        // Owned descriptor MUST already have model/x-ply stripped while retaining .licht!
        EXPECT_TRUE(detail::descriptorContainsMimeType(readFile(desc_path), "application/x-lichtfeld-project"));
        EXPECT_FALSE(detail::descriptorContainsMimeType(readFile(desc_path), "model/x-ply"));

        // 8. Base XML aliasing (~/.local/bin case): even if base env.mime_xml_content contains model/x-ply,
        // opting out (T, F) MUST strip model/x-ply from lichtfeld-studio.xml!
        env.mime_xml_content = detail::buildLinuxMimeXml("", true);
        env.run_mime_updater = [&](const std::filesystem::path& mime_dir,
                                   std::stop_token) -> std::pair<int, std::string> {
            ++mime_updates;
            writeBinaryFile(mime_dir / "mime.cache", "cache-" + std::to_string(mime_updates));
            return {0, ""};
        };
        const auto s_alias = detail::reconcileLinuxUserLayout(env, true, false, false);
        EXPECT_EQ(s_alias.state, NativeThumbnailerState::Enabled);
        EXPECT_EQ(readFile(xml_path).find("model/x-ply"), std::string::npos);

        // 9. Unreadable / symlinked owned .thumbnailer descriptor MUST fail closed BEFORE MIME updater runs,
        // AND dangling symlink at user_descriptor_path MUST ALSO fail closed in (false, false)!
        const int updates_before_unreadable = mime_updates;
        std::filesystem::remove(desc_path);
        const auto bogus_target = tmp / "bogus.thumbnailer";
        writeBinaryFile(bogus_target, "[Thumbnailer Entry]\nMimeType=model/x-ply;\n");
        std::filesystem::create_symlink(bogus_target, desc_path);
        const auto s_unreadable = detail::reconcileLinuxUserLayout(env, true, false, false);
        EXPECT_EQ(s_unreadable.state, NativeThumbnailerState::Failed);
        EXPECT_EQ(mime_updates, updates_before_unreadable);
        std::filesystem::remove(desc_path);

        // Dangling symlink in (false, false) must fail closed (never silently bypassed by exists()).
        std::filesystem::create_symlink(tmp / "nonexistent_target.thumbnailer", desc_path);
        const auto s_dangling_off = detail::reconcileLinuxUserLayout(env, false, false, false);
        EXPECT_EQ(s_dangling_off.state, NativeThumbnailerState::Failed);
        EXPECT_TRUE(std::filesystem::is_symlink(desc_path));
        std::filesystem::remove(desc_path);

        std::filesystem::remove_all(tmp);
    }
#endif

    // Portable in-memory HKCU registry double for verifying Windows dual-CLSID + PriorPlyHandler logic on all OSes.
    class FakeWindowsRegStore final : public detail::WindowsRegStore {
    public:
        static constexpr std::uint32_t kSz = 1u;
        static constexpr std::uint32_t kExpandSz = 2u;
        static constexpr std::uint32_t kBinary = 3u;
        static constexpr std::uint32_t kDword = 4u;

        struct KeyEntry {
            std::map<std::wstring, detail::RegRawValue> values;
        };

        std::map<std::wstring, KeyEntry> keys;
        std::wstring fail_write_subkey;
        std::wstring fail_read_subkey;
        std::wstring fail_delete_subkey;
        std::wstring cancel_on_write_subkey;
        std::stop_source* cancel_source = nullptr;
        std::function<void(std::wstring_view)> on_delete_tree;
        std::function<bool(std::wstring_view)> fail_read_predicate;

        static std::wstring normalizeKey(std::wstring_view k) {
            std::wstring out(k);
            for (auto& ch : out) {
                if (ch >= L'A' && ch <= L'Z')
                    ch = static_cast<wchar_t>(ch - L'A' + L'a');
            }
            return out;
        }

        static std::vector<std::uint8_t> encodeUtf16LeZ(const std::wstring& s) {
            std::vector<std::uint8_t> bytes;
            bytes.reserve((s.size() + 1) * 2);
            for (const wchar_t ch : s) {
                const auto u = static_cast<std::uint16_t>(ch);
                bytes.push_back(static_cast<std::uint8_t>(u & 0xFFu));
                bytes.push_back(static_cast<std::uint8_t>((u >> 8) & 0xFFu));
            }
            bytes.push_back(0);
            bytes.push_back(0);
            return bytes;
        }

        static std::wstring decodeUtf16LeZ(const std::vector<std::uint8_t>& bytes) {
            std::wstring out;
            for (std::size_t i = 0; i + 1 < bytes.size(); i += 2) {
                const auto ch = static_cast<wchar_t>(static_cast<std::uint16_t>(bytes[i]) |
                                                     (static_cast<std::uint16_t>(bytes[i + 1]) << 8));
                out.push_back(ch);
            }
            while (!out.empty() && out.back() == L'\0')
                out.pop_back();
            return out;
        }

        detail::RegQueryStatus keyExists(std::wstring_view subkey) const override {
            const auto nk = normalizeKey(subkey);
            if ((!fail_read_subkey.empty() && nk == normalizeKey(fail_read_subkey)) ||
                (fail_read_predicate && fail_read_predicate(subkey))) {
                return detail::RegQueryStatus::Error;
            }
            return keys.contains(nk) ? detail::RegQueryStatus::Found : detail::RegQueryStatus::NotFound;
        }

        detail::RegQueryStatus queryString(std::wstring_view subkey,
                                           std::wstring_view value_name,
                                           std::wstring& out) const override {
            out.clear();
            const auto nk = normalizeKey(subkey);
            if ((!fail_read_subkey.empty() && nk == normalizeKey(fail_read_subkey)) ||
                (fail_read_predicate && fail_read_predicate(subkey))) {
                return detail::RegQueryStatus::Error;
            }
            const auto kit = keys.find(nk);
            if (kit == keys.end())
                return detail::RegQueryStatus::NotFound;
            const auto vit = kit->second.values.find(normalizeKey(value_name));
            if (vit == kit->second.values.end())
                return detail::RegQueryStatus::NotFound;
            if ((vit->second.type != kSz && vit->second.type != kExpandSz) || (vit->second.data.size() % 2u) != 0u)
                return detail::RegQueryStatus::Error;
            out = decodeUtf16LeZ(vit->second.data);
            return detail::RegQueryStatus::Found;
        }

        detail::RegQueryStatus queryDword(std::wstring_view subkey,
                                          std::wstring_view value_name,
                                          std::uint32_t& out) const override {
            out = 0;
            const auto kit = keys.find(normalizeKey(subkey));
            if (kit == keys.end())
                return detail::RegQueryStatus::NotFound;
            const auto vit = kit->second.values.find(normalizeKey(value_name));
            if (vit == kit->second.values.end())
                return detail::RegQueryStatus::NotFound;
            if (vit->second.type != kDword || vit->second.data.size() != 4u)
                return detail::RegQueryStatus::Error;
            out = static_cast<std::uint32_t>(vit->second.data[0]) |
                  (static_cast<std::uint32_t>(vit->second.data[1]) << 8) |
                  (static_cast<std::uint32_t>(vit->second.data[2]) << 16) |
                  (static_cast<std::uint32_t>(vit->second.data[3]) << 24);
            return detail::RegQueryStatus::Found;
        }

        detail::RegQueryStatus queryRawValue(std::wstring_view subkey,
                                             std::wstring_view value_name,
                                             detail::RegRawValue& out) const override {
            out = {};
            const auto nk = normalizeKey(subkey);
            if (!fail_read_subkey.empty() && nk == normalizeKey(fail_read_subkey))
                return detail::RegQueryStatus::Error;
            const auto kit = keys.find(nk);
            if (kit == keys.end())
                return detail::RegQueryStatus::NotFound;
            const auto vit = kit->second.values.find(normalizeKey(value_name));
            if (vit == kit->second.values.end())
                return detail::RegQueryStatus::NotFound;
            out = vit->second;
            return detail::RegQueryStatus::Found;
        }

        bool createKey(std::wstring_view subkey, bool& changed) override {
            const auto nk = normalizeKey(subkey);
            if (!fail_write_subkey.empty() && nk == normalizeKey(fail_write_subkey))
                return false;
            if (!keys.contains(nk)) {
                keys[nk] = {};
                changed = true;
            }
            return true;
        }

        bool setStringIfChanged(std::wstring_view subkey,
                                std::wstring_view value_name,
                                const std::wstring& data,
                                bool& changed) override {
            std::wstring cur;
            const auto q = queryString(subkey, value_name, cur);
            if (q == detail::RegQueryStatus::Error)
                return false;
            if (q == detail::RegQueryStatus::Found && cur == data)
                return true;
            const auto nk = normalizeKey(subkey);
            if (!fail_write_subkey.empty() && nk == normalizeKey(fail_write_subkey))
                return false;
            keys[nk].values[normalizeKey(value_name)] = detail::RegRawValue{kSz, encodeUtf16LeZ(data)};
            changed = true;
            if (cancel_source && !cancel_on_write_subkey.empty() && nk == normalizeKey(cancel_on_write_subkey))
                cancel_source->request_stop();
            return true;
        }

        bool setDword(std::wstring_view subkey, std::wstring_view value_name, std::uint32_t value) override {
            const auto nk = normalizeKey(subkey);
            if (!fail_write_subkey.empty() && nk == normalizeKey(fail_write_subkey))
                return false;
            std::vector<std::uint8_t> bytes{
                static_cast<std::uint8_t>(value & 0xFFu),
                static_cast<std::uint8_t>((value >> 8) & 0xFFu),
                static_cast<std::uint8_t>((value >> 16) & 0xFFu),
                static_cast<std::uint8_t>((value >> 24) & 0xFFu),
            };
            keys[nk].values[normalizeKey(value_name)] = detail::RegRawValue{kDword, std::move(bytes)};
            return true;
        }

        bool setRawValue(std::wstring_view subkey,
                         std::wstring_view value_name,
                         std::uint32_t type,
                         std::span<const std::uint8_t> data,
                         bool& changed) override {
            const auto nk = normalizeKey(subkey);
            if (!fail_write_subkey.empty() && nk == normalizeKey(fail_write_subkey))
                return false;
            keys[nk].values[normalizeKey(value_name)] =
                detail::RegRawValue{type, std::vector<std::uint8_t>(data.begin(), data.end())};
            changed = true;
            return true;
        }

        bool deleteValueIfExists(std::wstring_view subkey, std::wstring_view value_name, bool& changed) override {
            const auto kit = keys.find(normalizeKey(subkey));
            if (kit == keys.end())
                return true;
            const auto erased = kit->second.values.erase(normalizeKey(value_name));
            if (erased > 0)
                changed = true;
            return true;
        }

        bool deleteTreeIfExists(std::wstring_view subkey, bool& changed) override {
            const auto nk = normalizeKey(subkey);
            if (!fail_delete_subkey.empty() && nk == normalizeKey(fail_delete_subkey))
                return false;
            const auto prefix = nk + L"\\";
            bool any = false;
            for (auto it = keys.begin(); it != keys.end();) {
                if (it->first == nk || it->first.starts_with(prefix)) {
                    it = keys.erase(it);
                    any = true;
                } else {
                    ++it;
                }
            }
            if (any)
                changed = true;
            if (on_delete_tree)
                on_delete_tree(subkey);
            return true;
        }
    };

    TEST(NativeThumbnailerTest, WindowsPlyPriorHandlerSnapshotUpgradeRestoreAndExternalTakeover) {
        constexpr std::wstring_view kLichtShellEx =
            L"Software\\Classes\\.licht\\ShellEx\\{E357FCCD-A995-4576-B01F-234630154E96}";
        constexpr std::wstring_view kPlyShellEx =
            L"Software\\Classes\\.ply\\ShellEx\\{E357FCCD-A995-4576-B01F-234630154E96}";
        constexpr std::wstring_view kLichtClsidKey =
            L"Software\\Classes\\CLSID\\{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}";
        constexpr std::wstring_view kPlyClsidKey =
            L"Software\\Classes\\CLSID\\{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}";
        constexpr std::wstring_view kPlyInprocKey =
            L"Software\\Classes\\CLSID\\{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}\\InprocServer32";
        constexpr std::wstring_view kPriorKey =
            L"Software\\LichtFeldStudio\\ThumbnailProvider\\PriorPlyHandler";

        const auto tmp = makeTempDir("win_ply_reg");
        const auto dll_v1 = tmp / "dist" / "v1" / "LichtFeldThumbnail.dll";
        const auto dll_v2 = tmp / "dist" / "v2" / "LichtFeldThumbnail.dll";
        const auto provider_root = tmp / "LocalAppData" / "LichtFeld" / "ThumbnailProvider";
        writeBinaryFile(dll_v1, "fake-pe-dll-v1");
        writeBinaryFile(dll_v2, "fake-pe-dll-v2");

        FakeWindowsRegStore reg;
        int notify_count = 0;
        detail::WindowsReconcileEnv env;
        env.packaged_dll = dll_v1;
        env.provider_root = provider_root;
        env.version = "0.9.0";
        env.reg = &reg;
        env.notify_shell_assoc_changed = [&] { ++notify_count; };

        // 1. Default (licht=true, ply=false) registers ONLY .licht and never touches .ply or PriorPlyHandler.
        const auto s1 = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false, .is_startup = true});
        EXPECT_EQ(s1.state, NativeThumbnailerState::Enabled);
        EXPECT_EQ(notify_count, 1);
        std::wstring val;
        EXPECT_EQ(reg.queryString(kLichtShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, L"{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}");
        EXPECT_EQ(reg.keyExists(kPlyShellEx), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kPriorKey), detail::RegQueryStatus::NotFound);

        // 2. Opt-in PLY when NO prior HKCU .ply handler existed -> opt-out removes .ply ShellEx cleanly.
        const auto s2 = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true,
                                          .ply_enabled = true,
                                          .is_startup = false,
                                          .explicit_ply_enable = true});
        EXPECT_EQ(s2.state, NativeThumbnailerState::Enabled);
        EXPECT_EQ(reg.queryString(kPlyShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, L"{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}");
        std::uint32_t key_existed = 99u;
        EXPECT_EQ(reg.queryDword(kPriorKey, L"KeyExisted", key_existed), detail::RegQueryStatus::Found);
        EXPECT_EQ(key_existed, 0u);

        const auto s2_off = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false, .is_startup = false});
        EXPECT_EQ(s2_off.state, NativeThumbnailerState::Enabled);
        EXPECT_EQ(reg.keyExists(kPlyShellEx), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kPlyClsidKey), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kPriorKey), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kLichtShellEx), detail::RegQueryStatus::Found);

        // 3. Prior REG_EXPAND_SZ .ply handler is snapshotted once, survives DLL upgrade, and restores byte-identically!
        const std::wstring prior_clsid = L"{11111111-2222-3333-4444-555555555555}";
        const auto prior_bytes = FakeWindowsRegStore::encodeUtf16LeZ(prior_clsid);
        bool seed_changed = false;
        ASSERT_TRUE(reg.setRawValue(kPlyShellEx, L"", FakeWindowsRegStore::kExpandSz, prior_bytes, seed_changed));

        // Explicit opt-in takes over and snapshots prior handler.
        const auto s3 = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true,
                                          .ply_enabled = true,
                                          .is_startup = false,
                                          .explicit_ply_enable = true});
        EXPECT_EQ(s3.state, NativeThumbnailerState::Enabled);
        EXPECT_EQ(reg.queryString(kPlyShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, L"{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}");

        // Upgrade DLL v1 -> v2 updates InprocServer32 without overwriting PriorPlyHandler.
        env.packaged_dll = dll_v2;
        const auto s3_upg = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = true, .is_startup = true});
        EXPECT_EQ(s3_upg.state, NativeThumbnailerState::Enabled);
        std::wstring inproc_v2;
        EXPECT_EQ(reg.queryString(kPlyInprocKey, L"", inproc_v2), detail::RegQueryStatus::Found);
        EXPECT_NE(inproc_v2.find(L"LichtFeldThumbnail.dll"), std::wstring::npos);

        // Disable .licht while keeping .ply enabled: shared DLL MUST remain installed for .ply!
        const auto s3_ply_only = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = false, .ply_enabled = true, .is_startup = false});
        EXPECT_EQ(s3_ply_only.state, NativeThumbnailerState::Enabled);
        EXPECT_EQ(reg.keyExists(kLichtShellEx), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kLichtClsidKey), detail::RegQueryStatus::NotFound);
        EXPECT_TRUE(std::filesystem::is_regular_file(std::filesystem::path(s3_ply_only.install_path)));

        // Opt-out .ply restores exact prior REG_EXPAND_SZ value + bytes and deletes CLSID + PriorPlyHandler.
        const auto s3_restore = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = false, .ply_enabled = false, .is_startup = false});
        EXPECT_EQ(s3_restore.state, NativeThumbnailerState::Disabled);
        detail::RegRawValue restored_raw;
        ASSERT_EQ(reg.queryRawValue(kPlyShellEx, L"", restored_raw), detail::RegQueryStatus::Found);
        EXPECT_EQ(restored_raw.type, FakeWindowsRegStore::kExpandSz);
        EXPECT_EQ(restored_raw.data, prior_bytes);
        EXPECT_EQ(reg.keyExists(kPlyClsidKey), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kPriorKey), detail::RegQueryStatus::NotFound);

        // 4. External takeover after opt-in: startup, sibling toggle, AND Refresh ALL preserve external handler!
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true,
                                                    .ply_enabled = true,
                                                    .is_startup = false,
                                                    .explicit_licht_enable = true,
                                                    .explicit_ply_enable = true})
                      .state,
                  NativeThumbnailerState::Enabled);
        const std::wstring external_clsid = L"{99999999-8888-7777-6666-555555555555}";
        bool ext_changed = false;
        ASSERT_TRUE(reg.setStringIfChanged(kPlyShellEx, L"", external_clsid, ext_changed));

        // 4a. Startup preserves external .ply handler.
        const auto s4_startup = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = true, .is_startup = true});
        EXPECT_EQ(s4_startup.state, NativeThumbnailerState::Enabled);
        EXPECT_TRUE(s4_startup.ply_externally_managed);
        EXPECT_EQ(reg.queryString(kPlyShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, external_clsid);

        // 4b. Refresh (force_reinstall=true, explicit_ply_enable=false) MUST NOT reclaim external .ply handler!
        const auto s4_refresh = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true,
                                          .ply_enabled = true,
                                          .force_reinstall = true,
                                          .is_startup = false,
                                          .explicit_licht_enable = false,
                                          .explicit_ply_enable = false});
        EXPECT_EQ(s4_refresh.state, NativeThumbnailerState::Enabled);
        EXPECT_TRUE(s4_refresh.ply_externally_managed);
        EXPECT_EQ(reg.queryString(kPlyShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, external_clsid);

        // 4c. Toggling sibling .licht OFF while ply_enabled stays true MUST NOT reclaim external .ply handler!
        const auto s4_sibling = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = false,
                                          .ply_enabled = true,
                                          .is_startup = false,
                                          .explicit_licht_enable = false,
                                          .explicit_ply_enable = false});
        EXPECT_EQ(s4_sibling.state, NativeThumbnailerState::ExternallyManaged);
        EXPECT_TRUE(s4_sibling.ply_externally_managed);
        EXPECT_EQ(reg.queryString(kPlyShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, external_clsid);

        // Re-enable .licht explicitly, then opt-out .ply: preserves external .ply handler and cleans up CLSID + backup.
        const auto s4_optout = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true,
                                          .ply_enabled = false,
                                          .is_startup = false,
                                          .explicit_licht_enable = true});
        EXPECT_EQ(s4_optout.state, NativeThumbnailerState::Enabled);
        EXPECT_TRUE(s4_optout.ply_externally_managed);
        EXPECT_EQ(reg.queryString(kPlyShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, external_clsid);
        EXPECT_EQ(reg.keyExists(kPlyClsidKey), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kPriorKey), detail::RegQueryStatus::NotFound);

        // 5. Request-wide rollback on mid-flight .ply failure: (F, T) failure MUST leave existing .licht intact and
        // emit ZERO spurious SHChangeNotify!
        const int notify_before_fail = notify_count;
        reg.fail_write_subkey = std::wstring(kPlyShellEx);
        const auto s5_fail = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = false,
                                          .ply_enabled = true,
                                          .is_startup = false,
                                          .explicit_ply_enable = true});
        EXPECT_EQ(s5_fail.state, NativeThumbnailerState::Failed);
        EXPECT_EQ(notify_count, notify_before_fail);
        EXPECT_EQ(reg.queryString(kLichtShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, L"{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}");
        EXPECT_EQ(reg.keyExists(kLichtClsidKey), detail::RegQueryStatus::Found);
        EXPECT_EQ(reg.keyExists(kPlyClsidKey), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kPriorKey), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.queryString(kPlyShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, external_clsid);
        reg.fail_write_subkey.clear();

        // 5b. Request-wide rollback on mid-flight stop_token cancellation after writing .licht ShellEx!
        // Reset .licht off first, then start (T, T) and cancel right when .licht ShellEx is written -> BOTH undo!
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = false, .ply_enabled = false})
                      .state,
                  NativeThumbnailerState::ExternallyManaged);
        const int notify_before_cancel = notify_count;
        std::stop_source mid_cancel;
        reg.cancel_on_write_subkey = std::wstring(kLichtShellEx);
        reg.cancel_source = &mid_cancel;
        (void)detail::reconcileWindowsUserLayout(
            env,
            NativeThumbnailerRequest{.licht_enabled = true,
                                     .ply_enabled = true,
                                     .explicit_licht_enable = true,
                                     .explicit_ply_enable = true},
            mid_cancel.get_token());
        reg.cancel_on_write_subkey.clear();
        reg.cancel_source = nullptr;
        EXPECT_EQ(notify_count, notify_before_cancel);
        EXPECT_EQ(reg.keyExists(kLichtShellEx), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kLichtClsidKey), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kPlyClsidKey), detail::RegQueryStatus::NotFound);
        EXPECT_EQ(reg.keyExists(kPriorKey), detail::RegQueryStatus::NotFound);

        // 6. P2-07: PriorPlyHandler cleanup failure MUST surface as Failed (and rollback cleanly),
        // and unknown SnapshotVersion=2 MUST fail closed without overwriting or deleting it!
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true,
                                                    .ply_enabled = true,
                                                    .explicit_licht_enable = true,
                                                    .explicit_ply_enable = true})
                      .state,
                  NativeThumbnailerState::Enabled);
        reg.fail_delete_subkey = std::wstring(kPriorKey);
        const auto s6_del_fail = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false});
        EXPECT_EQ(s6_del_fail.state, NativeThumbnailerState::Failed);
        EXPECT_NE(s6_del_fail.detail.find("PriorPlyHandler"), std::string::npos);
        // Rolled back cleanly so .ply ShellEx and ValidV1 PriorPlyHandler remain consistent for retry.
        EXPECT_EQ(reg.queryString(kPlyShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, L"{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}");
        std::uint32_t snap_ver = 0;
        EXPECT_EQ(reg.queryDword(kPriorKey, L"SnapshotVersion", snap_ver), detail::RegQueryStatus::Found);
        EXPECT_EQ(snap_ver, 1u);
        reg.fail_delete_subkey.clear();

        // Unknown newer schema version (SnapshotVersion=2) MUST fail closed and NEVER be deleted/overwritten!
        ASSERT_TRUE(reg.setDword(kPriorKey, L"SnapshotVersion", 2u));
        const auto s6_v2_unreg = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false});
        EXPECT_EQ(s6_v2_unreg.state, NativeThumbnailerState::Failed);
        EXPECT_NE(s6_v2_unreg.detail.find("schema"), std::string::npos);
        EXPECT_EQ(reg.queryDword(kPriorKey, L"SnapshotVersion", snap_ver), detail::RegQueryStatus::Found);
        EXPECT_EQ(snap_ver, 2u);
        // Restore SnapshotVersion=1 and cleanly opt out PLY.
        ASSERT_TRUE(reg.setDword(kPriorKey, L"SnapshotVersion", 1u));
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false})
                      .state,
                  NativeThumbnailerState::Enabled);

        // 7. P2-08: Unreadable HKCU .ply ShellEx MUST fail closed for PLY, while allowing independent .licht
        // inspection and reconciliation to succeed AND preserving the shared DLL without pruning!
        const auto older_dir = provider_root / "0.8.0-0123456789abcdef";
        writeBinaryFile(older_dir / "LichtFeldThumbnail.dll", "older-still-needed-by-unknown-ply");
        reg.fail_read_subkey = std::wstring(kPlyShellEx);
        const auto s7_ply_fail = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = true, .explicit_ply_enable = true});
        EXPECT_EQ(s7_ply_fail.state, NativeThumbnailerState::Failed);

        const auto s7_licht_ok = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false});
        EXPECT_EQ(s7_licht_ok.state, NativeThumbnailerState::Enabled);
        EXPECT_TRUE(s7_licht_ok.working);
        EXPECT_FALSE(s7_licht_ok.detail.empty());
        // Shared older DLL directory MUST be preserved when .ply ownership cannot be verified!
        EXPECT_TRUE(std::filesystem::is_regular_file(older_dir / "LichtFeldThumbnail.dll"));

        const auto s7_insp_ok = detail::inspectWindowsUserLayout(env, true, false, false);
        EXPECT_EQ(s7_insp_ok.state, NativeThumbnailerState::Enabled);
        EXPECT_TRUE(s7_insp_ok.working);
        reg.fail_read_subkey.clear();

        // 8. Gate 2b regressions: Incomplete & Retired snapshot rollback, concurrent SnapshotVersion=2 protection,
        // surviving COM DLL preservation during pruning, and zero spurious SHChangeNotify on post-commit read error.

        // 8a. Incomplete PriorPlyHandler rollback restores exact original incomplete entries (no leftover SnapshotVersion=1).
        ASSERT_TRUE(reg.setDword(kPriorKey, L"KeyExisted", 1u));
        reg.fail_write_subkey = std::wstring(kPlyShellEx);
        EXPECT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true,
                                                    .ply_enabled = true,
                                                    .explicit_ply_enable = true})
                      .state,
                  NativeThumbnailerState::Failed);
        reg.fail_write_subkey.clear();
        EXPECT_EQ(reg.queryDword(kPriorKey, L"KeyExisted", key_existed), detail::RegQueryStatus::Found);
        EXPECT_EQ(key_existed, 1u);
        EXPECT_EQ(reg.queryDword(kPriorKey, L"SnapshotVersion", snap_ver), detail::RegQueryStatus::NotFound);

        // 8b. Retired PriorPlyHandler rollback restores ALL original retired fields (not just SnapshotVersion=0).
        bool retired_seed_changed = false;
        const std::vector<std::uint8_t> retired_blob{0xAAu, 0xBBu, 0xCCu};
        ASSERT_TRUE(reg.setDword(kPriorKey, L"HadValue", 1u));
        ASSERT_TRUE(reg.setDword(kPriorKey, L"ValueType", FakeWindowsRegStore::kBinary));
        ASSERT_TRUE(reg.setRawValue(kPriorKey, L"ValueData", FakeWindowsRegStore::kBinary, retired_blob,
                                    retired_seed_changed));
        ASSERT_TRUE(reg.setDword(kPriorKey, L"SnapshotVersion", 0u));
        reg.fail_write_subkey = std::wstring(kPlyShellEx);
        EXPECT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true,
                                                    .ply_enabled = true,
                                                    .explicit_ply_enable = true})
                      .state,
                  NativeThumbnailerState::Failed);
        reg.fail_write_subkey.clear();
        EXPECT_EQ(reg.queryDword(kPriorKey, L"SnapshotVersion", snap_ver), detail::RegQueryStatus::Found);
        EXPECT_EQ(snap_ver, 0u);
        detail::RegRawValue restored_retired;
        ASSERT_EQ(reg.queryRawValue(kPriorKey, L"ValueData", restored_retired), detail::RegQueryStatus::Found);
        EXPECT_EQ(restored_retired.data, retired_blob);
        bool clear_prior = false;
        ASSERT_TRUE(reg.deleteTreeIfExists(kPriorKey, clear_prior));

        // 8c. Concurrent SnapshotVersion=2 written mid-unregister MUST NOT be overwritten or deleted by rollback!
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true,
                                                    .ply_enabled = true,
                                                    .explicit_ply_enable = true})
                      .state,
                  NativeThumbnailerState::Enabled);
        reg.on_delete_tree = [&](std::wstring_view deleted) {
            if (FakeWindowsRegStore::normalizeKey(deleted) == FakeWindowsRegStore::normalizeKey(kPlyClsidKey))
                (void)reg.setDword(kPriorKey, L"SnapshotVersion", 2u);
        };
        const auto s8_concurrent_v2 = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false});
        reg.on_delete_tree = nullptr;
        EXPECT_EQ(s8_concurrent_v2.state, NativeThumbnailerState::Failed);
        EXPECT_EQ(reg.queryDword(kPriorKey, L"SnapshotVersion", snap_ver), detail::RegQueryStatus::Found);
        EXPECT_EQ(snap_ver, 2u);
        EXPECT_EQ(reg.queryString(kPlyShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, L"{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}");
        ASSERT_TRUE(reg.setDword(kPriorKey, L"SnapshotVersion", 1u));
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false})
                      .state,
                  NativeThumbnailerState::Enabled);

        // 8d. Surviving COM class DLL directory MUST be preserved during pruning EVEN WITH CASE MISMATCH (Windows)
        // while an unrelated inactive version dir IS pruned, and post-commit read failure on a no-op MUST NOT fire
        // SHChangeNotify!
        const auto surviving_dir = provider_root / "0.8.5-fedcba9876543210";
        const auto surviving_dll = surviving_dir / "LichtFeldThumbnail.dll";
        writeBinaryFile(surviving_dll, "surviving-com-dll");
        const auto inactive_dummy_dir = provider_root / "0.1.0-0000000000000000";
        writeBinaryFile(inactive_dummy_dir / "LichtFeldThumbnail.dll", "stale-prunable-dll");
        const auto surviving_dll_upper_dir = provider_root / "0.8.5-FEDCBA9876543210" / "LichtFeldThumbnail.dll";
        bool prep_changed = false;
        ASSERT_TRUE(reg.setStringIfChanged(kLichtShellEx, L"", external_clsid, prep_changed));
        ASSERT_TRUE(reg.setStringIfChanged(
            L"Software\\Classes\\CLSID\\{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}\\InprocServer32", L"",
            surviving_dll_upper_dir.wstring(), prep_changed));
        int inproc_reads = 0;
        reg.fail_read_predicate = [&](std::wstring_view subkey) {
            if (FakeWindowsRegStore::normalizeKey(subkey) ==
                FakeWindowsRegStore::normalizeKey(
                    L"Software\\Classes\\CLSID\\{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}\\InprocServer32")) {
                // Reads 1-3: pre-snapshot; Read 4: pruning keep-list lookup (must succeed!); Read 5+: post-commit diff.
                return (++inproc_reads >= 5);
            }
            return false;
        };
        const int notify_before_noop = notify_count;
        const auto s8_ext_noop = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false, .is_startup = true});
        reg.fail_read_predicate = nullptr;
        EXPECT_EQ(s8_ext_noop.state, NativeThumbnailerState::ExternallyManaged);
        EXPECT_FALSE(std::filesystem::exists(inactive_dummy_dir));
        EXPECT_TRUE(std::filesystem::is_regular_file(surviving_dll));
        EXPECT_EQ(notify_count, notify_before_noop);

        // 8e. Failing the very first SnapshotVersion=0 retirement write on PriorPlyHandler MUST NOT arm a destructive
        // rollback that deletes or alters the untouched V1 snapshot!
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true,
                                                    .ply_enabled = true,
                                                    .explicit_licht_enable = true,
                                                    .explicit_ply_enable = true})
                      .state,
                  NativeThumbnailerState::Enabled);
        reg.fail_write_subkey = std::wstring(kPriorKey);
        const auto s8_retire_fail = detail::reconcileWindowsUserLayout(
            env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false});
        reg.fail_write_subkey.clear();
        EXPECT_EQ(s8_retire_fail.state, NativeThumbnailerState::Failed);
        EXPECT_EQ(reg.queryDword(kPriorKey, L"SnapshotVersion", snap_ver), detail::RegQueryStatus::Found);
        EXPECT_EQ(snap_ver, 1u);
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false})
                      .state,
                  NativeThumbnailerState::Enabled);

        // 8f. A -> Studio (snapshots A) -> B replaces .ply -> explicit user re-enable takes over from B ->
        // subsequent disable MUST restore B (not stale A)! Also verify failed reclaim rolls back to A.
        const std::wstring handler_a = L"{AAAAAAAA-1111-2222-3333-444444444444}";
        const std::wstring handler_b = L"{BBBBBBBB-5555-6666-7777-888888888888}";
        bool ab_changed = false;
        ASSERT_TRUE(reg.setStringIfChanged(kPlyShellEx, L"", handler_a, ab_changed));
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true,
                                                    .ply_enabled = true,
                                                    .explicit_ply_enable = true})
                      .state,
                  NativeThumbnailerState::Enabled);
        // External app B replaces .ply while Studio's PriorPlyHandler still holds A.
        ASSERT_TRUE(reg.setStringIfChanged(kPlyShellEx, L"", handler_b, ab_changed));
        // If explicit reclaim fails on .ply ShellEx write, rollback restores PriorPlyHandler back to A and keeps B.
        reg.fail_write_subkey = std::wstring(kPlyShellEx);
        EXPECT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true,
                                                    .ply_enabled = true,
                                                    .explicit_ply_enable = true})
                      .state,
                  NativeThumbnailerState::Failed);
        reg.fail_write_subkey.clear();
        detail::RegRawValue snap_after_fail;
        ASSERT_EQ(reg.queryRawValue(kPriorKey, L"ValueData", snap_after_fail), detail::RegQueryStatus::Found);
        EXPECT_EQ(FakeWindowsRegStore::decodeUtf16LeZ(snap_after_fail.data), handler_a);
        // Now explicit reclaim succeeds -> PriorPlyHandler updates to B -> opt-out restores B!
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true,
                                                    .ply_enabled = true,
                                                    .explicit_ply_enable = true})
                      .state,
                  NativeThumbnailerState::Enabled);
        ASSERT_EQ(detail::reconcileWindowsUserLayout(
                      env, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = false})
                      .state,
                  NativeThumbnailerState::Enabled);
        EXPECT_EQ(reg.queryString(kPlyShellEx, L"", val), detail::RegQueryStatus::Found);
        EXPECT_EQ(val, handler_b);
        EXPECT_EQ(reg.keyExists(kPriorKey), detail::RegQueryStatus::NotFound);

        // 9. Inspect reports Enabled cleanly when registered and Outdated when packaged DLL diverges.
        const auto insp_ok = detail::inspectWindowsUserLayout(env, true, false, false);
        EXPECT_EQ(insp_ok.state, NativeThumbnailerState::Enabled);
        EXPECT_TRUE(insp_ok.ply_externally_managed);
        env.packaged_dll = dll_v1;
        const auto insp_outdated = detail::inspectWindowsUserLayout(env, true, false, false);
        EXPECT_EQ(insp_outdated.state, NativeThumbnailerState::Outdated);

        std::filesystem::remove_all(tmp);
    }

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
        (void)detail::reconcileLinuxUserLayout(env, true, true, true, ss.get_token());
        EXPECT_EQ(updater_calls, 0);
        EXPECT_FALSE(std::filesystem::exists(env.user_bin_dir));
        EXPECT_FALSE(std::filesystem::exists(env.xdg_data_home));

        // FIFO at a metadata path must not block readAllTextFile / sha256File / isNativeLinuxElfFile.
        const auto fifo = tmp / "blocked.fifo";
        ASSERT_EQ(::mkfifo(fifo.c_str(), 0600), 0);
        EXPECT_FALSE(detail::sha256File(fifo).has_value());
        EXPECT_FALSE(detail::isNativeLinuxElfFile(fifo));
#endif

        // Pre-cancelled Windows reconcile performs zero registry or file mutations.
        FakeWindowsRegStore reg;
        detail::WindowsReconcileEnv wenv;
        wenv.packaged_dll = src;
        wenv.provider_root = root;
        wenv.version = "0.9.0";
        wenv.reg = &reg;
        (void)detail::reconcileWindowsUserLayout(
            wenv, NativeThumbnailerRequest{.licht_enabled = true, .ply_enabled = true, .is_startup = false},
            ss.get_token());
        EXPECT_TRUE(reg.keys.empty());
        EXPECT_FALSE(std::filesystem::exists(root));

        std::filesystem::remove_all(tmp);
    }

    TEST(NativeThumbnailerTest, FacadeRejectsMutationsWithoutActiveControllerAndHonorsSafeMode) {
        lfs::vis::gui::setActiveNativeThumbnailerController(nullptr);
        EXPECT_FALSE(lfs::vis::gui::setLichtThumbnailsEnabled(true));
        EXPECT_FALSE(lfs::vis::gui::setPlyThumbnailsEnabled(true));
        EXPECT_FALSE(lfs::vis::gui::refreshNativeThumbnailer());

        const auto tmp = makeTempDir("prefs_persistence");
        {
            ScopedEnvVar home_guard("LFS_HOME", tmp.string());
            ScopedEnvVar safe_guard("LFS_SAFE_MODE", std::nullopt);

            EXPECT_TRUE(lfs::vis::canPersistPreferences());
            const auto defaults = lfs::vis::loadThumbnailPreferences();
            EXPECT_TRUE(defaults.licht_enabled);
            EXPECT_FALSE(defaults.ply_enabled);
            ASSERT_TRUE(static_cast<bool>(lfs::vis::ensureThumbnailPreferencesPersisted()));

            const auto prefs_file = tmp / "config" / "preferences.json";
            ASSERT_TRUE(std::filesystem::is_regular_file(prefs_file));
            {
                std::ifstream in(prefs_file);
                const auto parsed = nlohmann::json::parse(in);
                ASSERT_TRUE(parsed.contains("thumbnails"));
                EXPECT_TRUE(parsed["thumbnails"]["licht_enabled"].get<bool>());
                EXPECT_FALSE(parsed["thumbnails"]["ply_enabled"].get<bool>());
            }

            ASSERT_TRUE(static_cast<bool>(
                lfs::vis::saveThumbnailPreferences({.licht_enabled = false, .ply_enabled = true})));
            const auto updated = lfs::vis::loadThumbnailPreferences();
            EXPECT_FALSE(updated.licht_enabled);
            EXPECT_TRUE(updated.ply_enabled);

            // Simulate a Tier 1 preferences.json containing only licht_enabled=false; migration must preserve it and add ply_enabled=false.
            const auto tmp_mig = makeTempDir("prefs_tier1_mig");
            {
                ScopedEnvVar mig_home("LFS_HOME", tmp_mig.string());
                const auto mig_file = tmp_mig / "config" / "preferences.json";
                writeBinaryFile(mig_file, "{\"schema_version\":1,\"thumbnails\":{\"licht_enabled\":false}}\n");
                ASSERT_TRUE(static_cast<bool>(lfs::vis::ensureThumbnailPreferencesPersisted()));
                const auto migrated = lfs::vis::loadThumbnailPreferences();
                EXPECT_FALSE(migrated.licht_enabled);
                EXPECT_FALSE(migrated.ply_enabled);
                {
                    std::ifstream in(mig_file);
                    const auto parsed = nlohmann::json::parse(in);
                    EXPECT_FALSE(parsed["thumbnails"]["licht_enabled"].get<bool>());
                    EXPECT_FALSE(parsed["thumbnails"]["ply_enabled"].get<bool>());
                }

                // Active controller + facade toggles preserve the sibling flag without clobbering.
                ScopedEnvVar allow_custom("LFS_THUMBNAIL_ALLOW_CUSTOM_HOME", std::string("1"));
                ScopedEnvVar xdg_override("LFS_THUMBNAIL_XDG_DATA_HOME", (tmp_mig / "xdg").string());
                ScopedEnvVar win_override("LFS_THUMBNAIL_PROVIDER_DIR", (tmp_mig / "provider").string());
                NativeThumbnailerRequest last_req{};
                NativeThumbnailerController ctrl([&](const NativeThumbnailerRequest& req, std::stop_token) {
                    last_req = req;
                    NativeThumbnailerStatus st;
                    st.supported = true;
                    st.licht_enabled = req.licht_enabled;
                    st.ply_enabled = req.ply_enabled;
                    st.state = (req.licht_enabled || req.ply_enabled) ? NativeThumbnailerState::Enabled
                                                                      : NativeThumbnailerState::Disabled;
                    return st;
                });
                lfs::vis::gui::setActiveNativeThumbnailerController(&ctrl);
                ASSERT_TRUE(lfs::vis::gui::setPlyThumbnailsEnabled(true));
                ctrl.waitForIdle();
                EXPECT_FALSE(last_req.licht_enabled);
                EXPECT_TRUE(last_req.ply_enabled);
                EXPECT_FALSE(last_req.explicit_licht_enable);
                EXPECT_TRUE(last_req.explicit_ply_enable);
                ASSERT_TRUE(lfs::vis::gui::setLichtThumbnailsEnabled(true));
                ctrl.waitForIdle();
                EXPECT_TRUE(last_req.licht_enabled);
                EXPECT_TRUE(last_req.ply_enabled);
                EXPECT_TRUE(last_req.explicit_licht_enable);
                EXPECT_FALSE(last_req.explicit_ply_enable);
                ASSERT_TRUE(lfs::vis::gui::refreshNativeThumbnailer());
                ctrl.waitForIdle();
                EXPECT_TRUE(last_req.force_reinstall);
                EXPECT_FALSE(last_req.explicit_licht_enable);
                EXPECT_FALSE(last_req.explicit_ply_enable);
                lfs::vis::gui::setActiveNativeThumbnailerController(nullptr);
                ctrl.shutdown();
            }
            std::filesystem::remove_all(tmp_mig);
        }

        {
            ScopedEnvVar home_guard("LFS_HOME", tmp.string());
            ScopedEnvVar safe_guard("LFS_SAFE_MODE", std::string("1"));

            EXPECT_FALSE(lfs::vis::canPersistPreferences());
            const auto failed = lfs::vis::saveThumbnailPreferences({.licht_enabled = true, .ply_enabled = false});
            EXPECT_FALSE(static_cast<bool>(failed));

            std::ifstream in(tmp / "config" / "preferences.json");
            const auto parsed = nlohmann::json::parse(in);
            EXPECT_FALSE(parsed["thumbnails"]["licht_enabled"].get<bool>());
            EXPECT_TRUE(parsed["thumbnails"]["ply_enabled"].get<bool>());
        }

        std::filesystem::remove_all(tmp);
    }

} // namespace
