/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/export.hpp"
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace lfs::vis::editor {
    enum class DocumentKind;
}

namespace lfs::vis::gui {

    // While an instance is alive on the calling thread, every native file dialog below
    // returns an empty path at once instead of opening. MCP requests run under one: a
    // modal dialog on the GUI thread blocks every later request and no MCP client can
    // answer it. Instances nest.
    class LFS_VIS_API ScopedNativeFileDialogBlock {
    public:
        ScopedNativeFileDialogBlock();
        ~ScopedNativeFileDialogBlock();
        ScopedNativeFileDialogBlock(const ScopedNativeFileDialogBlock&) = delete;
        ScopedNativeFileDialogBlock& operator=(const ScopedNativeFileDialogBlock&) = delete;

        // True when a dialog was requested, and suppressed, while this block was alive.
        [[nodiscard]] bool suppressedDialog() const;

    private:
        std::uint64_t suppressed_before_;
    };

    // A native dialog is open, and an epoch that changes whenever one opens or closes.
    LFS_VIS_API bool nativeFileDialogActive() noexcept;
    LFS_VIS_API uint64_t nativeFileDialogEpoch() noexcept;

    // Initializes the thread-local native dialog backend without opening a
    // dialog. Call only on the UI thread during an idle frame.
    LFS_VIS_API void warmupNativeFileDialogBackend();

    LFS_VIS_API std::filesystem::path OpenImageFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenReframePhotoFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenEnvironmentMapFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenFileDialog(const std::filesystem::path& defaultPath = {},
                                                     const std::string& dialogTitle = {});
    LFS_VIS_API std::filesystem::path PickFolderDialog(const std::filesystem::path& defaultPath = {},
                                                       const std::string& dialogTitle = {});
    LFS_VIS_API std::filesystem::path OpenPointCloudFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenMeshFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenInitFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenCheckpointFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenPPISPFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenProjectFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenDatasetFolderDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path PickColmapSparseFolderDialog(const std::filesystem::path& defaultSparsePath = {});
    LFS_VIS_API std::filesystem::path OpenJsonFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenCubeFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenCsvFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenXmlFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenLasFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenVideoFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenSlamCaptureFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::vector<std::filesystem::path> OpenSlamCaptureFilesDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenNewProjectFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::vector<std::filesystem::path> OpenVideoFilesDialog(const std::filesystem::path& defaultPath = {});

    LFS_VIS_API std::filesystem::path SaveLasFileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveLazFileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenPythonFileDialog(const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path OpenPythonFileDialog(const std::filesystem::path& defaultPath,
                                                           editor::DocumentKind kind);

    LFS_VIS_API std::filesystem::path SavePlyFileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveJsonFileDialog(const std::string& defaultName,
                                                         const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::pair<std::filesystem::path, bool> SaveJsonFileDialogWithConfirmation(
        const std::string& defaultName, const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::pair<std::filesystem::path, bool> SaveObjFileDialogWithConfirmation(const std::string& defaultName);
    LFS_VIS_API std::filesystem::path SavePngFileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveJpgFileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveTextFileDialog(const std::string& defaultName,
                                                         const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveSogFileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveSsogFileDialog(const std::string& defaultName);
    LFS_VIS_API std::filesystem::path SaveSpzFileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveSchematicFileDialog(const std::string& defaultName);
    LFS_VIS_API std::filesystem::path SaveAsogFileDialog(const std::string& defaultName);
    LFS_VIS_API std::filesystem::path SaveTrigsbinFileDialog(const std::string& defaultName);
    LFS_VIS_API std::filesystem::path SaveGlbFileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveUsdFileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveUsdzFileDialog(const std::string& defaultName,
                                                         const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveHtmlFileDialog(const std::string& defaultName,
                                                         const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveRadFileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SaveMp4FileDialog(const std::string& defaultName,
                                                        const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SavePythonFileDialog(const std::string& defaultName,
                                                           const std::filesystem::path& defaultPath = {});
    LFS_VIS_API std::filesystem::path SavePythonFileDialog(const std::string& defaultName,
                                                           const std::filesystem::path& defaultPath,
                                                           editor::DocumentKind kind);
    LFS_VIS_API std::filesystem::path SaveProjectFileDialog(const std::string& defaultName = "project.licht",
                                                            const std::filesystem::path& defaultPath = {});

} // namespace lfs::vis::gui
