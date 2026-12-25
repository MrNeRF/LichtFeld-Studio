/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/error.hpp"
#include "core/export.hpp"
#include "viewport_frame_desc.hpp"
#include "viewport_frame_result.hpp"
#include <memory>
namespace lfs::vis {
    class GraphicsContext;
    struct GraphicsFrame;
    struct ViewRenderState;
    struct WindowCapture;
    class LFS_VIS_API ViewportReferenceResources {
    public:
        ViewportReferenceResources();
        ~ViewportReferenceResources();

    private:
        friend class ViewportReferenceRenderer;
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
    // Temporary reference adapter, NOT an extensible per-backend compositor.
    // Delete after the single tensor-program compositor reaches parity.
    class LFS_VIS_API ViewportReferenceRenderer {
    public:
        explicit ViewportReferenceRenderer(std::shared_ptr<ViewportReferenceResources> resources = {});
        ~ViewportReferenceRenderer();
        [[nodiscard]] bool initialize(GraphicsContext&);
        void prepare(GraphicsContext&, const ViewportFrameDesc&, ViewRenderState&);
        void record(const GraphicsFrame&, const ViewportFrameDesc&);
        void recordFrame(const GraphicsFrame&, const ViewportFrameDesc&, ViewRenderState&);
        void prepareImport(GraphicsContext&, const ViewportFrameDesc&, ViewRenderState&, ViewportReferenceRenderer* resident);
        void discardImportMesh(uint64_t mesh_id);
        [[nodiscard]] SceneUpscalerSelection sceneUpscalerSelection() const;

    private:
        [[nodiscard]] bool hasPreRenderWork(const ViewportFrameDesc&) const;
        [[nodiscard]] bool recordPreRenderWork(const GraphicsFrame&, const ViewportFrameDesc&);
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
    // Composes single renders with camera effects outside the window's frames. It
    // owns its view state, so an export never disturbs a visible view. Pipelines
    // stay alive between exports; release() frees the images.
    class LFS_VIS_API OffscreenViewportRenderer {
    public:
        explicit OffscreenViewportRenderer(GraphicsContext&);
        ~OffscreenViewportRenderer();
        OffscreenViewportRenderer(const OffscreenViewportRenderer&) = delete;
        OffscreenViewportRenderer& operator=(const OffscreenViewportRenderer&) = delete;

        // False when this graphics context cannot compose or read back such a render.
        [[nodiscard]] bool supported(bool require_depth) const;
        // Several renders in a row use every frame slot, each with its own effect scratch.
        [[nodiscard]] lfs::Status checkSize(glm::ivec2 render_size, std::uint64_t effect_scratch_bytes,
                                            bool several_renders) const;
        // Retires the previous render and returns the view state for the next one.
        [[nodiscard]] lfs::Result<ViewRenderState*> begin();
        // The frame was rendered into the state from begin(). The description
        // supplies the background colour and the camera effects.
        [[nodiscard]] lfs::Result<WindowCapture> compose(const ViewportFrameResult&, const ViewportFrameDesc&,
                                                         bool keep_targets);
        void release();

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
    LFS_VIS_API void snapshotViewportReference(const ViewRenderState&, ViewportFrameDesc&);
    // Hands a rendered frame to the view's compositor input. Tensor frames need no hand-over.
    LFS_VIS_API void publishViewportReference(ViewRenderState&, const ViewportFrameResult&, bool crop_to_fill);
    LFS_VIS_API void prepareViewportReference(GraphicsContext&, ViewRenderState&, bool export_locked, bool resize_deferring);
    LFS_VIS_API void clearViewportReference(ViewRenderState&);
    // Drops every image that belongs to the scene renderer before it frees them.
    LFS_VIS_API void retireViewportReference(ViewRenderState&);
    LFS_VIS_API void trimViewportReference(ViewRenderState&, GraphicsContext&);
    LFS_VIS_API void shutdownViewportReference(ViewRenderState&, GraphicsContext*);
    [[nodiscard]] LFS_VIS_API size_t viewportReferenceFramesInFlight(GraphicsContext&);
    [[nodiscard]] LFS_VIS_API size_t viewportReferenceMemoryBytes(GraphicsContext&, size_t additional_blocks, size_t additional_allocations);
    [[nodiscard]] LFS_VIS_API std::unique_ptr<ViewportReferenceRenderer> createViewportReferenceRenderer(
        GraphicsContext&, std::shared_ptr<ViewportReferenceResources>&);
} // namespace lfs::vis
