/*
 * Copyright 2016, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#pragma once

#include "common/plane_2d.h"
#include "sift_conf.h"

#include <cstdint>

namespace popsift {

    /*************************************************************
     * ImageBase
     *************************************************************/

    struct ImageBase {
        ImageBase();

        /** Create a device-sided buffer of the given dimensions */
        ImageBase(int w, int h);

        virtual ~ImageBase() = default;

        /** Reallocation that takes care of pitch when new dimensions
         *  are smaller and actually reallocation when they are bigger.
         */
        virtual void resetDimensions(int w, int h) = 0;

        /* This loading function copies all image data to a local
         * buffer that is pinned in memory. We should offer two
         * other functions: one that take a device-sided buffer
         * if the image is already uploaded, and one that takes
         * an image in pinned memory.
         */
        virtual void load(void* input) = 0;

        /** Make an already resident, row-major device image available to PopSift. */
        virtual void loadDevice(const void* input, size_t pitch_bytes) = 0;

        /* Fallback copies run on the stream that samples the texture.
         * completeDeviceLoad(true) waits for that copy; false only clears the
         * request after the caller has synchronized the sampling stream. */
        virtual void prepareDeviceLoad(cudaStream_t) {}
        virtual void completeDeviceLoad(bool) {}

        inline cudaTextureObject_t& getInputTexture() {
            return _input_image_tex;
        }

        inline int getWidth() const { return _w; }
        inline int getHeight() const { return _h; }

    private:
        virtual void allocate(int w, int h) = 0;
        virtual void createTexture() = 0;
        virtual void destroyTexture() = 0;

    protected:
        int _w;     // width  of current image
        int _h;     // height of current image
        int _max_w; // allocated width  of image
        int _max_h; // allocated height of image

        /* Texture information for input image on device */
        cudaTextureObject_t _input_image_tex{};
        cudaTextureDesc _input_image_texDesc{};
        cudaResourceDesc _input_image_resDesc{};
    };

    /*************************************************************
     * Image
     *************************************************************/

    struct Image : public ImageBase {
        Image();

        /** Create a device-sided buffer of the given dimensions */
        Image(int w, int h);

        ~Image() override;

        /** Reallocation that takes care of pitch when new dimensions
         *  are smaller and actually reallocation when they are bigger.
         */
        void resetDimensions(int w, int h) override;

        /* This loading function copies all image data to a local
         * buffer that is pinned in memory. We should offer two
         * other functions: one that take a device-sided buffer
         * if the image is already uploaded, and one that takes
         * an image in pinned memory.
         */
        void load(void* input) override;
        void loadDevice(const void* input, size_t pitch_bytes) override;

    private:
        void allocate(int w, int h) override;
        void createTexture() override;
        void destroyTexture() override;

    private:
        /* 2D plane holding input image on host for uploading
         * to device. */
        Plane2D_uint8 _input_image_h;

        /* 2D plane holding input image on device for upscaling */
        Plane2D_uint8 _input_image_d;
    };

    /*************************************************************
     * ImageFloat
     *************************************************************/

    struct ImageFloat : public ImageBase {
        ImageFloat();

        /** Create a device-sided buffer of the given dimensions */
        ImageFloat(int w, int h);

        ~ImageFloat() override;

        /** Reallocation that takes care of pitch when new dimensions
         *  are smaller and actually reallocation when they are bigger.
         */
        void resetDimensions(int w, int h) override;

        /* This loading function copies all image data to a local
         * buffer that is pinned in memory. We should offer two
         * other functions: one that take a device-sided buffer
         * if the image is already uploaded, and one that takes
         * an image in pinned memory.
         */
        void load(void* input) override;
        void loadDevice(const void* input, size_t pitch_bytes) override;
        void prepareDeviceLoad(cudaStream_t stream) override;
        void completeDeviceLoad(bool wait) override;

    private:
        void allocate(int w, int h) override;
        void createTexture() override;
        void destroyTexture() override;

    private:
        /* 2D plane holding input image on host for uploading
         * to device. */
        Plane2D_float _input_image_h;

        /* 2D plane holding input image on device for upscaling */
        Plane2D_float _input_image_d;

        /* Device jobs bind aligned caller storage directly. The internal plane
         * stages device input whose pointer or pitch cannot be bound. */
        bool _external_texture = false;
        size_t _texture_alignment = 0;
        size_t _texture_pitch_alignment = 0;
        size_t _max_texture_pitch = 0;
        const void* _pending_device = nullptr;
        size_t _pending_pitch = 0;
        bool _pending_copy = false;
        bool _copy_armed = false;
        cudaStream_t _copy_stream = nullptr;
        cudaEvent_t _copy_ready = nullptr;
    };

} // namespace popsift
