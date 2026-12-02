/*
 * Copyright 2016, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include "common/assist.h"
#include "common/debug_macros.h"
#include "s_image.h"
#include "sift_config.h"

#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>

using namespace std;

namespace popsift {

    /*************************************************************
     * ImageBase
     *************************************************************/

    ImageBase::ImageBase()
        : _w(0), _h(0), _max_w(0), _max_h(0) {
    }

    ImageBase::ImageBase(int w, int h)
        : _w(w), _h(h), _max_w(w), _max_h(h) {
    }

    /*************************************************************
     * Image
     *************************************************************/

    Image::Image()
        : ImageBase(0, 0) {
    }

    Image::Image(int w, int h)
        : ImageBase(w, h) {
        allocate(w, h);
    }

    Image::~Image() {
        if (_max_w == 0)
            return;

        destroyTexture();
        _input_image_d.freeDev();
        _input_image_h.freeHost(popsift::CudaAllocated);
    }

    void Image::load(void* input) {
        /* The host memcpy may seem like a really stupid idea, but _input_image_h
         * is in CUDA-allocated pinned host memory, which makes the H2D copy
         * much faster.
         */
        memcpy(_input_image_h.data, input, _w * _h); // assume that host Plane2D has no pitch
        _input_image_h.memcpyToDevice(_input_image_d);
    }

    void Image::loadDevice(const void* input, size_t pitch_bytes) {
        assert(input != nullptr);
        if (pitch_bytes == 0)
            pitch_bytes = static_cast<size_t>(_w);
        cudaError_t err = cudaMemcpy2D(_input_image_d.data,
                                       _input_image_d.getPitchInBytes(),
                                       input,
                                       pitch_bytes,
                                       static_cast<size_t>(_w),
                                       static_cast<size_t>(_h),
                                       cudaMemcpyDeviceToDevice);
        POP_CUDA_FATAL_TEST(err, "Could not copy device byte image: ");
    }

    void Image::resetDimensions(int w, int h) {
        if (_max_w == 0 && _max_h == 0) {
            _max_w = _w = w;
            _max_h = _h = h;
            allocate(w, h);
            return;
        }

        if (w == _w && h == _h)
            return;
        /* everything OK, nothing to do */

        _w = w;
        _h = h;

        if (w <= _max_w && h <= _max_h) {
            _input_image_h.resetDimensionsHost(w, h);
            _input_image_d.resetDimensionsDev(w, h);

            destroyTexture();
            createTexture();
        } else {
            _max_w = max(w, _max_w);
            _max_h = max(h, _max_h);
            _input_image_h.freeHost(popsift::CudaAllocated);
            _input_image_d.freeDev();
            _input_image_h.allocHost(_max_w, _max_h, popsift::CudaAllocated);
            _input_image_d.allocDev(_max_w, _max_h);
            _input_image_h.resetDimensionsHost(w, h);
            _input_image_d.resetDimensionsDev(w, h);

            destroyTexture();
            createTexture();
        }
    }

    void Image::allocate(int w, int h) {
        _input_image_h.allocHost(w, h, popsift::CudaAllocated);
        _input_image_d.allocDev(w, h);

        createTexture();
    }

    void Image::destroyTexture() {
        cudaError_t err;
        err = cudaDestroyTextureObject(_input_image_tex);
        POP_CUDA_FATAL_TEST(err, "Could not destroy texture object: ");
    }

    void Image::createTexture() {
        /* initializing texture for upscaling
         */
        memset(&_input_image_texDesc, 0, sizeof(cudaTextureDesc));
        _input_image_texDesc.normalizedCoords = 1;
        _input_image_texDesc.addressMode[0] = cudaAddressModeClamp;
        _input_image_texDesc.addressMode[1] = cudaAddressModeClamp;
        _input_image_texDesc.addressMode[2] = cudaAddressModeClamp;
        _input_image_texDesc.readMode = cudaReadModeNormalizedFloat; // automatic conversion from uchar to float
        _input_image_texDesc.filterMode = cudaFilterModeLinear;      // bilinear interpolation
        // _input_image_texDesc.filterMode       = cudaFilterModePoint; // nearest neighbour mode

        memset(&_input_image_resDesc, 0, sizeof(cudaResourceDesc));
        _input_image_resDesc.resType = cudaResourceTypePitch2D;
        _input_image_resDesc.res.pitch2D.devPtr = _input_image_d.data;
        _input_image_resDesc.res.pitch2D.desc.f = cudaChannelFormatKindUnsigned;
        _input_image_resDesc.res.pitch2D.desc.x = 8; // sizeof(uint8_t)*8
        _input_image_resDesc.res.pitch2D.desc.y = 0;
        _input_image_resDesc.res.pitch2D.desc.z = 0;
        _input_image_resDesc.res.pitch2D.desc.w = 0;
        assert(_input_image_d.elemSize() == 1);
        _input_image_resDesc.res.pitch2D.pitchInBytes = _input_image_d.getPitchInBytes();
        _input_image_resDesc.res.pitch2D.width = _input_image_d.getCols();
        _input_image_resDesc.res.pitch2D.height = _input_image_d.getRows();

        cudaError_t err;
        err = cudaCreateTextureObject(&_input_image_tex, &_input_image_resDesc, &_input_image_texDesc, 0);
        POP_CUDA_FATAL_TEST(err, "Could not create texture object: ");
    }

    /*************************************************************
     * ImageFloat
     *************************************************************/

    ImageFloat::ImageFloat()
        : ImageBase(0, 0) {
    }

    ImageFloat::ImageFloat(int w, int h)
        : ImageBase(w, h) {
        allocate(w, h);
    }

    ImageFloat::~ImageFloat() {
        if (_copy_armed && _copy_ready != nullptr)
            cudaEventSynchronize(_copy_ready);
        _pending_copy = false;
        _pending_device = nullptr;
        _pending_pitch = 0;
        _copy_armed = false;
        _copy_stream = nullptr;
        if (_copy_ready != nullptr) {
            cudaEventDestroy(_copy_ready);
            _copy_ready = nullptr;
        }
        if (_max_w == 0)
            return;

        destroyTexture();
        _input_image_d.freeDev();
        _input_image_h.freeHost(popsift::CudaAllocated);
    }

    void ImageFloat::load(void* input) {
        if (_external_texture) {
            destroyTexture();
            createTexture();
        }
        _pending_copy = false;
        _pending_device = nullptr;
        _pending_pitch = 0;
        _copy_armed = false;
        _copy_stream = nullptr;
        /* The host memcpy may seem like a really stupid idea, but _input_image_h
         * is in CUDA-allocated pinned host memory, which makes the H2D copy
         * much faster.
         */
        memcpy(_input_image_h.data, input, _w * _h * sizeof(float)); // assume that host Plane2D has no pitch
        _input_image_h.memcpyToDevice(_input_image_d);
    }

    void ImageFloat::loadDevice(const void* input, size_t pitch_bytes) {
        assert(input != nullptr);
        const size_t row_bytes = static_cast<size_t>(_w) * sizeof(float);
        if (pitch_bytes == 0)
            pitch_bytes = row_bytes;
        if (pitch_bytes < row_bytes)
            POP_FATAL("Device float image pitch is too small");

        cudaError_t err;
        if (_texture_pitch_alignment == 0) {
            int device = 0;
            err = cudaGetDevice(&device);
            POP_CUDA_FATAL_TEST(err, "Could not get device for float image texture: ");
            cudaDeviceProp properties{};
            err = cudaGetDeviceProperties(&properties, device);
            POP_CUDA_FATAL_TEST(err, "Could not get float image texture limits: ");
            _texture_alignment = properties.textureAlignment;
            _texture_pitch_alignment = properties.texturePitchAlignment;
            _max_texture_pitch = properties.maxTexture2DLinear[2];
        }

        // Bind aligned caller storage directly. Otherwise the pitched plane is
        // filled later, on the stream that samples this texture.
        _pending_copy = false;
        _pending_device = nullptr;
        _pending_pitch = 0;
        _copy_armed = false;
        _copy_stream = nullptr;
        destroyTexture();
        if (reinterpret_cast<uintptr_t>(input) % _texture_alignment != 0 ||
            pitch_bytes % _texture_pitch_alignment != 0 ||
            pitch_bytes > _max_texture_pitch) {
            _pending_device = input;
            _pending_pitch = pitch_bytes;
            _pending_copy = true;
            createTexture();
            return;
        }
        memset(&_input_image_texDesc, 0, sizeof(cudaTextureDesc));
        _input_image_texDesc.normalizedCoords = 1;
        _input_image_texDesc.addressMode[0] = cudaAddressModeClamp;
        _input_image_texDesc.addressMode[1] = cudaAddressModeClamp;
        _input_image_texDesc.addressMode[2] = cudaAddressModeClamp;
        _input_image_texDesc.readMode = cudaReadModeElementType;
        _input_image_texDesc.filterMode = cudaFilterModeLinear;

        memset(&_input_image_resDesc, 0, sizeof(cudaResourceDesc));
        _input_image_resDesc.resType = cudaResourceTypePitch2D;
        _input_image_resDesc.res.pitch2D.devPtr = const_cast<void*>(input);
        _input_image_resDesc.res.pitch2D.desc.f = cudaChannelFormatKindFloat;
        _input_image_resDesc.res.pitch2D.desc.x = 32;
        _input_image_resDesc.res.pitch2D.pitchInBytes = pitch_bytes;
        _input_image_resDesc.res.pitch2D.width = _w;
        _input_image_resDesc.res.pitch2D.height = _h;

        err = cudaCreateTextureObject(
            &_input_image_tex, &_input_image_resDesc, &_input_image_texDesc, 0);
        POP_CUDA_FATAL_TEST(err, "Could not bind device float image texture: ");
        _external_texture = true;
    }

    void ImageFloat::prepareDeviceLoad(cudaStream_t stream) {
        if (!_pending_copy) {
            if (_copy_armed && stream != _copy_stream) {
                cudaError_t err = cudaStreamWaitEvent(stream, _copy_ready, 0);
                POP_CUDA_FATAL_TEST(err, "Could not order device float image copy: ");
            }
            return;
        }
        if (stream == nullptr)
            POP_FATAL("Device float image copy has no consumer stream");

        const size_t row_bytes = static_cast<size_t>(_w) * sizeof(float);
        cudaError_t err = cudaMemcpy2DAsync(_input_image_d.data,
                                            _input_image_d.getPitchInBytes(),
                                            _pending_device,
                                            _pending_pitch,
                                            row_bytes,
                                            static_cast<size_t>(_h),
                                            cudaMemcpyDeviceToDevice,
                                            stream);
        POP_CUDA_FATAL_TEST(err, "Could not copy device float image to aligned texture: ");
        if (_copy_ready == nullptr) {
            err = cudaEventCreateWithFlags(&_copy_ready, cudaEventDisableTiming);
            POP_CUDA_FATAL_TEST(err, "Could not create device float image copy event: ");
        }
        err = cudaEventRecord(_copy_ready, stream);
        POP_CUDA_FATAL_TEST(err, "Could not record device float image copy: ");
        _pending_copy = false;
        _pending_device = nullptr;
        _copy_armed = true;
        _copy_stream = stream;
    }

    void ImageFloat::completeDeviceLoad(bool wait) {
        if (wait && _copy_armed && _copy_ready != nullptr) {
            cudaError_t err = cudaEventSynchronize(_copy_ready);
            POP_CUDA_FATAL_TEST(err, "Could not finish device float image copy: ");
        }
        _pending_copy = false;
        _pending_device = nullptr;
        _pending_pitch = 0;
        _copy_armed = false;
        _copy_stream = nullptr;
    }

    void ImageFloat::resetDimensions(int w, int h) {
        if (_max_w == 0 && _max_h == 0) {
            _max_w = _w = w;
            _max_h = _h = h;
            allocate(w, h);
            return;
        }

        if (w == _w && h == _h)
            return;
        /* everything OK, nothing to do */

        _w = w;
        _h = h;

        if (w <= _max_w && h <= _max_h) {
            _input_image_h.resetDimensionsHost(w, h);
            _input_image_d.resetDimensionsDev(w, h);

            destroyTexture();
            createTexture();
        } else {
            _max_w = max(w, _max_w);
            _max_h = max(h, _max_h);
            _input_image_h.freeHost(popsift::CudaAllocated);
            _input_image_d.freeDev();
            _input_image_h.allocHost(_max_w, _max_h, popsift::CudaAllocated);
            _input_image_d.allocDev(_max_w, _max_h);
            _input_image_h.resetDimensionsHost(w, h);
            _input_image_d.resetDimensionsDev(w, h);

            destroyTexture();
            createTexture();
        }
    }

    void ImageFloat::allocate(int w, int h) {
        _input_image_h.allocHost(w, h, popsift::CudaAllocated);
        _input_image_d.allocDev(w, h);

        createTexture();
    }

    void ImageFloat::destroyTexture() {
        if (_input_image_tex == 0)
            return;
        cudaError_t err;
        err = cudaDestroyTextureObject(_input_image_tex);
        POP_CUDA_FATAL_TEST(err, "Could not destroy texture object: ");
        _input_image_tex = 0;
    }

    void ImageFloat::createTexture() {
        /* initializing texture for upscaling
         */
        memset(&_input_image_texDesc, 0, sizeof(cudaTextureDesc));
        _input_image_texDesc.normalizedCoords = 1;
        _input_image_texDesc.addressMode[0] = cudaAddressModeClamp;
        _input_image_texDesc.addressMode[1] = cudaAddressModeClamp;
        _input_image_texDesc.addressMode[2] = cudaAddressModeClamp;
        _input_image_texDesc.readMode = cudaReadModeElementType; // no conversion
        _input_image_texDesc.filterMode = cudaFilterModeLinear;  // bilinear interpolation
        // _input_image_texDesc.filterMode       = cudaFilterModePoint; // nearest neighbour mode

        memset(&_input_image_resDesc, 0, sizeof(cudaResourceDesc));
        _input_image_resDesc.resType = cudaResourceTypePitch2D;
        _input_image_resDesc.res.pitch2D.devPtr = _input_image_d.data;
        _input_image_resDesc.res.pitch2D.desc.f = cudaChannelFormatKindFloat;
        _input_image_resDesc.res.pitch2D.desc.x = 32; // sizeof(float)*8
        _input_image_resDesc.res.pitch2D.desc.y = 0;
        _input_image_resDesc.res.pitch2D.desc.z = 0;
        _input_image_resDesc.res.pitch2D.desc.w = 0;
        assert(_input_image_d.elemSize() == 4);
        _input_image_resDesc.res.pitch2D.pitchInBytes = _input_image_d.getPitchInBytes();
        _input_image_resDesc.res.pitch2D.width = _input_image_d.getCols();
        _input_image_resDesc.res.pitch2D.height = _input_image_d.getRows();

        cudaError_t err;
        err = cudaCreateTextureObject(&_input_image_tex, &_input_image_resDesc, &_input_image_texDesc, 0);
        POP_CUDA_FATAL_TEST(err, "Could not create texture object: ");
        _external_texture = false;
    }

} // namespace popsift
