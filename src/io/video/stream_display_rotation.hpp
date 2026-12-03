/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/display.h>
}

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace lfs::io::video {
    inline int normalizedDisplayRotation(int degrees) {
        const int angle = ((degrees % 360) + 360) % 360;
        return angle % 90 == 0 ? angle : 0;
    }

    inline int matrixDisplayRotation(const uint8_t* data, size_t size) {
        int32_t matrix[9];
        if (!data || size < sizeof(matrix))
            return 0;
        std::memcpy(matrix, data, sizeof(matrix));
        const double angle = av_display_rotation_get(matrix);
        return std::isfinite(angle) ? normalizedDisplayRotation(static_cast<int>(std::round(-angle))) : 0;
    }

    inline int frameDisplayRotation(const AVFrame& frame) {
        const auto* side = av_frame_get_side_data(&frame, AV_FRAME_DATA_DISPLAYMATRIX);
        return side ? matrixDisplayRotation(side->data, side->size) : 0;
    }

    // Clockwise turns for presentation of pixels from this particular stream.
    inline int streamDisplayRotation(const AVStream& stream) {
        if (const auto* tag = av_dict_get(stream.metadata, "rotate", nullptr, 0); tag && tag->value)
            return normalizedDisplayRotation(std::atoi(tag->value));
        if (!stream.codecpar)
            return 0;
        for (int i = 0; i < stream.codecpar->nb_coded_side_data; ++i) {
            const auto& side = stream.codecpar->coded_side_data[i];
            if (side.type == AV_PKT_DATA_DISPLAYMATRIX)
                return matrixDisplayRotation(side.data, side.size);
        }
        return 0;
    }
} // namespace lfs::io::video
