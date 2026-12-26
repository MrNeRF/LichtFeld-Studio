[SpecializationConstant] const uint operation = 0;

struct Parameters {
    uint64_t alpha;
    uint64_t mask;
    uint64_t roi;
    uint64_t output;
    uint64_t partials;
    uint64_t extra;
    uint count;
    uint maskBytes;
    uint hasRoi;
    uint mode;
    float power;
    float gradScale;
    float keepMin;
    float segmentMin;
    float bgR;
    float bgG;
    float bgB;
    uint flags;
    uint width;
    uint height;
    uint radius;
    uint padding;
};

static const float kCensorLo0 = 6.0f / 255.0f;
static const float kCensorLo1 = 14.0f / 255.0f;
static const float kCensorHi0 = 246.0f / 255.0f;
static const float kCensorHi1 = 252.0f / 255.0f;
static const float kUnclippedLo = 14.5f / 255.0f;
static const float kShadowHingeScale = 0.12f;
static const float kHighlightHingeScale = 0.15f;

groupshared float reduction[256];

float maskValue(Parameters p, uint i) {
    return p.maskBytes != 0 ? float(((Ptr<uint8_t, Access.Read>)p.mask)[i])
                            : ((Ptr<float, Access.Read>)p.mask)[i];
}

float normalizedMask(Parameters p, uint i) {
    return p.maskBytes != 0 ? maskValue(p, i) * (1.0f / 255.0f) : maskValue(p, i);
}

float maskAsFloat(Parameters p, uint i) {
    const float value = maskValue(p, i);
    return p.maskBytes != 0 ? (value != 0.0f ? 1.0f : 0.0f) : value;
}

float opacityBackground(Parameters p, uint i) {
    if (p.mode == 1) {
        const float value = normalizedMask(p, i);
        return value >= p.segmentMin && value <= p.keepMin ? 1.0f : 0.0f;
    }
    return 1.0f - maskAsFloat(p, i);
}

// Whether the photometric loss ignores the pixel. The exponent test catches NaN and infinity.
bool maskIgnored(Parameters p, uint i) {
    const float value = maskValue(p, i);
    if (p.maskBytes != 0)
        return p.mode == 1 ? value < 128.0f : value == 0.0f;
    return (asuint(value) & 0x7f800000u) == 0x7f800000u || value < (p.mode == 1 ? p.segmentMin : 0.5f);
}

float smoothstep01(float edge0, float edge1, float x) {
    const float t = clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float gtUnit(Parameters p, uint i) {
    if ((p.flags & 1u) != 0u) {
        return float(((Ptr<uint8_t, Access.Read>)p.extra)[i]) * (1.0f / 255.0f);
    }
    return ((Ptr<float, Access.Read>)p.extra)[i];
}

float unpackHalf(uint h) {
    const uint sign = (h & 0x8000u) << 16u;
    const uint exp = (h >> 10u) & 0x1fu;
    const uint mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u)
            return asfloat(sign);
        const float value = ldexp(float(mant), -24);
        return sign != 0u ? -value : value;
    }
    if (exp == 31u) {
        return asfloat(sign | 0x7f800000u | (mant << 13u));
    }
    return asfloat(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

float loadCorrected(Parameters p, uint idx) {
    if ((p.flags & 2u) != 0u) {
        const uint word = ((Ptr<uint, Access.Read>)p.alpha)[idx >> 1u];
        const uint h = (idx & 1u) != 0u ? (word >> 16u) : (word & 0xffffu);
        return unpackHalf(h);
    }
    return ((Ptr<float, Access.Read>)p.alpha)[idx];
}

[numthreads(256, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint lane : SV_GroupIndex, uniform Parameters p) {
    uint3 groups = spirv_asm { result:$$uint3 = OpLoad builtin(NumWorkgroups:uint3); };
    Ptr<float, Access.ReadWrite> output = (Ptr<float, Access.ReadWrite>)p.output;
    if (operation == 0) {
        for (uint i = groupId.x * 256 + lane; i < p.count; i += groups.x * 256) {
            float value = p.mode == 1 ? (normalizedMask(p, i) > p.keepMin ? 1.0f : 0.0f)
                                      : maskAsFloat(p, i);
            if (p.hasRoi != 0) value *= ((Ptr<float, Access.Read>)p.roi)[i];
            output[i] = value;
        }
        return;
    }
    if (operation == 1 || operation == 2) {
        float sum = 0.0f;
        Ptr<float, Access.Read> alpha = (Ptr<float, Access.Read>)p.alpha;
        Ptr<float, Access.ReadWrite> partials = (Ptr<float, Access.ReadWrite>)p.partials;
        for (uint i = groupId.x * 256 + lane; i < p.count; i += groups.x * 256) {
            float value;
            if (operation == 1) {
                const float background = opacityBackground(p, i);
                value = background <= 0.0f ? 0.0f : ((background >= 1.0f && p.power > 0.0f)
                                                               ? 1.0f
                                                               : pow(background, p.power));
                if (p.hasRoi != 0) value *= ((Ptr<float, Access.Read>)p.roi)[i];
                output[i] = value * p.gradScale;
                sum += alpha[i] * value;
            } else {
                const float diff = alpha[i] - maskAsFloat(p, i);
                const float sign = diff > 0.0f ? 1.0f : (diff < 0.0f ? -1.0f : 0.0f);
                const float roi = p.hasRoi != 0 ? ((Ptr<float, Access.Read>)p.roi)[i] : 1.0f;
                output[i] = sign * roi * p.gradScale;
                sum += abs(diff) * roi;
            }
        }
        reduction[lane] = sum;
        GroupMemoryBarrierWithGroupSync();
        for (uint offset = 128; offset > 0; offset >>= 1) {
            if (lane < offset) reduction[lane] += reduction[lane + offset];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0) partials[groupId.x] = reduction[0];
        return;
    }
    if (operation == 3) {
        Ptr<float, Access.Read> partials = (Ptr<float, Access.Read>)p.partials;
        float sum = 0.0f;
        for (uint i = lane; i < p.mode; i += 256) sum += partials[i];
        reduction[lane] = sum;
        GroupMemoryBarrierWithGroupSync();
        for (uint offset = 128; offset > 0; offset >>= 1) {
            if (lane < offset) reduction[lane] += reduction[lane + offset];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0) output[0] = p.power * (reduction[0] / float(p.count));
        return;
    }
    if (operation == 4) {
        for (uint i = groupId.x * 256 + lane; i < p.count; i += groups.x * 256) output[i] = 0.0f;
        if (groupId.x == 0 && lane == 0) ((Ptr<float, Access.ReadWrite>)p.alpha)[0] = 0.0f;
        return;
    }
    if (operation == 5) {
        for (uint i = groupId.x * 256 + lane; i < p.count; i += groups.x * 256) {
            const float value = p.mode == 1 ? (normalizedMask(p, i) > p.keepMin ? 1.0f : 0.0f)
                                            : maskAsFloat(p, i);
            if (value <= 0.0f)
                output[i] = 0.0f;
        }
        return;
    }
    if (operation == 6) {
        for (uint i = groupId.x * 256 + lane; i < p.count; i += groups.x * 256) {
            const float m = (p.flags & 8u) != 0u ? maskAsFloat(p, i) : 1.0f;
            if (m == 0.0f) {
                output[i] = 0.0f;
                continue;
            }
            const float r = gtUnit(p, i);
            if (r >= kUnclippedLo && r <= kCensorHi0) {
                output[i] = m;
                continue;
            }
            const float g = gtUnit(p, p.count + i);
            const float b = gtUnit(p, 2u * p.count + i);
            const float cMax = max(r, max(g, b));
            const float cMin = min(r, min(g, b));
            const float wShadow = smoothstep01(kCensorLo0, kCensorLo1, cMax);
            const float wHighlight = 1.0f - smoothstep01(kCensorHi0, kCensorHi1, cMin);
            output[i] = m * wShadow * wHighlight;
        }
        return;
    }
    if (operation == 7) {
        float sum = 0.0f;
        Ptr<float, Access.ReadWrite> partials = (Ptr<float, Access.ReadWrite>)p.partials;
        for (uint i = groupId.x * 256 + lane; i < p.count; i += groups.x * 256) {
            const float m = (p.flags & 8u) != 0u ? maskAsFloat(p, i) : 1.0f;
            if (m <= 0.0f)
                continue;
            const float r = gtUnit(p, i);
            if (r >= kUnclippedLo && r <= kCensorHi0)
                continue;
            const float g = gtUnit(p, p.count + i);
            const float b = gtUnit(p, 2u * p.count + i);
            const float cMax = max(r, max(g, b));
            const float cMin = min(r, min(g, b));
            const float shadowPen = 1.0f - smoothstep01(kCensorLo0, kCensorLo1, cMax);
            const float hiPen = smoothstep01(kCensorHi0, kCensorHi1, cMin);
            const float gtArr[3] = {r, g, b};
            if (shadowPen > 0.0f) {
                const float w = m * shadowPen * kShadowHingeScale;
                for (uint c = 0u; c < 3u; ++c) {
                    const uint idx = c * p.count + i;
                    const float yh = loadCorrected(p, idx);
                    const float gtC = gtArr[c];
                    if (yh > gtC) {
                        sum += w * (yh - gtC);
                        output[idx] += p.gradScale * w;
                    }
                }
            }
            if (hiPen > 0.0f) {
                const float w = m * hiPen * kHighlightHingeScale;
                for (uint c = 0u; c < 3u; ++c) {
                    const uint idx = c * p.count + i;
                    const float yh = loadCorrected(p, idx);
                    const float gtC = gtArr[c];
                    if (yh < gtC) {
                        sum += w * (gtC - yh);
                        output[idx] -= p.gradScale * w;
                    }
                }
            }
        }
        reduction[lane] = sum;
        GroupMemoryBarrierWithGroupSync();
        for (uint offset = 128; offset > 0; offset >>= 1) {
            if (lane < offset) reduction[lane] += reduction[lane + offset];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0) partials[groupId.x] = reduction[0];
        return;
    }
    if (operation == 8) {
        Ptr<float, Access.Read> alpha = (Ptr<float, Access.Read>)p.alpha;
        for (uint i = groupId.x * 256 + lane; i < p.count; i += groups.x * 256) {
            float delta = 0.0f;
            const float a = alpha[i];
            const float T = 1.0f - a;
            if (isfinite(a) && T > 0.05f) {
                const float sup = p.hasRoi != 0 ? ((Ptr<float, Access.Read>)p.roi)[i] : 1.0f;
                if (sup > 0.0f && isfinite(sup)) {
                    const float dr = abs(gtUnit(p, i) - p.bgR);
                    const float dg = abs(gtUnit(p, p.count + i) - p.bgG);
                    const float db = abs(gtUnit(p, 2u * p.count + i) - p.bgB);
                    if (dr < 0.14f && dg < 0.14f && db < 0.14f) {
                        const float d = max(max(dr, dg), db);
                        const float ts = clamp((0.14f - d) * (1.0f / 0.06f), 0.0f, 1.0f);
                        const float s = ts * ts * (3.0f - 2.0f * ts);
                        const float u = clamp((T - 0.05f) * (1.0f / 0.15f), 0.0f, 1.0f);
                        const float gt = u * u * (3.0f - 2.0f * u);
                        delta = -p.power * sup * s * gt;
                    }
                }
            }
            if ((p.flags & 4u) != 0u) {
                if (delta != 0.0f)
                    output[i] += delta;
            } else {
                output[i] = delta;
            }
        }
        return;
    }
    // The ignore band grown by a square of the radius: first along the rows into partials, then along the columns,
    // where the weight in alpha passes through to the output.
    if (operation == 9) {
        Ptr<float, Access.ReadWrite> keep = (Ptr<float, Access.ReadWrite>)p.partials;
        for (uint i = groupId.x * 256 + lane; i < p.count; i += groups.x * 256) {
            const uint x = i % p.width;
            const uint row = i - x;
            const uint last = x + min(p.radius, p.width - 1 - x);
            float kept = 1.0f;
            for (uint sx = x - min(p.radius, x); sx <= last; ++sx) {
                if (maskIgnored(p, row + sx)) {
                    kept = 0.0f;
                    break;
                }
            }
            keep[i] = kept;
        }
        return;
    }
    if (operation == 10) {
        Ptr<float, Access.Read> keep = (Ptr<float, Access.Read>)p.partials;
        Ptr<float, Access.Read> weight = (Ptr<float, Access.Read>)p.alpha;
        for (uint i = groupId.x * 256 + lane; i < p.count; i += groups.x * 256) {
            const uint x = i % p.width;
            const uint y = i / p.width;
            const uint last = y + min(p.radius, p.height - 1 - y);
            bool kept = true;
            for (uint sy = y - min(p.radius, y); sy <= last && kept; ++sy)
                kept = keep[sy * p.width + x] > 0.0f;
            output[i] = kept ? weight[i] : 0.0f;
        }
    }
}
