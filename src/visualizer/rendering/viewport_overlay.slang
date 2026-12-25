// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

// World and UI overlays of the viewport compositor, ported from
// resources/viewport/{overlay,shape_overlay,textured_overlay,pivot,frustum}.*.
// One parameter block serves every entry point so a frame's overlays share
// one raster batch. Overlay positions are Vulkan-convention NDC (+Y down)
// relative to the viewport panel; GPU programs use +Y up, so vertex shaders
// negate Y.
struct Parameters {
    // Per-vertex float4 records; `vertexStride` records per vertex.
    Ptr<float4, Access.Read> vertices;
    // Frustum instances: four model columns, a color and the lens, 6 records each.
    // Environment: spherical harmonics color coefficients of a learned skybox.
    Ptr<float4, Access.Read> instances;
    Ptr<uint8_t, Access.Read> texture;
    // Linear view depth of the splats, [depthSize.y, depthSize.x].
    Ptr<float, Access.Read> depth;
    column_major float4x4 view;
    // Framebuffer pixel rectangle of the viewport panel.
    float4 viewportRect;
    // x: splat depth available, y: flip depth V, z: line thickness,
    // w: projection mode (0 perspective, 1 orthographic, 2 equirectangular).
    float4 depthParams;
    // Valid depth UV region: xy scale, zw clamp max.
    float4 uvRegion;
    // Frustum panel position and size, in the batch's render coordinates.
    float4 panel;
    // Frustum render size and focal lengths.
    float4 projection;
    // Textured tint/opacity, or pivot color/opacity.
    float4 tint;
    // Textured effects, or pivot center/size in NDC.
    float4 effects;
    // xy: texture size, zw: depth size.
    uint4 sizes;
    // x: float texture, y: CHW texture, z: first instance, w: vertex stride.
    uint4 flags;
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;

static const float PI = 3.14159265358979323846;

float4 record(uint vertexId, uint index) {
    return p.vertices[vertexId * p.flags.w + index];
}

float4 ndcPosition(float2 position) {
    return float4(position.x, -position.y, 0.0, 1.0);
}

static const float EMPTY_DEPTH = 1.0e10;

// Orthographic view depth is signed: geometry at and behind the eye plane is drawn.
bool orthographicView() {
    return abs(p.depthParams.w - 1.0) < 0.5;
}

bool validSurfaceDepth(float depth) {
    return depth < 1.0e9 && (orthographicView() ? depth > -1.0e9 : depth > 0.0);
}

// Splat depth at a framebuffer pixel; empty when none covers it.
float splatDepth(float2 fragCoord) {
    if (p.depthParams.x < 0.5 || p.sizes.z == 0 || p.sizes.w == 0)
        return EMPTY_DEPTH;
    float2 viewport = max(p.viewportRect.zw, float2(1.0));
    float2 uv = (fragCoord - p.viewportRect.xy) / viewport;
    if (p.depthParams.y > 0.5)
        uv.y = 1.0 - uv.y;
    uv = min(uv * p.uvRegion.xy, p.uvRegion.zw);
    uint2 q = uint2(clamp(uv, 0.0, 1.0) * float2(p.sizes.zw - 1u) + 0.5);
    return p.depth[q.y * p.sizes.z + q.x];
}

// viewDepth: x view depth, y above 0.5 for geometry the splats can hide. Interface
// overlays leave it at 0, so an orthographic depth of exactly 0 is still tested.
bool depthTested(float2 viewDepth) {
    return viewDepth.y > 0.5 && (orthographicView() || viewDepth.x > 0.0);
}

// --- Flat triangles -----------------------------------------------------------

struct OverlayOutput {
    float4 position : SV_Position;
    float4 color : COLOR0;
};

[shader("vertex")]
OverlayOutput overlayVertex(uint vertexId : SV_VertexID) {
    OverlayOutput result;
    result.position = ndcPosition(record(vertexId, 0).xy);
    result.color = record(vertexId, 1);
    return result;
}

[shader("fragment")]
float4 overlayFragment(OverlayOutput input) : SV_Target {
    return input.color;
}

// --- Anti-aliased segments, discs and rings -------------------------------------

struct ShapeOutput {
    float4 position : SV_Position;
    float2 screen : TEXCOORD0;
    float2 p0 : TEXCOORD1;
    float2 p1 : TEXCOORD2;
    float4 color : COLOR0;
    float4 shape : TEXCOORD3;
    float2 viewDepth : TEXCOORD4;
};

[shader("vertex")]
ShapeOutput shapeVertex(uint vertexId : SV_VertexID) {
    float4 a = record(vertexId, 0), b = record(vertexId, 1);
    ShapeOutput result;
    result.position = ndcPosition(a.xy);
    result.screen = a.zw;
    result.p0 = b.xy;
    result.p1 = b.zw;
    result.color = record(vertexId, 2);
    result.shape = record(vertexId, 3);
    result.viewDepth = record(vertexId, 4).xy;
    return result;
}

float sdSegment(float2 point, float2 a, float2 b) {
    float2 pa = point - a, ba = b - a;
    float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-6));
    return length(pa - ba * h);
}

[shader("fragment")]
float4 shapeFragment(ShapeOutput input) : SV_Target {
    float thickness = max(input.shape.y, 1.0);
    float radius = max(input.shape.z, 0.0);
    float aa = max(input.shape.w, 0.75);
    float distance = -aa;
    if (input.shape.x < 0.5)
        distance = sdSegment(input.screen, input.p0, input.p1) - thickness * 0.5;
    else if (input.shape.x < 1.5)
        distance = length(input.screen - input.p0) - radius;
    else if (input.shape.x < 2.5)
        distance = abs(length(input.screen - input.p0) - radius) - thickness * 0.5;
    float alpha = input.color.a * smoothstep(aa, -aa, distance);
    // Lines behind dense splats fade to a quarter so outlines stay readable.
    if (depthTested(input.viewDepth)) {
        float splat = splatDepth(input.position.xy);
        if (validSurfaceDepth(splat))
            alpha *= lerp(1.0, 0.25, smoothstep(0.01, 0.15, input.viewDepth.x - splat));
    }
    if (alpha <= 0.001)
        discard;
    return float4(input.color.rgb, alpha);
}

// --- Camera frusta: thick edge quads per instance --------------------------------
// The wireframe follows the lens: pinhole pyramid, orthographic prism, fisheye dome or
// equirectangular sphere, each with an arrow along the view direction.

static const uint FRUSTUM_RECORDS = 6u;
static const float FISHEYE_MAX_HALF_ANGLE = 2.18166156;

// Visualizer cameras look along -Z; the scene transform converts optical +Z.
static const float3 PINHOLE_POINTS[10] = {
    float3(-0.5, -0.5, -1.0), float3(0.5, -0.5, -1.0), float3(0.5, 0.5, -1.0), float3(-0.5, 0.5, -1.0),
    float3(0.0, 0.0, 0.0), float3(0.0, 0.0, -1.7),
    float3(-0.09, 0.0, -1.4), float3(0.09, 0.0, -1.4), float3(0.0, -0.09, -1.4), float3(0.0, 0.09, -1.4)
};
static const int2 PINHOLE_EDGES[13] = {
    int2(0, 1), int2(1, 2), int2(2, 3), int2(3, 0),
    int2(0, 4), int2(1, 4), int2(2, 4), int2(3, 4),
    int2(4, 5), int2(5, 6), int2(5, 7), int2(5, 8), int2(5, 9)
};
static const float3 ORTHO_POINTS[14] = {
    float3(-0.5, -0.5, -1.0), float3(0.5, -0.5, -1.0), float3(0.5, 0.5, -1.0), float3(-0.5, 0.5, -1.0),
    float3(-0.5, -0.5, 0.0), float3(0.5, -0.5, 0.0), float3(0.5, 0.5, 0.0), float3(-0.5, 0.5, 0.0),
    float3(0.0, 0.0, 0.0), float3(0.0, 0.0, -1.6),
    float3(-0.09, 0.0, -1.35), float3(0.09, 0.0, -1.35), float3(0.0, -0.09, -1.35), float3(0.0, 0.09, -1.35)
};
static const int2 ORTHO_EDGES[17] = {
    int2(0, 1), int2(1, 2), int2(2, 3), int2(3, 0),
    int2(4, 5), int2(5, 6), int2(6, 7), int2(7, 4),
    int2(0, 4), int2(1, 5), int2(2, 6), int2(3, 7),
    int2(8, 9), int2(9, 10), int2(9, 11), int2(9, 12), int2(9, 13)
};

float3 fisheyeDomePoint(float radialFraction, float phi, float thetaX, float thetaY, float radius) {
    float c = cos(phi), s = sin(phi);
    float inverseRim = length(float2(c / max(thetaX, 1e-4), s / max(thetaY, 1e-4)));
    float rim = clamp(1.0 / max(inverseRim, 1e-4), 0.05, FISHEYE_MAX_HALF_ANGLE);
    float theta = radialFraction * rim;
    return float3(radius * sin(theta) * c, radius * sin(theta) * s, -radius * cos(theta));
}

// Edges 0..4 of the view direction arrow of a dome or sphere.
void lensArrow(uint edge, float radius, float wing, out float3 a, out float3 b) {
    float3 tip = float3(0.0, 0.0, -radius * 1.55);
    float w = radius * wing, z = -radius * 1.32;
    a = tip;
    if (edge == 0u) {
        a = float3(0.0, 0.0, -radius);
        b = tip;
    } else if (edge == 1u)
        b = float3(-w, 0.0, z);
    else if (edge == 2u)
        b = float3(w, 0.0, z);
    else if (edge == 3u)
        b = float3(0.0, -w, z);
    else
        b = float3(0.0, w, z);
}

// Camera-space ends of one wireframe edge; false past the shape's last edge.
bool lensEdge(float4 lens, uint edge, out float3 a, out float3 b, out bool arrow) {
    uint shape = uint(lens.x + 0.5);
    a = b = float3(0.0);
    arrow = false;
    if (shape == 0u) {
        if (edge >= 13u)
            return false;
        a = PINHOLE_POINTS[PINHOLE_EDGES[edge].x];
        b = PINHOLE_POINTS[PINHOLE_EDGES[edge].y];
        arrow = edge >= 8u;
        return true;
    }
    if (shape == 1u) {
        if (edge >= 17u)
            return false;
        a = ORTHO_POINTS[ORTHO_EDGES[edge].x];
        b = ORTHO_POINTS[ORTHO_EDGES[edge].y];
        arrow = edge >= 12u;
        return true;
    }
    const uint RING = 24u;
    const float STEP = 2.0 * PI / float(RING);
    if (shape == 2u) {
        const uint MERIDIAN = 5u;
        float thetaX = max(lens.y, 0.15), thetaY = max(lens.z, 0.15);
        float radius = lens.w > 0.0 ? lens.w : 0.75;
        if (edge < 2u * RING) {
            float fraction = edge < RING ? 1.0 : 0.55;
            uint segment = edge % RING;
            a = fisheyeDomePoint(fraction, float(segment) * STEP, thetaX, thetaY, radius);
            b = fisheyeDomePoint(fraction, float(segment + 1u) * STEP, thetaX, thetaY, radius);
            return true;
        }
        edge -= 2u * RING;
        if (edge < 4u * MERIDIAN) {
            float phi = float(edge / MERIDIAN) * (0.5 * PI);
            uint segment = edge % MERIDIAN;
            a = fisheyeDomePoint(float(segment) / float(MERIDIAN), phi, thetaX, thetaY, radius);
            b = fisheyeDomePoint(float(segment + 1u) / float(MERIDIAN), phi, thetaX, thetaY, radius);
            return true;
        }
        edge -= 4u * MERIDIAN;
        if (edge < 4u) {
            b = fisheyeDomePoint(1.0, (float(edge) + 0.5) * (0.5 * PI), thetaX, thetaY, radius);
            return true;
        }
        edge -= 4u;
        if (edge >= 5u)
            return false;
        lensArrow(edge, radius, 0.10, a, b);
        arrow = true;
        return true;
    }
    if (shape == 3u) {
        const uint LATITUDE = 16u;
        float radius = lens.w > 0.0 ? lens.w : 0.55;
        if (edge < 3u * RING) {
            uint segment = edge % RING;
            float phi0 = float(segment) * STEP, phi1 = float(segment + 1u) * STEP;
            float2 e0 = radius * float2(sin(phi0), cos(phi0)), e1 = radius * float2(sin(phi1), cos(phi1));
            if (edge < RING) {
                a = float3(e0.x, 0.0, -e0.y);
                b = float3(e1.x, 0.0, -e1.y);
            } else if (edge < 2u * RING) {
                a = float3(0.0, e0.x, -e0.y);
                b = float3(0.0, e1.x, -e1.y);
            } else {
                a = float3(e0.y, e0.x, 0.0);
                b = float3(e1.y, e1.x, 0.0);
            }
            return true;
        }
        edge -= 3u * RING;
        if (edge < 2u * LATITUDE) {
            const float LATITUDE_STEP = 2.0 * PI / float(LATITUDE);
            float ring = radius * 0.70710678;
            float y = edge < LATITUDE ? ring : -ring;
            float phi0 = float(edge % LATITUDE) * LATITUDE_STEP, phi1 = float(edge % LATITUDE + 1u) * LATITUDE_STEP;
            a = float3(ring * sin(phi0), y, -ring * cos(phi0));
            b = float3(ring * sin(phi1), y, -ring * cos(phi1));
            return true;
        }
        edge -= 2u * LATITUDE;
        if (edge >= 5u)
            return false;
        lensArrow(edge, radius, 0.12, a, b);
        arrow = true;
        return true;
    }
    return false;
}

static const float2 EDGE_QUAD[6] = {
    float2(0.0, 1.0), float2(1.0, 1.0), float2(1.0, -1.0),
    float2(0.0, 1.0), float2(1.0, -1.0), float2(0.0, -1.0)
};

ShapeOutput degenerateShape() {
    ShapeOutput result;
    result.position = float4(0.0, 0.0, 2.0, 1.0);
    result.screen = result.p0 = result.p1 = float2(0.0);
    result.color = float4(0.0);
    result.shape = float4(0.0, 1.0, 0.0, 1.0);
    result.viewDepth = float2(0.0);
    return result;
}

bool projectEquirect(float3 view, float2 panelPos, float2 panelSize, out float2 screen, out float depth) {
    depth = length(view);
    screen = float2(0.0);
    if (depth <= 1e-6)
        return false;
    float3 direction = view / depth;
    float ndcX = atan2(direction.x, -direction.z) / PI;
    float ndcY = -asin(clamp(direction.y, -1.0, 1.0)) / (PI * 0.5);
    screen = panelPos + float2((ndcX * 0.5 + 0.5) * panelSize.x, (ndcY * 0.5 + 0.5) * panelSize.y);
    return true;
}

bool segmentOutsidePanel(float2 a, float2 b, float2 panelPos, float2 panelSize, float extent) {
    float2 panelMin = panelPos - float2(extent), panelMax = panelPos + panelSize + float2(extent);
    float2 segmentMin = min(a, b), segmentMax = max(a, b);
    return segmentMax.x < panelMin.x || segmentMax.y < panelMin.y ||
           segmentMin.x > panelMax.x || segmentMin.y > panelMax.y;
}

[shader("vertex")]
ShapeOutput frustumVertex(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID) {
    uint edge = vertexId / 6u, corner = vertexId % 6u;
    uint base = (instanceId + p.flags.z) * FRUSTUM_RECORDS;
    float4x4 model = float4x4(p.instances[base], p.instances[base + 1u], p.instances[base + 2u], p.instances[base + 3u]);
    // Records are columns; float4x4(rows) needs a transpose.
    model = transpose(model);
    float4 color = p.instances[base + 4u];
    float3 localA, localB;
    bool arrow;
    if (!lensEdge(p.instances[base + 5u], edge, localA, localB, arrow))
        return degenerateShape();
    if (arrow)
        color.rgb = float3(0.15, 0.8, 1.0);
    float3 viewA = mul(p.view, mul(model, float4(localA, 1.0))).xyz;
    float3 viewB = mul(p.view, mul(model, float4(localB, 1.0))).xyz;

    float2 panelPos = p.panel.xy;
    float2 panelSize = max(p.panel.zw, float2(1.0));
    float2 renderSize = max(p.projection.xy, float2(1.0));
    float2 center = renderSize * 0.5;
    float2 scale = panelSize / renderSize;
    bool equirectangular = p.depthParams.w > 1.5;
    bool ortho = p.depthParams.w > 0.5 && p.depthParams.w < 1.5;

    // Orthographic projection has no singularity at the eye plane: geometry behind the eye
    // still projects, so only perspective clips against it.
    if (!equirectangular && !ortho) {
        const float minViewZ = -1e-4;
        bool aBehind = viewA.z >= minViewZ, bBehind = viewB.z >= minViewZ;
        if (aBehind && bBehind)
            return degenerateShape();
        if (aBehind) {
            float t = (minViewZ - viewA.z) / (viewB.z - viewA.z);
            viewA = lerp(viewA, viewB, saturate(t));
            viewA.z = minViewZ;
        } else if (bBehind) {
            float t = (minViewZ - viewB.z) / (viewA.z - viewB.z);
            viewB = lerp(viewB, viewA, saturate(t));
            viewB.z = minViewZ;
        }
    }

    float2 screenA, screenB;
    float depthA = 0.0, depthB = 0.0;
    if (equirectangular) {
        if (!projectEquirect(viewA, panelPos, panelSize, screenA, depthA) ||
            !projectEquirect(viewB, panelPos, panelSize, screenB, depthB))
            return degenerateShape();
        if (abs((screenA.x - screenB.x) / panelSize.x) > 0.5)
            return degenerateShape();
    } else if (ortho) {
        float orthoScale = max(p.projection.z, 1.0e-6);
        screenA = panelPos + float2(center.x + viewA.x * orthoScale, center.y - viewA.y * orthoScale) * scale;
        screenB = panelPos + float2(center.x + viewB.x * orthoScale, center.y - viewB.y * orthoScale) * scale;
        depthA = -viewA.z;
        depthB = -viewB.z;
    } else {
        float perspectiveA = max(-viewA.z, 1.0e-6), perspectiveB = max(-viewB.z, 1.0e-6);
        screenA = panelPos + float2(center.x + viewA.x * p.projection.z / perspectiveA,
                                    center.y - viewA.y * p.projection.w / perspectiveA) * scale;
        screenB = panelPos + float2(center.x + viewB.x * p.projection.z / perspectiveB,
                                    center.y - viewB.y * p.projection.w / perspectiveB) * scale;
        depthA = max(-viewA.z, 0.0);
        depthB = max(-viewB.z, 0.0);
    }

    float thickness = max(p.depthParams.z, 1.0);
    float extent = thickness * 0.5 + 2.0;
    if (segmentOutsidePanel(screenA, screenB, panelPos, panelSize, extent))
        return degenerateShape();
    float2 delta = screenB - screenA;
    float len = length(delta);
    float2 direction = len > 1e-4 ? delta / len : float2(1.0, 0.0);
    float2 normal = float2(-direction.y, direction.x);
    float2 quad = EDGE_QUAD[corner];
    float2 endpoint = quad.x < 0.5 ? screenA - direction * extent : screenB + direction * extent;
    float2 screen = endpoint + normal * (quad.y * extent);

    ShapeOutput result;
    result.screen = screen;
    result.p0 = screenA;
    result.p1 = screenB;
    result.color = color;
    result.shape = float4(0.0, thickness, 0.0, 1.0);
    result.viewDepth = float2(quad.x < 0.5 ? depthA : depthB, 1.0);
    float2 ndc = (screen - panelPos) / panelSize * 2.0 - 1.0;
    result.position = ndcPosition(ndc);
    return result;
}

// --- Textured quads: camera thumbnails, text and icons ----------------------------

struct TexturedOutput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    float2 viewDepth : TEXCOORD1;
};

[shader("vertex")]
TexturedOutput texturedVertex(uint vertexId : SV_VertexID) {
    float4 a = record(vertexId, 0);
    TexturedOutput result;
    result.position = ndcPosition(a.xy);
    result.uv = a.zw;
    result.viewDepth = record(vertexId, 1).xy;
    return result;
}

float texel(uint2 q, uint component) {
    uint2 size = p.sizes.xy;
    uint index = p.flags.y != 0 ? component * size.x * size.y + q.y * size.x + q.x
                                : (q.y * size.x + q.x) * 4u + component;
    return p.flags.x != 0 ? ((Ptr<float, Access.Read>)p.texture)[index]
                          : float(p.texture[index]) * (1.0 / 255.0);
}

float4 texel4(uint2 q) {
    return float4(texel(q, 0), texel(q, 1), texel(q, 2), texel(q, 3));
}

// Bilinear, clamp-to-edge, like the Vulkan overlay sampler.
float4 sampleBilinear(float2 uv) {
    float2 size = float2(max(p.sizes.xy, uint2(1u)));
    float2 position = clamp(uv, 0.0, 1.0) * size - 0.5;
    float2 base = floor(position);
    float2 f = position - base;
    int2 maxIndex = int2(size) - 1;
    uint2 q0 = uint2(clamp(int2(base), int2(0), maxIndex));
    uint2 q1 = uint2(clamp(int2(base) + 1, int2(0), maxIndex));
    float4 top = lerp(texel4(q0), texel4(uint2(q1.x, q0.y)), f.x);
    float4 bottom = lerp(texel4(uint2(q0.x, q1.y)), texel4(q1), f.x);
    return lerp(top, bottom, f.y);
}

[shader("fragment")]
float4 texturedFragment(TexturedOutput input) : SV_Target {
    // Thumbnails hide behind dense splats.
    if (depthTested(input.viewDepth)) {
        float splat = splatDepth(input.position.xy);
        if (validSurfaceDepth(splat) && input.viewDepth.x > splat + 0.01)
            discard;
    }
    float4 sampled = sampleBilinear(input.uv);
    float3 rgb = lerp(sampled.rgb, p.tint.rgb, saturate(p.effects.x));
    rgb = lerp(rgb, float3(0.5), saturate(p.effects.y));
    return float4(rgb, sampled.a * saturate(p.tint.a));
}

// --- Pivot marker -----------------------------------------------------------------

static const float2 PIVOT_CORNERS[6] = {
    float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),
    float2(-1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0)
};

struct PivotOutput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
PivotOutput pivotVertex(uint vertexId : SV_VertexID) {
    float2 corner = PIVOT_CORNERS[vertexId];
    PivotOutput result;
    result.uv = corner;
    result.position = ndcPosition(p.effects.xy + corner * p.effects.zw);
    return result;
}

float pivotRing(float distance, float radius, float width, float edge) {
    float inner = radius - width * 0.5, outer = radius + width * 0.5;
    return smoothstep(inner - edge, inner + edge, distance) * (1.0 - smoothstep(outer - edge, outer + edge, distance));
}

[shader("fragment")]
float4 pivotFragment(PivotOutput input) : SV_Target {
    const float dotRadius = 0.06, ringWidth = 0.045, maxRadius = 0.92, edge = 0.015;
    float distance = length(input.uv);
    float opacity = p.tint.w;
    float progress = 1.0 - opacity;
    float flashIntensity = pow(max(0.0, 1.0 - progress * 4.0), 2.0);
    float flash = (1.0 - smoothstep(0.0, 0.25, distance)) * flashIntensity;
    float dotScale = 1.0 + 0.3 * sin(progress * 6.28) * (1.0 - progress);
    float radius = dotRadius * dotScale;
    float dotAlpha = (1.0 - smoothstep(radius - edge, radius + edge, distance)) * pow(opacity, 0.5);
    float ring1Progress = saturate(progress * 1.5);
    float ring1Radius = dotRadius + ring1Progress * (maxRadius - dotRadius);
    float ring1 = pivotRing(distance, ring1Radius, ringWidth, edge) * pow(1.0 - ring1Progress, 1.5);
    float ring2Progress = saturate((progress - 0.15) * 1.5);
    float ring2Radius = dotRadius + ring2Progress * (maxRadius * 0.85 - dotRadius);
    float ring2 = pivotRing(distance, ring2Radius, ringWidth * 0.7, edge) * pow(1.0 - ring2Progress, 1.5) * 0.6;
    float glow = exp(-pow((distance - ring1Radius * 0.95) * 4.0, 2.0)) * (1.0 - ring1Progress) * 0.3;
    float alpha = max(max(dotAlpha, flash), max(ring1 + ring2, glow));
    if (alpha < 0.01)
        discard;
    return float4(p.tint.rgb + float3(0.4) * (flash + dotAlpha * 0.3), alpha);
}

// --- Environment background, ported from resources/viewport/environment.frag ---
// view: camera-to-world rotation (upper 3x3); projection: focal x/y, principal
// point; panel: render size, exposure, rotation; effects.x: equirectangular
// view, y: orthographic view (projection.xy is then the lens shear), z: learned skybox,
// whose colors need no tone mapping; texture: Float16 RGBA equirectangular map of size
// sizes.xy. A skybox without a map is its spherical harmonics: flags.x is the degree
// and `instances` holds the coefficients.

static const float2 FULLSCREEN[6] = {
    float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),
    float2(-1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0)
};

struct EnvironmentOutput {
    float4 position : SV_Position;
};

[shader("vertex")]
EnvironmentOutput environmentVertex(uint vertexId : SV_VertexID) {
    EnvironmentOutput result;
    result.position = float4(FULLSCREEN[vertexId], 0.0, 1.0);
    return result;
}

float4 environmentTexel(int2 q) {
    int2 size = int2(max(p.sizes.xy, uint2(1u)));
    q.x = ((q.x % size.x) + size.x) % size.x; // repeat around the horizon
    q.y = clamp(q.y, 0, size.y - 1);
    uint index = (uint(q.y) * uint(size.x) + uint(q.x)) * 4u;
    Ptr<half, Access.Read> texels = (Ptr<half, Access.Read>)p.texture;
    return float4(texels[index], texels[index + 1], texels[index + 2], texels[index + 3]);
}

// eval_skybox_sh_rgb of core/skybox_sh_snapshot.hpp.
float3 skyboxColor(float3 d) {
    uint degree = min(p.flags.x, 3u);
    float3 color = 0.5 + p.instances[0].rgb * 0.28209479177387814;
    if (degree >= 1u) {
        const float C1 = 0.4886025119029199;
        color += p.instances[1].rgb * (-C1 * d.y) + p.instances[2].rgb * (C1 * d.z) + p.instances[3].rgb * (-C1 * d.x);
    }
    float xx = d.x * d.x, yy = d.y * d.y, zz = d.z * d.z;
    if (degree >= 2u) {
        color += p.instances[4].rgb * (1.0925484305920792 * d.x * d.y);
        color += p.instances[5].rgb * (-1.0925484305920792 * d.y * d.z);
        color += p.instances[6].rgb * (0.31539156525252005 * (2.0 * zz - xx - yy));
        color += p.instances[7].rgb * (-1.0925484305920792 * d.x * d.z);
        color += p.instances[8].rgb * (0.5462742152960396 * (xx - yy));
    }
    if (degree >= 3u) {
        color += p.instances[9].rgb * (-0.5900435899266435 * d.y * (3.0 * xx - yy));
        color += p.instances[10].rgb * (2.890611442640554 * d.x * d.y * d.z);
        color += p.instances[11].rgb * (-0.4570457994644658 * d.y * (4.0 * zz - xx - yy));
        color += p.instances[12].rgb * (0.3731763325901154 * d.z * (2.0 * zz - 3.0 * xx - 3.0 * yy));
        color += p.instances[13].rgb * (-0.4570457994644658 * d.x * (4.0 * zz - xx - yy));
        color += p.instances[14].rgb * (1.445305721320277 * d.z * (xx - yy));
        color += p.instances[15].rgb * (-0.5900435899266435 * d.x * (xx - 3.0 * yy));
    }
    return max(color, 0.0);
}

float3 acesTonemap(float3 x) {
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[shader("fragment")]
float4 environmentFragment(EnvironmentOutput input) : SV_Target {
    // Bottom-left origin inside the panel, as the Vulkan screen quad.
    float2 uv = (input.position.xy - p.viewportRect.xy) / max(p.viewportRect.zw, float2(1.0));
    uv.y = 1.0 - uv.y;
    float3 local;
    if (p.effects.x > 0.5) {
        float lon = (uv.x - 0.5) * (2.0 * PI);
        float lat = (uv.y - 0.5) * PI;
        local = normalize(float3(sin(lon) * cos(lat), sin(lat), -cos(lon) * cos(lat)));
    } else if (p.effects.y > 0.5) {
        local = normalize(float3(-p.projection.xy, -1.0));
    } else {
        float2 pixel = uv * p.panel.xy;
        local = normalize(float3((pixel.x - p.projection.z) / max(p.projection.x, 1e-6),
                                 (pixel.y - p.projection.w) / max(p.projection.y, 1e-6), -1.0));
    }
    float3 world = normalize(mul(float3x3(p.view[0].xyz, p.view[1].xyz, p.view[2].xyz), local));
    float c = cos(p.panel.w), s = sin(p.panel.w);
    world = normalize(float3(c * world.x + s * world.z, world.y, -s * world.x + c * world.z));
    const bool skybox = p.effects.z > 0.5;
    if (skybox && p.sizes.x == 0u)
        return float4(skyboxColor(world) * exp2(p.panel.z), 1.0);
    float2 mapUv = float2(atan2(world.x, -world.z) / (2.0 * PI) + 0.5,
                          0.5 - asin(clamp(world.y, -1.0, 1.0)) / PI);
    mapUv.x = frac(mapUv.x);
    // Bilinear, like the Vulkan linear sampler.
    float2 position = mapUv * float2(max(p.sizes.xy, uint2(1u))) - 0.5;
    float2 base = floor(position);
    float2 f = position - base;
    int2 q = int2(base);
    float4 top = lerp(environmentTexel(q), environmentTexel(q + int2(1, 0)), f.x);
    float4 bottom = lerp(environmentTexel(q + int2(0, 1)), environmentTexel(q + int2(1, 1)), f.x);
    float3 color = lerp(top, bottom, f.y).rgb * exp2(p.panel.z);
    if (skybox)
        return float4(max(color, 0.0), 1.0);
    color = pow(acesTonemap(color), float3(1.0 / 2.2));
    return float4(color, 1.0);
}
