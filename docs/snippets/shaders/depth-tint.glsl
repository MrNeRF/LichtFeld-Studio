// LichtFeld Studio v0.5.5 user splat shader (Slang ABI v1)
// Tints splats from warm near-camera tones to cool distant tones by camera distance.
import lfs;

struct Params {
    [LfsParam(0.1, 20.0, 1.0)] float nearDist;
    [LfsParam(1.0, 100.0, 12.0)] float farDist;
    [LfsParam(0.0, 1.0, 0.65)] float strength;
};

LfsElement effect(LfsElement e, LfsContext ctx, Params p) {
    float dist = length(e.position - ctx.cameraPosition);
    float span = max(p.farDist - p.nearDist, 1e-4f);
    float t = lfs_ease((dist - p.nearDist) / span);

    float3 nearTint = float3(1.0f, 0.88f, 0.72f);
    float3 farTint = float3(0.22f, 0.52f, 0.95f);
    float3 ramp = lerp(nearTint, farTint, t);

    e.color = lerp(e.color, e.color * ramp, p.strength);
    return e;
}
