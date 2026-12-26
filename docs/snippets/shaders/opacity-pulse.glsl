// LichtFeld Studio v0.5.5 user splat shader (Slang ABI v1)
// Pulses splat opacity along a radial wave driven by the scene timeline (ctx.time)
// and cooperates with Custom reveal clips via lfs_reveal_mask().
import lfs;

struct Params {
    [LfsParam(0.1, 6.0, 1.5)] float speed;
    [LfsParam(0.2, 8.0, 2.0)] float frequency;
    [LfsParam(0.0, 1.0, 0.35)] float minOpacity;
};

LfsElement effect(LfsElement e, LfsContext ctx, Params p) {
    float radial = length(e.position - ctx.center);
    float wave = 0.5f + 0.5f * sin(radial * p.frequency - ctx.time * p.speed);
    float mask = lfs_reveal_mask(e.position, ctx);

    float pulse = lerp(p.minOpacity, 1.0f, lfs_ease(wave));
    e.opacity *= pulse * mask;
    e.color += float3(0.06f, 0.14f, 0.24f) * (1.0f - wave) * mask;
    return e;
}
