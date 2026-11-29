//! Phase 4: SPH particle point sprites (billboards reading the live sim position buffer).
//!
//! The mesh is `capacity * 4` vertices (one quad per allocated particle slot), with the
//! particle index and the corner offset carried as per-vertex ATTRIBUTES (never decoded
//! from `vertex_index` — on backends that fold `base_vertex` into `vertex_index`
//! (Vulkan), the merged-buffer draw shifts the raw index by a non-multiple-of-4, which
//! assigned a quad's two triangles to different particles). Quads past the live count
//! (the stream brush appends particles up to the capacity at runtime) are discarded via
//! the `count` flag. The vertex shader reads the particle's position from the storage
//! buffer (mirrored GPU-side by `gpu::copy_particles_to_shader_buffer` — no CPU
//! round-trips), billboards the quad using the camera's right/up axes
//! (`view.world_from_view`), and the fragment shader draws a soft round sprite with a
//! bright core.

import bevy_render::view::View;

// Must match `particles::ParticleUniform` (16 bytes, 16-byte aligned).
struct ParticleUniform {
    size: f32,
    alpha: f32,
    count: f32,
    _pad: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> particle_uniform: ParticleUniform;

@group(constants::MATERIAL_BIND_GROUP) @binding(1)
var<storage, read> particles: array<vec4<f32>>;

@group(0) @binding(0)
var<uniform> view: View;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) particle_idx: f32,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    // The particle index is a per-vertex attribute (all 4 corners of a quad carry the
    // same value), NOT decoded from `vertex_index`: on backends that fold `base_vertex`
    // into `vertex_index` (Vulkan), a `vertex_index / 4` decode assigns a quad's two
    // triangles to DIFFERENT particles — a sliver triangle between two particles that
    // chains into long thin "beam" ribbons. The corner offset is likewise the per-vertex
    // `position` attribute, so no decode happens at all.
    let quad = u32(in.particle_idx);
    var out: VertexOutput;
    if (quad >= u32(particle_uniform.count)) {
        // The mesh is built at the full particle capacity (the stream brush grows the
        // live count without re-uploading): push quads past the live count outside the
        // clip volume instead of drawing them at a stale position.
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = in.uv;
        return out;
    }
    let center = particles[quad];
    // Near-plane cull: a billboard whose center is at/behind the camera plane has
    // clip-space w <= ~0, and the perspective divide of a quad straddling that plane
    // projects as GIANT screen-crossing beams (quads near w ~ 0 project as screen-size
    // = world-size / w — a 0.16 m quad at w = 0.005 is a ~30 m screen sliver). A HARD
    // cull (push the quad outside the clip volume); a soft size-fade does NOT work —
    // it only makes the culprit smaller, and the tiny quad at w -> 0 still projects
    // huge (this caused the persistent beam artifact).
    let center_clip = view.clip_from_world * vec4<f32>(center.xyz, 1.0);
    if (center_clip.w < 0.5) {
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = in.uv;
        return out;
    }
    // The mesh's per-vertex positions are the unit-corner offsets ([-0.5..0.5]).
    let off = in.position.xy * particle_uniform.size;
    // Billboard: offset the center along the camera's right/up axes (world space).
    let world_pos = center.xyz
        + view.world_from_view[0].xyz * off.x
        + view.world_from_view[1].xyz * off.y;

    out.position = view.clip_from_world * vec4<f32>(world_pos, 1.0);
    out.uv = in.uv;
    return out;
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
}

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    // Round sprite: hard-core, soft rim (the smoothstep band is the antialiased edge).
    let r = length(in.uv - vec2<f32>(0.5)) * 2.0;
    let a = smoothstep(0.5, 0.25, r) * particle_uniform.alpha;
    if a < 0.01 {
        discard;
    }
    let rim = smoothstep(0.0, 0.6, r);
    let base = vec3<f32>(0.35, 0.74, 0.94);
    let core = vec3<f32>(0.70, 0.93, 1.0);
    let color = mix(core, base, rim);

    var out: FragmentOutput;
    out.color = vec4<f32>(color, a);
    return out;
}
