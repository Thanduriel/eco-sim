import bevy_pbr::render::forward_io::{Vertex, VertexOutput, FragmentOutput};
import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::view_transformations::position_world_to_clip;

// Must match `water_surface::WaterSurfaceUniform` (32 bytes, 16-byte aligned).
struct WaterSurfaceUniform {
    center: vec2<f32>,
    world_size: f32,
    depth_scale: f32,
    edge_band: f32,
    base_alpha: f32,
    deep_alpha: f32,
    _pad: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> surface_uniform: WaterSurfaceUniform;

@group(constants::MATERIAL_BIND_GROUP) @binding(1)
var surface_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2)
var surface_sampler: sampler;

const SURFACE_SIZE: f32 = 256.0;
const NO_WATER_COVERAGE: f32 = 0.0;

// The surface texture is `Rgba32Float`: not linearly filterable without the
// `float32-filterable` feature, so it is re-sampled manually with `textureLoad` +
// bilinear interpolation (same approach as `field_vis.wesl`). Each cell stores
// `[surface, depth, coverage, 0]` (see `water::surface_to_texels`): surface = the
// DILATED envelope height (the plane extends one cell past the waterline so the
// terrain depth-clips the actual shoreline), coverage = 1 for water AND the extension.
// Interpolating between texel centers makes a smooth water surface. The same 4 texels
// also give the *gradient* of the bilinear interpolant (exact, not a finite
// difference), which yields a smooth per-pixel normal.
struct SurfaceSample {
    height: f32,
    depth: f32,
    coverage: f32,
    // Gradient in texel units (height change per texel step); multiply by
    // SURFACE_SIZE / world_size for the per-meter slope.
    grad_texel: vec2<f32>,
}

fn surface_value(uv: vec2<f32>) -> SurfaceSample {
    let t = uv * SURFACE_SIZE;
    let base = vec2<i32>(floor(t));
    let f = t - vec2<f32>(base);
    let n_min = 0;
    let n_max = 255;
    let x0 = u32(clamp(base.x, n_min, n_max));
    let y0 = u32(clamp(base.y, n_min, n_max));
    let x1 = u32(clamp(base.x + 1, n_min, n_max));
    let y1 = u32(clamp(base.y + 1, n_min, n_max));
    let v00 = textureLoad(surface_texture, vec2<u32>(x0, y0), 0).xyz;
    let v10 = textureLoad(surface_texture, vec2<u32>(x1, y0), 0).xyz;
    let v01 = textureLoad(surface_texture, vec2<u32>(x0, y1), 0).xyz;
    let v11 = textureLoad(surface_texture, vec2<u32>(x1, y1), 0).xyz;

    let height = mix(mix(v00.x, v10.x, f.x), mix(v01.x, v11.x, f.x), f.y);
    let depth = mix(mix(v00.y, v10.y, f.x), mix(v01.y, v11.y, f.x), f.y);
    let coverage = mix(mix(v00.z, v10.z, f.x), mix(v01.z, v11.z, f.x), f.y);
    // Bilinear interpolant: h(f) = ...; dh/df.x = mix(v10-v00, v11-v01, f.y),
    // dh/df.y = mix(v01-v00, v11-v10, f.x).
    let grad_texel = vec2<f32>(
        mix(v10.x - v00.x, v11.x - v01.x, f.y),
        mix(v01.x - v00.x, v11.x - v10.x, f.x),
    );
    return SurfaceSample(height, depth, coverage, grad_texel);
}

@vertex
fn vertex(in: Vertex) -> VertexOutput {
    // The mesh is a centered plane; the entity transform places it on the domain
    // (Transform::from_xyz(CENTER.x, 0, CENTER.y)).
    var model = mesh_functions::get_world_from_local(in.instance_index);
    var world_pos = mesh_functions::mesh_position_local_to_world(
        model,
        vec4<f32>(in.position, 1.0)
    );

    // Texture UV: texel (0,0) covers world (0,0) .. (h, h); bilinear between texel centers.
    let uv = ((world_pos.xz - surface_uniform.center) + surface_uniform.world_size * 0.5)
        / surface_uniform.world_size;
    // Lift the vertex to the water surface height (the mesh is one vertex per texel, so
    // the piecewise-linear geometry follows the bilinear surface to sub-mm accuracy).
    world_pos.y = surface_value(uv).height;

    var out: VertexOutput;
    out.world_position = world_pos;
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
    out.position = position_world_to_clip(world_pos.xyz);
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    let uv = ((in.world_position.xz - surface_uniform.center) + surface_uniform.world_size * 0.5)
        / surface_uniform.world_size;
    let s = surface_value(uv);
    let depth = s.depth;
    if (s.coverage <= NO_WATER_COVERAGE) {
        // No water within the dilated envelope: hide the plane (it lies at y=0, below
        // most terrain — the dry below-y=0 valleys stay clean).
        discard;
    }

    // Smooth per-pixel normal from the exact bilinear gradient — no faceted quad normals,
    // and the geometry matches (vertex displacement on the same texel grid).
    let slope = s.grad_texel * (SURFACE_SIZE / surface_uniform.world_size);
    let normal = normalize(vec3<f32>(-slope.x, 1.0, -slope.y));

    // Depth tint: bright turquoise at the shore, saturated BLUE in deep water. Both
    // the original (0.02,0.16,0.38) and the intermediate (0.06,0.30,0.60) deep colors
    // still read as "dark basin shading" at alpha ~0.9 over the shadowed floors
    // (settled pools are 0.7-1.9 m deep -> t = 0.35-0.95). The ramp must never leave
    // the legibly-blue range for realistic depths. `smoothstep` keeps the sensitive
    // shallow end (where a settled pool's depth oscillates slightly) on the flat part
    // of the ramp instead of the steep middle.
    let t = smoothstep(0.0, max(surface_uniform.depth_scale, 0.001), depth);
    let shallow = vec3<f32>(0.42, 0.76, 0.84);
    let deep = vec3<f32>(0.10, 0.42, 0.72);
    let base = mix(shallow, deep, t);

    // Coverage-based alpha: the pool interior renders at its full mix(base, deep) alpha
    // (the 1-2 layer film keeps `base_alpha` — readable, not the old depth-proportional
    // fade to ~0.2); the SHORELINE itself (where the terrain clips the plane) is
    // defined by GEOMETRY, and the soft depth fade over `edge_band` m plus the
    // bilinear coverage ramp just feather the very contact line. The simulated pool
    // surface is what the depth (and thus the color) tracks, so a settled pool is
    // stable by construction.
    let edge = max(surface_uniform.edge_band, 0.001);
    let presence = smoothstep(0.0, edge, depth);
    let alpha = s.coverage * presence
        * mix(surface_uniform.base_alpha, surface_uniform.deep_alpha, t);

    var out: FragmentOutput;
    out.color = vec4<f32>(base, alpha);
    return out;
}
