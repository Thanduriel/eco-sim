import bevy_pbr::render::forward_io::{Vertex, VertexOutput, FragmentOutput};
import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::view_transformations::position_world_to_clip;
import bevy_render::view::View;
import bevy_render::globals::Globals;
import bevy_pbr::render::mesh_view_types as mesh_view_types;

// Must match `water_surface::WaterSurfaceUniform` (96 bytes, 16-byte aligned — a vec3
// aligns to 16, so sky_tint sits at offset 48 and the struct ends at 96).
struct WaterSurfaceUniform {
    center: vec2<f32>,
    world_size: f32,
    surface_size: f32,
    depth_scale: f32,
    edge_band: f32,
    base_alpha: f32,
    deep_alpha: f32,
    fresnel_strength: f32,
    specular_strength: f32,
    sky_tint: vec3<f32>,
    specular_power: f32,
    wave_amplitude: f32,
    wave_size: f32,
    wave_speed: f32,
    foam_strength: f32,
    foam_band: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> surface_uniform: WaterSurfaceUniform;

@group(constants::MATERIAL_BIND_GROUP) @binding(1)
var surface_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2)
var surface_sampler: sampler;

// The mesh-view bind group (same declarations as `particles.wesl`): camera transform for
// the view direction (fresnel), Bevy's own LIVE sun direction/color (so the glint tracks
// the day cycle, no CPU-side plumbing) and the frame time for the ripple animation
// (no per-frame uniform uploads).
@group(0) @binding(0)
var<uniform> view: View;
@group(0) @binding(1)
var<uniform> lights: mesh_view_types::Lights;
@group(0) @binding(11)
var<uniform> globals: Globals;

const NO_WATER_COVERAGE: f32 = 0.0;

// The surface texture is `Rgba32Float`: not linearly filterable without the
// `float32-filterable` feature, so it is re-sampled manually (same approach as
// `field_vis.wesl`). Each cell stores `[surface, depth, coverage, 0]` (see
// `water::surface_to_texels`): surface = the DILATED envelope height (the plane extends
// one cell past the waterline so the terrain depth-clips the actual shoreline),
// coverage = 1 for water AND the extension.
//
// BICUBIC (Catmull-Rom) resampling, not bilinear: the bilinear interpolant's GRADIENT is
// discontinuous at every texel border (the value is C0, the slope is not), and the
// shading normal amplified that into visible 0.25 m crease lines in the fresnel/specular
// sheen ("visible quads in the sheen areas"). Bicubic is C1: smooth normals everywhere.
// The interpolated height is clamped into the sampled texel range so the cubic
// overshoot cannot ring at the waterline's sharp field step.
struct SurfaceSample {
    height: f32,
    depth: f32,
    coverage: f32,
    // Gradient in texel units (height change per texel step); multiply by
    // surface_size / world_size for the per-meter slope.
    grad_texel: vec2<f32>,
}

// Catmull-Rom cubic weights for the 4 taps at offsets -1..2 (f in [0,1)).
fn catmull_weights(f: f32) -> vec4<f32> {
    let f2 = f * f;
    let f3 = f2 * f;
    return vec4<f32>(
        (-f3 + 2.0 * f2 - f) * 0.5,
        (3.0 * f3 - 5.0 * f2 + 2.0) * 0.5,
        (-3.0 * f3 + 4.0 * f2 + f) * 0.5,
        (f3 - f2) * 0.5,
    );
}

fn catmull_deriv(f: f32) -> vec4<f32> {
    let f2 = f * f;
    return vec4<f32>(
        (-3.0 * f2 + 4.0 * f - 1.0) * 0.5,
        (9.0 * f2 - 10.0 * f) * 0.5,
        (-9.0 * f2 + 8.0 * f + 1.0) * 0.5,
        (3.0 * f2 - 2.0 * f) * 0.5,
    );
}

fn surface_value(uv: vec2<f32>) -> SurfaceSample {
    // Texture texel (i, j) is the cell CENTER at world ((i+0.5)/N, (j+0.5)/N):
    // shift by half a texel so t = i samples texel i exactly, and clamp at the borders
    // (without the shift the whole plane is displaced by half a cell, so dry cells next
    // to wet ones bleed water up the terrain and clip/flicker at shorelines).
    let n = surface_uniform.surface_size;
    let t = clamp(uv * n - vec2<f32>(0.5, 0.5), vec2<f32>(0.0, 0.0), vec2<f32>(n - 1.0, n - 1.0));
    let base = vec2<i32>(floor(t));
    let f = t - vec2<f32>(base);
    let wx = catmull_weights(f.x);
    let wy = catmull_weights(f.y);
    let dx = catmull_deriv(f.x);
    let dy = catmull_deriv(f.y);

    // Only texels with positive coverage contribute to the height/depth/normal (the
    // dry-cell height is below the terrain and must not pull the geometry into a wedge
    // climbing the hills). Coverage is the normalized sum of the Catmull weights, so
    // this is still the smooth bicubic surface inside the water and fades smoothly at
    // the shoreline; outside all coverage it collapses the vertex well under the
    // terrain (terrain clips/discards those cells).
    var h_sum = 0.0;
    var d_sum = 0.0;
    var c_sum = 0.0;
    var nx_raw = 0.0;
    var ny_raw = 0.0;
    var cx_sum = 0.0;
    var cy_sum = 0.0;
    var hmin = 1.0e30;
    var hmax = -1.0e30;
    for (var ox = -1; ox <= 2; ox = ox + 1) {
        var cx_i = base.x + ox;
        if cx_i < 0 { cx_i = 0; }
        if cx_i > i32(n) - 1 { cx_i = i32(n) - 1; }
        let cx = u32(cx_i);
        for (var oy = -1; oy <= 2; oy = oy + 1) {
            var cy_i = base.y + oy;
            if cy_i < 0 { cy_i = 0; }
            if cy_i > i32(n) - 1 { cy_i = i32(n) - 1; }
            let cy = u32(cy_i);
            let v = textureLoad(surface_texture, vec2<u32>(cx, cy), 0).xyz;
            let cov = max(v.z, 0.0);
            let wxi = wx[u32(ox + 1)];
            let wyi = wy[u32(oy + 1)];
            let wgt = wxi * wyi;
            h_sum += v.x * cov * wgt;
            d_sum += v.y * cov * wgt;
            c_sum += cov * wgt;
            let gxi = dx[u32(ox + 1)] * wyi;
            let gyi = dy[u32(oy + 1)] * wxi;
            nx_raw += v.x * cov * gxi;
            ny_raw += v.x * cov * gyi;
            cx_sum += cov * gxi;
            cy_sum += cov * gyi;
            if (cov > 0.5) {
                hmin = min(hmin, v.x);
                hmax = max(hmax, v.x);
            }
        }
    }
    var height = -100.0;
    var depth = 0.0;
    var grad = vec2<f32>(0.0, 0.0);
    var coverage = 0.0;
    if (c_sum > 1.0e-5) {
        coverage = clamp(c_sum, 0.0, 1.0);
        height = h_sum / c_sum;
        if (hmin <= hmax) {
            height = clamp(height, hmin, hmax);
        }
        depth = max(d_sum / c_sum, 0.0);
        // Quotient rule for (sum h*cov*w) / (sum cov*w).
        let inv_c2 = 1.0 / (c_sum * c_sum);
        grad = vec2<f32>(
            (nx_raw * c_sum - h_sum * cx_sum) * inv_c2,
            (ny_raw * c_sum - h_sum * cy_sum) * inv_c2,
        );
    }
    return SurfaceSample(height, depth, coverage, grad);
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
        // No water within the dilated envelope: hide the plane (it lies under the
        // terrain — the dry below-y=0 valleys stay clean).
        discard;
    }

    // Smooth per-pixel normal from the exact bilinear gradient (the geometry follows
    // this same surface), PLUS the calm-ripple perturbation — NORMAL ONLY: the
    // geometry stays on the sim's surface field, so there is no feedback into the
    // physics and no shoreline motion. Depth-gated so thin films and the shore stay
    // glass-flat (the most stable, calm look).
    let slope = s.grad_texel * (surface_uniform.surface_size / surface_uniform.world_size);
    let wave_k = 6.2831853 / max(surface_uniform.wave_size, 0.05);
    let wave_amp = surface_uniform.wave_amplitude * smoothstep(0.10, 0.50, depth);
    let wp = in.world_position.xz;
    let wt = globals.time * surface_uniform.wave_speed * wave_k;
    let d1 = normalize(vec2<f32>(1.0, 0.35));
    let d2 = normalize(vec2<f32>(-0.55, 1.0));
    let d3 = normalize(vec2<f32>(0.30, -1.0));
    let ripple =
        cos(dot(wp, d1) * wave_k + wt) * d1
        + cos(dot(wp, d2) * wave_k * 1.7 + wt * 1.35) * d2 * 0.7
        + cos(dot(wp, d3) * wave_k * 2.9 + wt * 1.12) * d3 * 0.5;
    var normal = normalize(vec3<f32>(
        -(slope.x + ripple.x * wave_amp),
        1.0,
        -(slope.y + ripple.y * wave_amp),
    ));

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
    var base = mix(shallow, deep, t);

    // Fresnel sky reflection: blend toward the sky tint at grazing angles (a flat pool
    // catches the sky; a calm pan from above stays body-colored). Analytic Schlick.
    let view_dir = normalize(view.world_from_view[3].xyz - in.world_position.xyz);
    let fres = 0.02 + 0.98 * pow(1.0 - clamp(dot(normal, view_dir), 0.0, 1.0), 5.0);
    base = mix(
        base,
        surface_uniform.sky_tint,
        clamp(fres * surface_uniform.fresnel_strength, 0.0, 1.0)
    );

    // Sun glint: Blinn-Phong on the (rippled) normal; the sun direction/color come from
    // Bevy's own light uniform, so the glint tracks the day cycle exactly. CRITICAL:
    // `DirectionalLight.color` is PREMULTIPLIED BY ILLUMINANCE (sunlight ~100,000 lux),
    // so adding it directly saturated the entire specular lobe to white ("the sheen got
    // much stronger and wider"). Clamp to the displayable tint first and use it only as
    // a hue/warmth guide.
    let sun = normalize(lights.directional_lights[0].direction_to_light);
    let half_vec = normalize(sun + view_dir);
    let spec = pow(
        clamp(dot(normal, half_vec), 0.0, 1.0),
        max(surface_uniform.specular_power, 1.0)
    ) * surface_uniform.specular_strength;
    let sun_tint = min(lights.directional_lights[0].color.rgb, vec3<f32>(1.0));
    base += sun_tint * spec;

    // Rim foam: a soft white band inside the waterline (depth [0, foam_band]), gated by
    // coverage. The rim must be the MOST opaque, pure-white part of the shoreline — the
    // old color mix peaked at ~55% white ON the presence fade (alpha -> 0), so the band
    // rendered as a pale TRANSLUCENT sheet next to brighter shallow water ("more
    // transparent and less white than the surrounding surface"). Now the mix saturates
    // to full white at the foam peak and the alpha rises to match.
    let foam = (1.0 - smoothstep(0.0, max(surface_uniform.foam_band, 0.001), depth))
        * s.coverage;
    let foam_amount = foam * surface_uniform.foam_strength;
    base = mix(
        base,
        vec3<f32>(0.97, 0.99, 1.0),
        smoothstep(0.25, 0.85, foam_amount)
    );

    // Coverage-based alpha: the pool interior renders at its full mix(base, deep) alpha
    // (the 1-2 layer film keeps `base_alpha` — readable, not the old depth-proportional
    // fade to ~0.2); the SHORELINE itself (where the terrain clips the plane) is
    // defined by GEOMETRY, and the soft depth fade over `edge_band` m plus the
    // bilinear coverage ramp just feather the very contact line. The simulated pool
    // surface is what the depth (and thus the color) tracks, so a settled pool is
    // stable by construction.
    let edge = max(surface_uniform.edge_band, 0.001);
    let presence = smoothstep(0.0, edge, depth);
    var alpha = s.coverage * presence
        * mix(surface_uniform.base_alpha, surface_uniform.deep_alpha, t);
    // The foam rim raises the alpha toward solid (it must not read as a translucent
    // pale band over the pool).
    alpha = max(alpha, foam_amount * 0.8);

    var out: FragmentOutput;
    out.color = vec4<f32>(base, alpha);
    return out;
}
