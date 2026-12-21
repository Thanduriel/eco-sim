//! Physically based water surface: bicubic heightfield displacement, dual scrolling
//! detail normals, screen-space refraction with Beer-Lambert absorption, Fresnel
//! environment reflection, GGX sun glint (atmosphere-attenuated), caustics and
//! noise-broken shore/flow foam. See `water/render.rs` for the Rust side and the
//! render-stream layout.

import bevy_pbr::render::forward_io::{Vertex, VertexOutput, FragmentOutput};
import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::view_transformations::{position_ndc_to_world, position_world_to_clip};
import bevy_pbr::render::mesh_view_bindings as view_bindings;
import bevy_pbr::prepass::utils as prepass_utils;
import bevy_render::maths::quat_rotate;

// Must match `water::render::WaterSurfaceUniform` (128 bytes, 16-byte aligned).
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
    absorption: f32,
    scattering: f32,
    refraction: f32,
    detail_strength: f32,
    detail_scale: f32,
    detail_speed: f32,
    caustics: f32,
    flow_foam: f32,
    foam_noise: f32,
    shore_softness: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> surface_uniform: WaterSurfaceUniform;

@group(constants::MATERIAL_BIND_GROUP) @binding(1)
var surface_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2)
var surface_sampler: sampler;

@group(constants::MATERIAL_BIND_GROUP) @binding(3)
var detail_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(4)
var detail_sampler: sampler;

const PI: f32 = 3.14159265359;
const NO_WATER_COVERAGE: f32 = 0.001;
const WATER_F0: f32 = 0.02;
const WATER_IOR: f32 = 1.333;
const FALLBACK_SKY_SCALE: f32 = 8000.0;

// The surface texture is `Rgba32Float` (manual sampling — not linearly filterable
// without the float32-filterable feature): per cell `[surface, depth, coverage, flow_speed]`.
// BICUBIC (Catmull-Rom) resampling gives C1-smooth normals everywhere; height is clamped
// into the sampled texel range so the cubic cannot ring at the waterline's sharp step.
struct SurfaceSample {
    height: f32,
    depth: f32,
    coverage: f32,
    speed: f32,
    // Gradient in texel units (height change per texel step); multiply by
    // surface_size / world_size for the per-meter slope.
    grad_texel: vec2<f32>,
}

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
    let n = surface_uniform.surface_size;
    let t = clamp(uv * n - vec2<f32>(0.5, 0.5), vec2<f32>(0.0, 0.0), vec2<f32>(n - 1.0, n - 1.0));
    let base = vec2<i32>(floor(t));
    let f = t - vec2<f32>(base);
    let wx = catmull_weights(f.x);
    let wy = catmull_weights(f.y);
    let dx = catmull_deriv(f.x);
    let dy = catmull_deriv(f.y);

    var h_sum = 0.0;
    var h_bed_sum = 0.0;
    var w_sum = 0.0;
    var d_sum = 0.0;
    var c_sum = 0.0;
    var s_sum = 0.0;
    var nx_raw = 0.0;
    var ny_raw = 0.0;
    var cx_sum = 0.0;
    var cy_sum = 0.0;
    var hmin = 1.0e30;
    var hmax = -1.0e30;
    var gmin = 1.0e30;
    var gmax = -1.0e30;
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
            let v = textureLoad(surface_texture, vec2<u32>(cx, cy), 0);
            let cov = max(v.z, 0.0);
            let wxi = wx[u32(ox + 1)];
            let wyi = wy[u32(oy + 1)];
            let wgt = wxi * wyi;
            h_sum += v.x * cov * wgt;
            // Dry texels carry the terrain bed height in `.x`, so the unweighted
            // spline is the terrain surface away from water and blends smoothly to the
            // free surface at the shore. Used for the mesh height; a coverage-weighted
            // height alone would extrapolate the wet surface over dry cells and drop
            // to a sentinel at the zero-coverage boundary, producing triangle-sized
            // cliffs / sawtooth intersections with the terrain.
            h_bed_sum += v.x * wgt;
            w_sum += wgt;
            gmin = min(gmin, v.x);
            gmax = max(gmax, v.x);
            d_sum += v.y * cov * wgt;
            s_sum += max(v.w, 0.0) * cov * wgt;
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
    var height = 0.0;
    var depth = 0.0;
    var speed = 0.0;
    var grad = vec2<f32>(0.0, 0.0);
    var coverage = 0.0;
    // Bed-aware geometry height: everywhere defined, terrain height where dry.
    if (abs(w_sum) > 1.0e-5) {
        height = clamp(h_bed_sum / w_sum, gmin, gmax);
    }
    if (c_sum > 1.0e-5) {
        coverage = clamp(c_sum, 0.0, 1.0);
        var h_wet = h_sum / c_sum;
        if (hmin <= hmax) {
            h_wet = clamp(h_wet, hmin, hmax);
        }
        // Full wet surface in the interior, bed at the waterline, continuous between.
        height = mix(height, h_wet, coverage);
        depth = max(d_sum / c_sum, 0.0);
        speed = max(s_sum / c_sum, 0.0);
        let inv_c2 = 1.0 / (c_sum * c_sum);
        grad = vec2<f32>(
            (nx_raw * c_sum - h_sum * cx_sum) * inv_c2,
            (ny_raw * c_sum - h_sum * cy_sum) * inv_c2,
        );
    }
    return SurfaceSample(height, depth, coverage, speed, grad);
}

// ---- Microfacet helpers (GGX / Schlick) ------------------------------------------------

fn d_ggx(alpha: f32, n_dot_h: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1.0e-7);
}

fn v_smith_ggx(alpha: f32, n_dot_v: f32, n_dot_l: f32) -> f32 {
    let a2 = alpha * alpha;
    let gv = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let gl = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1.0e-7);
}

fn f_schlick_vec(f0: vec3<f32>, f90: f32, cos_theta: f32) -> vec3<f32> {
    return f0 + (vec3<f32>(f90) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// ---- Environment lighting ---------------------------------------------------------------

// Specular environment radiance along `dir` at the given perceptual roughness. Falls back
// to the uniform sky tint when the view has no environment cubemap yet.
fn sample_env_specular(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    @if(ENVIRONMENT_MAP)
    {
        let idx = view_bindings::light_probes.view_cubemap_index;
        if (idx >= 0) {
            var sample_dir = quat_rotate(view_bindings::light_probes.view_rotation, dir);
            sample_dir.z = -sample_dir.z;
            let level = clamp(roughness, 0.0, 1.0)
                * f32(view_bindings::light_probes.smallest_specular_mip_level_for_view);
            @if(MULTIPLE_LIGHT_PROBES_IN_ARRAY)
            let radiance = textureSampleLevel(
                view_bindings::specular_environment_maps[u32(idx)],
                view_bindings::environment_map_sampler,
                sample_dir,
                level,
            ).rgb;
            @else
            let radiance = textureSampleLevel(
                view_bindings::specular_environment_map,
                view_bindings::environment_map_sampler,
                sample_dir,
                level,
            ).rgb;
            return radiance * view_bindings::light_probes.intensity_for_view;
        }
    }
    return surface_uniform.sky_tint * FALLBACK_SKY_SCALE;
}

// Diffuse environment irradiance along `normal` (used for body in-scattering and foam).
fn sample_env_diffuse(normal: vec3<f32>) -> vec3<f32> {
    @if(ENVIRONMENT_MAP)
    {
        let idx = view_bindings::light_probes.view_cubemap_index;
        if (idx >= 0) {
            var sample_dir = quat_rotate(view_bindings::light_probes.view_rotation, normal);
            sample_dir.z = -sample_dir.z;
            @if(MULTIPLE_LIGHT_PROBES_IN_ARRAY)
            let radiance = textureSampleLevel(
                view_bindings::diffuse_environment_maps[u32(idx)],
                view_bindings::environment_map_sampler,
                sample_dir,
                0.0,
            ).rgb;
            @else
            let radiance = textureSampleLevel(
                view_bindings::diffuse_environment_map,
                view_bindings::environment_map_sampler,
                sample_dir,
                0.0,
            ).rgb;
            return radiance * view_bindings::light_probes.intensity_for_view;
        }
    }
    return surface_uniform.sky_tint * FALLBACK_SKY_SCALE;
}

// Atmosphere transmittance * visible-sun-ratio for a directional light at world position P.
// Mirrors Bevy's `directional_light` so the water's sun glint dims/tints with the day cycle
// exactly like the terrain instead of glowing through the night.
@if(ATMOSPHERE) {
fn sun_attenuation(p: vec3<f32>, l: vec3<f32>, sun_angular_size: f32) -> vec3<f32> {
    let atm = view_bindings::atmosphere;
    let p_as = (atm.world_to_atmosphere * vec4<f32>(p, 1.0)).xyz;
    let min_radius = atm.inner_radius + 1.0;
    var p_clamped = p_as;
    let r0 = length(p_as);
    if (r0 > 0.0 && r0 < min_radius) {
        p_clamped = normalize(p_as) * min_radius;
    }
    let r = length(p_clamped);
    let local_up = normalize(p_clamped);
    let mu = dot(l, local_up);

    let h = sqrt(atm.outer_radius * atm.outer_radius - atm.inner_radius * atm.inner_radius);
    let rho = sqrt(max(r * r - atm.inner_radius * atm.inner_radius, 0.0));
    let disc = max(r * r * (mu * mu - 1.0) + atm.outer_radius * atm.outer_radius, 0.0);
    let d = max(-r * mu + sqrt(disc), 0.0);
    let d_min = atm.outer_radius - r;
    let d_max = rho + h;
    let u = (d - d_min) / max(d_max - d_min, 1.0e-6);
    let v = rho / max(h, 1.0e-6);
    let transmittance = textureSampleLevel(
        view_bindings::atmosphere_transmittance_texture,
        view_bindings::atmosphere_transmittance_sampler,
        vec2<f32>(u, v),
        0.0,
    ).rgb;

    let angular = max(sun_angular_size, 1.0e-4);
    let horizon_cos = -sqrt(max(1.0 - (atm.inner_radius * atm.inner_radius) / max(r * r, 1.0), 0.0));
    let horizon_angle = acos(clamp(horizon_cos, -1.0, 1.0));
    let sun_zenith = acos(clamp(mu, -1.0, 1.0));
    var visibility = 1.0;
    if (sun_zenith + angular * 0.5 > horizon_angle) {
        if (sun_zenith - angular * 0.5 >= horizon_angle) {
            visibility = 0.0;
        } else {
            let f = (horizon_angle - sun_zenith) / (angular * 0.5);
            visibility = clamp(0.5 + f * 0.5, 0.0, 1.0);
        }
    }
    return transmittance * visibility;
}
}

// ---- Screen-space background / refraction -----------------------------------------------

// Samples the opaque scene's transmission texture at `uv` (full-target UV), returning
// pre-exposure RGB with alpha = 1 when inside the viewport. No depth test: this is the
// exact background behind the water fragment itself (used for the shoreline composite).
@if(VIEW_TRANSMISSION_TEXTURE) {
fn fetch_transmission_raw(uv: vec2<f32>) -> vec4<f32> {
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) {
        return vec4<f32>(0.0);
    }
    let sample = textureSampleLevel(
        view_bindings::view_transmission_texture,
        view_bindings::view_transmission_sampler,
        uv,
        0.0,
    );
    let exposure = max(view_bindings::view.exposure, 1.0e-6);
    return vec4<f32>(sample.rgb / exposure, 1.0);
}

// Refracted background sample at `uv`: rejects foreground occluders via the depth
// prepass (reverse-Z: larger = nearer, so scene_depth > frag_depth means something is in
// front of the refracted ray) and cleared/sky pixels (no opaque geometry).
fn fetch_background(uv: vec2<f32>, frag_depth: f32) -> vec4<f32> {
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) {
        return vec4<f32>(0.0);
    }
    @if(DEPTH_PREPASS) {
        let prepass_size = vec2<f32>(textureDimensions(view_bindings::depth_prepass_texture));
        let scene_depth = prepass_utils::prepass_depth(
            vec4<f32>(uv * prepass_size, 0.0, 0.0),
            0u,
        );
        if (scene_depth > frag_depth || scene_depth <= 0.00001) {
            return vec4<f32>(0.0);
        }
    }
    return fetch_transmission_raw(uv);
}

// Soft shoreline intersection against the depth prepass. Reconstruct the world-space
// terrain hit behind this pixel and fade the water over the last `shore_softness` metres
// of clearance on the water side (positive clearance = terrain above water; fragments
// with clearance >= 0 are already rejected by the hardware depth test). This hides the
// geometric contact line without an extra mesh/depth slice.
fn shore_soft_factor(world_pos: vec3<f32>, frag_coord: vec4<f32>) -> f32 {
    let softness = max(surface_uniform.shore_softness, 0.0001);
    @if(DEPTH_PREPASS) {
        let scene_depth = prepass_utils::prepass_depth(frag_coord, 0u);
        if (scene_depth > 1.0e-5) {
            let prepass_size = vec2<f32>(textureDimensions(view_bindings::depth_prepass_texture));
            let ndc = vec3<f32>(
                frag_coord.x / prepass_size.x * 2.0 - 1.0,
                1.0 - frag_coord.y / prepass_size.y * 2.0,
                scene_depth,
            );
            let hit = position_ndc_to_world(ndc);
            let clearance = hit.y - world_pos.y;
            // Water is only rendered when it is in front of the terrain (hardware depth
            // test); feather the last `softness` metres of clearance on the water side so
            // the geometric contact line fades seamlessly to zero presence.
            return 1.0 - smoothstep(-softness, 0.0, clearance);
        }
    }
    return 1.0;
}

// Refracted background with a small 5-tap softness; returns pre-exposure RGB and a
// validity flag (alpha). Falls back to the unrefracted fragment background on rejection.
fn sample_refracted_background(
    refracted_uv: vec2<f32>,
    base_uv: vec2<f32>,
    frag_depth: f32,
    blur_px: f32,
) -> vec4<f32> {
    let full_size = vec2<f32>(textureDimensions(view_bindings::view_transmission_texture));
    let offset = vec2<f32>(blur_px) / max(full_size, vec2<f32>(1.0));
    var acc = vec3<f32>(0.0);
    var count = 0.0;
    let s0 = fetch_background(refracted_uv, frag_depth);
    if (s0.a > 0.5) { acc += s0.rgb; count += 1.0; }
    let s1 = fetch_background(refracted_uv + vec2<f32>(offset.x, 0.0), frag_depth);
    if (s1.a > 0.5) { acc += s1.rgb; count += 1.0; }
    let s2 = fetch_background(refracted_uv - vec2<f32>(offset.x, 0.0), frag_depth);
    if (s2.a > 0.5) { acc += s2.rgb; count += 1.0; }
    let s3 = fetch_background(refracted_uv + vec2<f32>(0.0, offset.y), frag_depth);
    if (s3.a > 0.5) { acc += s3.rgb; count += 1.0; }
    let s4 = fetch_background(refracted_uv - vec2<f32>(0.0, offset.y), frag_depth);
    if (s4.a > 0.5) { acc += s4.rgb; count += 1.0; }
    if (count > 0.0) {
        return vec4<f32>(acc / count, 1.0);
    }
    // Foreground or screen-edge rejection: use the exact unrefracted background behind
    // this water fragment (water is in front of it by the main-pass depth test).
    return fetch_transmission_raw(base_uv);
}
}

@vertex
fn vertex(in: Vertex) -> VertexOutput {
    var model = mesh_functions::get_world_from_local(in.instance_index);
    var world_pos = mesh_functions::mesh_position_local_to_world(
        model,
        vec4<f32>(in.position, 1.0)
    );

    let uv = ((world_pos.xz - surface_uniform.center) + surface_uniform.world_size * 0.5)
        / surface_uniform.world_size;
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
        discard;
    }

    // Re-evaluate the exact height at the fragment (not the triangle-interpolated
    // vertex y): the surface field is a smooth heightfield over xz, and using the
    // interpolated value makes the shore softness cutoff follow mesh triangle edges.
    let world_pos = vec3<f32>(in.world_position.x, s.height, in.world_position.z);
    let soft_shore = shore_soft_factor(world_pos, in.position);
    if (soft_shore <= 0.001) {
        discard;
    }
    let frag_coord = in.position.xyz;
    let view_dir = normalize(view_bindings::view.world_from_view[3].xyz - world_pos);

    // ---- Shading normal: sim heightfield + large swell + two scrolling detail layers ----
    let slope = s.grad_texel * (surface_uniform.surface_size / surface_uniform.world_size);
    let depth_gate = smoothstep(0.06, 0.45, depth);
    let wave_k = 6.2831853 / max(surface_uniform.wave_size, 0.05);
    let wave_amp = surface_uniform.wave_amplitude * smoothstep(0.10, 0.50, depth);
    let wp = world_pos.xz;
    let wt = view_bindings::globals.time * surface_uniform.wave_speed * wave_k;
    let d1 = normalize(vec2<f32>(1.0, 0.35));
    let d2 = normalize(vec2<f32>(-0.55, 1.0));
    let d3 = normalize(vec2<f32>(0.30, -1.0));
    let swell =
        cos(dot(wp, d1) * wave_k + wt) * d1
        + cos(dot(wp, d2) * wave_k * 1.7 + wt * 1.35) * d2 * 0.7
        + cos(dot(wp, d3) * wave_k * 2.9 + wt * 1.12) * d3 * 0.5;

    let detail_tile = max(surface_uniform.detail_scale, 0.05);
    let detail_uv = wp / detail_tile;
    let t = view_bindings::globals.time;
    let detail_t = t * surface_uniform.detail_speed;
    // Two decorrelated layers: primary drift and a rotated, faster secondary layer. SWE's
    // exported flow speed (texel w) adds a flow-proportional drift along a fixed ripple
    // direction (kept modest so speed changes do not visibly pop the pattern).
    let flow_dir = normalize(vec2<f32>(0.82, 0.57));
    let flow_phase = min(s.speed, 4.0) * t * 0.035;
    let uv0 = detail_uv + vec2<f32>(0.031, 0.017) * detail_t + flow_dir * flow_phase;
    let rot = mat2x2<f32>(0.8, -0.6, 0.6, 0.8);
    let uv1 = (rot * detail_uv) * 2.13 - vec2<f32>(0.023, 0.041) * detail_t * 1.37
        + flow_dir * flow_phase * 1.6;
    let d0 = textureSampleLevel(detail_texture, detail_sampler, uv0, 0.0);
    let d1s = textureSampleLevel(detail_texture, detail_sampler, uv1, 0.0);
    let detail_xy = ((d0.rg * 2.0 - 1.0) + (d1s.rg * 2.0 - 1.0) * 0.62)
        * surface_uniform.detail_strength
        * depth_gate
        * (1.0 + min(s.speed, 2.0) * 0.18);

    var normal = normalize(vec3<f32>(
        -(slope.x + swell.x * wave_amp) + detail_xy.x,
        1.0,
        -(slope.y + swell.y * wave_amp) + detail_xy.y,
    ));
    let n_dot_v = max(dot(normal, view_dir), 0.001);

    // ---- Light + environment terms (pre-exposure HDR radiance) --------------------------
    let light = view_bindings::lights.directional_lights[0];
    let sun_dir = normalize(light.direction_to_light);
    let n_dot_l = max(dot(normal, sun_dir), 0.0);
    var sun_radiance = light.color.rgb;
    @if(ATMOSPHERE)
    {
        sun_radiance *= sun_attenuation(world_pos, sun_dir, light.sun_disk_angular_size);
    }
    let env_diffuse = sample_env_diffuse(normal);
    let env_specular = sample_env_specular(reflect(-view_dir, normal), 0.14);

    // Fresnel reflection weight (physical F0 = 0.02, scaled by the tunable strength).
    let fresnel = f_schlick_vec(vec3<f32>(WATER_F0), 1.0, n_dot_v)
        * surface_uniform.fresnel_strength;
    let reflection_weight = clamp(fresnel, vec3<f32>(0.0), vec3<f32>(1.0));

    // Sun glint: GGX specular with the sun's physical illuminance (exposure applied below).
    let alpha = clamp(sqrt(2.0 / (max(surface_uniform.specular_power, 1.0) + 2.0)), 0.002, 1.0);
    let half_vec = normalize(sun_dir + view_dir);
    let n_dot_h = max(dot(normal, half_vec), 0.0);
    let v_dot_h = max(dot(view_dir, half_vec), 0.0);
    let d_term = d_ggx(alpha, n_dot_h);
    let v_term = v_smith_ggx(alpha, n_dot_v, n_dot_l);
    let f_term = f_schlick_vec(vec3<f32>(WATER_F0), 1.0, v_dot_h);
    let sun_specular = sun_radiance * n_dot_l * d_term * v_term * f_term
        * surface_uniform.specular_strength;

    // ---- Refraction + absorption + in-scattering ----------------------------------------
    let eta = 1.0 / WATER_IOR;
    let incident = -view_dir;
    let n_dot_i = dot(normal, incident);
    let k_snell = max(1.0 - eta * eta * (1.0 - n_dot_i * n_dot_i), 0.0);
    let refracted_dir = normalize(eta * incident - (eta * n_dot_i + sqrt(k_snell)) * normal);

    var background_pre = env_diffuse * 0.5;
    var background_post = background_pre * view_bindings::view.exposure;
    @if(VIEW_TRANSMISSION_TEXTURE)
    {
        let full_size = vec2<f32>(textureDimensions(view_bindings::view_transmission_texture));
        let base_uv = (frag_coord.xy - view_bindings::view.viewport.xy) / full_size;
        // Exit point: propagate the refracted ray down to an apparent bed depth
        // proportional to the local water depth (screen-space thickness approximation;
        // the ray is mostly vertical, so divide by its vertical component).
        let thickness = max(depth, 0.02) * surface_uniform.refraction
            / max(-refracted_dir.y, 0.25);
        let exit_world = world_pos + refracted_dir * thickness;
        var refracted_uv = base_uv;
        let clip_exit = view_bindings::view.clip_from_world * vec4<f32>(exit_world, 1.0);
        if (clip_exit.w > 1.0e-4) {
            let subview = (clip_exit.xy / clip_exit.w) * vec2<f32>(0.5, -0.5) + 0.5;
            refracted_uv = (subview * view_bindings::view.viewport.zw
                + view_bindings::view.viewport.xy) / full_size;
        }
        let refracted = sample_refracted_background(
            refracted_uv,
            base_uv,
            frag_coord.z,
            1.2 + surface_uniform.detail_strength * 4.0,
        );
        if (refracted.a > 0.5) {
            background_pre = refracted.rgb;
        } else {
            // No opaque geometry behind the water (sky at the horizon): use the refracted
            // environment sky radiance.
            background_pre = sample_env_specular(refracted_dir, 0.65);
        }
        let base_bg = fetch_transmission_raw(base_uv);
        if (base_bg.a > 0.5) {
            background_post = base_bg.rgb * view_bindings::view.exposure;
        } else {
            background_post = background_pre * view_bindings::view.exposure;
        }
    }

    // Caustics: project the refracted bed hit point and modulate the bed brightness.
    let travel_to_bed = depth / max(-refracted_dir.y, 0.18);
    let bed_hit = world_pos.xz + refracted_dir.xz * travel_to_bed;
    let caustic_uv = bed_hit / max(detail_tile * 0.55, 0.08);
    let caustic_a = textureSampleLevel(
        detail_texture,
        detail_sampler,
        caustic_uv + vec2<f32>(t * 0.028, t * 0.019),
        0.0,
    ).a;
    let caustic_b = textureSampleLevel(
        detail_texture,
        detail_sampler,
        rot * caustic_uv * 1.63 - vec2<f32>(t * 0.021, t * 0.031),
        0.0,
    ).a;
    let caustic_pattern = clamp(caustic_a * 0.55 + caustic_a * caustic_b * 1.5, 0.0, 1.6);
    let caustic_gate = smoothstep(0.0, 0.2, depth) * (1.0 - smoothstep(4.0, 9.0, depth));
    let caustic_factor = 1.0 + caustic_pattern * surface_uniform.caustics * caustic_gate;

    // Spectral Beer-Lambert absorption (red absorbed fastest -> turquoise body). The
    // extinction is deliberately stronger than clear ocean water so the SWE solver's
    // broad shallow (~0.1-0.5 m) films read as water from the default top-down camera.
    let absorb_coeff = vec3<f32>(2.6, 0.8, 0.38) * max(surface_uniform.absorption, 0.0);
    let transmit = exp(-absorb_coeff * depth);

    // Sky/sun in-scattering tinted by the water body albedo (shallow turquoise -> deep
    // blue). `base_alpha` / `deep_alpha` act as the scattering body's optical density
    // (thin film -> deep pool).
    let scatter_source = env_diffuse * 0.55 + sun_radiance * n_dot_l * (1.0 / PI) * 0.55;
    let depth_t = smoothstep(0.0, max(surface_uniform.depth_scale, 0.001), depth);
    let body_albedo = mix(
        vec3<f32>(0.08, 0.42, 0.42),
        vec3<f32>(0.025, 0.20, 0.45),
        depth_t,
    );
    let body_opacity = mix(surface_uniform.base_alpha, surface_uniform.deep_alpha, depth_t);
    let scattered = scatter_source * body_albedo
        * max(surface_uniform.scattering, 0.0) * body_opacity;
    let refracted_body = background_pre * caustic_factor * transmit + scattered;

    // ---- Foam: noise-broken shoreline band + flow-speed whitewater ----------------------
    let foam_tile = max(detail_tile * 0.55, 0.08);
    let foam_uv = wp / foam_tile + vec2<f32>(0.05, -0.033) * detail_t
        + flow_dir * (s.speed * t * 0.08);
    let foam_noise_sample = textureSampleLevel(detail_texture, detail_sampler, foam_uv, 0.0).b;
    let foam_contrast = mix(1.0, 0.35, clamp(surface_uniform.foam_noise, 0.0, 1.0));

    let shore_band = 1.0 - smoothstep(0.0, max(surface_uniform.foam_band, 0.001), depth);
    let shore_amount = clamp(shore_band * surface_uniform.foam_strength, 0.0, 1.0);
    let shore_threshold = 1.0 - shore_amount * 0.85 * foam_contrast;
    let shore_foam = smoothstep(
        shore_threshold,
        shore_threshold + 0.16,
        foam_noise_sample,
    ) * smoothstep(0.0, 0.2, shore_amount);

    // Flow whitewater is independent of the shore-foam strength: SWE previews force
    // `foam_strength = 0` (no shallow-film white slab) but still get flow foam on fast
    // fronts via the exported flow speed in texel `.w`.
    let flow_amount = clamp(
        smoothstep(3.0, 6.0, s.speed) * surface_uniform.flow_foam,
        0.0,
        1.0,
    );
    let flow_threshold = 1.0 - flow_amount * 0.8 * foam_contrast;
    let flow_foam_mask = smoothstep(
        flow_threshold,
        flow_threshold + 0.14,
        foam_noise_sample,
    ) * smoothstep(0.0, 0.2, flow_amount);

    let foam_mask = clamp(shore_foam + flow_foam_mask, 0.0, 1.0);
    let foam_albedo = vec3<f32>(0.86, 0.90, 0.93);
    let foam_lit = foam_albedo * (
        env_diffuse * 0.9 + sun_radiance * n_dot_l * (1.0 / PI)
    );

    // ---- Composite (opaque; shoreline feathers into the exact unrefracted background) ---
    let reflected = env_specular * reflection_weight;
    var lit = refracted_body * (vec3<f32>(1.0) - reflection_weight)
        + reflected
        + sun_specular;
    lit = mix(lit, foam_lit, foam_mask);

    let surface_post = lit * view_bindings::view.exposure;
    let edge = max(surface_uniform.edge_band, 0.0001);
    let presence = smoothstep(0.0, edge, depth) * clamp(s.coverage, 0.0, 1.0)
        * soft_shore;
    let final_color = mix(background_post, surface_post, presence);

    var out: FragmentOutput;
    out.color = vec4<f32>(final_color, 1.0);
    return out;
}
