import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::alpha_discard,
};

@if(PREPASS_PIPELINE)
import bevy_pbr::{
    prepass::io::{VertexOutput, FragmentOutput},
    deferred::functions::deferred_output,
};
@else
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

// Must match `terrain::FieldVisUniform` (32 bytes, 16-byte aligned).
struct FieldVisUniform {
    weight: f32,
    min: f32,
    max: f32,
    field_size: f32,
    domain_size: f32,
    half_texel: f32,
    kind: u32,
    _pad: u32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> field_vis: FieldVisUniform;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var field_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var field_sampler: sampler;

@group(constants::MATERIAL_BIND_GROUP) @binding(103)
var color_lut: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104)
var color_lut_sampler: sampler;

// Must match `terrain::SoilVisualUniform` (24 f32 = 96 bytes, 16-byte aligned).
struct SoilVisualUniform {
    strength: f32,
    dry_ref: f32,
    wet_ref: f32,
    curve: f32,
    darkening: f32,
    tint_amount: f32,
    wet_roughness: f32,
    roughness_noise: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    puddle_threshold: f32,
    puddle_softness: f32,
    puddle_noise: f32,
    puddle_max_slope: f32,
    puddle_roughness: f32,
    normal_flatten: f32,
    noise_scale: f32,
    noise_amount: f32,
    field_size: f32,
    domain_size: f32,
    sph_surface_size: f32,
    swe_surface_size: f32,
    _pad2: f32,
    _pad3: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(105)
var soil_moisture_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(106)
var soil_moisture_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(107)
var<uniform> soil_visual: SoilVisualUniform;
@group(constants::MATERIAL_BIND_GROUP) @binding(108)
var soil_detail_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(109)
var soil_detail_sampler: sampler;

// Water surface streams (`[surface_or_bed, depth, coverage, flow_speed]`) for the
// underwater mask: submerged terrain must stay matte instead of showing wet-soil gloss.
@group(constants::MATERIAL_BIND_GROUP) @binding(110)
var sph_surface_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(111)
var sph_surface_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(112)
var swe_surface_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(113)
var swe_surface_sampler: sampler;

const LUT_SIZE: f32 = 256.0;

/// Seamless tileable fbm noise from the shared procedural detail map (B channel), two
/// scales. Replaces analytic value noise, whose square lattice read as blocky patches
/// when thresholded by the puddle mask.
fn soil_noise_at(world_pos: vec2<f32>) -> f32 {
    let uv = world_pos * soil_visual.noise_scale * 0.125;
    let a = textureSampleLevel(soil_detail_texture, soil_detail_sampler, uv, 0.0).b;
    let b = textureSampleLevel(
        soil_detail_texture,
        soil_detail_sampler,
        uv * 2.7 + vec2<f32>(0.37, 0.61),
        0.0
    ).b;
    return clamp(0.65 * a + 0.35 * b, 0.0, 1.0);
}

fn soil_moisture_texel(x: i32, y: i32) -> f32 {
    let n_i32 = i32(soil_visual.field_size);
    let coord = vec2<u32>(
        u32(clamp(x, 0, n_i32 - 1)),
        u32(clamp(y, 0, n_i32 - 1)),
    );
    return textureLoad(soil_moisture_texture, coord, 0).r;
}

fn surface_coord(x: i32, y: i32, n: i32) -> vec2<u32> {
    return vec2<u32>(
        u32(clamp(x, 0, n - 1)),
        u32(clamp(y, 0, n - 1)),
    );
}

/// Coverage-weighted bilinear water surface from four texels; returns the terrain depth
/// below the surface (metres, 0 when above/dry). Dry texels carry the bed height with
/// coverage 0, so they contribute no depth.
fn blend_water_surface(
    v00: vec4<f32>,
    v10: vec4<f32>,
    v01: vec4<f32>,
    v11: vec4<f32>,
    f: vec2<f32>,
    world_y: f32,
) -> f32 {
    let w00 = (1.0 - f.x) * (1.0 - f.y);
    let w10 = f.x * (1.0 - f.y);
    let w01 = (1.0 - f.x) * f.y;
    let w11 = f.x * f.y;
    let c00 = max(v00.z, 0.0);
    let c10 = max(v10.z, 0.0);
    let c01 = max(v01.z, 0.0);
    let c11 = max(v11.z, 0.0);
    let c = c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11;
    let h = (v00.x * c00 * w00 + v10.x * c10 * w10 + v01.x * c01 * w01 + v11.x * c11 * w11)
        / max(c, 1.0e-5);
    return max(h - world_y, 0.0) * clamp(c, 0.0, 1.0);
}

/// Terrain depth below the SPH water surface at `world_pos`.
fn sph_water_depth(world_pos: vec3<f32>, size: f32) -> f32 {
    let n = max(i32(size), 1);
    let t = world_pos.xz / soil_visual.domain_size * size - vec2<f32>(0.5, 0.5);
    let base = vec2<i32>(floor(t));
    let f = t - vec2<f32>(base);
    let v00 = textureLoad(sph_surface_texture, surface_coord(base.x, base.y, n), 0);
    let v10 = textureLoad(sph_surface_texture, surface_coord(base.x + 1, base.y, n), 0);
    let v01 = textureLoad(sph_surface_texture, surface_coord(base.x, base.y + 1, n), 0);
    let v11 = textureLoad(sph_surface_texture, surface_coord(base.x + 1, base.y + 1, n), 0);
    return blend_water_surface(v00, v10, v01, v11, f, world_pos.y);
}

/// Terrain depth below the SWE water surface at `world_pos`.
fn swe_water_depth(world_pos: vec3<f32>, size: f32) -> f32 {
    let n = max(i32(size), 1);
    let t = world_pos.xz / soil_visual.domain_size * size - vec2<f32>(0.5, 0.5);
    let base = vec2<i32>(floor(t));
    let f = t - vec2<f32>(base);
    let v00 = textureLoad(swe_surface_texture, surface_coord(base.x, base.y, n), 0);
    let v10 = textureLoad(swe_surface_texture, surface_coord(base.x + 1, base.y, n), 0);
    let v01 = textureLoad(swe_surface_texture, surface_coord(base.x, base.y + 1, n), 0);
    let v11 = textureLoad(swe_surface_texture, surface_coord(base.x + 1, base.y + 1, n), 0);
    return blend_water_surface(v00, v10, v01, v11, f, world_pos.y);
}

/// Bilinear soil saturation at a world-space xz position (same vertex-field convention
/// as `field_value`).
fn soil_moisture_at(world_pos: vec2<f32>) -> f32 {
    let t = world_pos / soil_visual.domain_size * soil_visual.field_size;
    let base = vec2<i32>(floor(t));
    let f = t - vec2<f32>(base);
    let v00 = soil_moisture_texel(base.x, base.y);
    let v10 = soil_moisture_texel(base.x + 1, base.y);
    let v01 = soil_moisture_texel(base.x, base.y + 1);
    let v11 = soil_moisture_texel(base.x + 1, base.y + 1);
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

// The field texture is `Rgba32Float`: not linearly filterable without the
// `float32-filterable` feature, so values are re-sampled manually with `textureLoad` +
// bilinear interpolation. This also makes the texel mapping exact:
//
// * Vertex (point) fields store `buffer[i]` at grid point `i` (world position i*h). Texel
//   `i` holds that value, so the texel coordinate of a world position is
//   `world_pos / domain_size * field_size` and interpolation happens between texels
//   `floor(t)` and `floor(t)+1`.
// * Cell fields store one value per cell; the nearest texel displays each cell as a block.
// Clamped `textureLoad` of one field texel.
fn field_texel(x: i32, y: i32) -> f32 {
    let n_i32 = i32(field_vis.field_size);
    let coord = vec2<u32>(
        u32(clamp(x, 0, n_i32 - 1)),
        u32(clamp(y, 0, n_i32 - 1)),
    );
    return textureLoad(field_texture, coord, 0).r;
}

fn field_value(world_pos: vec2<f32>) -> f32 {
    let n = field_vis.field_size;
    let domain = field_vis.domain_size;
    let t = world_pos / domain * n;

    if (field_vis.kind == 1u) {
        // Cell field: nearest texel.
        let coord = vec2<u32>(clamp(round(t), vec2<f32>(0.0), vec2<f32>(n - 1.0)));
        return textureLoad(field_texture, coord, 0).r;
    }

    // Vertex field: bilinear between the four surrounding texels.
    let base = vec2<i32>(floor(t));
    let f = t - vec2<f32>(base);
    let v00 = field_texel(base.x, base.y);
    let v10 = field_texel(base.x + 1, base.y);
    let v01 = field_texel(base.x, base.y + 1);
    let v11 = field_texel(base.x + 1, base.y + 1);
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);

    pbr_input.material.base_color = alpha_discard(
        pbr_input.material.flags,
        pbr_input.material.alpha_cutoff,
        pbr_input.material.base_color
    );

    // Wet-soil PBR effect, driven by the soil saturation texture. Applied before the
    // forward/deferred branch so both pipelines carry the modified PbrInput.
    let soil_s = clamp(soil_moisture_at(in.world_position.xz), 0.0, 1.0);
    let s_noise = soil_noise_at(in.world_position.xz);
    let span = max(soil_visual.wet_ref - soil_visual.dry_ref, 0.001);
    let wet_curve = pow(clamp((soil_s - soil_visual.dry_ref) / span, 0.0, 1.0), soil_visual.curve);
    let wetness = clamp(wet_curve * soil_visual.strength, 0.0, 1.0);
    let wet = clamp(wetness * (1.0 + (s_noise - 0.5) * soil_visual.noise_amount), 0.0, 1.0);

    // Submerged terrain (under the SPH or SWE water surface) stays matte: the water
    // surface carries the reflections, so do not add wet-soil gloss underneath it. The
    // darkening/tint still applies (submerged soil is wet); only the specular layers
    // (roughness reduction, normal flattening, clearcoat, puddles) are suppressed. A
    // short depth fade hides the transition at the waterline.
    let sph_depth = sph_water_depth(in.world_position.xyz, soil_visual.sph_surface_size);
    let swe_depth = swe_water_depth(in.world_position.xyz, soil_visual.swe_surface_size);
    let underwater = smoothstep(0.0, 0.03, max(sph_depth, swe_depth));
    let wet_spec = wet * (1.0 - underwater);

    // Standing-water puddles: only where the soil is actually wet under the current
    // dry_ref/wet_ref/curve mapping (so dry_ref = 1 removes them), near saturation, and
    // on flat ground (drainage).
    let slope = 1.0 - clamp(pbr_input.world_normal.y, 0.0, 1.0);
    let flat = 1.0 - smoothstep(0.0, max(soil_visual.puddle_max_slope, 0.001), slope);
    let puddle_signal = soil_s + (s_noise - 0.5) * soil_visual.puddle_noise;
    let puddle_soft = max(soil_visual.puddle_softness, 0.001);
    let puddle = clamp(
        smoothstep(
            soil_visual.puddle_threshold - puddle_soft,
            soil_visual.puddle_threshold + puddle_soft,
            puddle_signal
        ) * flat * wetness * (1.0 - underwater),
        0.0,
        1.0
    );

    // Albedo: wet soil darkens (water replaces pore air, stronger absorption) and
    // shifts slightly warm/brown.
    let tint = vec3<f32>(
        1.0,
        1.0 - 0.18 * soil_visual.tint_amount,
        1.0 - 0.38 * soil_visual.tint_amount
    );
    let wet_tint = mix(vec3<f32>(1.0, 1.0, 1.0), tint, wet);
    let wet_dark = 1.0 - soil_visual.darkening * wet;
    let base_before_wet = pbr_input.material.base_color;
    pbr_input.material.base_color = vec4<f32>(
        base_before_wet.rgb * wet_tint * wet_dark,
        base_before_wet.a
    );

    // Roughness: damp soil is smoother, micro-noise breaks up the sheen; puddles are
    // glossier but still carry the same micro-noise so they never become a perfect mirror.
    let dry_rough = pbr_input.material.perceptual_roughness;
    var rough = mix(dry_rough, soil_visual.wet_roughness, wet_spec);
    rough = mix(rough, soil_visual.puddle_roughness, puddle);
    rough = rough + (s_noise - 0.5) * soil_visual.roughness_noise * wet_spec;
    pbr_input.material.perceptual_roughness = clamp(rough, 0.03, 1.0);

    // Water fills pores and smooths micro-relief; `normal_flatten` bounds both wetness and
    // puddles so the texture's normal detail is never completely overridden. The clearcoat
    // film shares the same flattened normal so its highlight keeps the surface roughening
    // instead of forming an untextured mirror layer on top.
    let geom_n = normalize(pbr_input.world_normal);
    let flatten = clamp(soil_visual.normal_flatten * max(wet_spec, puddle), 0.0, 1.0);
    pbr_input.N = normalize(mix(pbr_input.N, geom_n, flatten));
    pbr_input.clearcoat_N = pbr_input.N;

    // Geometric specular anti-aliasing: raise roughness where the shading normal varies
    // across a pixel (minified normal-map detail), otherwise a low-roughness wet surface
    // produces single-pixel sun glints (fireflies that bloom into cross shapes).
    let dndx = dpdx(pbr_input.N);
    let dndy = dpdy(pbr_input.N);
    let normal_var = min(0.25 * (dot(dndx, dndx) + dot(dndy, dndy)), 0.25);
    pbr_input.material.perceptual_roughness = sqrt(
        clamp(
            pbr_input.material.perceptual_roughness * pbr_input.material.perceptual_roughness
                + normal_var,
            0.0,
            1.0
        )
    );

    // Clearcoat is the thin water film: fades in only once the soil is quite wet (so
    // slightly damp ground darkens without turning glossy), full in puddles.
    let film = smoothstep(0.55, 1.0, wet_spec);
    pbr_input.material.clearcoat = clamp(max(soil_visual.clearcoat * film, puddle), 0.0, 1.0);
    let cc_rough = mix(soil_visual.clearcoat_roughness, soil_visual.puddle_roughness, puddle)
        + (s_noise - 0.5) * soil_visual.roughness_noise * wet_spec;
    pbr_input.material.clearcoat_perceptual_roughness = sqrt(
        clamp(cc_rough * cc_rough + normal_var, 0.0, 1.0)
    );

    var out: FragmentOutput;
    @if(PREPASS_PIPELINE) {
        // Deferred mode: only the pre-lighting PbrInput can be modified.
        out = deferred_output(in, pbr_input);
    } @else {
        if (field_vis.weight > 0.5) {
            let value = field_value(in.world_position.xz);

            var t = (value - field_vis.min) / (field_vis.max - field_vis.min);
            t = clamp(t, 0.0, 1.0);

            // Sample the centre of the corresponding LUT texel, letting the linear filter
            // interpolate between the color stops.
            let lut_uv = vec2<f32>(t * ((LUT_SIZE - 1.0) / LUT_SIZE) + 0.5 / LUT_SIZE, 0.5);
            let field_color = textureSampleLevel(color_lut, color_lut_sampler, lut_uv, 0.0);

            // Override the surface albedo with the field color, then light it normally. This
            // keeps the terrain lit (including its normal map) as if it were painted, instead
            // of baking the lit color on the CPU. (Build the whole vec4 — naga rejects
            // assigning to a multi-component swizzle such as `.rgb`.)
            pbr_input.material.base_color = vec4<f32>(
                mix(pbr_input.material.base_color.rgb, field_color.rgb, field_vis.weight),
                pbr_input.material.base_color.a
            );
        }

        out.color = apply_pbr_lighting(pbr_input);
        out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    }

    return out;
}
