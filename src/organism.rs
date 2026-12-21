use crate::grass;
use crate::parameters;
use crate::{Surface, Terrain};
use bevy::prelude::*;
use bevy_prng::WyRand;
use bevy_rand::prelude::*;
use rand::prelude::*;
use std::f32::consts::PI;

#[derive(Component, Default)]
pub struct Organism {
    age: f32, // [s]
    surface_area: f32,
    stress: f32, // [0,1]
}

#[derive(Bundle)]
pub struct OrganismBundle {
    pub mesh: Mesh3d,
    pub no_shadow: bevy::light::NotShadowCaster,
    pub material: MeshMaterial3d<grass::GrassMaterial>,
    pub transform: Transform,
    pub organism: Organism,
}

const MAX_SIZE: f32 = 1.0;

pub fn update_organisms_system(
    time: Res<Time>,
    mut commands: Commands,
    mut surface_query: Query<&mut Surface>,
    mut organism_query: Query<(Entity, &mut Transform, &mut Organism)>,
    general_params: Res<parameters::GeneralParameters>,
) {
    //let now = std::time::Instant::now();
    let mut surface = surface_query.single_mut().unwrap();

    //let mut count = 0;
    for (id, mut transform, mut organism) in organism_query.iter_mut() {
        //count += 1;
        let p = transform.translation.xz();
        let dt = time.delta_secs();

        // sample nearest so that the value can ever become negative
        let available_water = surface.soil_moisture.get_nearest(p).max(0.0);
        let required_water = general_params.grass.water_usage * dt;
        // `add_volume` subtracts from the nearest cell, so never take more than that cell
        // actually holds (otherwise the field itself goes negative and feeds back).
        let used_water = required_water.min(available_water);

        // water stress
        // too much or too little water -> increase stress
        if used_water <= 0.0 || available_water > general_params.grass.max_moisture {
            organism.stress += dt * general_params.grass.water_stress_factor;
        } else if used_water == required_water {
            // optimial conditions -> reduce stress
            organism.stress -= dt * general_params.grass.water_stress_factor;
        }

        // Guard against 0/0 when dt (or water_usage) is zero.
        let metabolism_dt = if required_water > 0.0 {
            dt * (used_water / required_water).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if used_water > 0.0 {
            surface.soil_moisture.add_volume(p, -used_water);

            // still growing
            if organism.age < MAX_SIZE {
                let delta = metabolism_dt.min(1.0 - organism.age);
                transform.scale = Vec3::ONE * (organism.age + delta).clamp(0.0, MAX_SIZE);

                // add surface area usage
                let delta_area = delta * general_params.grass.surface_area;
                surface
                    .veg_density
                    .add_kernel(p, organism.surface_area, -1.0);
                organism.surface_area += delta_area;
                surface
                    .veg_density
                    .add_kernel(p, organism.surface_area, 1.0);
            }
        }

        organism.age += metabolism_dt;

        // death
        if organism.stress >= 1.0 || organism.age > general_params.grass.max_age {
            surface
                .veg_density
                .add_kernel(p, organism.surface_area, -1.0);
            // delete entity
            commands.entity(id).despawn();
        }
    }
    //println!("entities: {}, {}s", count, now.elapsed().as_secs_f64());
}

pub fn propagate_organisms_system(
    mut commands: Commands,
    organism_query: Query<(&Transform, &Organism)>,
    terrain_query: Query<&Terrain>,
    surface_query: Query<&Surface>,
    mut rng: Single<&mut WyRand, With<GlobalRng>>,
    grass_assets: Res<crate::GrassAssets>,
    general_params: Res<parameters::GeneralParameters>,
) {
    //let now = std::time::Instant::now();

    let terrain = terrain_query.single().unwrap();
    let surface = surface_query.single().unwrap();

    let mut new_organisms = Vec::<OrganismBundle>::new();

    for (transform, organism) in organism_query.iter() {
        if organism.age < general_params.grass.min_propagation_age {
            continue;
        }
        if rng.random::<f32>() >= general_params.grass.propagation_propability {
            continue;
        }

        let area = Circle::new(general_params.grass.spawn_radius);
        let p = area.sample_interior(&mut rng) + transform.translation.xz();
        let bounds = Rect::from_corners(Vec2::ZERO, surface.veg_density.world_size);
        if !bounds.contains(p) {
            continue;
        }
        if surface.veg_density.get_bilinear(p) > 0.5 {
            continue;
        }
        if surface.soil_moisture.get_bilinear(p) > general_params.grass.max_moisture {
            continue;
        }

        new_organisms.push(OrganismBundle {
            mesh: Mesh3d(grass_assets.mesh.clone()),
            no_shadow: bevy::light::NotShadowCaster::default(),
            material: MeshMaterial3d(grass_assets.material.clone()),
            transform: Transform::from_translation(Vec3::new(
                p.x,
                terrain.height_map.get_bilinear(p) - general_params.grass.below_surface_depth,
                p.y,
            ))
            .with_scale(Vec3::ZERO)
            .with_rotation(Quat::from_euler(
                EulerRot::XYZEx,
                (rng.random::<f32>() - 0.5) * PI * general_params.grass.orientation_max_angle,
                rng.random::<f32>() * 2.0 * PI,
                0.0,
            )),
            organism: Organism::default(),
        });
    }

    commands.spawn_batch(new_organisms);
    //println!("spawn organisms: {}s", now.elapsed().as_secs_f64());
}
