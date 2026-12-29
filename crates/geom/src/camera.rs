//! The shared orbit camera (3D view navigation) and its rays for a whole frame.

pub use craft_mesh_ops::{OrbitCamera, Ray};

mod ray_caster;

pub use ray_caster::RayCaster;

#[cfg(test)]
mod tests {
    use glam::{Vec2, Vec3, Vec4};

    use super::*;

    #[test]
    fn rays_set_up_once_per_frame_match_the_per_ray_formula() {
        let level = OrbitCamera::default();
        let cameras = [
            level,
            OrbitCamera { target: Vec3::new(0.4, -0.3, 1.2), yaw: 2.7, pitch: -1.2, distance: 3.1, fov: 70.0, scene_radius: 1.4, ..level },
            OrbitCamera { yaw: -0.8, pitch: 0.9, fov: 20.0, ortho: true, ..level },
        ];
        for camera in cameras {
            for aspect in [0.5, 16.0 / 9.0, f32::NAN] {
                let rays = RayCaster::new(&camera, aspect);
                let inverse = camera.view_proj(aspect).inverse();
                for step in 0..21 * 21 {
                    let ndc = Vec2::new((step % 21) as f32 / 10.0 - 1.0, (step / 21) as f32 / 10.0 - 1.0);

                    // The formula a ray used before the setup moved out of it
                    let near = inverse * Vec4::new(ndc.x, ndc.y, 0.0, 1.0);
                    let far = inverse * Vec4::new(ndc.x, ndc.y, 1.0, 1.0);
                    let (near, far) = (near.truncate() / near.w, far.truncate() / far.w);
                    let expected = Ray { origin: near, dir: (far - near).try_normalize().unwrap_or(camera.forward()) };

                    assert_eq!(rays.ray(ndc), expected, "{camera:?} at {aspect}, {ndc}");
                }
                assert_eq!((rays.eye(), rays.forward()), (camera.eye(), camera.forward()));
            }
        }
    }
}
