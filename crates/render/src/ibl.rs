//! The 3D view's environments: the bundled HDR panoramas and the procedural lighting shown
//! where none is bundled. `craft-pbr` holds the images and filters them.

use craft_pbr::{Environment, Limits, PbrError};
use materialcraft_geom::glam::Vec3;
use rayon::prelude::*;

pub use craft_pbr::{EnvImage, dir_of};

/// The browser build embeds no photographs: the four EXRs (~15 MiB) would push its WASM past
/// the 24 MiB gate in packaging/web/package.sh, so callers fall back to procedural lighting.
#[cfg(target_arch = "wasm32")]
pub fn panorama(_name: &str) -> Option<EnvImage> {
    None
}

/// Decode the selected equirectangular photograph in linear HDR at its native resolution.
/// Returns `None` for an unknown name or a file with invalid radiance values.
#[cfg(not(target_arch = "wasm32"))]
pub fn panorama(name: &str) -> Option<EnvImage> {
    let (_, filename) = materialcraft_geom::view::environment_asset(name)?;
    macro_rules! embedded {
        ($($file:literal),+) => { match filename {
            $($file => include_bytes!(concat!("../../../assets/hdr/", $file)).as_slice(),)+
            _ => return None,
        }};
    }
    let bytes = embedded!("brown_photostudio_02_1k.exr", "spiaggia_di_mondello_1k.exr", "monochrome_studio_02_1k.exr", "metro_noord_1k.exr");
    let image = image::load_from_memory_with_format(bytes, image::ImageFormat::OpenExr).ok()?.into_rgb32f();
    let (width, height) = image.dimensions();

    // RGB32F is packed, but a decoder can leave spare capacity between whole pixels
    let mut data: Vec<[f32; 3]> = bytemuck::allocation::try_cast_vec(image.into_raw()).unwrap_or_else(|(_, raw)| raw.as_chunks::<3>().0.to_vec());

    // A photograph can hold tiny negative values, which are not radiance
    for v in data.as_flattened_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }

    EnvImage::try_from_linear(width, height, data, &Limits::default()).ok()
}

/// Render the procedural environment for a 3D view id (unknown ids give the default studio).
pub(crate) fn procedural(id: &str, width: u32) -> Result<EnvImage, PbrError> {
    let environment = match id {
        "sunset" => Environment::Sunset,
        "overcast" => Environment::Overcast,
        "night" => Environment::Night,
        "contrast" => Environment::StudioContrast,
        "warehouse" => Environment::Warehouse,
        _ => return studio(width),
    };
    environment.try_render(width, &Limits::default())
}

/// A soft rectangular light: azimuth/elevation center (degrees), half sizes (degrees).
struct SoftBox {
    az: f32,
    el: f32,
    hw: f32,
    hh: f32,
    color: Vec3,
}

impl SoftBox {
    fn eval(&self, d: Vec3) -> Vec3 {
        let el = d.y.clamp(-1.0, 1.0).asin().to_degrees();
        let az = d.z.atan2(d.x).to_degrees();
        let daz = ((az - self.az + 540.0).rem_euclid(360.0)) - 180.0;
        let (x, y) = (daz.abs() / self.hw, (el - self.el).abs() / self.hh);
        let e = |t: f32| 1.0 - smooth((t - 0.8) / 0.4);
        self.color * e(x) * e(y)
    }
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn sky(d: Vec3, zenith: Vec3, horizon: Vec3, ground: Vec3) -> Vec3 {
    if d.y >= 0.0 { horizon.lerp(zenith, d.y.powf(0.6)) } else { horizon.lerp(ground, (-d.y).powf(0.25)) }
}

/// The default studio, dimmer than `craft-pbr`'s: a low, off-center key separates adjacent
/// faces without washing out the material.
fn studio(width: u32) -> Result<EnvImage, PbrError> {
    let limits = Limits::default();
    let height = width / 2;
    let mut data = vec![[0.0f32; 3]; limits.check(width, height)?];
    data.par_chunks_mut(width as usize).enumerate().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            let d = Vec3::from(dir_of((x as f32 + 0.5) / width as f32, (y as f32 + 0.5) / height as f32));
            let base = sky(d, Vec3::new(0.14, 0.145, 0.16), Vec3::new(0.14, 0.14, 0.145), Vec3::new(0.04, 0.0375, 0.035));
            *px = (base
                + SoftBox { az: -5.0, el: 18.0, hw: 28.0, hh: 20.0, color: Vec3::new(2.75, 2.6, 2.4) }.eval(d)
                + SoftBox { az: -170.0, el: 15.0, hw: 35.0, hh: 22.0, color: Vec3::new(0.45, 0.5, 0.6) }.eval(d)
                + SoftBox { az: 130.0, el: 55.0, hw: 8.0, hh: 25.0, color: Vec3::new(0.9, 0.9, 0.9) }.eval(d))
            .to_array();
        }
    });
    EnvImage::try_from_linear(width, height, data, &limits)
}

/// The basis matches `craft-pbr`'s coefficient order and accepts directions of any length, as in `shade.wgsl`.
pub(crate) fn sh_basis(d: Vec3) -> [f32; 9] {
    let (x, y, z) = (d.x, d.y, d.z);
    [
        0.282_095,
        0.488_603 * y,
        0.488_603 * z,
        0.488_603 * x,
        1.092_548 * x * y,
        1.092_548 * y * z,
        0.315_392 * (3.0 * z * z - 1.0),
        1.092_548 * x * z,
        0.546_274 * (x * x - y * y),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sh_basis_matches_craft_pbr_for_unit_directions() {
        for direction in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1.0, -2.0, 3.0).normalize()] {
            let expected = craft_pbr::sh_basis(direction.to_array()).unwrap();
            for (i, (actual, expected)) in sh_basis(direction).into_iter().zip(expected).enumerate() {
                assert!((actual - expected).abs() <= 1e-6, "basis index {i} for {direction:?}");
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn every_bundled_photograph_is_a_valid_environment() {
        for (id, file) in materialcraft_geom::view::ENVIRONMENTS {
            assert!(panorama(id).is_some(), "{file}");
        }
    }

    #[test]
    fn each_procedural_id_has_its_own_environment() {
        let images = ["studio", "sunset", "overcast", "night", "contrast", "warehouse"].map(|id| procedural(id, 64).unwrap());
        for (i, image) in images.iter().enumerate() {
            assert!(images[..i].iter().all(|other| other != image));
        }
        assert_eq!(procedural("unknown", 64).unwrap(), images[0]);
    }
}
