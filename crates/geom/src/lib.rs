//! # materialcraft-geom
//!
//! Geometry for MaterialCraft: the shared [`Mesh`] and [`OrbitCamera`] of craft-mesh-ops, built-in
//! [`primitives`] (material ball, sphere, cube, …), a [`Bvh`] for ray casts and box queries that
//! can follow a moving mesh, edge splitting for reliefs, and the 3D view's settings.
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod bvh;
pub mod camera;
mod mesh;
pub mod primitives;
pub mod view;

pub use bvh::{Bvh, Hit};
pub use camera::{OrbitCamera, Ray};
pub use craft_mesh_ops::{GeomError, MAX_TRIANGLES, MAX_UV, Mesh, Result, SubMesh};
pub use glam;
pub use mesh::{compute_tangents, subdivided_into};
