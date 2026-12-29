//! What the 3D view adds to the shared triangle mesh of craft-mesh-ops: edges split into any
//! number of parts, and one tangent per vertex where mirrored UVs meet.

use std::cmp::Ordering;

use craft_mesh_ops::{Mesh, SubMesh};
use rayon::prelude::*;

mod edge_split;
use edge_split::EdgeSplit;

/// MikkTSpace tangents, one per vertex: a vertex shared by triangles with mirrored UVs takes the
/// frame of the last corner that uses it. The vertices and indices stay as they are; missing
/// normals are computed, and UVs that are not one per vertex become zero. On a mesh that
/// [`Mesh::compute_tangents_split`] does not split, one with indices or attribute counts that do
/// not fit its vertices, such a vertex takes the frame of its first corner.
pub fn compute_tangents(mesh: &mut Mesh) {
    let vertices = mesh.positions.len();
    let indices = mesh.indices.clone();
    if mesh.compute_tangents_split().is_empty() {
        return;
    }

    // Undo the split, giving each vertex the frame of its last corner
    let frame_of_corner = std::mem::replace(&mut mesh.indices, indices);
    let frames = std::mem::take(&mut mesh.tangents);
    mesh.tangents = frames[..vertices].to_vec();
    for (&vertex, &frame) in mesh.indices.iter().zip(&frame_of_corner) {
        mesh.tangents[vertex as usize] = frames[frame as usize];
    }

    // Give back the memory of the split copies too
    mesh.positions.truncate(vertices);
    mesh.positions.shrink_to_fit();
    mesh.normals.truncate(vertices);
    mesh.normals.shrink_to_fit();
    for uvs in std::iter::once(&mut mesh.uvs).chain(&mut mesh.extra_uvs) {
        uvs.truncate(vertices);
        uvs.shrink_to_fit();
    }
    mesh.colors.truncate(vertices);
    mesh.colors.shrink_to_fit();
}

/// Each triangle of `mesh` split into `factor` × `factor` triangles at the points that divide its
/// edges into `factor` equal parts (shared edges share their points); attributes are interpolated
/// and submesh ranges keep their triangles. An edge's points do not depend on which way a
/// triangle runs along it, so copies of one edge along a seam get the very same points.
/// A factor of 0 counts as 1, triangles with an index out of range are left out, and the result
/// has no polygon diagonals.
pub fn subdivided_into(mesh: &Mesh, factor: usize) -> Mesh {
    let vertex_count = mesh.positions.len();
    let complete = |t: &&[u32; 3]| t.iter().all(|&i| (i as usize) < vertex_count);
    let triangles: Vec<[u32; 3]> = mesh.indices.as_chunks::<3>().0.iter().filter(complete).copied().collect();
    let (edges, edge_of_slot) = shared_edges(&triangles, vertex_count);

    // Each edge's points run from its end that comes first by position
    let positions = &mesh.positions;
    let from_first =
        edges.par_iter().map(|&(a, b)| positions[b as usize].to_array().partial_cmp(&positions[a as usize].to_array()) != Some(Ordering::Less)).collect();
    let split = EdgeSplit::new(factor, vertex_count, &triangles, &edges, from_first, &edge_of_slot);

    let positions = split.interpolated(&mesh.positions, |p, w| p[0] * w[0] + p[1] * w[1] + p[2] * w[2]);
    let normals = split.interpolated(&mesh.normals, |n, w| (n[0] * w[0] + n[1] * w[1] + n[2] * w[2]).normalize_or_zero());
    let tangents = split
        .interpolated(&mesh.tangents, |t, w| (t[0].truncate() * w[0] + t[1].truncate() * w[1] + t[2].truncate() * w[2]).normalize_or_zero().extend(t[0].w));
    let split_uvs = |uvs: &[_]| split.interpolated(uvs, |uv: [glam::Vec2; 3], w| uv[0] * w[0] + uv[1] * w[1] + uv[2] * w[2]);
    let (uvs, extra_uvs) = (split_uvs(&mesh.uvs), mesh.extra_uvs.iter().map(|uvs| split_uvs(uvs)).collect());
    let colors = split.interpolated(&mesh.colors, |color, w| color[0] * w[0] + color[1] * w[1] + color[2] * w[2]);
    let indices = split.indices();

    let squared = split.triangles_per_triangle() as u32;
    let submeshes = mesh.submeshes.iter().map(|s| SubMesh { start: s.start * squared, count: s.count * squared, ..s.clone() }).collect();
    Mesh { positions, normals, tangents, uvs, extra_uvs, colors, indices, submeshes, materials: mesh.materials.clone(), diagonals: Vec::new() }
}

/// The edges of `triangles`, each once as the first slot that names it, in that order, and the
/// number of each slot's edge in that list. Slot 3t + k is (a, b), (b, c), (c, a) of triangle t,
/// as the triangle names it.
fn shared_edges(triangles: &[[u32; 3]], vertex_count: usize) -> (Vec<(u32, u32)>, Vec<u32>) {
    let edge = |slot: usize| {
        let t = triangles[slot / 3];
        (t[slot % 3], t[(slot + 1) % 3])
    };
    let slots = triangles.len() * 3;

    // Counting sort of the slots by their lower vertex, each bucket in slot order
    let mut starts = vec![0u32; vertex_count + 1];
    for slot in 0..slots {
        let (a, b) = edge(slot);
        starts[a.min(b) as usize + 1] += 1;
    }

    let mut sum = 0;
    for start in &mut starts {
        sum += *start;
        *start = sum;
    }

    let mut fill = starts.clone();
    let mut sorted = vec![(0u32, 0u32); slots];
    for slot in 0..slots {
        let (a, b) = edge(slot);
        let at = &mut fill[a.min(b) as usize];
        sorted[*at as usize] = (a.max(b), slot as u32);
        *at += 1;
    }

    // Within each lower-vertex bucket, reuse `fill` to look up the first slot by upper vertex
    // Scan in reverse so the first slot wins, then read only entries just filled
    let mut numbers = vec![0u32; slots];
    for range in starts.windows(2) {
        let bucket = &sorted[range[0] as usize..range[1] as usize];
        for &(hi, slot) in bucket.iter().rev() {
            fill[hi as usize] = slot;
        }
        for &(hi, slot) in bucket {
            numbers[slot as usize] = fill[hi as usize];
        }
    }
    drop((sorted, starts, fill));

    // Number the edges in the order their first slot names them
    let mut unique_edges = Vec::with_capacity(slots / 2);
    for slot in 0..slots {
        let first = numbers[slot] as usize;
        numbers[slot] = if first == slot {
            unique_edges.push(edge(slot));
            (unique_edges.len() - 1) as u32
        } else {
            numbers[first]
        };
    }

    (unique_edges, numbers)
}

#[cfg(test)]
mod tests {
    use glam::{Vec2, Vec3, Vec4};

    use super::*;

    fn quad() -> Mesh {
        Mesh::from_parts(
            vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)],
            None,
            vec![Vec2::new(0.0, 1.0), Vec2::new(1.0, 1.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 0.0)],
            vec![0, 1, 2, 0, 2, 3],
            "Default",
        )
        .unwrap()
    }

    /// Two quads whose UVs mirror each other across the edge they share (vertices 1 and 4), the
    /// right one last
    fn mirrored_quads() -> Mesh {
        let grid = || (0..6).map(|i| ((i % 3) as f32 - 1.0, (i / 3) as f32));
        Mesh {
            positions: grid().map(|(x, y)| Vec3::new(x, y, 0.0)).collect(),
            uvs: grid().map(|(x, y)| Vec2::new(x.abs(), 1.0 - y)).collect(),
            colors: vec![Vec4::ONE; 6],
            indices: vec![0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4],
            ..Mesh::default()
        }
    }

    #[test]
    fn a_vertex_between_mirrored_uvs_takes_its_last_corners_tangent() {
        let mut mesh = mirrored_quads();

        compute_tangents(&mut mesh);

        // U grows to the left on the left quad and to the right on the right one
        let expected = [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0].map(|side| Vec4::new(side, 0.0, 0.0, side));
        assert!(mesh.tangents.iter().zip(&expected).all(|(tangent, expected)| (*tangent - *expected).length() < 1e-5), "{:?}", mesh.tangents);

        let source = mirrored_quads();
        assert_eq!((&mesh.positions, &mesh.uvs, &mesh.colors, &mesh.indices), (&source.positions, &source.uvs, &source.colors, &source.indices));
        assert_eq!((mesh.tangents.len(), mesh.normals.len()), (6, 6));

        // With the quads in the other order the shared vertices follow the left one
        let mut reversed = mirrored_quads();
        reversed.indices.rotate_left(6);
        compute_tangents(&mut reversed);

        assert!(reversed.tangents[1].w < 0.0 && reversed.tangents[4].w < 0.0, "{:?}", reversed.tangents);

        // Incomplete colors leave the first corner's frame, here the left quad's
        let mut incomplete = mirrored_quads();
        incomplete.colors.pop();
        compute_tangents(&mut incomplete);

        assert!(incomplete.tangents[1].w < 0.0 && incomplete.tangents[4].w < 0.0, "{:?}", incomplete.tangents);
    }

    /// Each triangle as its corners' position bits, turned to start at its smallest corner so the
    /// winding is kept, all sorted: the surface regardless of vertex and triangle order
    fn triangle_set(mesh: &Mesh) -> Vec<[[u32; 3]; 3]> {
        let mut triangles: Vec<[[u32; 3]; 3]> = (0..mesh.triangle_count())
            .filter_map(|t| mesh.tri(t))
            .map(|corners| {
                let mut bits = corners.map(|corner| mesh.positions[corner].to_array().map(|x| (x + 0.0).to_bits()));
                let smallest = (0..3).min_by_key(|&k| bits[k]).unwrap_or(0);
                bits.rotate_left(smallest);
                bits
            })
            .collect();
        triangles.sort_unstable();
        triangles
    }

    /// The meshes the edge split is checked on: the built-in meshes small enough to split several times
    fn split_meshes() -> impl Iterator<Item = (&'static str, Mesh)> {
        let built_in = crate::primitives::BUILTINS.iter().map(|(id, _)| (*id, crate::primitives::builtin(id).unwrap_or_default()));
        built_in.filter(|(_, mesh)| mesh.triangle_count() < 60_000)
    }

    #[test]
    fn splitting_edges_in_two_gives_the_midpoint_subdivision() {
        let mut colored = quad();
        colored.colors = (0..4).map(|i| Vec4::splat(i as f32 / 3.0)).collect();
        colored.normals.pop();

        // A triangle without all its corners adds nothing to the split
        let mut damaged = colored.clone();
        damaged.indices.extend_from_slice(&[0, 2, 99]);
        assert_eq!(subdivided_into(&damaged, 3), subdivided_into(&colored, 3));
        assert_eq!(subdivided_into(&colored, 0), subdivided_into(&colored, 1));

        // Another UV layout is split like the first one
        colored.extra_uvs = vec![colored.uvs.iter().map(|uv| *uv * 2.0).collect()];
        let split = subdivided_into(&colored, 4);
        assert_eq!(split.extra_uvs, [split.uvs.iter().map(|uv| *uv * 2.0).collect::<Vec<_>>()]);

        for (id, mesh) in split_meshes().chain([("colored", colored)]) {
            let (split, midpoints) = (subdivided_into(&mesh, 2), mesh.subdivided());

            assert_eq!(triangle_set(&split), triangle_set(&midpoints), "{id}");
            assert_eq!(
                (split.normals.len(), split.colors.len(), &split.submeshes),
                (midpoints.normals.len(), midpoints.colors.len(), &midpoints.submeshes),
                "{id}"
            );
        }
    }

    /// Faces that meet along a seam have their own copies of its vertices and run along it in
    /// opposite directions; split, the copies' points land on the same bits, so a relief moves
    /// them together and opens no crack
    #[test]
    fn split_seam_copies_get_the_same_points() {
        let (start, end) = (Vec3::new(0.1, 0.7, 0.3), Vec3::new(1.3, 0.2, 0.9));
        let positions = vec![start, end, Vec3::new(0.4, 1.9, 0.2), end, start, Vec3::new(1.1, -0.8, 0.6)];
        let mesh = Mesh { positions, indices: vec![0, 1, 2, 3, 4, 5], ..Mesh::default() };
        let factor = 7;

        let split = subdivided_into(&mesh, factor);

        let distinct: std::collections::HashSet<[u32; 3]> = split.positions.iter().map(|p| p.to_array().map(|x| (x + 0.0).to_bits())).collect();
        let per_triangle = (factor + 1) * (factor + 2) / 2;

        assert_eq!(distinct.len(), 2 * per_triangle - (factor + 1), "the seam's points differ between its copies");
    }
}
