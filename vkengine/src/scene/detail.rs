use super::Scene;
use crate::model::{Aabb, LodGroup};
use glam::Mat4;
use std::ops::Range;

impl Scene {
    pub fn lod_groups(&self) -> &[LodGroup] {
        &self.lod_groups
    }

    /// Update the selected geometry for manual scene rendering. SceneRenderer
    /// does this automatically after updating the camera. Returns true on a switch.
    pub fn select_lods(&mut self, view_proj: Mat4) -> bool {
        let mut changed = false;
        for group in &self.lod_groups {
            // Always measure the original geometry, even while it is hidden.
            let bounds = group.levels[0]
                .instances
                .iter()
                .map(|&i| {
                    let mesh = &self.meshes[i];
                    mesh.mesh.bounds?.transformed(mesh.renderer.model)
                })
                .reduce(|a, b| Some(a?.union(b?)))
                .flatten();
            let selected = select(group, bounds, view_proj);
            for (index, level) in group.levels.iter().enumerate() {
                let visible = Some(index) == selected;
                for &i in &level.instances {
                    let mesh = &mut self.meshes[i];
                    changed |= mesh.lod_visible != visible;
                    mesh.lod_visible = visible;
                }
            }
        }
        changed
    }
}

fn select(group: &LodGroup, bounds: Option<Aabb>, view_proj: Mat4) -> Option<usize> {
    let Some(bounds) = bounds else { return Some(0) };
    // Diameter of a sphere enclosing the full-detail bounds in viewport heights.
    // The norm of the clip Y row is the vertical scale for either projection.
    let radius = (bounds.max - bounds.min).length() * 0.5;
    let center = (bounds.max + bounds.min) * 0.5;
    let w = view_proj.row(3).dot(center.extend(1.0));
    if w <= radius * view_proj.row(3).truncate().length() || !w.is_finite() {
        return Some(0);
    }
    let coverage = radius * view_proj.row(1).truncate().length() / w;
    group.levels.iter().position(|level| coverage >= level.min_coverage)
}

fn indices(group: &mut LodGroup) -> impl Iterator<Item = &mut usize> {
    group.levels.iter_mut().flat_map(|level| &mut level.instances)
}

pub(super) fn offset_groups(groups: &mut [LodGroup], start: usize) {
    for i in groups.iter_mut().flat_map(indices) {
        *i += start;
    }
}

pub(super) fn remove_groups(groups: &mut Vec<LodGroup>, removed: Range<usize>) {
    // All members are owned by the same placement.
    groups.retain(|g| !removed.contains(&g.levels[0].instances[0]));
    for i in groups.iter_mut().flat_map(indices) {
        if *i >= removed.end {
            *i -= removed.len();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LodLevel;
    use glam::Vec3;

    fn group() -> LodGroup {
        LodGroup {
            levels: vec![
                LodLevel {
                    min_coverage: 0.5,
                    instances: vec![0, 1],
                },
                LodLevel {
                    min_coverage: 0.125,
                    instances: vec![2],
                },
            ],
        }
    }

    #[test]
    fn selects_one_subtree_and_honors_final_cutoff() {
        let mut g = group();
        let bounds = |z| {
            Some(Aabb {
                min: Vec3::new(-1., 0., z),
                max: Vec3::new(1., 0., z),
            })
        };
        let mut projection = glam::camera::rh::proj::vulkan::perspective_infinite_reverse(std::f32::consts::FRAC_PI_2, 1., 0.1);
        projection.y_axis.y = -1.;
        for (z, expected) in [(-0.1, Some(0)), (-2., Some(0)), (-4., Some(1)), (-8., Some(1)), (-9., None)] {
            assert_eq!(select(&g, bounds(z), projection), expected);
        }
        assert_eq!(select(&g, None, projection), Some(0));
        g.levels[1].min_coverage = 0.;
        assert_eq!(select(&g, bounds(-1000.), projection), Some(1));
        let ortho = glam::camera::rh::proj::vulkan::orthographic(-4., 4., -4., 4., 0.1, 100.);
        for z in [-1., -60.] {
            assert_eq!(select(&g, bounds(z), ortho), Some(1));
        }
    }

    #[test]
    fn placements_own_their_levels_after_removal() {
        let mut groups = vec![group(), group(), group()];
        offset_groups(&mut groups[1..2], 3);
        offset_groups(&mut groups[2..], 6);
        remove_groups(&mut groups, 3..6);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].levels[1].instances, [2]);
        assert_eq!(groups[1].levels[0].instances, [3, 4]);
        assert_eq!(groups[1].levels[1].instances, [5]);
    }
}
