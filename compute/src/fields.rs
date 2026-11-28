//! Shared FieldCraft stress operator, evaluated without per-cell kernel construction.
use crate::grid::CORNERS;
use crate::{Grid, Material, Result};
use fieldcraft_fem::{
    element::{Formulation, Solid},
    material::isotropic,
    plane::{Plane, Theory},
};
use fieldcraft_model::ElementKind;
use fieldcraft_parallel::chunks_mut;

pub fn von_mises(grid: &Grid, material: Material, active: &[bool], u: &[f64]) -> Result<Vec<f32>> {
    grid.validate()?;
    material.validate()?;
    if active.len() != grid.cell_count()
        || u.len() != grid.dofs()
        || u.iter().any(|v| !v.is_finite())
    {
        return Err("invalid stress recovery fields".into());
    }
    let d = grid.dimension;
    let nd = grid.edofs();
    let xyz = CORNERS
        .iter()
        .take(grid.corners())
        .map(|p| std::array::from_fn(|a| p[a] as f64 * grid.size_mm[a] / grid.cells[a] as f64))
        .collect::<Vec<_>>();
    let elastic = isotropic(material.young_mpa, material.poisson).map_err(|e| e.to_string())?;
    let mut coefficients = Vec::new();
    for basis in 0..nd {
        let mut vectors = vec![[0.; 3]; grid.corners()];
        vectors[basis / d][basis % d] = 1.;
        let points = if d == 3 {
            Solid::new(ElementKind::Hex8, &xyz, Formulation::Full)
                .and_then(|s| s.stresses(&elastic, &vectors))
        } else {
            Plane::new(
                ElementKind::Quad4,
                &xyz,
                Formulation::Full,
                Theory::PlaneStress {
                    thickness: material.thickness_mm,
                },
            )
            .and_then(|s| {
                s.stresses(
                    &elastic,
                    &vectors.iter().map(|v| [v[0], v[1]]).collect::<Vec<_>>(),
                )
            })
        }
        .map_err(|e| e.to_string())?;
        if coefficients.is_empty() {
            coefficients = vec![vec![0.; nd * 6]; points.len()];
        }
        for (i, point) in points.iter().enumerate() {
            for a in 0..6 {
                coefficients[i][a * nd + basis] = point.stress[a];
            }
        }
    }
    let mut values = vec![0.; grid.cell_count()];
    chunks_mut(&mut values, 256, |block, out| {
        for (j, value) in out.iter_mut().enumerate() {
            let cell = block * 256 + j;
            if !active[cell] {
                continue;
            }
            let nodes = grid.cell_nodes(cell);
            let mut ue = [0.; 24];
            for i in 0..grid.corners() {
                for a in 0..d {
                    ue[i * d + a] = u[nodes[i] * d + a];
                }
            }
            let mut maximum = 0.0_f64;
            for c in &coefficients {
                let mut s = [0.; 6];
                for a in 0..6 {
                    for i in 0..nd {
                        s[a] += c[a * nd + i] * ue[i];
                    }
                }
                let vm = (0.5
                    * ((s[0] - s[1]).powi(2) + (s[1] - s[2]).powi(2) + (s[2] - s[0]).powi(2))
                    + 3. * (s[3].powi(2) + s[4].powi(2) + s[5].powi(2)))
                .max(0.)
                .sqrt();
                maximum = maximum.max(vm);
            }
            *value = maximum as f32;
        }
    });
    if values.iter().any(|v| !v.is_finite()) {
        return Err("non-finite recovered stress".into());
    }
    Ok(values)
}
