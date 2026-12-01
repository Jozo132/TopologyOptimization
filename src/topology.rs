//! Force-driven compliance optimization using the unmodified FieldCraft solver.
//! Regular quad/hex design cells retain their labels throughout SIMP iteration.
use crate::*;
#[cfg(test)]
use fieldcraft_model::Elastic;
use fieldcraft_model::{BoundaryCondition, Model};
use fieldcraft_solver::{Limits, StaticResult};
use std::collections::{BTreeMap, BTreeSet};

const MIN_DENSITY: f64 = 0.001;
const MIN_STIFFNESS: f64 = 1e-6;

struct Cell {
    label: u32,
    nodes: Vec<u32>,
    stiffness: Vec<f64>,
    dimensions: usize,
    center: [f64; 3],
    protected: bool,
}

/// Reuse FieldCraft's mesh, kernels and constraint reduction between density updates.
/// Only matrix values change. Full stress recovery is reserved for the final verification.
struct IterationSolver {
    matrix: fieldcraft_solver::sparse::Csr,
    scatter: Vec<Vec<usize>>,
    cell_dofs: Vec<Vec<usize>>,
    reduction: fieldcraft_solver::constraints::Reduction,
    force: Vec<f64>,
    max_factor_entries: usize,
}

impl IterationSolver {
    fn new(base: &Model, cells: &[Cell], limits: &Limits) -> Result<Self, PluginError> {
        use fieldcraft_solver::{
            constraints::{Budget, Reduction, symmetry_rows},
            sparse::NodeGraph,
            system::{Mesh, loads, prescribed},
        };
        let resolved = base.resolve().map_err(|e| invalid("analysis", e))?;
        let mesh =
            Mesh::new(base, &resolved, limits.max_dofs).map_err(|e| invalid("analysis", e))?;
        let step = base
            .step("Static")
            .ok_or_else(|| invalid("analysis", "missing static step"))?;
        let graph = NodeGraph::new(
            mesh.labels.len(),
            mesh.elements.iter().map(|e| e.nodes.as_slice()),
        );
        let order = fieldcraft_solver::ordering::fill_reducing_order(&mesh.xyz, &graph.adjacency);
        let rows = symmetry_rows(base, &resolved, &mesh, step, |d| {
            d < mesh.layout.node_dofs()
        })
        .map_err(|e| invalid("fixture", e))?;
        let mut warnings = Vec::new();
        let reduction = Reduction::new(
            &mesh.layout,
            std::iter::empty(),
            &order,
            &rows,
            |active| prescribed(base, &resolved, &mesh, step, true, active, &mut warnings),
            Budget {
                max_bytes: limits.max_factor_entries.saturating_mul(8),
                pattern_entries: graph.entries(&mesh.layout),
                matrices: 1,
            },
        )
        .map_err(|e| invalid("fixture", e))?;
        if reduction.neq() == 0 {
            return Err(invalid("fixture", "every degree of freedom is prescribed"));
        }
        let force = loads(base, &resolved, &mesh, step, &reduction.active)
            .map_err(|e| invalid("force", e))?;
        let matrix = graph.zero_matrix(&mesh.layout);
        let mut scatter = Vec::with_capacity(cells.len());
        let mut cell_dofs = Vec::with_capacity(cells.len());
        for cell in cells {
            let mut dofs = Vec::new();
            for label in &cell.nodes {
                let slot = mesh
                    .node(*label)
                    .ok_or_else(|| invalid("analysis", "missing element node"))?;
                let range = mesh.layout.range(slot);
                if range.len() != cell.dimensions {
                    return Err(invalid(
                        "analysis",
                        "unsupported element degrees of freedom",
                    ));
                }
                dofs.extend(range);
            }
            let mut entries = Vec::with_capacity(cell.stiffness.len());
            for &row in &dofs {
                for column in &dofs {
                    let offset =
                        matrix.row(row).0.binary_search(column).map_err(|_| {
                            invalid("analysis", "element missing from sparse pattern")
                        })?;
                    let start = matrix
                        .ptr
                        .get(row)
                        .ok_or_else(|| invalid("analysis", "invalid sparse row"))?;
                    entries.push(start + offset);
                }
            }
            scatter.push(entries);
            cell_dofs.push(dofs);
        }
        Ok(Self {
            matrix,
            scatter,
            cell_dofs,
            reduction,
            force,
            max_factor_entries: limits.max_factor_entries,
        })
    }

    fn solve(&mut self, cells: &[Cell], density: &[f64]) -> Result<(f64, Vec<f64>), PluginError> {
        if cancelled() {
            return Err(PluginError::Cancelled);
        }
        if cells.len() != density.len() || cells.len() != self.scatter.len() {
            return Err(invalid("analysis", "density and assembly sizes differ"));
        }
        self.matrix.val.fill(0.);
        for ((cell, entries), rho) in cells.iter().zip(&self.scatter).zip(density) {
            let scale = factor(*rho);
            for (index, stiffness) in entries.iter().zip(&cell.stiffness) {
                let value = self
                    .matrix
                    .val
                    .get_mut(*index)
                    .ok_or_else(|| invalid("analysis", "invalid assembly index"))?;
                *value += scale * stiffness;
            }
        }
        let [reduced] = self
            .reduction
            .reduce([&self.matrix])
            .map_err(|e| invalid("solver", e))?;
        let upper = fieldcraft_solver::cholesky::UpperColumns::from_symmetric(&reduced);
        let factor = fieldcraft_solver::cholesky::Factor::new(&upper, self.max_factor_entries)
            .map_err(|e| invalid("solver", format!("FieldCraft factorization: {e:?}")))?;
        let mut q = self.reduction.rhs(&self.force, &self.matrix);
        factor.solve(&mut q).map_err(|e| invalid("solver", e))?;
        let u = self.reduction.expand(&q, true);
        if u.iter().any(|v| !v.is_finite()) {
            return Err(invalid("solver", "non-finite displacement"));
        }
        let compliance = u.iter().zip(&self.force).map(|(u, f)| u * f).sum::<f64>() * 1000.;
        let mut energies = Vec::with_capacity(cells.len());
        for (cell, dofs) in cells.iter().zip(&self.cell_dofs) {
            let values = dofs
                .iter()
                .map(|d| {
                    u.get(*d)
                        .copied()
                        .ok_or_else(|| invalid("solver", "missing displacement"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let energy = cell
                .stiffness
                .chunks_exact(values.len())
                .enumerate()
                .map(|(i, row)| {
                    values[i] * row.iter().zip(&values).map(|(k, u)| k * u).sum::<f64>()
                })
                .sum::<f64>();
            if !energy.is_finite() || energy < -1e-10 {
                return Err(invalid("solver", "invalid element strain energy"));
            }
            energies.push(energy.max(0.));
        }
        if cancelled() {
            return Err(PluginError::Cancelled);
        }
        Ok((compliance, energies))
    }
}

pub(crate) struct Optimized {
    pub model: Model,
    pub result: StaticResult,
    pub summary: Value,
}

pub(crate) fn enabled(params: &Value) -> Result<bool, PluginError> {
    match params
        .get("analysis_mode")
        .and_then(Value::as_str)
        .unwrap_or("analyze")
    {
        "analyze" => Ok(false),
        "optimize" => Ok(true),
        _ => Err(invalid("analysis_mode", "choose analyze or optimize")),
    }
}

fn factor(density: f64) -> f64 {
    MIN_STIFFNESS + (1. - MIN_STIFFNESS) * density.powi(3)
}

fn compliance(result: &StaticResult, force: &BTreeMap<u32, [f64; 3]>) -> f64 {
    result
        .nodes
        .iter()
        .zip(&result.displacement)
        .map(|(label, u)| force.get(label).map_or(0., |f| dot3(*f, *u)))
        .sum::<f64>()
        * 1000.
}

fn solve(model: &Model, limits: &Limits) -> Result<StaticResult, PluginError> {
    if cancelled() {
        return Err(PluginError::Cancelled);
    }
    let result = fieldcraft_solver::solve_static(model, Some("Static"), limits)
        .map_err(|e| invalid("solver", e))?;
    if cancelled() {
        return Err(PluginError::Cancelled);
    }
    Ok(result)
}

fn cells(base: &Model, limits: &Limits) -> Result<(Vec<Cell>, [f64; 3]), PluginError> {
    let resolved = base.resolve().map_err(|e| invalid("analysis", e))?;
    let mesh = fieldcraft_solver::system::Mesh::new(base, &resolved, limits.max_dofs)
        .map_err(|e| invalid("analysis", e))?;
    // Internal decks use explicit node sets only for supports and applied forces.
    let protected = base
        .sets()
        .values()
        .flat_map(|s| s.nodes.iter().copied())
        .collect::<BTreeSet<_>>();
    let mut result = Vec::new();
    let mut spacing = [0.0_f64; 3];
    for e in &mesh.elements {
        let stiffness = e
            .kernel()
            .map_err(|e| invalid("analysis", e))?
            .stiffness(&e.d)
            .map_err(|e| invalid("analysis", e))?
            .data;
        let nodes = e
            .nodes
            .iter()
            .map(|i| {
                mesh.labels
                    .get(*i)
                    .copied()
                    .ok_or_else(|| invalid("analysis", "missing element node"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let dimensions = if e.theory.is_some() { 2 } else { 3 };
        let dofs = dimensions * nodes.len();
        if stiffness.len() != dofs * dofs {
            return Err(invalid("analysis", "unsupported element stiffness"));
        }
        let center =
            std::array::from_fn(|a| e.xyz.iter().map(|p| p[a]).sum::<f64>() / e.xyz.len() as f64);
        for (a, size) in spacing.iter_mut().enumerate() {
            let low = e.xyz.iter().map(|p| p[a]).fold(f64::INFINITY, f64::min);
            let high = e.xyz.iter().map(|p| p[a]).fold(f64::NEG_INFINITY, f64::max);
            *size = size.max(high - low);
        }
        result.push(Cell {
            label: e.label,
            protected: nodes.iter().any(|n| protected.contains(n)),
            nodes,
            stiffness,
            dimensions,
            center,
        });
    }
    Ok((result, spacing))
}

fn neighbors(cells: &[Cell], spacing: [f64; 3], radius: f64) -> Vec<Vec<(usize, f64)>> {
    let origin = cells.first().map_or([0.; 3], |c| c.center);
    let bin = |c: &Cell| -> [i64; 3] {
        std::array::from_fn(|axis| {
            if spacing[axis] > 0. {
                ((c.center[axis] - origin[axis]) / (spacing[axis] * radius)).floor() as i64
            } else {
                0
            }
        })
    };
    let mut bins: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    for (index, cell) in cells.iter().enumerate() {
        bins.entry(bin(cell)).or_default().push(index);
    }
    cells
        .iter()
        .map(|a| {
            let center = bin(a);
            let mut list = Vec::new();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if spacing[2] == 0. && dz != 0 {
                            continue;
                        }
                        let Some(x) = center[0].checked_add(dx) else {
                            continue;
                        };
                        let Some(y) = center[1].checked_add(dy) else {
                            continue;
                        };
                        let Some(z) = center[2].checked_add(dz) else {
                            continue;
                        };
                        if let Some(indices) = bins.get(&[x, y, z]) {
                            for &index in indices {
                                let b = &cells[index];
                                let distance = (0..3)
                                    .map(|axis| {
                                        if spacing[axis] > 0. {
                                            ((a.center[axis] - b.center[axis]) / spacing[axis])
                                                .powi(2)
                                        } else {
                                            0.
                                        }
                                    })
                                    .sum::<f64>()
                                    .sqrt();
                                let weight = radius - distance;
                                if weight > 0. {
                                    list.push((index, weight));
                                }
                            }
                        }
                    }
                }
            }
            // Keep summation order identical to the exhaustive filter for reproducibility.
            list.sort_unstable_by_key(|(index, _)| *index);
            list
        })
        .collect()
}

#[cfg(test)]
fn energies(cells: &[Cell], result: &StaticResult) -> Result<Vec<f64>, PluginError> {
    let motion = result
        .nodes
        .iter()
        .copied()
        .zip(result.displacement.iter().copied())
        .collect::<BTreeMap<_, _>>();
    cells
        .iter()
        .map(|cell| {
            let mut u = Vec::new();
            for label in &cell.nodes {
                let v = motion
                    .get(label)
                    .ok_or_else(|| invalid("solver", "missing optimized node motion"))?;
                u.extend_from_slice(&v[..cell.dimensions]);
            }
            let mut energy = 0.;
            for (i, row) in cell.stiffness.chunks_exact(u.len()).enumerate() {
                energy += u[i] * row.iter().zip(&u).map(|(k, v)| k * v).sum::<f64>();
            }
            if !energy.is_finite() || energy < -1e-10 {
                return Err(invalid("solver", "invalid element strain energy"));
            }
            Ok(energy.max(0.))
        })
        .collect()
}

fn filter(density: &[f64], raw: &[f64], neighbors: &[Vec<(usize, f64)>]) -> Vec<f64> {
    neighbors
        .iter()
        .enumerate()
        .map(|(i, list)| {
            let sum = list
                .iter()
                .map(|(j, w)| w * density[*j] * raw[*j])
                .sum::<f64>();
            sum / (density[i].max(0.01) * list.iter().map(|(_, w)| w).sum::<f64>())
        })
        .collect()
}

fn update(
    density: &[f64],
    sensitivity: &[f64],
    protected: &[bool],
    volumes: &[f64],
    target: f64,
) -> Vec<f64> {
    let total = volumes.iter().sum::<f64>();
    let mut low = 0.;
    let mut high = sensitivity
        .iter()
        .zip(volumes)
        .map(|(s, v)| -s / v)
        .fold(1e-30_f64, f64::max)
        / MIN_DENSITY.powi(2);
    let mut next = density.to_vec();
    for _ in 0..80 {
        let multiplier = (low + high) * 0.5;
        for (i, value) in next.iter_mut().enumerate() {
            *value = if protected[i] {
                1.
            } else {
                (density[i] * (-sensitivity[i].min(-1e-30) / (multiplier * volumes[i])).sqrt())
                    .clamp(
                        (density[i] - 0.15).max(MIN_DENSITY),
                        (density[i] + 0.15).min(1.),
                    )
            };
        }
        if next.iter().zip(volumes).map(|(r, v)| r * v).sum::<f64>() > target * total {
            low = multiplier;
        } else {
            high = multiplier;
        }
    }
    next
}

pub(crate) fn run(
    params: &Value,
    base: &Model,
    force: &BTreeMap<u32, [f64; 3]>,
    limits: &Limits,
) -> Result<Optimized, PluginError> {
    let target = number(params, "volume_fraction", 0.5)?;
    let iterations = integer(params, "iterations", 20)?;
    let radius = number(params, "filter_radius_elements", 1.5)?;
    let threshold = number(params, "density_threshold", 0.35)?;
    let tolerance = number(params, "convergence_tolerance", 0.01)?;
    if !(0.1..=0.9).contains(&target)
        || !(1..=50).contains(&iterations)
        || !(1.0..=4.0).contains(&radius)
        || !(0.05..=0.95).contains(&threshold)
        || !(0.001..=0.1).contains(&tolerance)
    {
        return Err(invalid(
            "optimization",
            "optimization parameters are outside supported ranges",
        ));
    }
    if base.boundary_conditions().values().any(|bc| matches!(bc, BoundaryCondition::Displacement{values,..} if values.iter().flatten().any(|v| *v != 0.))) {
        return Err(invalid("fixture", "compliance optimization requires zero-displacement fixtures; prescribed motion is supported in analysis mode"));
    }
    if !force.values().any(|f| dot3(*f, *f) > 0.) {
        return Err(invalid(
            "force",
            "optimization requires a nonzero applied force",
        ));
    }
    let count = base.elements().len();
    let solid = base.elements().values().any(|e| {
        matches!(
            e.kind,
            fieldcraft_model::ElementKind::Hex8
                | fieldcraft_model::ElementKind::Tet4
                | fieldcraft_model::ElementKind::Tet10
        )
    });
    let max_cells = 65_536;
    let max_work = if solid { 2_000_000 } else { 200_000 };
    if count == 0 || count > max_cells || count.saturating_mul(iterations) > max_work {
        return Err(invalid(
            "elements_x",
            format!(
                "iterative FEA is limited to {max_cells} cells and {max_work} cell-iterations; reduce the mesh or iterations"
            ),
        ));
    }
    let (cells, mut spacing) = cells(base, limits)?;
    let protected = cells.iter().map(|c| c.protected).collect::<Vec<_>>();
    let held = protected.iter().filter(|p| **p).count();
    let volumes = base
        .elements()
        .values()
        .map(|element| {
            let xyz = element
                .nodes
                .iter()
                .map(|node| {
                    base.nodes()
                        .get(node)
                        .map(|n| n.xyz)
                        .ok_or_else(|| invalid("mesh", "missing node"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            fieldcraft_mesh::quality::element_quality(element.kind, &xyz)
                .map(|q| q.size)
                .map_err(|e| invalid("mesh", e))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if volumes.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err(invalid("mesh", "elements must have positive measure"));
    }
    let total_volume = volumes.iter().sum::<f64>();
    if base.elements().values().any(|e| {
        matches!(
            e.kind,
            fieldcraft_model::ElementKind::Tet4 | fieldcraft_model::ElementKind::Tet10
        )
    }) {
        let characteristic = (6.0 * total_volume / count as f64).cbrt();
        spacing = [characteristic; 3];
    }

    let held_volume = volumes
        .iter()
        .zip(&protected)
        .filter(|(_, held)| **held)
        .map(|(v, _)| v)
        .sum::<f64>();
    let density_fraction = |density: &[f64]| {
        density
            .iter()
            .zip(&volumes)
            .map(|(r, v)| r * v)
            .sum::<f64>()
            / total_volume
    };

    if target * total_volume <= held_volume + MIN_DENSITY * (total_volume - held_volume) {
        return Err(invalid(
            "volume_fraction",
            format!(
                "{} of {} cells touch loads or fixtures and must stay solid; increase the target volume or refine/localize the selected regions",
                held, count
            ),
        ));
    }
    let free_density = (target * total_volume - held_volume) / (total_volume - held_volume);
    let mut density = protected
        .iter()
        .map(|p| if *p { 1. } else { free_density })
        .collect::<Vec<_>>();
    let neighbors = neighbors(&cells, spacing, radius);
    report_progress(0.4, "FieldCraft: solving the original full-material design");
    let baseline = solve(base, limits)?;
    let baseline_compliance = compliance(&baseline, force);
    if !baseline_compliance.is_finite() || baseline_compliance <= 1e-20 {
        return Err(invalid(
            "force",
            "optimization requires forces doing positive work on free degrees of freedom",
        ));
    }
    let mut iteration_solver = IterationSolver::new(base, &cells, limits)?;
    let mut history = Vec::new();
    let mut converged = false;
    let mut final_density_compliance = 0.;
    // The last pass evaluates the final updated densities, so metrics never lag one step.
    for iteration in 0..=iterations {
        report_progress(
            0.45 + 0.4 * iteration as f32 / iterations as f32,
            &format!(
                "FieldCraft topology: FEA solve {}/{}",
                iteration + 1,
                iterations + 1
            ),
        );
        let (compliance, energy) = iteration_solver.solve(&cells, &density)?;
        final_density_compliance = compliance;
        let raw = energy
            .iter()
            .zip(&density)
            .map(|(e, r)| -3. * (1. - MIN_STIFFNESS) * r.powi(2) * e)
            .collect::<Vec<_>>();
        let sensitivity = filter(&density, &raw, &neighbors);
        let next = if iteration == iterations || converged {
            density.clone()
        } else {
            update(&density, &sensitivity, &protected, &volumes, target)
        };
        let change = density
            .iter()
            .zip(&next)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        history.push(json!({"solve":iteration+1,"compliance_n_mm":final_density_compliance,"density_fraction":density_fraction(&density),"next_max_density_change":change}));
        if iteration == iterations || converged {
            break;
        }
        converged = change < tolerance && iteration >= 4;
        density = next;
    }
    drop(iteration_solver);
    drop(neighbors);
    report_progress(0.9, "FieldCraft: verifying the retained solid mesh");
    let mut cutoff = threshold;
    let mut verified = None;
    for _ in 0..4 {
        let removed = cells
            .iter()
            .zip(&density)
            .filter_map(|(cell, value)| (!cell.protected && *value < cutoff).then_some(cell.label))
            .collect::<BTreeSet<_>>();
        if removed.is_empty() {
            break;
        }
        let mut retained = base.clone();
        for label in &removed {
            retained
                .remove_element(*label)
                .map_err(|e| invalid("optimization", e))?;
        }
        for (name, set) in base.sets() {
            let mut set = set.clone();
            set.elements.retain(|element| !removed.contains(element));
            retained
                .replace_set(name, set)
                .map_err(|e| invalid("optimization", e))?;
        }
        let used = retained
            .elements()
            .values()
            .flat_map(|e| e.nodes.iter().copied())
            .collect::<BTreeSet<_>>();
        for label in base.nodes().keys().filter(|node| !used.contains(node)) {
            retained
                .remove_node(*label)
                .map_err(|e| invalid("optimization", e))?;
        }
        match solve(&retained, limits) {
            Ok(result) => {
                verified = Some((retained, removed, result));
                break;
            }
            Err(PluginError::Cancelled) => return Err(PluginError::Cancelled),
            Err(PluginError::InvalidInput(failure))
                if failure.field == "solver" && failure.reason.contains("singular") =>
            {
                cutoff *= 0.7
            }
            Err(error) => return Err(error),
        }
    }
    let (retained, removed, result) = verified.ok_or_else(|| invalid("density_threshold", "Could not produce a stable retained mesh. Increase the retained volume or adjust the fixture and load regions."))?;
    let summary = json!({"method":"SIMP compliance / FieldCraft finite elements","penalty":3,"minimum_stiffness_ratio":MIN_STIFFNESS,
        "target_volume_fraction":target,"optimized_density_fraction":density_fraction(&density),
        "retained_cell_fraction":(count-removed.len()) as f64/count as f64,"protected_cells":held,"removed_cells":removed.len(),
        "original_cells":count,"retained_cells":count-removed.len(),"density_threshold":cutoff,"requested_density_threshold":threshold,
        "converged":converged,"stop_reason":if converged {"density_change"} else {"iteration_limit"},
        "iterations":history.len()-1,"fea_solves":history.len()+2,"baseline_compliance_n_mm":baseline_compliance,
        "density_model_compliance_n_mm":final_density_compliance,"verified_solid_compliance_n_mm":compliance(&result, force),
        "verification":"full-material retained cells; removed cells absent; same nodal loads and fixtures",
        "output":"analysis mesh; original CAD body preserved","history":history,
        "cells":cells.iter().zip(&density).map(|(c,r)| json!({"element":c.label,"density":r,"protected":c.protected,"removed":removed.contains(&c.label)})).collect::<Vec<_>>()});
    Ok(Optimized {
        model: retained,
        result,
        summary,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn cached_fieldcraft_solves_match_full_solves_with_inclined_rollers() -> Result<(), PluginError>
    {
        for solid in [false, true] {
            for inclined in [false, true] {
                let (mut base, force) = cantilever(solid)?;
                if inclined {
                    base.add_boundary_condition(
                        "Roller",
                        BoundaryCondition::Symmetry {
                            target: fieldcraft_model::Target::Set("Loaded".into()),
                            plane: fieldcraft_model::Symmetry::Normal(if solid {
                                [0.6, 0., 0.8]
                            } else {
                                [0.6, 0.8, 0.]
                            }),
                        },
                    )
                    .map_err(|e| invalid("test", e))?;
                    let mut step = base.step("Static").unwrap().clone();
                    step.boundary_conditions.insert("Roller".into());
                    base.replace_step(step).map_err(|e| invalid("test", e))?;
                }
                let (cells, _) = cells(&base, &limits())?;
                let mut prepared = IterationSolver::new(&base, &cells, &limits())?;
                let section = base.sections().values().next().unwrap().clone();
                let material = base.material(&section.material).unwrap().clone();
                let mut reference = base.clone();
                for name in base.sections().keys() {
                    reference
                        .remove_section(name)
                        .map_err(|e| invalid("test", e))?;
                }
                let rho = cells
                    .iter()
                    .enumerate()
                    .map(|(i, _)| 0.2 + 0.07 * (i % 11) as f64)
                    .collect::<Vec<_>>();
                for (cell, r) in cells.iter().zip(&rho) {
                    let name = format!("Test{}", cell.label);
                    let mut m = material.clone();
                    m.elastic = Some(Elastic::Isotropic {
                        young: 70000e6 * factor(*r),
                        poisson: 0.3,
                    });
                    reference
                        .add_set(
                            &name,
                            fieldcraft_model::Set {
                                elements: vec![cell.label],
                                ..Default::default()
                            },
                        )
                        .map_err(|e| invalid("test", e))?;
                    reference
                        .add_material(&name, m)
                        .map_err(|e| invalid("test", e))?;
                    let mut section = section.clone();
                    section.set = name.clone();
                    section.material = name.clone();
                    reference
                        .add_section(&name, section)
                        .map_err(|e| invalid("test", e))?;
                }
                let full = solve(&reference, &limits())?;
                let (actual, energy) = prepared.solve(&cells, &rho)?;
                let expected = compliance(&full, &force);
                assert!((actual - expected).abs() / expected.abs() < 1e-8);
                let reference_energy = energies(&cells, &full)?;
                let scale = reference_energy.iter().copied().fold(0.0_f64, f64::max);
                assert!(
                    energy
                        .iter()
                        .zip(reference_energy)
                        .all(|(a, b)| (a - b).abs() < scale * 1e-8)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn local_filter_matches_exhaustive_filter_on_anisotropic_cells_and_holes() {
        for solid in [false, true] {
            let spacing = [0.1, 3., if solid { 0.2 } else { 0. }];
            let mut cells = Vec::new();
            for z in 0..if solid { 3 } else { 1 } {
                for y in 0..9 {
                    for x in 0..11 {
                        if (x + 3 * y + z) % 7 == 0 {
                            continue;
                        }
                        cells.push(Cell {
                            label: cells.len() as u32,
                            nodes: Vec::new(),
                            stiffness: Vec::new(),
                            dimensions: if solid { 3 } else { 2 },
                            protected: false,
                            center: [
                                1e8 + x as f64 * spacing[0],
                                -8e6 + y as f64 * spacing[1],
                                z as f64 * spacing[2],
                            ],
                        });
                    }
                }
            }
            for radius in [1., 1.5, 4.] {
                let actual = neighbors(&cells, spacing, radius);
                for (cell, list) in cells.iter().zip(actual) {
                    let expected = cells
                        .iter()
                        .enumerate()
                        .filter_map(|(i, b)| {
                            let distance = (0..3)
                                .map(|a| {
                                    if spacing[a] > 0. {
                                        ((cell.center[a] - b.center[a]) / spacing[a]).powi(2)
                                    } else {
                                        0.
                                    }
                                })
                                .sum::<f64>()
                                .sqrt();
                            (radius > distance).then_some((i, radius - distance))
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(list, expected);
                }
            }
        }
    }
    fn cantilever(solid: bool) -> Result<(Model, BTreeMap<u32, [f64; 3]>), PluginError> {
        use std::fmt::Write;
        let (nx, ny, nz) = if solid { (6, 4, 4) } else { (16, 8, 0) };
        let node = |x, y, z| 1 + x + (nx + 1) * (y + (ny + 1) * z);
        let mut deck = String::from("*NODE\n");
        for z in 0..=nz {
            for y in 0..=ny {
                for x in 0..=nx {
                    writeln!(deck, "{},{x},{y},{z}", node(x, y, z))
                        .map_err(|e| invalid("test", e))?;
                }
            }
        }
        writeln!(
            deck,
            "*ELEMENT,TYPE={},ELSET=Domain",
            if solid { "C3D8" } else { "CPS4" }
        )
        .map_err(|e| invalid("test", e))?;
        let mut id = 1;
        for z in 0..nz.max(1) {
            for y in 0..ny {
                for x in 0..nx {
                    let mut nodes = vec![
                        node(x, y, z),
                        node(x + 1, y, z),
                        node(x + 1, y + 1, z),
                        node(x, y + 1, z),
                    ];
                    if solid {
                        nodes.extend([
                            node(x, y, z + 1),
                            node(x + 1, y, z + 1),
                            node(x + 1, y + 1, z + 1),
                            node(x, y + 1, z + 1),
                        ]);
                    }
                    writeln!(
                        deck,
                        "{id},{}",
                        nodes
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(",")
                    )
                    .map_err(|e| invalid("test", e))?;
                    id += 1;
                }
            }
        }
        deck.push_str("*NSET,NSET=Fixed\n");
        for z in 0..=nz {
            for y in 0..=ny {
                writeln!(deck, "{}", node(0, y, z)).map_err(|e| invalid("test", e))?;
            }
        }
        let loaded = node(nx, ny / 2, nz / 2) as u32;
        writeln!(deck,"*NSET,NSET=Loaded\n{loaded}\n*MATERIAL,NAME=Material\n*ELASTIC\n70000,0.3\n*SOLID SECTION,ELSET=Domain,MATERIAL=Material\n1").map_err(|e| invalid("test",e))?;
        let mut model = fieldcraft_decks::abaqus::read::read_in(
            &deck,
            fieldcraft_model::units::Preset::MmTonneS,
        )
        .map_err(|e| invalid("test", e))?
        .model;
        model
            .add_boundary_condition(
                "Clamp",
                BoundaryCondition::Fixed {
                    target: fieldcraft_model::Target::Set("Fixed".into()),
                },
            )
            .map_err(|e| invalid("test", e))?;
        let force = if solid {
            [0., 0., -100.]
        } else {
            [0., -100., 0.]
        };
        model.add_load("Force",serde_json::from_value(json!({"type":"force","target":{"set":"Loaded"},"vector":force,"distribution":"total"})).map_err(|e| invalid("test",e))?).map_err(|e| invalid("test",e))?;
        let mut step =
            fieldcraft_model::Step::new("Static", fieldcraft_model::Procedure::Static {});
        step.boundary_conditions.insert("Clamp".into());
        step.loads.insert("Force".into());
        model.add_step(step, None).map_err(|e| invalid("test", e))?;
        Ok((model, BTreeMap::from([(loaded, force)])))
    }
    fn limits() -> Limits {
        Limits {
            max_dofs: 18000,
            max_factor_entries: 1_000_000,
            max_lanczos_vectors: 1,
            max_newton_iterations: 1,
        }
    }

    #[test]
    fn fieldcraft_2d_and_3d_optimization_remove_cells_and_verify_force_balance()
    -> Result<(), PluginError> {
        for solid in [false, true] {
            let (model, force) = cantilever(solid)?;
            let optimized = run(
                &json!({"iterations":15,"volume_fraction":0.6,"density_threshold":0.25}),
                &model,
                &force,
                &limits(),
            )?;
            let summary = &optimized.summary;
            assert!(optimized.model.elements().len() < model.elements().len());
            assert!((summary["optimized_density_fraction"].as_f64().unwrap() - 0.6).abs() < 1e-6);
            let history = summary["history"].as_array().unwrap();
            assert!(
                summary["density_model_compliance_n_mm"].as_f64().unwrap()
                    < history[0]["compliance_n_mm"].as_f64().unwrap()
            );
            assert!(
                summary["cells"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|c| c["protected"] != true || c["removed"] == false)
            );
            for (f, r) in optimized
                .result
                .applied_total
                .iter()
                .zip(optimized.result.reaction_total)
            {
                assert!((f + r).abs() < 1e-5);
            }
            assert!(
                optimized
                    .result
                    .displacement
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite())
            );
        }
        Ok(())
    }

    #[test]
    fn simp_sensitivity_matches_fieldcraft_finite_difference() -> Result<(), PluginError> {
        let (base, force) = cantilever(false)?;
        let (cells, _) = cells(&base, &limits())?;
        let mut soft = base.clone();
        let material = base.material("Material").unwrap().clone();
        let rho = 0.6;
        let epsilon = 1e-5;
        let mut values = Vec::new();
        let mut energy = 0.;
        for r in [rho, rho + epsilon] {
            let mut m = material.clone();
            m.elastic = Some(Elastic::Isotropic {
                young: 70000e6 * factor(r),
                poisson: 0.3,
            });
            soft.replace_material("Material", m)
                .map_err(|e| invalid("test", e))?;
            let result = solve(&soft, &limits())?;
            values.push(compliance(&result, &force));
            if r == rho {
                energy = energies(&cells, &result)?.iter().sum::<f64>();
            }
        }
        let analytic = -3. * (1. - MIN_STIFFNESS) * rho.powi(2) * energy * 1000.;
        let numerical = (values[1] - values[0]) / epsilon;
        assert!((analytic - numerical).abs() / analytic.abs() < 0.0001);
        assert!((energy * factor(rho) * 1000. - values[0]).abs() / values[0] < 1e-8);
        Ok(())
    }

    #[test]
    fn infeasible_targets_prescribed_motion_and_work_budgets_are_refused() -> Result<(), PluginError>
    {
        let (mut model, force) = cantilever(true)?;
        assert!(
            matches!(run(&json!({"volume_fraction":0.1}), &model, &force, &limits()), Err(PluginError::InvalidInput(FieldFailure { field, .. })) if field == "volume_fraction")
        );
        assert!(run(&json!({"iterations":51}), &model, &force, &limits()).is_err());
        let mut values = [None; 6];
        values[0] = Some(0.001);
        model
            .replace_boundary_condition(
                "Clamp",
                BoundaryCondition::Displacement {
                    target: fieldcraft_model::Target::Set("Fixed".into()),
                    values,
                },
            )
            .map_err(|e| invalid("test", e))?;
        assert!(run(&json!({}), &model, &force, &limits()).is_err());
        Ok(())
    }
    #[test]
    fn density_update_honors_global_volume_and_protected_cells() {
        let density = vec![1., 0.5, 0.5, 0.5, 0.5];
        let next = update(
            &density,
            &[-1., -5., -2., -1., -0.1],
            &[true, false, false, false, false],
            &[1.; 5],
            0.6,
        );
        let graded = update(&[0.5, 0.5], &[-2., -1.], &[false, false], &[2., 1.], 0.5);
        assert!((graded[0] * 2. + graded[1] - 1.5).abs() < 1e-8);
        assert_eq!(next[0], 1.);
        assert!((next.iter().sum::<f64>() - 3.).abs() < 1e-8);
        assert!(next[1] > next[4]);
        assert!(
            next.iter()
                .zip(density)
                .all(|(a, b)| (a - b).abs() <= 0.15000001)
        );
    }
}
