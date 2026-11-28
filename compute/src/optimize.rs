use crate::{Boundary, Control, Event, Grid, Material, Operator, Result, Solution, SolveOptions};
use fieldcraft_parallel::chunks_mut;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OptimizeOptions {
    pub iterations: usize,
    pub volume_fraction: f64,
    pub filter_radius: f64,
    pub density_threshold: f64,
    pub density_tolerance: f64,
}
impl Default for OptimizeOptions {
    fn default() -> Self {
        Self {
            iterations: 30,
            volume_fraction: 0.5,
            filter_radius: 1.5,
            density_threshold: 0.35,
            density_tolerance: 0.01,
        }
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct History {
    pub iteration: usize,
    pub compliance: f64,
    pub pcg_iterations: usize,
    pub relative_residual: f64,
    pub volume_fraction: f64,
    pub next_density_change: f64,
}
pub struct Optimized {
    pub solution: Solution,
    pub density: Vec<f64>,
    pub retained: Vec<bool>,
    pub protected: Vec<bool>,
    pub pruned_cells: usize,
    pub history: Vec<History>,
    pub baseline_compliance: f64,
    pub converged: bool,
}

fn filtered(grid: &Grid, active: &[bool], rho: &[f64], raw: &[f64], radius: f64) -> Vec<f64> {
    let r = radius.ceil() as isize;
    let mut offsets = Vec::new();
    for z in if grid.dimension == 3 { -r } else { 0 }..=if grid.dimension == 3 { r } else { 0 } {
        for y in -r..=r {
            for x in -r..=r {
                let distance = ((x * x + y * y + z * z) as f64).sqrt();
                if distance < radius {
                    offsets.push(([x, y, z], radius - distance));
                }
            }
        }
    }
    let mut result = vec![0.; rho.len()];
    chunks_mut(&mut result, 256, |block, out| {
        for (j, v) in out.iter_mut().enumerate() {
            let cell = block * 256 + j;
            if !active[cell] {
                continue;
            }
            let p = grid.cell_xyz(cell);
            let mut sum = 0.;
            let mut weight = 0.;
            for (off, w) in &offsets {
                let q = std::array::from_fn::<_, 3, _>(|a| p[a] as isize + off[a]);
                if (0..3).any(|a| q[a] < 0 || q[a] >= grid.cells[a] as isize) {
                    continue;
                }
                let i = grid.cell(q.map(|x| x as usize));
                if active[i] {
                    sum += w * rho[i] * raw[i];
                    weight += w;
                }
            }
            *v = sum / (rho[cell].max(0.01) * weight);
        }
    });
    result
}
fn update(
    rho: &[f64],
    sensitivity: &[f64],
    active: &[bool],
    protected: &[bool],
    target: f64,
    count: usize,
) -> Vec<f64> {
    let mut low = 0.;
    let mut high = sensitivity.iter().map(|x| -x).fold(1e-30_f64, f64::max) / 1e-6;
    let mut next = rho.to_vec();
    for _ in 0..60 {
        let lambda = (low + high) * 0.5;
        chunks_mut(&mut next, 1024, |block, out| {
            for (j, v) in out.iter_mut().enumerate() {
                let i = block * 1024 + j;
                *v = if !active[i] {
                    0.
                } else if protected[i] {
                    1.
                } else {
                    (rho[i] * (-sensitivity[i].min(-1e-30) / lambda).sqrt())
                        .clamp((rho[i] - 0.15).max(0.001), (rho[i] + 0.15).min(1.))
                };
            }
        });
        let total = next.iter().sum::<f64>();
        if total > target * count as f64 {
            low = lambda;
        } else {
            high = lambda;
        }
        if (high - low) / (high + low).max(1e-30) < 1e-8 {
            break;
        }
    }
    next
}

#[allow(clippy::too_many_arguments)]
pub fn optimize(
    grid: Grid,
    material: Material,
    active: &[bool],
    boundary: Boundary,
    force: &[f64],
    options: OptimizeOptions,
    solver: SolveOptions,
    control: &mut dyn Control,
) -> Result<Optimized> {
    grid.validate()?;
    material.validate()?;
    if active.len() != grid.cell_count()
        || force.len() != grid.dofs()
        || !(1..=200).contains(&options.iterations)
        || !(0.05..=0.95).contains(&options.volume_fraction)
        || !(1.0..=6.0).contains(&options.filter_radius)
        || !(0.05..=0.95).contains(&options.density_threshold)
        || !(0.001..=0.1).contains(&options.density_tolerance)
    {
        return Err("invalid optimization settings".into());
    }
    if boundary.prescribed.iter().any(|x| *x != 0.) {
        return Err(
            "force-driven compliance optimization requires zero-displacement supports".into(),
        );
    }
    let count = active.iter().filter(|a| **a).count();
    if count == 0 {
        return Err("empty analysis domain".into());
    }
    let mut protected = vec![false; grid.cell_count()];
    for cell in 0..grid.cell_count() {
        if active[cell] {
            protected[cell] = grid.cell_nodes(cell).iter().take(grid.corners()).any(|n| {
                boundary.ids[*n] != 0
                    || force[*n * grid.dimension..(*n + 1) * grid.dimension]
                        .iter()
                        .any(|f| *f != 0.)
            });
        }
    }
    let held = protected.iter().filter(|a| **a).count();
    if options.volume_fraction * count as f64 <= held as f64 + 0.001 * (count - held) as f64 {
        return Err(format!(
            "target volume infeasible: {held}/{count} cells protect loads and fixtures"
        ));
    }
    let initial = (options.volume_fraction * count as f64 - held as f64) / (count - held) as f64;
    let mut density = active
        .iter()
        .zip(&protected)
        .map(|(a, p)| {
            if !a {
                0.
            } else if *p {
                1.
            } else {
                initial
            }
        })
        .collect::<Vec<_>>();
    control.event(Event::stage("baseline", 0, 0.))?;
    let mut prepared = crate::PreparedSolver::new(
        Operator::new(
            grid.clone(),
            material,
            active,
            &vec![1.; grid.cell_count()],
            boundary,
            1e-6,
        )?,
        control,
    )?;
    let mut baseline = prepared.solve(force, None, solver, control)?;
    if !baseline.compliance.is_finite() || baseline.compliance <= 0. {
        return Err("applied forces must do positive work on free degrees of freedom".into());
    }
    let baseline_compliance = baseline.compliance;
    let mut warm = std::mem::take(&mut baseline.displacement);
    drop(baseline);
    let mut history = Vec::new();
    let mut converged = false;
    for iteration in 0..=options.iterations {
        let mut scoped = |mut event: Event| {
            event.optimization_iteration = Some(iteration);
            control.event(event)
        };
        prepared.set_density(active, &density, 1e-6, &mut scoped)?;
        let solved = prepared.solve(force, Some(&warm), solver, &mut scoped)?;
        let raw = density
            .iter()
            .zip(&solved.energies)
            .map(|(r, e)| -3. * (1. - 1e-6) * r * r * e)
            .collect::<Vec<_>>();
        let sensitivity = filtered(&grid, active, &density, &raw, options.filter_radius);
        let next = if iteration == options.iterations || converged {
            density.clone()
        } else {
            update(
                &density,
                &sensitivity,
                active,
                &protected,
                options.volume_fraction,
                count,
            )
        };
        let change = density
            .iter()
            .zip(&next)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let fraction = density.iter().sum::<f64>() / count as f64;
        history.push(History {
            iteration,
            compliance: solved.compliance,
            pcg_iterations: solved.iterations,
            relative_residual: solved.relative_residual,
            volume_fraction: fraction,
            next_density_change: change,
        });
        let mut event = Event::stage("density_update", iteration, solved.relative_residual);
        event.compliance = Some(solved.compliance);
        event.volume_fraction = Some(fraction);
        control.event(event)?;
        warm = solved.displacement;
        if iteration == options.iterations || converged {
            break;
        }
        converged = change < options.density_tolerance && iteration >= 4;
        density = next;
    }
    let mut retained = active
        .iter()
        .zip(&density)
        .zip(&protected)
        .map(|((a, r), p)| *a && (*p || *r >= options.density_threshold))
        .collect::<Vec<_>>();
    if retained == active {
        return Err("no cells fall below the removal threshold".into());
    }
    let pruned_cells = crate::support::prune(&grid, &mut retained, prepared.boundary(), force)?;
    control.event(Event::stage("retained_verification", history.len() - 1, 0.))?;
    prepared.set_density(&retained, &vec![1.; grid.cell_count()], 0., control)?;
    let solution=prepared.solve(force,Some(&warm),solver,control)
    .map_err(|e| {
        if matches!(e.as_str(), "cancelled" | "job deadline exceeded") { e }
        else { format!("retained-solid verification failed; lower the cut threshold or increase volume: {e}") }
    })?;
    Ok(Optimized {
        solution,
        density,
        retained,
        protected,
        pruned_cells,
        history,
        baseline_compliance,
        converged,
    })
}
