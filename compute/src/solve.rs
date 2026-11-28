use crate::multigrid::Multigrid;
use crate::{Operator, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize)]
pub struct Event {
    pub optimization_iteration: Option<usize>,
    pub compliance: Option<f64>,
    pub volume_fraction: Option<f64>,
    pub stage: String,
    pub iteration: usize,
    pub relative_residual: f64,
}
impl Event {
    pub fn stage(stage: &str, iteration: usize, relative_residual: f64) -> Self {
        Self {
            optimization_iteration: None,
            compliance: None,
            volume_fraction: None,
            stage: stage.into(),
            iteration,
            relative_residual,
        }
    }
}
pub trait Control {
    fn event(&mut self, event: Event) -> Result<()>;
}
impl<F: FnMut(Event) -> Result<()>> Control for F {
    fn event(&mut self, event: Event) -> Result<()> {
        self(event)
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolveOptions {
    pub relative_tolerance: f64,
    pub max_iterations: usize,
}
impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            relative_tolerance: 1e-7,
            max_iterations: 300,
        }
    }
}
pub struct Solution {
    pub compute_device: String,
    pub displacement: Vec<f64>,
    pub iterations: usize,
    pub relative_residual: f64,
    pub compliance: f64,
    pub reaction: Vec<f64>,
    pub energies: Vec<f64>,
    pub levels: usize,
}
pub(crate) fn dot(x: &[f64], y: &[f64]) -> f64 {
    if x.len() < 16384 {
        crate::dot4(x, y)
    } else {
        fieldcraft_parallel::map_grained(x.len().div_ceil(4096), 8, |i| {
            let start = i * 4096;
            let end = (start + 4096).min(x.len());
            crate::dot4(&x[start..end], &y[start..end])
        })
        .iter()
        .sum()
    }
}

pub struct PreparedSolver {
    mg: Multigrid,
    original_ids: Vec<u16>,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    gpu: Option<crate::gpu::Gpu>,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    gpu_note: Option<String>,
}
impl PreparedSolver {
    pub fn new(operator: Operator, control: &mut dyn Control) -> Result<Self> {
        let original_ids = operator.boundary.ids.clone();
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        let mut gpu_note = None;
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        let gpu = if crate::gpu::policy() == 2
            || (crate::gpu::policy() == 1 && operator.grid.dofs() >= 50000)
        {
            match crate::gpu::Gpu::new() {
                Ok(gpu) => Some(gpu),
                Err(error) if crate::gpu::policy() == 2 => return Err(error),
                Err(error) => {
                    gpu_note = Some(error);
                    control.event(Event::stage("gpu_unavailable_cpu_fallback", 0, 0.))?;
                    None
                }
            }
        } else {
            None
        };
        Ok(Self {
            mg: Multigrid::new(operator, control)?,
            original_ids,
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            gpu,
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            gpu_note,
        })
    }
    pub fn boundary(&self) -> &crate::Boundary {
        &self.mg.levels[0].boundary
    }
    pub fn set_density(
        &mut self,
        active: &[bool],
        density: &[f64],
        minimum: f64,
        control: &mut dyn Control,
    ) -> Result<()> {
        self.mg.levels[0]
            .boundary
            .ids
            .copy_from_slice(&self.original_ids);
        if minimum == 0. {
            crate::support::validate(&self.mg.levels[0].grid, active, &self.mg.levels[0].boundary)?;
        }
        self.mg.update(active, density, minimum, control)
    }
    pub fn solve(
        &mut self,
        force: &[f64],
        warm: Option<&[f64]>,
        options: SolveOptions,
        control: &mut dyn Control,
    ) -> Result<Solution> {
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        if let Some(gpu) = &self.gpu {
            match gpu.solve(&self.mg.levels, force, warm, options, control) {
                Ok((u, iterations)) => {
                    let mut result =
                        solve_prepared(&mut self.mg, force, Some(&u), options, control)?;
                    result.iterations += iterations;
                    result.compute_device = format!("GPU: {}", gpu.name);
                    return Ok(result);
                }
                Err(error)
                    if crate::gpu::policy() == 2
                        || error == "cancelled"
                        || error == "job deadline exceeded" =>
                {
                    return Err(error);
                }
                Err(error) => {
                    self.gpu_note = Some(error);
                    self.gpu = None;
                    control.event(Event::stage("gpu_solve_failed_cpu_fallback", 0, 0.))?;
                }
            }
        }
        #[allow(unused_mut)]
        let mut result = solve_prepared(&mut self.mg, force, warm, options, control)?;
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        if let Some(reason) = &self.gpu_note {
            result.compute_device = format!("CPU (GPU fallback: {reason})");
        }
        Ok(result)
    }
}
pub fn solve(
    operator: Operator,
    force: &[f64],
    warm: Option<&[f64]>,
    options: SolveOptions,
    control: &mut dyn Control,
) -> Result<Solution> {
    PreparedSolver::new(operator, control)?.solve(force, warm, options, control)
}
fn solve_prepared(
    mg: &mut Multigrid,
    force: &[f64],
    warm: Option<&[f64]>,
    options: SolveOptions,
    control: &mut dyn Control,
) -> Result<Solution> {
    let operator = &mg.levels[0];
    if force.len() != operator.grid.dofs()
        || force.iter().any(|v| !v.is_finite())
        || !(1e-10..=0.1).contains(&options.relative_tolerance)
        || !(1..=2000).contains(&options.max_iterations)
    {
        return Err("invalid solve input or convergence limits".into());
    }
    let n = force.len();
    let d = operator.grid.dimension;
    let mut prescribed_force = vec![0.; n];
    if operator.boundary.prescribed.iter().any(|x| *x != 0.) {
        operator.apply_raw(&operator.boundary.prescribed, &mut prescribed_force)?;
    }
    let mut rhs = force
        .iter()
        .zip(&prescribed_force)
        .map(|(f, p)| f - p)
        .collect::<Vec<_>>();
    operator.boundary.project(d, &mut rhs);
    let rhs_norm = dot(&rhs, &rhs).sqrt();
    if rhs_norm < 1e-30 {
        let u = operator.boundary.prescribed.clone();
        let mut reaction = vec![0.; n];
        operator.apply_raw(&u, &mut reaction)?;
        for (node, r) in reaction.chunks_exact_mut(d).enumerate() {
            let raw = std::array::from_fn(|a| {
                if a < d {
                    r[a] - force[node * d + a]
                } else {
                    0.
                }
            });
            let free = crate::operator::mv(operator.boundary.p(node), raw);
            for a in 0..d {
                r[a] = raw[a] - free[a];
            }
        }
        control.event(Event::stage("verified_residual", 0, 0.))?;
        let energies = operator.energies(&u)?;
        let compliance = dot(force, &u);
        return Ok(Solution {
            compute_device: "CPU".into(),
            displacement: u,
            reaction,
            energies,
            compliance,
            iterations: 0,
            relative_residual: 0.,
            levels: mg.levels.len(),
        });
    }
    let mut u = if let Some(warm) = warm {
        if warm.len() != n || warm.iter().any(|v| !v.is_finite()) {
            return Err("invalid warm start".into());
        }
        warm.iter()
            .zip(&operator.boundary.prescribed)
            .map(|(u, p)| u - p)
            .collect()
    } else {
        vec![0.; n]
    };
    operator.boundary.project(d, &mut u);
    let mut ap = vec![0.; n];
    if u.iter().any(|x| *x != 0.) {
        mg.levels[0].apply(&u, &mut ap)?;
    }
    let mut r = rhs.iter().zip(&ap).map(|(b, a)| b - a).collect::<Vec<_>>();
    let mut z = vec![0.; n];
    let mut p = vec![0.; n];
    let mut previous = 0.;
    let mut iterations = 0;
    let mut residual = dot(&r, &r).sqrt() / rhs_norm;
    for iteration in 0..options.max_iterations {
        control.event(Event::stage("pcg", iteration, residual))?;
        if residual <= options.relative_tolerance {
            break;
        }
        mg.precondition(&r, &mut z)?;
        let rz = dot(&r, &z);
        if !rz.is_finite() || rz <= 0. {
            return Err(
                "multigrid preconditioner is not positive definite; inspect supports/connectivity"
                    .into(),
            );
        }
        let beta = if iteration == 0 { 0. } else { rz / previous };
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        mg.levels[0].apply(&p, &mut ap)?;
        let curvature = dot(&p, &ap);
        if !curvature.is_finite() || curvature <= 0. {
            return Err("elasticity operator is singular; inspect supports/connectivity".into());
        }
        let alpha = rz / curvature;
        for i in 0..n {
            u[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        iterations = iteration + 1;
        residual = dot(&r, &r).sqrt() / rhs_norm;
        if residual <= options.relative_tolerance || iterations % 25 == 0 {
            mg.levels[0].apply(&u, &mut ap)?;
            for i in 0..n {
                r[i] = rhs[i] - ap[i];
            }
            residual = dot(&r, &r).sqrt() / rhs_norm;
        }
        previous = rz;
    }
    control.event(Event::stage("verified_residual", iterations, residual))?;
    if !residual.is_finite() || residual > options.relative_tolerance {
        return Err(format!(
            "PCG did not converge: {iterations} iterations, true relative residual {residual:.3e}"
        ));
    }
    let fine = &mg.levels[0];
    for (x, p) in u.iter_mut().zip(&fine.boundary.prescribed) {
        *x += p;
    }
    fine.apply_raw(&u, &mut ap)?;
    for (a, f) in ap.iter_mut().zip(force) {
        *a -= f;
    }
    for (node, reaction) in ap.chunks_exact_mut(d).enumerate() {
        let raw = [
            reaction[0],
            reaction[1],
            if d == 3 { reaction[2] } else { 0. },
        ];
        let free = crate::operator::mv(fine.boundary.p(node), raw);
        for a in 0..d {
            reaction[a] -= free[a];
        }
    }
    let compliance = dot(force, &u);
    let energies = fine.energies(&u)?;
    Ok(Solution {
        compute_device: "CPU".into(),
        displacement: u,
        iterations,
        relative_residual: residual,
        compliance,
        reaction: ap,
        energies,
        levels: mg.levels.len(),
    })
}
