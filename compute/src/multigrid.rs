//! Symmetric Galerkin V cycles; fine-grid element operators remain matrix-free.
use crate::grid::CORNERS;
use crate::operator::{Boundary, Storage, mv};
use crate::{Control, Event, Grid, Operator, Result};
use fieldcraft_parallel::chunks_mut;

fn axis_weight(n: usize, c: usize, i: usize) -> f64 {
    let center = (2 * c).min(n);
    if i == center {
        1.
    } else if i < center && c > 0 {
        let left = (2 * (c - 1)).min(n);
        if i > left {
            (i - left) as f64 / (center - left) as f64
        } else {
            0.
        }
    } else if i > center && center < n {
        let right = (2 * (c + 1)).min(n);
        if i < right {
            (right - i) as f64 / (right - center) as f64
        } else {
            0.
        }
    } else {
        0.
    }
}

pub(crate) fn prolong(fine: &Operator, coarse: &Operator, x: &[f64], out: &mut [f64]) {
    let d = fine.grid.dimension;
    chunks_mut(out, d * 256, |block, values| {
        for (local, u) in values.chunks_exact_mut(d).enumerate() {
            let node = block * 256 + local;
            let p = fine.grid.node_xyz(node);
            let mut sum = [0.; 3];
            let low = std::array::from_fn::<_, 3, _>(|a| {
                if a < d {
                    if p[a] == fine.grid.cells[a] {
                        coarse.grid.cells[a]
                    } else {
                        p[a] / 2
                    }
                } else {
                    0
                }
            });
            for corner in CORNERS.iter().take(fine.grid.corners()) {
                let c = std::array::from_fn(|a| if a < d { low[a] + corner[a] } else { 0 });
                if (0..d).any(|a| c[a] > coarse.grid.cells[a]) {
                    continue;
                }
                let w = (0..d)
                    .map(|a| axis_weight(fine.grid.cells[a], c[a], p[a]))
                    .product::<f64>();
                if w == 0. {
                    continue;
                }
                let j = coarse.grid.node(c);
                let v = mv(
                    coarse.boundary.p(j),
                    [
                        x[j * d],
                        x[j * d + 1],
                        if d == 3 { x[j * d + 2] } else { 0. },
                    ],
                );
                for a in 0..d {
                    sum[a] += w * v[a];
                }
            }
            sum = mv(fine.boundary.p(node), sum);
            u.copy_from_slice(&sum[..d]);
        }
    });
}
pub(crate) fn restrict(fine: &Operator, coarse: &Operator, x: &[f64], out: &mut [f64]) {
    let d = fine.grid.dimension;
    chunks_mut(out, d * 256, |block, values| {
        for (local, u) in values.chunks_exact_mut(d).enumerate() {
            let node = block * 256 + local;
            let c = coarse.grid.node_xyz(node);
            let mut sum = [0.; 3];
            let low = std::array::from_fn::<_, 3, _>(|a| {
                if a < d && c[a] > 0 {
                    (2 * (c[a] - 1)).min(fine.grid.cells[a]) + 1
                } else {
                    0
                }
            });
            let high = std::array::from_fn::<_, 3, _>(|a| {
                if a >= d {
                    0
                } else if c[a] < coarse.grid.cells[a] {
                    (2 * (c[a] + 1)).min(fine.grid.cells[a]) - 1
                } else {
                    fine.grid.cells[a]
                }
            });
            for z in low[2]..=high[2] {
                for y in low[1]..=high[1] {
                    for xx in low[0]..=high[0] {
                        let p = [xx, y, z];
                        let w = (0..d)
                            .map(|a| axis_weight(fine.grid.cells[a], c[a], p[a]))
                            .product::<f64>();
                        if w == 0. {
                            continue;
                        }
                        let j = fine.grid.node(p);
                        let v = mv(
                            fine.boundary.p(j),
                            [
                                x[j * d],
                                x[j * d + 1],
                                if d == 3 { x[j * d + 2] } else { 0. },
                            ],
                        );
                        for a in 0..d {
                            sum[a] += w * v[a];
                        }
                    }
                }
            }
            sum = mv(coarse.boundary.p(node), sum);
            u.copy_from_slice(&sum[..d]);
        }
    });
}

fn transformed(
    grid: &Grid,
    k: &[f64],
    nodes: &[usize; 8],
    boundary: &Boundary,
    arity: [usize; 3],
    child: [usize; 3],
) -> Vec<f64> {
    let d = grid.dimension;
    let nc = grid.corners();
    let nd = grid.edofs();
    let mut weights = [[0.; 8]; 8];
    for i in 0..nc {
        for j in 0..nc {
            weights[i][j] = (0..d)
                .map(|a| {
                    let t = (child[a] + CORNERS[i][a]) as f64 / arity[a] as f64;
                    if CORNERS[j][a] == 1 { t } else { 1. - t }
                })
                .product();
        }
    }
    let mut projected = vec![0.; nd * nd];
    for i in 0..nc {
        for j in 0..nc {
            let pi = boundary.p(nodes[i]);
            let pj = boundary.p(nodes[j]);
            if boundary.ids[nodes[i]] == 0 && boundary.ids[nodes[j]] == 0 {
                for a in 0..d {
                    for b in 0..d {
                        projected[(i * d + a) * nd + j * d + b] = k[(i * d + a) * nd + j * d + b];
                    }
                }
            } else {
                for a in 0..d {
                    for b in 0..d {
                        let mut value = 0.;
                        for p in 0..d {
                            for q in 0..d {
                                value +=
                                    pi[a * 3 + p] * k[(i * d + p) * nd + j * d + q] * pj[q * 3 + b];
                            }
                        }
                        projected[(i * d + a) * nd + j * d + b] = value;
                    }
                }
            }
        }
    }
    let mut temp = vec![0.; nd * nd];
    let mut result = vec![0.; nd * nd];
    for i in 0..nd {
        for j in 0..nc {
            for b in 0..d {
                let mut value = 0.;
                for q in 0..nc {
                    value += projected[i * nd + q * d + b] * weights[q][j];
                }
                temp[i * nd + j * d + b] = value;
            }
        }
    }
    for i in 0..nc {
        for a in 0..d {
            for j in 0..nd {
                let mut value = 0.;
                for p in 0..nc {
                    value += weights[p][i] * temp[(p * d + a) * nd + j];
                }
                result[(i * d + a) * nd + j] = value;
            }
        }
    }
    result
}

fn coarsen(fine: &Operator, buffer: Option<Vec<f64>>) -> Result<Operator> {
    let grid = fine.grid.coarse();
    let d = grid.dimension;
    let nd = grid.edofs();
    let mut boundary = Boundary::free(&grid);
    boundary.table = fine.boundary.table.clone();
    for (i, id) in boundary.ids.iter_mut().enumerate() {
        let c = grid.node_xyz(i);
        let p = std::array::from_fn(|a| {
            if a < d {
                (c[a] * 2).min(fine.grid.cells[a])
            } else {
                0
            }
        });
        *id = fine.boundary.ids[fine.grid.node(p)];
    }
    // Uniform fine-grid transformations are shared, not recomputed per voxel.
    let mut cache = Vec::new();
    if let Storage::Uniform { matrix, .. } = &fine.storage {
        let free = Boundary::free(&Grid {
            cells: [1, 1, 1],
            ..fine.grid.clone()
        });
        let nodes = [0; 8];
        for mask in 0..(1 << d) {
            let arity = std::array::from_fn(|a| if a < d && mask & (1 << a) != 0 { 2 } else { 1 });
            for child in CORNERS.iter().take(grid.corners()) {
                if (0..d).any(|a| child[a] >= arity[a]) {
                    cache.push(vec![0.; nd * nd]);
                } else {
                    cache.push(transformed(&grid, matrix, &nodes, &free, arity, *child));
                }
            }
        }
    }
    let mut matrices = buffer.unwrap_or_default();
    matrices.resize(grid.cell_count() * nd * nd, 0.);
    matrices.fill(0.);
    chunks_mut(&mut matrices, nd * nd * 8, |block, values| {
        for (local, out) in values.chunks_exact_mut(nd * nd).enumerate() {
            let id = block * 8 + local;
            let parent = grid.cell_xyz(id);
            let arity = std::array::from_fn(|a| {
                if a < d {
                    (fine.grid.cells[a] - 2 * parent[a]).min(2)
                } else {
                    1
                }
            });
            let mask = (0..d).fold(0, |m, a| m | if arity[a] == 2 { 1 << a } else { 0 });
            for (child_index, child) in CORNERS.iter().enumerate().take(grid.corners()) {
                if (0..d).any(|a| child[a] >= arity[a]) {
                    continue;
                }
                let c = std::array::from_fn(|a| if a < d { parent[a] * 2 + child[a] } else { 0 });
                let cell = fine.grid.cell(c);
                let (k, scale) = fine.matrix(cell);
                if scale == 0. {
                    continue;
                }
                let nodes = fine.grid.cell_nodes(cell);
                if !cache.is_empty()
                    && nodes
                        .iter()
                        .take(grid.corners())
                        .all(|n| fine.boundary.ids[*n] == 0)
                {
                    for (v, k) in out
                        .iter_mut()
                        .zip(&cache[mask * grid.corners() + child_index])
                    {
                        *v += scale * k;
                    }
                } else {
                    let k = transformed(&grid, k, &nodes, &fine.boundary, arity, *child);
                    for (v, k) in out.iter_mut().zip(k) {
                        *v += scale * k;
                    }
                }
            }
        }
    });
    let mut coarse = Operator {
        grid,
        boundary,
        storage: Storage::Dense(matrices),
        inverse: Vec::new(),
    };
    coarse.prepare_diagonal()?;
    Ok(coarse)
}

struct Workspace {
    u: Vec<f64>,
    r: Vec<f64>,
    t: Vec<f64>,
}
pub(crate) struct Multigrid {
    pub levels: Vec<Operator>,
    work: Vec<Workspace>,
    factor: fieldcraft_fem::dense::Cholesky,
}
impl Multigrid {
    pub fn new(fine: Operator, control: &mut dyn Control) -> Result<Self> {
        let mut levels = vec![fine];
        while levels
            .last()
            .is_some_and(|l| l.grid.cells.iter().take(l.grid.dimension).any(|n| *n > 2))
        {
            control.event(Event::stage("coarsening", levels.len(), 0.))?;
            let current = levels.last().ok_or("missing fine level")?;
            levels.push(coarsen(current, None)?);
        }
        let last = levels.last().ok_or("empty hierarchy")?;
        let factor = coarse_factor(last)?;
        let work = levels
            .iter()
            .map(|l| Workspace {
                u: vec![0.; l.grid.dofs()],
                r: vec![0.; l.grid.dofs()],
                t: vec![0.; l.grid.dofs()],
            })
            .collect();
        Ok(Self {
            levels,
            work,
            factor,
        })
    }
    pub fn update(
        &mut self,
        active: &[bool],
        density: &[f64],
        minimum: f64,
        control: &mut dyn Control,
    ) -> Result<()> {
        let fine = &mut self.levels[0];
        if active.len() != fine.grid.cell_count()
            || density.len() != active.len()
            || density
                .iter()
                .any(|x| !x.is_finite() || !(0.0..=1.).contains(x))
            || !(0.0..=0.01).contains(&minimum)
        {
            return Err("invalid density update".into());
        }
        if let Storage::Uniform { factors, .. } = &mut fine.storage {
            for ((value, r), a) in factors.iter_mut().zip(density).zip(active) {
                *value = if *a {
                    minimum + (1. - minimum) * r.powi(3)
                } else {
                    0.
                };
            }
        }
        fine.prepare_diagonal()?;
        for level in 1..self.levels.len() {
            control.event(Event::stage("coarsening", level, 0.))?;
            let (head, tail) = self.levels.split_at_mut(level);
            let old = std::mem::replace(&mut tail[0].storage, Storage::Dense(Vec::new()));
            let buffer = match old {
                Storage::Dense(m) => Some(m),
                _ => None,
            };
            tail[0] = coarsen(&head[level - 1], buffer)?;
        }
        self.factor = coarse_factor(self.levels.last().ok_or("empty hierarchy")?)?;
        Ok(())
    }
    pub fn precondition(&mut self, r: &[f64], z: &mut [f64]) -> Result<()> {
        self.work[0].r.copy_from_slice(r);
        self.work[0].u.fill(0.);
        self.cycle(0)?;
        z.copy_from_slice(&self.work[0].u);
        Ok(())
    }
    fn smooth(&mut self, level: usize, reverse: bool) -> Result<()> {
        let op = &self.levels[level];
        let d = op.grid.dimension;
        let upper = op.grid.corners() as f64;
        let low = upper / 10.;
        let theta = (upper + low) / 2.;
        let delta = (upper - low) / 2.;
        let work = &mut self.work[level];
        for step in 0..3 {
            let step = if reverse { 2 - step } else { step };
            let omega =
                1. / (theta - delta * ((2 * step + 1) as f64 * std::f64::consts::PI / 6.).cos());
            if !reverse && step == 0 {
                work.t.fill(0.);
            } else {
                op.apply(&work.u, &mut work.t)?;
            }
            chunks_mut(&mut work.u, d * 256, |block, out| {
                for (j, u) in out.chunks_exact_mut(d).enumerate() {
                    let node = block * 256 + j;
                    let i = node * d;
                    let r = [
                        work.r[i] - work.t[i],
                        work.r[i + 1] - work.t[i + 1],
                        if d == 3 {
                            work.r[i + 2] - work.t[i + 2]
                        } else {
                            0.
                        },
                    ];
                    let m = &op.inverse[node * 9..node * 9 + 9];
                    for a in 0..d {
                        u[a] +=
                            omega * (m[a * 3] * r[0] + m[a * 3 + 1] * r[1] + m[a * 3 + 2] * r[2]);
                    }
                }
            });
            op.boundary.project(d, &mut work.u);
        }
        Ok(())
    }
    fn cycle(&mut self, level: usize) -> Result<()> {
        if level + 1 == self.levels.len() {
            let w = &mut self.work[level];
            w.u.copy_from_slice(&w.r);
            self.factor.solve(&mut w.u);
            self.levels[level]
                .boundary
                .project(self.levels[level].grid.dimension, &mut w.u);
            return Ok(());
        }
        self.smooth(level, false)?;
        {
            let (fine, coarse) = self.work.split_at_mut(level + 1);
            let f = &mut fine[level];
            let c = &mut coarse[0];
            self.levels[level].apply(&f.u, &mut f.t)?;
            for (i, t) in f.t.iter_mut().enumerate() {
                *t = f.r[i] - *t;
            }
            restrict(&self.levels[level], &self.levels[level + 1], &f.t, &mut c.r);
            c.u.fill(0.);
        }
        self.cycle(level + 1)?;
        {
            let (fine, coarse) = self.work.split_at_mut(level + 1);
            let f = &mut fine[level];
            let c = &coarse[0];
            prolong(&self.levels[level], &self.levels[level + 1], &c.u, &mut f.t);
            for (u, t) in f.u.iter_mut().zip(&f.t) {
                *u += t;
            }
        }
        self.smooth(level, true)
    }
}

pub(crate) fn coarse_factor(last: &Operator) -> Result<fieldcraft_fem::dense::Cholesky> {
    let n = last.grid.dofs();
    let d = last.grid.dimension;
    let mut matrix = fieldcraft_fem::dense::Matrix::zeros(n);
    let mut x = vec![0.; n];
    let mut y = vec![0.; n];
    for j in 0..n {
        x.fill(0.);
        x[j] = 1.;
        last.apply(&x, &mut y)?;
        let node = j / d;
        let axis = j % d;
        let p = last.boundary.p(node);
        for a in 0..d {
            y[node * d + a] += if a == axis { 1. } else { 0. } - p[a * 3 + axis];
        }
        for (i, v) in y.iter().enumerate() {
            matrix.data[i * n + j] = *v;
        }
    }
    fieldcraft_fem::dense::Cholesky::new(&matrix).map_err(|e| format!("coarse solve: {e}"))
}
