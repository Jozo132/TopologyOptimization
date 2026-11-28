use crate::grid::CORNERS;
use crate::{Grid, Material, Result};
use fieldcraft_parallel::chunks_mut;

const IDENTITY: [f64; 9] = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
pub fn mv(p: &[f64; 9], x: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| p[3 * i] * x[0] + p[3 * i + 1] * x[1] + p[3 * i + 2] * x[2])
}

#[derive(Clone)]
pub struct Boundary {
    pub(crate) ids: Vec<u16>,
    pub(crate) table: Vec<[f64; 9]>,
    pub prescribed: Vec<f64>,
}
impl Boundary {
    pub fn free(grid: &Grid) -> Self {
        Self {
            ids: vec![0; grid.node_count()],
            table: vec![IDENTITY, [0.; 9]],
            prescribed: vec![0.; grid.dofs()],
        }
    }
    pub fn hold(
        &mut self,
        node: usize,
        normal: [f64; 3],
        value_mm: f64,
        dimension: usize,
    ) -> Result<()> {
        if node >= self.ids.len()
            || !matches!(dimension, 2 | 3)
            || self.prescribed.len() != self.ids.len().saturating_mul(dimension)
            || normal.iter().any(|v| !v.is_finite() || v.abs() > 1e9)
            || !value_mm.is_finite()
            || value_mm.abs() > 1e9
        {
            return Err("invalid constraint".into());
        }
        let old = self.table[self.ids[node] as usize];
        let n = mv(&old, normal);
        let norm = n.iter().map(|x| x * x).sum::<f64>().sqrt();
        let delta = value_mm
            - (0..dimension)
                .map(|i| normal[i] * self.prescribed[node * dimension + i])
                .sum::<f64>();
        if norm < 1e-10 {
            return if delta.abs() < 1e-8 {
                Ok(())
            } else {
                Err("conflicting prescribed displacements".into())
            };
        }
        let n = n.map(|x| x / norm);
        let mut p = old;
        for i in 0..3 {
            for j in 0..3 {
                p[i * 3 + j] -= n[i] * n[j];
                if p[i * 3 + j].abs() < 1e-14 {
                    p[i * 3 + j] = 0.;
                }
            }
        }
        for (i, v) in n.iter().enumerate().take(dimension) {
            self.prescribed[node * dimension + i] += v * delta / norm;
        }
        let id = if let Some(id) = self
            .table
            .iter()
            .position(|x| x.iter().zip(p).all(|(a, b)| (a - b).abs() < 1e-12))
        {
            id
        } else {
            if self.table.len() >= u16::MAX as usize {
                return Err("too many distinct constraints".into());
            }
            self.table.push(p);
            self.table.len() - 1
        };
        self.ids[node] = id as u16;
        Ok(())
    }
    pub fn project(&self, dim: usize, v: &mut [f64]) {
        for (node, x) in v.chunks_exact_mut(dim).enumerate() {
            let id = self.ids[node];
            if id != 0 {
                let y = mv(
                    &self.table[id as usize],
                    [x[0], x[1], if dim == 3 { x[2] } else { 0. }],
                );
                x.copy_from_slice(&y[..dim]);
            }
        }
    }
    pub(crate) fn p(&self, node: usize) -> &[f64; 9] {
        &self.table[self.ids[node] as usize]
    }
}

pub(crate) enum Storage {
    Uniform { matrix: Vec<f64>, factors: Vec<f64> },
    Dense(Vec<f64>),
}
pub struct Operator {
    pub grid: Grid,
    pub boundary: Boundary,
    pub(crate) storage: Storage,
    pub(crate) inverse: Vec<f64>,
}
impl Operator {
    pub fn new(
        grid: Grid,
        material: Material,
        active: &[bool],
        density: &[f64],
        boundary: Boundary,
        minimum: f64,
    ) -> Result<Self> {
        grid.validate()?;
        material.validate()?;
        if active.len() != grid.cell_count()
            || density.len() != grid.cell_count()
            || boundary.ids.len() != grid.node_count()
            || boundary.prescribed.len() != grid.dofs()
            || density
                .iter()
                .any(|x| !x.is_finite() || !(0.0..=1.).contains(x))
            || !(0.0..=0.01).contains(&minimum)
        {
            return Err("invalid operator fields".into());
        }
        crate::support::validate(&grid, active, &boundary)?;
        let factors = active
            .iter()
            .zip(density)
            .map(|(a, r)| {
                if *a {
                    minimum + (1. - minimum) * r.powi(3)
                } else {
                    0.
                }
            })
            .collect();
        let mut op = Self {
            storage: Storage::Uniform {
                matrix: grid.kernel(material)?,
                factors,
            },
            grid,
            boundary,
            inverse: Vec::new(),
        };
        op.prepare_diagonal()?;
        Ok(op)
    }
    pub(crate) fn matrix(&self, cell: usize) -> (&[f64], f64) {
        match &self.storage {
            Storage::Uniform { matrix, factors } => (matrix, factors[cell]),
            Storage::Dense(m) => {
                let n = self.grid.edofs().pow(2);
                (&m[cell * n..(cell + 1) * n], 1.)
            }
        }
    }
    pub fn apply(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        self.apply_mode(x, y, true)
    }
    pub fn apply_raw(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        self.apply_mode(x, y, false)
    }
    fn apply_mode(&self, x: &[f64], y: &mut [f64], project: bool) -> Result<()> {
        let d = self.grid.dimension;
        if x.len() != self.grid.dofs() || y.len() != x.len() {
            return Err("operator vector size mismatch".into());
        }
        // Each task owns complete node planes. Adjacent tasks may read the same
        // boundary element, but only write their own rows: no atomics or unsafe aliasing.
        let axis = d - 1;
        let plane = if d == 3 {
            self.grid.node_shape()[0] * self.grid.node_shape()[1]
        } else {
            self.grid.node_shape()[0]
        };
        let height = if self.grid.dofs() < 4096 {
            self.grid.node_shape()[axis]
        } else if self.grid.node_shape()[axis] > 32 {
            4
        } else {
            2
        };
        let slab = plane * height;
        let cells_per_plane = if d == 3 {
            self.grid.cells[0] * self.grid.cells[1]
        } else {
            self.grid.cells[0]
        };
        let nd = self.grid.edofs();
        chunks_mut(y, d * slab, |block, out| {
            out.fill(0.);
            let first = block * slab;
            let last = first + out.len() / d;
            let low = (first / plane).saturating_sub(1);
            let high = (last / plane).min(self.grid.cells[axis]);
            for cell in low * cells_per_plane..high * cells_per_plane {
                let (k, scale) = self.matrix(cell);
                if scale == 0. {
                    continue;
                }
                let nodes = self.grid.cell_nodes(cell);
                let mut u = [0.; 24];
                for (i, &node) in nodes.iter().enumerate().take(self.grid.corners()) {
                    let mut v = [
                        x[node * d],
                        x[node * d + 1],
                        if d == 3 { x[node * d + 2] } else { 0. },
                    ];
                    if project && self.boundary.ids[node] != 0 {
                        v = mv(self.boundary.p(node), v);
                    }
                    u[i * d..i * d + d].copy_from_slice(&v[..d]);
                }
                for (i, &node) in nodes.iter().enumerate().take(self.grid.corners()) {
                    if node < first || node >= last {
                        continue;
                    }
                    for a in 0..d {
                        let row = (i * d + a) * nd;
                        let value = crate::dot4(&k[row..row + nd], &u[..nd]);
                        out[(node - first) * d + a] += scale * value;
                    }
                }
            }
            if project {
                for (j, value) in out.chunks_exact_mut(d).enumerate() {
                    let node = first + j;
                    if self.boundary.ids[node] != 0 {
                        let p = mv(
                            self.boundary.p(node),
                            [value[0], value[1], if d == 3 { value[2] } else { 0. }],
                        );
                        value.copy_from_slice(&p[..d]);
                    }
                }
            }
        });
        Ok(())
    }
    pub(crate) fn prepare_diagonal(&mut self) -> Result<()> {
        let d = self.grid.dimension;
        let mut inverse = std::mem::take(&mut self.inverse);
        inverse.resize(self.grid.node_count() * 9, 0.);
        inverse.fill(0.);
        chunks_mut(&mut inverse, 9 * 256, |block, out| {
            for (local, inv) in out.as_chunks_mut::<9>().0.iter_mut().enumerate() {
                let node = block * 256 + local;
                let p = self.grid.node_xyz(node);
                let mut a = [0.; 9];
                for (corner, off) in CORNERS.iter().enumerate().take(self.grid.corners()) {
                    if (0..d).any(|axis| {
                        p[axis] < off[axis] || p[axis] - off[axis] >= self.grid.cells[axis]
                    }) {
                        continue;
                    }
                    let cell = self.grid.cell(std::array::from_fn(|axis| {
                        if axis < d { p[axis] - off[axis] } else { 0 }
                    }));
                    let (k, scale) = self.matrix(cell);
                    let nd = self.grid.edofs();
                    for i in 0..d {
                        for j in 0..d {
                            a[3 * i + j] += scale * k[(corner * d + i) * nd + corner * d + j];
                        }
                    }
                }
                let p = self.boundary.p(node);
                let mut ap = [0.; 9];
                let mut b = [0.; 9];
                for i in 0..d {
                    for j in 0..d {
                        for q in 0..d {
                            ap[3 * i + j] += a[3 * i + q] * p[3 * q + j];
                        }
                    }
                }
                for i in 0..d {
                    for j in 0..d {
                        for q in 0..d {
                            b[3 * i + j] += p[3 * i + q] * ap[3 * q + j];
                        }
                        b[3 * i + j] += if i == j { 1. } else { 0. } - p[3 * i + j];
                    }
                }
                if d == 2 {
                    b[8] = 1.;
                }
                if a.iter().all(|v| v.abs() < 1e-30) {
                    inv.copy_from_slice(&[0.; 9]);
                    continue;
                }
                let det = b[0] * (b[4] * b[8] - b[5] * b[7]) - b[1] * (b[3] * b[8] - b[5] * b[6])
                    + b[2] * (b[3] * b[7] - b[4] * b[6]);
                if det <= 0. || !det.is_finite() {
                    inv.fill(f64::NAN);
                    continue;
                }
                let vals = [
                    b[4] * b[8] - b[5] * b[7],
                    b[2] * b[7] - b[1] * b[8],
                    b[1] * b[5] - b[2] * b[4],
                    b[5] * b[6] - b[3] * b[8],
                    b[0] * b[8] - b[2] * b[6],
                    b[2] * b[3] - b[0] * b[5],
                    b[3] * b[7] - b[4] * b[6],
                    b[1] * b[6] - b[0] * b[7],
                    b[0] * b[4] - b[1] * b[3],
                ];
                for i in 0..9 {
                    inv[i] = vals[i] / det;
                }
            }
        });
        if inverse.iter().any(|v| !v.is_finite()) {
            return Err("non-positive block diagonal".into());
        }
        for (node, block) in inverse.as_chunks::<9>().0.iter().enumerate() {
            if block.iter().all(|x| *x == 0.) {
                self.boundary.ids[node] = 1;
            }
        }
        self.inverse = inverse;
        Ok(())
    }
    pub fn energies(&self, u: &[f64]) -> Result<Vec<f64>> {
        if u.len() != self.grid.dofs() {
            return Err("displacement size mismatch".into());
        }
        let d = self.grid.dimension;
        let mut energy = vec![0.; self.grid.cell_count()];
        chunks_mut(&mut energy, 256, |block, out| {
            for (j, e) in out.iter_mut().enumerate() {
                let cell = block * 256 + j;
                let nodes = self.grid.cell_nodes(cell);
                let (k, _) = self.matrix(cell);
                let nd = self.grid.edofs();
                let mut ue = [0.; 24];
                for n in 0..self.grid.corners() {
                    for a in 0..d {
                        ue[n * d + a] = u[nodes[n] * d + a];
                    }
                }
                for i in 0..nd {
                    for j in 0..nd {
                        *e += ue[i] * k[i * nd + j] * ue[j];
                    }
                }
            }
        });
        Ok(energy)
    }
}
