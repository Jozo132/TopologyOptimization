use crate::Result;
use serde::{Deserialize, Serialize};

pub const CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
];

/// x-fast cell and node numbering. Lengths, displacements in mm; forces in N.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub dimension: usize,
    pub cells: [usize; 3],
    pub size_mm: [f64; 3],
    pub origin_mm: [f64; 3],
}
impl Grid {
    pub fn validate(&self) -> Result<()> {
        if !matches!(self.dimension, 2 | 3)
            || self.cells.iter().any(|n| *n == 0 || *n > 512)
            || (self.dimension == 2 && self.cells[2] != 1)
            || self.cell_count() > 8_000_000
            || self
                .size_mm
                .iter()
                .any(|x| !x.is_finite() || *x <= 0. || *x > 1e9)
            || self
                .origin_mm
                .iter()
                .any(|x| !x.is_finite() || x.abs() > 1e9)
        {
            return Err("invalid grid: 2D/3D, positive sizes, at most 512 cells per axis and 8 million total".into());
        }
        Ok(())
    }
    pub fn cell_count(&self) -> usize {
        self.cells.iter().fold(1usize, |a, b| a.saturating_mul(*b))
    }
    pub fn node_shape(&self) -> [usize; 3] {
        [
            self.cells[0] + 1,
            self.cells[1] + 1,
            if self.dimension == 3 {
                self.cells[2] + 1
            } else {
                1
            },
        ]
    }
    pub fn node_count(&self) -> usize {
        self.node_shape().iter().product()
    }
    pub fn dofs(&self) -> usize {
        self.node_count() * self.dimension
    }
    pub fn corners(&self) -> usize {
        if self.dimension == 3 { 8 } else { 4 }
    }
    pub fn edofs(&self) -> usize {
        self.corners() * self.dimension
    }
    pub fn node(&self, p: [usize; 3]) -> usize {
        let n = self.node_shape();
        p[0] + n[0] * (p[1] + n[1] * p[2])
    }
    pub fn node_xyz(&self, i: usize) -> [usize; 3] {
        let n = self.node_shape();
        [i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1])]
    }
    pub fn cell(&self, p: [usize; 3]) -> usize {
        p[0] + self.cells[0] * (p[1] + self.cells[1] * p[2])
    }
    pub fn cell_xyz(&self, i: usize) -> [usize; 3] {
        [
            i % self.cells[0],
            (i / self.cells[0]) % self.cells[1],
            i / (self.cells[0] * self.cells[1]),
        ]
    }
    pub fn cell_nodes(&self, i: usize) -> [usize; 8] {
        let c = self.cell_xyz(i);
        std::array::from_fn(|j| {
            self.node(std::array::from_fn(|a| {
                c[a] + if self.dimension == 2 && a == 2 {
                    0
                } else {
                    CORNERS[j][a]
                }
            }))
        })
    }
    pub fn position(&self, node: usize) -> [f64; 3] {
        let p = self.node_xyz(node);
        std::array::from_fn(|a| {
            self.origin_mm[a] + p[a] as f64 * self.size_mm[a] / self.cells[a] as f64
        })
    }
    pub fn coarse(&self) -> Self {
        let mut g = self.clone();
        for a in 0..self.dimension {
            g.cells[a] = self.cells[a].div_ceil(2);
        }
        g
    }
    pub fn kernel(&self, material: Material) -> Result<Vec<f64>> {
        use fieldcraft_fem::{
            element::{Formulation, Solid},
            material::isotropic,
            plane::{Plane, Theory},
        };
        use fieldcraft_model::ElementKind;
        material.validate()?;
        let xyz = CORNERS
            .iter()
            .take(self.corners())
            .map(|c| std::array::from_fn(|a| c[a] as f64 * self.size_mm[a] / self.cells[a] as f64))
            .collect::<Vec<_>>();
        let d = isotropic(material.young_mpa, material.poisson).map_err(|e| e.to_string())?;
        let k = if self.dimension == 3 {
            Solid::new(ElementKind::Hex8, &xyz, Formulation::Full).and_then(|s| s.stiffness(&d))
        } else {
            Plane::new(
                ElementKind::Quad4,
                &xyz,
                Formulation::Full,
                Theory::PlaneStress {
                    thickness: material.thickness_mm,
                },
            )
            .and_then(|s| s.stiffness(&d))
        };
        Ok(k.map_err(|e| e.to_string())?.data)
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub young_mpa: f64,
    pub poisson: f64,
    pub thickness_mm: f64,
}
impl Material {
    pub fn validate(self) -> Result<()> {
        if !(1e-6..=1e10).contains(&self.young_mpa)
            || !(0.0..0.499).contains(&self.poisson)
            || !(1e-6..=1e9).contains(&self.thickness_mm)
        {
            Err("invalid material".into())
        } else {
            Ok(())
        }
    }
}
