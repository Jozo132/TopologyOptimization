//! Versioned, bounded job data shared by native hosts. No commands, paths or scripts.
use crate::{Grid, Material, OptimizeOptions, Result, SolveOptions};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub origin: [f64; 3],
    pub x: [f64; 3],
    pub y: [f64; 3],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Domain {
    Box,
    Plate {
        polygons: Vec<Vec<[f64; 2]>>,
    },
    Mesh {
        positions: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Region {
    Point {
        at: [f64; 3],
    },
    Edge {
        a: [f64; 3],
        b: [f64; 3],
    },
    Polyline {
        points: Vec<[f64; 3]>,
    },
    Face {
        origin: [f64; 3],
        x: [f64; 3],
        y: [f64; 3],
        polygons: Vec<Vec<[f64; 2]>>,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Restraint {
    pub normal: [f64; 3],
    pub displacement_mm: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ConditionKind {
    Fixture {
        restraints: Vec<Restraint>,
    },
    Force {
        vector_n: [f64; 3],
        per_location: bool,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Condition {
    pub name: String,
    pub locations: Vec<Region>,
    pub kind: ConditionKind,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Display {
    pub field: String,
    pub deformed: bool,
    pub markers: bool,
    pub deformation_scale: f64,
}
impl Default for Display {
    fn default() -> Self {
        Self {
            field: "von_mises".into(),
            deformed: false,
            markers: true,
            deformation_scale: 0.,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub protocol: u32,
    pub job_id: String,
    pub source_key: String,
    pub body: String,
    pub grid: Grid,
    pub material: Material,
    pub domain: Domain,
    pub conditions: Vec<Condition>,
    pub optimize: Option<OptimizeOptions>,
    #[serde(default)]
    pub solver: SolveOptions,
    pub frame: Option<Frame>,
    #[serde(default)]
    pub display: Display,
    #[serde(default = "default_memory")]
    pub max_memory_mib: usize,
}
fn default_memory() -> usize {
    4096
}
pub fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 48 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}
impl Request {
    pub fn validate(&self) -> Result<()> {
        self.grid.validate()?;
        if !matches!(self.display.field.as_str(), "von_mises" | "displacement")
            || !(0.0..=1e6).contains(&self.display.deformation_scale)
        {
            return Err("invalid display options".into());
        }
        self.material.validate()?;
        if self.protocol != 1
            || !valid_id(&self.job_id)
            || self.source_key.len() > 64
            || self.body.len() > 256
            || self.conditions.is_empty()
            || self.conditions.len() > 32
            || !(128..=32768).contains(&self.max_memory_mib)
        {
            return Err("invalid job identity, memory budget or condition count".into());
        }
        let estimate = self.estimated_memory_bytes();
        if estimate == usize::MAX || estimate > self.max_memory_mib.saturating_mul(1024 * 1024) {
            return Err(format!(
                "estimated compute allocation {estimate} bytes exceeds the requested memory budget"
            ));
        }
        let point = |p: &[f64; 3]| p.iter().all(|v| v.is_finite() && v.abs() <= 1e9);
        if let Some(f) = &self.frame
            && (!point(&f.origin)
                || !point(&f.x)
                || !point(&f.y)
                || (f.x.iter().map(|v| v * v).sum::<f64>() - 1.).abs() > 1e-6
                || (f.y.iter().map(|v| v * v).sum::<f64>() - 1.).abs() > 1e-6
                || f.x.iter().zip(f.y).map(|(a, b)| a * b).sum::<f64>().abs() > 1e-6)
        {
            return Err("invalid orthonormal result frame".into());
        }
        let polygons = |p: &Vec<Vec<[f64; 2]>>| {
            !p.is_empty()
                && p.len() <= 1024
                && p.iter().map(Vec::len).sum::<usize>() <= 20000
                && p.iter().all(|p| {
                    p.len() >= 3 && p.iter().flatten().all(|v| v.is_finite() && v.abs() <= 1e9)
                })
        };
        match &self.domain {
            Domain::Box => {}
            Domain::Plate { polygons: p } => {
                if self.grid.dimension != 2 || !polygons(p) {
                    return Err("invalid plate polygons".into());
                }
            }
            Domain::Mesh {
                positions,
                triangles,
            } => {
                if self.grid.dimension != 3
                    || positions.len() < 4
                    || positions.len() > 500000
                    || triangles.len() < 4
                    || triangles.len() > 500000
                    || positions.iter().any(|p| !point(p))
                    || triangles
                        .iter()
                        .flatten()
                        .any(|i| *i as usize >= positions.len())
                {
                    return Err("invalid analysis surface mesh".into());
                }
            }
        }
        for c in &self.conditions {
            if c.name.len() > 48 || c.locations.is_empty() || c.locations.len() > 64 {
                return Err("invalid named condition".into());
            }
            for r in &c.locations {
                match r {
                    Region::Point { at } => {
                        if !point(at) {
                            return Err("invalid point".into());
                        }
                    }
                    Region::Edge { a, b } => {
                        if !point(a) || !point(b) || a.iter().zip(b).all(|(a, b)| a == b) {
                            return Err("invalid edge".into());
                        }
                    }
                    Region::Polyline { points } => {
                        if !(3..=1024).contains(&points.len())
                            || points.iter().any(|p| !point(p))
                            || points.windows(2).any(|p| p[0] == p[1])
                        {
                            return Err("invalid edge polyline".into());
                        }
                    }
                    Region::Face {
                        origin,
                        x,
                        y,
                        polygons: p,
                    } => {
                        if !point(origin) || !point(x) || !point(y) || !polygons(p) {
                            return Err("invalid face region".into());
                        }
                    }
                }
            }
            match &c.kind {
                ConditionKind::Force { vector_n, .. } => {
                    if !point(vector_n)
                        || vector_n.iter().all(|v| *v == 0.)
                        || (self.grid.dimension == 2 && vector_n[2].abs() > 1e-8)
                    {
                        return Err("invalid force vector or out-of-plane 2D load".into());
                    }
                }
                ConditionKind::Fixture { restraints } => {
                    if restraints.is_empty()
                        || restraints.len() > 3
                        || restraints.iter().any(|r| {
                            !point(&r.normal)
                                || !r.displacement_mm.is_finite()
                                || r.displacement_mm.abs() > 1e6
                                || r.normal.iter().map(|v| v * v).sum::<f64>() < 1e-20
                        })
                    {
                        return Err("invalid fixture".into());
                    }
                }
            }
        }
        Ok(())
    }
    pub fn estimated_memory_bytes(&self) -> usize {
        estimated_memory_bytes(&self.grid)
    }
}
/// Conservative linear-storage estimate; saturates instead of wrapping on wasm32.
pub fn estimated_memory_bytes(grid: &Grid) -> usize {
    if grid.validate().is_err() {
        return usize::MAX;
    }
    let mut coarse = grid.clone();
    let mut bytes = grid
        .dofs()
        .saturating_mul(96)
        .saturating_add(grid.node_count().saturating_mul(80))
        .saturating_add(grid.cell_count().saturating_mul(64));
    while coarse.cells.iter().take(coarse.dimension).any(|n| *n > 2) {
        coarse = coarse.coarse();
        bytes = bytes
            .saturating_add(
                coarse
                    .cell_count()
                    .saturating_mul(coarse.edofs().pow(2))
                    .saturating_mul(8),
            )
            .saturating_add(coarse.dofs().saturating_mul(40))
            .saturating_add(coarse.node_count().saturating_mul(80));
    }
    bytes.saturating_add(64 * 1024 * 1024)
}
