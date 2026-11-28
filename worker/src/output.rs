use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use topology_compute::{Result, Solution, request::Request};

pub fn atomic(path: &Path, data: &[u8]) -> Result<()> {
    atomic_mode(path, data, true)
}
pub fn checkpoint(path: &Path, data: &[u8]) -> Result<()> {
    atomic_mode(path, data, false)
}
fn atomic_mode(path: &Path, data: &[u8], durable: bool) -> Result<()> {
    let temp = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|e| e.to_string())?;
    let result = (|| {
        file.write_all(data)?;
        if durable {
            file.sync_all()?;
        }
        drop(file);
        std::fs::rename(&temp, path)
    })()
    .map_err(|e: std::io::Error| e.to_string());
    if result.is_err() {
        let _ = std::fs::remove_file(temp);
    }
    result
}
pub fn fields(
    path: &Path,
    request: &Request,
    solution: &Solution,
    density: &[f64],
    retained: &[bool],
    stress: &[f32],
) -> Result<()> {
    let temp = path.with_extension(format!("tmp-{}", std::process::id()));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|e| e.to_string())?;
    let mut file = std::io::BufWriter::with_capacity(1024 * 1024, file);
    let result = (|| -> std::io::Result<()> {
        file.write_all(b"TOPOFEA\0")?;
        file.write_all(&1u32.to_le_bytes())?;
        file.write_all(&(request.grid.dimension as u32).to_le_bytes())?;
        for n in request.grid.cells {
            file.write_all(&(n as u32).to_le_bytes())?;
        }
        for x in request
            .grid
            .origin_mm
            .into_iter()
            .chain(request.grid.size_mm)
        {
            file.write_all(&x.to_le_bytes())?;
        }
        for n in [solution.displacement.len(), density.len(), stress.len()] {
            file.write_all(&(n as u64).to_le_bytes())?;
        }
        for x in solution.displacement.iter().chain(density) {
            file.write_all(&x.to_le_bytes())?;
        }
        for x in stress {
            file.write_all(&x.to_le_bytes())?;
        }
        for x in retained {
            file.write_all(&[u8::from(*x)])?;
        }
        file.flush()?;
        file.get_ref().sync_all()?;
        drop(file);
        std::fs::rename(&temp, path)
    })()
    .map_err(|e| e.to_string());
    if result.is_err() {
        let _ = std::fs::remove_file(temp);
    }
    result
}
const COLORS: [[f64; 3]; 8] = [
    [0.10, 0.16, 0.75],
    [0.05, 0.40, 0.95],
    [0., 0.70, 0.85],
    [0.05, 0.75, 0.45],
    [0.55, 0.85, 0.10],
    [0.98, 0.85, 0.05],
    [1., 0.42, 0.03],
    [0.85, 0.06, 0.08],
];
#[derive(Default)]
struct Mesh {
    positions: Vec<f64>,
    triangles: Vec<u32>,
}
fn world(request: &Request, p: [f64; 3]) -> [f64; 3] {
    if let Some(f) = &request.frame {
        std::array::from_fn(|a| f.origin[a] + f.x[a] * p[0] + f.y[a] * p[1])
    } else {
        p
    }
}
pub fn preview(
    request: &Request,
    retained: &[bool],
    stress: &[f32],
    displacement: &[f64],
    summary: &Value,
) -> Result<Value> {
    let g = &request.grid;
    let mut field = stress.to_vec();
    let max_u = displacement
        .chunks_exact(g.dimension)
        .map(|u| u.iter().map(|v| v * v).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max);
    if request.display.field == "displacement" {
        for (cell, value) in field.iter_mut().enumerate() {
            *value = if retained[cell] {
                g.cell_nodes(cell)
                    .iter()
                    .take(g.corners())
                    .map(|n| {
                        displacement[*n * g.dimension..(*n + 1) * g.dimension]
                            .iter()
                            .map(|v| v * v)
                            .sum::<f64>()
                            .sqrt()
                    })
                    .fold(0.0_f64, f64::max) as f32
            } else {
                0.
            };
        }
    }
    let high = field.iter().copied().fold(0.0_f32, f32::max) as f64;
    let diagonal = g
        .size_mm
        .iter()
        .take(g.dimension)
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    let scale = if !request.display.deformed {
        0.
    } else if request.display.deformation_scale > 0. {
        request.display.deformation_scale
    } else if max_u > 0. {
        (0.1 * diagonal / max_u).min(1e6)
    } else {
        0.
    };
    for stride in [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
        let shape = g.cells.map(|n| n.div_ceil(stride));
        let count = shape.iter().product::<usize>();
        let mut occupied = vec![false; count];
        let mut values = vec![0.0_f32; count];
        let id = |p: [usize; 3]| p[0] + shape[0] * (p[1] + shape[1] * p[2]);
        for (cell, keep) in retained.iter().enumerate() {
            if *keep {
                let c = g.cell_xyz(cell).map(|v| v / stride);
                let i = id(c);
                occupied[i] = true;
                values[i] = values[i].max(field[cell]);
            }
        }
        let faces = [
            (0usize, false, [0, 4, 7, 3]),
            (0, true, [1, 2, 6, 5]),
            (1, false, [0, 1, 5, 4]),
            (1, true, [3, 7, 6, 2]),
            (2, false, [0, 3, 2, 1]),
            (2, true, [4, 5, 6, 7]),
        ];
        let mut meshes: Vec<Mesh> = (0..8).map(|_| Mesh::default()).collect();
        let mut triangles = 0usize;
        'cells: for z in 0..shape[2] {
            for y in 0..shape[1] {
                for x in 0..shape[0] {
                    let c = [x, y, z];
                    let i = id(c);
                    if !occupied[i] {
                        continue;
                    }
                    for &(axis, positive, corners) in &faces {
                        if g.dimension == 2 && (axis != 2 || !positive) {
                            continue;
                        }
                        if g.dimension == 3 {
                            let mut neighbor = c;
                            let outside = if positive {
                                neighbor[axis] += 1;
                                neighbor[axis] >= shape[axis]
                            } else if neighbor[axis] == 0 {
                                true
                            } else {
                                neighbor[axis] -= 1;
                                false
                            };
                            if !outside && occupied[id(neighbor)] {
                                continue;
                            }
                        }
                        let band = if high > 0. {
                            ((values[i] as f64 / high * 8.).ceil() as usize)
                                .saturating_sub(1)
                                .min(7)
                        } else {
                            0
                        };
                        let mesh = &mut meshes[band];
                        let first = (mesh.positions.len() / 3) as u32;
                        for corner in corners {
                            let offset = topology_compute::corner(corner);
                            let p: [f64; 3] = std::array::from_fn(|a| {
                                if g.dimension == 2 && a == 2 {
                                    0.
                                } else {
                                    g.origin_mm[a]
                                        + ((c[a] + offset[a]) * stride).min(g.cells[a]) as f64
                                            * g.size_mm[a]
                                            / g.cells[a] as f64
                                }
                            });
                            let node = g.node(std::array::from_fn(|a| {
                                if a < g.dimension {
                                    ((c[a] + offset[a]) * stride).min(g.cells[a])
                                } else {
                                    0
                                }
                            }));
                            let p: [f64; 3] = std::array::from_fn(|a| {
                                p[a] + if a < g.dimension {
                                    scale * displacement[node * g.dimension + a]
                                } else {
                                    0.
                                }
                            });
                            for value in world(request, p) {
                                mesh.positions.push((value * 1e6).round() / 1e6);
                            }
                        }
                        mesh.triangles.extend([
                            first,
                            first + 1,
                            first + 2,
                            first,
                            first + 2,
                            first + 3,
                        ]);
                        triangles += 2;
                        if triangles > 10000 {
                            break 'cells;
                        }
                    }
                }
            }
        }
        if triangles > 10000 {
            continue;
        }
        let meshes=meshes.into_iter().enumerate().filter(|(_,m)|!m.triangles.is_empty()).map(|(i,m)|json!({"name":format!("Native stress band {}",i+1),"positions":m.positions,"triangles":m.triangles,"color":COLORS[i]})).collect::<Vec<_>>();
        let mut markers = Vec::new();
        for item in summary
            .get("mapped_conditions")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            for glyph in item
                .get("glyphs")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .take(128)
            {
                let point = |value: &Value| -> Option<[f64; 3]> {
                    let p = value.as_array()?;
                    Some([
                        p.first()?.as_f64()?,
                        p.get(1)?.as_f64()?,
                        p.get(2)?.as_f64()?,
                    ])
                };
                if let Some(at) = glyph.get("at").and_then(point) {
                    let vector = glyph.get("vector").and_then(point).map(|v| {
                        if let Some(f) = &request.frame {
                            std::array::from_fn(|a| f.x[a] * v[0] + f.y[a] * v[1])
                        } else {
                            v
                        }
                    });
                    markers.push(json!({"at":world(request,at),"vector":vector}));
                }
            }
        }
        let result = json!({"protocol":1,"job_id":request.job_id,"source_key":request.source_key,"body":request.body,
            "meshes":meshes,"markers":markers,"field":request.display.field,"unit":if request.display.field=="displacement"{"mm"}else{"MPa"},"maximum":high,"deformation_scale":scale,"lod_stride":stride,"preview_triangles":triangles,
            "grid":request.grid,"frame":request.frame,"summary":summary});
        if serde_json::to_vec(&result)
            .map_err(|e| e.to_string())?
            .len()
            <= 500000
        {
            return Ok(result);
        }
    }
    Err("surface preview cannot fit the bounded plugin handoff".into())
}
