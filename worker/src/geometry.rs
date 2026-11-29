use fieldcraft_parallel::chunks_mut;
use topology_compute::request::{ConditionKind, Domain, Region, Request};
use topology_compute::{Boundary, Control, Event, Grid, Result};

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn distance(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let ap = sub(p, a);
    let t = (dot(ap, ab) / dot(ab, ab)).clamp(0., 1.);
    dot(
        std::array::from_fn(|i| ap[i] - t * ab[i]),
        std::array::from_fn(|i| ap[i] - t * ab[i]),
    )
    .sqrt()
}
fn inside(p: [f64; 2], loops: &[Vec<[f64; 2]>]) -> bool {
    let mut inside = false;
    for points in loops {
        for (a, b) in points
            .iter()
            .zip(points.iter().cycle().skip(1))
            .take(points.len())
        {
            if (a[1] > p[1]) != (b[1] > p[1])
                && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
            {
                inside = !inside;
            }
        }
    }
    inside
}
struct Tree {
    lo: [f64; 2],
    hi: [f64; 2],
    items: Vec<usize>,
    children: Option<Box<[Tree; 2]>>,
}
impl Tree {
    fn new(vertices: &[[f64; 3]], triangles: &[[u32; 3]], mut ids: Vec<usize>) -> Self {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for i in &ids {
            for v in triangles[*i] {
                let p = vertices[v as usize];
                for a in 0..2 {
                    lo[a] = lo[a].min(p[a + 1]);
                    hi[a] = hi[a].max(p[a + 1]);
                }
            }
        }
        if ids.len() <= 16 {
            return Self {
                lo,
                hi,
                items: ids,
                children: None,
            };
        }
        let axis = if hi[0] - lo[0] > hi[1] - lo[1] { 1 } else { 2 };
        ids.sort_unstable_by(|a, b| {
            let center = |i: usize| {
                triangles[i]
                    .iter()
                    .map(|v| vertices[*v as usize][axis])
                    .sum::<f64>()
            };
            center(*a).total_cmp(&center(*b))
        });
        let rest = ids.split_off(ids.len() / 2);
        Self {
            lo,
            hi,
            items: Vec::new(),
            children: Some(Box::new([
                Self::new(vertices, triangles, ids),
                Self::new(vertices, triangles, rest),
            ])),
        }
    }
    fn hits(
        &self,
        y: f64,
        z: f64,
        vertices: &[[f64; 3]],
        triangles: &[[u32; 3]],
        out: &mut Vec<f64>,
    ) {
        if y < self.lo[0] || y > self.hi[0] || z < self.lo[1] || z > self.hi[1] {
            return;
        }
        if let Some(children) = &self.children {
            for child in children.iter() {
                child.hits(y, z, vertices, triangles, out);
            }
            return;
        }
        for id in &self.items {
            let t = triangles[*id];
            let a = vertices[t[0] as usize];
            let b = vertices[t[1] as usize];
            let c = vertices[t[2] as usize];
            let det = (b[1] - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (b[2] - a[2]);
            if det.abs() < 1e-24 {
                continue;
            }
            let u = ((y - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (z - a[2])) / det;
            let v = ((b[1] - a[1]) * (z - a[2]) - (y - a[1]) * (b[2] - a[2])) / det;
            if u >= 0. && v >= 0. && u + v <= 1. {
                out.push(a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]));
            }
        }
    }
}
pub fn rasterize(request: &Request, control: &mut dyn Control) -> Result<Vec<bool>> {
    let grid = &request.grid;
    control.event(Event::stage("rasterizing", 0, 0.))?;
    let mut active = vec![false; grid.cell_count()];
    let h = std::array::from_fn::<_, 3, _>(|a| grid.size_mm[a] / grid.cells[a] as f64);
    match &request.domain {
        Domain::Box => active.fill(true),
        Domain::Plate { polygons } => chunks_mut(&mut active, 256, |block, out| {
            for (i, a) in out.iter_mut().enumerate() {
                let c = grid.cell_xyz(block * 256 + i);
                *a = inside(
                    [
                        grid.origin_mm[0] + (c[0] as f64 + 0.5) * h[0],
                        grid.origin_mm[1] + (c[1] as f64 + 0.5) * h[1],
                    ],
                    polygons,
                );
            }
        }),
        Domain::Mesh {
            positions,
            triangles,
        } => {
            let tree = Tree::new(positions, triangles, (0..triangles.len()).collect());
            let bad = std::sync::atomic::AtomicBool::new(false);
            chunks_mut(&mut active, grid.cells[0] * grid.cells[1], |z, out| {
                for (y, row) in out.chunks_exact_mut(grid.cells[0]).enumerate() {
                    let yy = grid.origin_mm[1] + (y as f64 + 0.50000013) * h[1];
                    let zz = grid.origin_mm[2] + (z as f64 + 0.50000027) * h[2];
                    let mut hits = Vec::new();
                    tree.hits(yy, zz, positions, triangles, &mut hits);
                    hits.sort_unstable_by(f64::total_cmp);
                    hits.dedup_by(|a, b| (*a - *b).abs() < grid.size_mm[0] * 1e-10);
                    if hits.len() % 2 != 0 {
                        bad.store(true, std::sync::atomic::Ordering::Relaxed);
                        continue;
                    }
                    let mut index = 0;
                    for (x, value) in row.iter_mut().enumerate() {
                        let xx = grid.origin_mm[0] + (x as f64 + 0.5) * h[0];
                        while index < hits.len() && hits[index] < xx {
                            index += 1;
                        }
                        *value = index % 2 == 1;
                    }
                }
            });
            if bad.load(std::sync::atomic::Ordering::Relaxed) {
                return Err("analysis surface has open or inconsistent scanlines".into());
            }
        }
    }
    if !active.iter().any(|a| *a) {
        return Err("analysis mesh contains no cells".into());
    }
    Ok(active)
}
fn node_active(grid: &Grid, active: &[bool], node: usize) -> bool {
    let p = grid.node_xyz(node);
    (0..grid.corners()).any(|corner| {
        let off = topology_compute::corner(corner);
        if (0..grid.dimension).any(|a| p[a] < off[a] || p[a] - off[a] >= grid.cells[a]) {
            return false;
        }
        active[grid.cell(std::array::from_fn(|a| {
            if a < grid.dimension { p[a] - off[a] } else { 0 }
        }))]
    })
}
fn selected(grid: &Grid, active: &[bool], region: &Region) -> Result<Vec<usize>> {
    let h = std::array::from_fn::<_, 3, _>(|a| grid.size_mm[a] / grid.cells[a] as f64);
    let tolerance = 0.55
        * h.iter()
            .take(grid.dimension)
            .copied()
            .fold(f64::INFINITY, f64::min);
    if let Region::Point { at } = region {
        let p = std::array::from_fn::<_, 3, _>(|a| {
            if a < grid.dimension {
                ((at[a] - grid.origin_mm[a]) / h[a])
                    .round()
                    .clamp(0., grid.cells[a] as f64) as usize
            } else {
                0
            }
        });
        let node = grid.node(p);
        let point = grid.position(node);
        let distance = (0..grid.dimension)
            .map(|a| (point[a] - at[a]).powi(2))
            .sum::<f64>()
            .sqrt();
        if node_active(grid, active, node)
            && distance
                < 0.9
                    * h.iter()
                        .take(grid.dimension)
                        .map(|x| x * x)
                        .sum::<f64>()
                        .sqrt()
        {
            return Ok(vec![node]);
        }
        return Err("point reaches no active node; refine the grid or move the point".into());
    }
    let mut indices = Vec::new();
    for node in 0..grid.node_count() {
        if !node_active(grid, active, node) {
            continue;
        }
        let p = grid.position(node);
        let yes = match region {
            Region::Edge { a, b } => distance(p, *a, *b) <= tolerance,
            Region::Polyline { points } => points
                .windows(2)
                .any(|edge| distance(p, edge[0], edge[1]) <= tolerance),
            Region::Face {
                origin,
                x,
                y,
                polygons,
            } => {
                let delta = sub(p, *origin);
                let normal = cross(*x, *y);
                let xy = [dot(delta, *x), dot(delta, *y)];
                dot(delta, normal).abs() <= tolerance
                    && (inside(xy, polygons)
                        || polygons.iter().any(|poly| {
                            poly.iter()
                                .zip(poly.iter().cycle().skip(1))
                                .take(poly.len())
                                .any(|(a, b)| {
                                    distance([xy[0], xy[1], 0.], [a[0], a[1], 0.], [b[0], b[1], 0.])
                                        <= tolerance * 0.25
                                })
                        }))
            }
            Region::Point { .. } => false,
        };
        if yes {
            indices.push(node);
        }
    }
    if indices.is_empty() {
        Err("region reaches no active analysis nodes; refine the grid".into())
    } else {
        Ok(indices)
    }
}
pub fn conditions(
    request: &Request,
    active: &[bool],
    control: &mut dyn Control,
) -> Result<(Boundary, Vec<f64>, Vec<serde_json::Value>)> {
    let grid = &request.grid;
    let d = grid.dimension;
    let mut boundary = Boundary::free(grid);
    let mut force = vec![0.; grid.dofs()];
    let mut mapped = Vec::new();
    for (index, condition) in request.conditions.iter().enumerate() {
        control.event(Event::stage("mapping_conditions", index, 0.))?;
        let mut parts = Vec::new();
        let mut count = 0;
        for region in &condition.locations {
            let nodes = selected(grid, active, region)?;
            count += nodes.len();
            if count > 4_000_000 {
                return Err("condition mapping exceeds 4 million selected nodes".into());
            }
            parts.push(nodes);
        }
        let per_location = matches!(
            condition.kind,
            ConditionKind::Force {
                per_location: true,
                ..
            }
        );
        if !per_location {
            let mut union = parts.into_iter().flatten().collect::<Vec<_>>();
            union.sort_unstable();
            union.dedup();
            parts = vec![union];
        }
        let nodes = parts.iter().map(Vec::len).sum::<usize>();
        let mut total = [0.; 3];
        let mut glyphs = Vec::new();
        for indices in parts {
            if request.display.markers {
                let mut at = [0.; 3];
                for node in &indices {
                    let p = grid.position(*node);
                    for a in 0..3 {
                        at[a] += p[a] / indices.len() as f64;
                    }
                }
                glyphs.push(match &condition.kind {
                    ConditionKind::Force { vector_n, .. } => {
                        serde_json::json!({"at":at,"vector":vector_n})
                    }
                    ConditionKind::Fixture { .. } => serde_json::json!({"at":at}),
                });
            }
            match &condition.kind {
                ConditionKind::Force { vector_n, .. } => {
                    for a in 0..d {
                        total[a] += vector_n[a];
                        for node in &indices {
                            force[node * d + a] += vector_n[a] / indices.len() as f64;
                        }
                    }
                }
                ConditionKind::Fixture { restraints } => {
                    for node in indices {
                        for restraint in restraints {
                            let mut n = restraint.normal;
                            if d == 2 {
                                n[2] = 0.;
                            }
                            if dot(n, n) < 1e-20 {
                                if restraint.displacement_mm != 0. {
                                    return Err(
                                        "prescribed displacement is outside the 2D plane".into()
                                    );
                                }
                                continue;
                            }
                            boundary.hold(node, n, restraint.displacement_mm, d)?;
                        }
                    }
                }
            }
        }
        mapped.push(
            serde_json::json!({"name":condition.name,"nodes":nodes,"resultant_force_n":total,"glyphs":glyphs}),
        );
    }
    Ok((boundary, force, mapped))
}
