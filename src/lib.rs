#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]

#[cfg(feature = "solidcraft-compute-mvp")]
mod compute_demo;
mod conditions;
mod fieldcraft;
mod meshing;
mod native;
#[cfg(feature = "solidcraft-compute-mvp")]
mod panel;
mod results;
mod topology;

#[cfg(not(feature = "solidcraft-compute-mvp"))]
wit_bindgen::generate!({ path: "wit", world: "command-plugin" });
#[cfg(feature = "solidcraft-compute-mvp")]
wit_bindgen::generate!({ path: "wit-compute-mvp", world: "panel-plugin", generate_all });

use craft::plugin::commands;
#[cfg(not(test))]
use craft::plugin::control;
use craft::plugin::types::{FieldFailure, PluginError};
use exports::craft::plugin::entry::Guest;
use serde_json::{Value, json};
use std::collections::HashMap;

struct Plugin;

impl Guest for Plugin {
    fn execute(entry: String, params: String) -> Result<String, PluginError> {
        let params: Value =
            serde_json::from_str(&params).map_err(|error| invalid("params", error))?;
        match entry.as_str() {
            "prepare-mesh" => meshing::prepare(&params).map(|v| v.to_string()),
            "show-mesh" => meshing::show().map(|v| v.to_string()),
            "hide-mesh" => meshing::hide().map(|v| v.to_string()),
            #[cfg(feature = "solidcraft-compute-mvp")]
            "gpu-compute-demo" => compute_demo::run(&params).map(|value| value.to_string()),
            "add-fixture" => conditions::put(&params, "fixture").map(|v| v.to_string()),
            "add-force" => conditions::put(&params, "force").map(|v| v.to_string()),
            "remove-condition" => conditions::remove(&params).map(|v| v.to_string()),
            "clear-setup" => conditions::clear().map(|v| v.to_string()),
            "show-setup" => conditions::show().map(|v| v.to_string()),
            "clear-results" => results::clear().map(|result| result.to_string()),
            "native-status" => native::status(&params).map(|v| v.to_string()),
            "native-import" => native::import(&params).map(|v| v.to_string()),
            "native-cancel" => native::cancel(&params).map(|v| v.to_string()),
            "native-clear-history" => native::clear_history().map(|v| v.to_string()),
            "fieldcraft-2d" => fea_entry(&params, false).map(|result| result.to_string()),
            "fieldcraft-3d" => fea_entry(&params, true).map(|result| result.to_string()),
            "optimize" => optimization_entry(&params, false).map(|result| result.to_string()),
            "optimize-3d" => optimization_entry(&params, true).map(|result| result.to_string()),
            _ => Err(invalid("entry", format!("no entry `{entry}`"))),
        }
    }
}

export!(Plugin);

fn fea_entry(params: &Value, solid: bool) -> Result<Value, PluginError> {
    match params
        .get("compute_backend")
        .and_then(Value::as_str)
        .unwrap_or("embedded")
    {
        "auto" | "native" => native::queue(
            params,
            if solid { 3 } else { 2 },
            topology::enabled(params)?,
        ),
        "embedded" => {
            if solid {
                fieldcraft::submit_3d(params)
            } else {
                fieldcraft::submit_2d(params)
            }
        }
        _ => Err(invalid(
            "compute_backend",
            "choose auto, embedded or native",
        )),
    }
}

fn optimization_entry(params: &Value, solid: bool) -> Result<Value, PluginError> {
    match params
        .get("backend")
        .and_then(Value::as_str)
        .unwrap_or("fieldcraft")
    {
        "fieldcraft" => {
            let mut params = params.clone();
            params["analysis_mode"] = json!("optimize");
            if solid {
                fieldcraft::submit_3d(&params)
            } else {
                fieldcraft::submit_2d(&params)
            }
        }
        "auto" | "native" => native::queue(params, if solid { 3 } else { 2 }, true),
        "legacy" => {
            if solid {
                optimize_3d_entry(params)
            } else {
                optimize_entry(params)
            }
        }
        _ => Err(invalid(
            "backend",
            "choose auto, fieldcraft, native or legacy",
        )),
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Point2 {
    x: f64,
    y: f64,
}

impl Point2 {
    fn distance(self, other: Self) -> f64 {
        (self.x - other.x).hypot(self.y - other.y)
    }
}

#[derive(Clone, Copy)]
struct Plane {
    origin: [f64; 3],
    x: [f64; 3],
    y: [f64; 3],
}

#[derive(Clone, Copy)]
struct Segment {
    a: Point2,
    b: Point2,
}

#[derive(Clone, Copy)]
struct Element {
    id: usize,
    i: usize,
    j: usize,
    nodes: [usize; 4],
}

struct Grid {
    nx: usize,
    ny: usize,
    x_min: f64,
    y_min: f64,
    hx: f64,
    hy: f64,
    elements: Vec<Element>,
    element_at: Vec<Option<usize>>,
    node_count: usize,
    active_nodes: Vec<bool>,
}

const VOID_STIFFNESS_THRESHOLD: f64 = 1e-6;

struct SolverWorkspace {
    used_nodes: Vec<bool>,
    constrained: Vec<bool>,
    diagonal: Vec<f64>,
    solution: Vec<f64>,
    residual: Vec<f64>,
    preconditioned: Vec<f64>,
    direction: Vec<f64>,
    product: Vec<f64>,
}

impl SolverWorkspace {
    fn new(node_count: usize) -> Self {
        let dof_count = node_count * 2;
        Self {
            used_nodes: vec![false; node_count],
            constrained: vec![false; dof_count],
            diagonal: vec![0.0; dof_count],
            solution: vec![0.0; dof_count],
            residual: vec![0.0; dof_count],
            preconditioned: vec![0.0; dof_count],
            direction: vec![0.0; dof_count],
            product: vec![0.0; dof_count],
        }
    }
}

#[derive(Clone, Copy)]
struct VoxelElement {
    id: usize,
    i: usize,
    j: usize,
    k: usize,
    nodes: [usize; 8],
}

struct VoxelGrid {
    nx: usize,
    ny: usize,
    nz: usize,
    minimum: [f64; 3],
    maximum: [f64; 3],
    step: [f64; 3],
    elements: Vec<VoxelElement>,
    element_at: Vec<Option<usize>>,
    node_count: usize,
}

struct Settings3d {
    youngs_modulus: f64,
    poisson_ratio: f64,
    force: f64,
    volume_fraction: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    iterations: usize,
    filter_radius: f64,
    density_threshold: f64,
}

struct SolverWorkspace3d {
    used_nodes: Vec<bool>,
    constrained: Vec<bool>,
    diagonal: Vec<f64>,
    solution: Vec<f64>,
    residual: Vec<f64>,
    preconditioned: Vec<f64>,
    direction: Vec<f64>,
    product: Vec<f64>,
}

impl SolverWorkspace3d {
    fn new(node_count: usize) -> Self {
        let dof_count = node_count * 3;
        Self {
            used_nodes: vec![false; node_count],
            constrained: vec![false; dof_count],
            diagonal: vec![0.0; dof_count],
            solution: vec![0.0; dof_count],
            residual: vec![0.0; dof_count],
            preconditioned: vec![0.0; dof_count],
            direction: vec![0.0; dof_count],
            product: vec![0.0; dof_count],
        }
    }
}

struct Settings {
    thickness: f64,
    youngs_modulus: f64,
    poisson_ratio: f64,
    force: f64,
    force_angle: f64,
    volume_fraction: f64,
    nx: usize,
    ny: usize,
    iterations: usize,
    filter_radius: f64,
    density_threshold: f64,
}

struct OptimizationResult {
    density: Vec<f64>,
    compliance: f64,
    iterations: usize,
}

fn invalid(field: &str, reason: impl ToString) -> PluginError {
    PluginError::InvalidInput(FieldFailure {
        field: field.into(),
        reason: reason.to_string(),
    })
}

fn cancelled() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        control::cancelled()
    }
}

fn report_progress(fraction: f32, message: &str) {
    #[cfg(test)]
    let _ = (fraction, message);
    #[cfg(not(test))]
    control::progress(fraction, message);
}

fn command(command: &str, args: Value) -> Result<Value, PluginError> {
    let reply = commands::run(command, &args.to_string())?;
    serde_json::from_str(&reply)
        .map_err(|error| invalid(command, format!("invalid command reply: {error}")))
}

fn number(params: &Value, name: &str, default: f64) -> Result<f64, PluginError> {
    let value = match params.get(name) {
        None => default,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| invalid(name, "must be a number"))?,
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid(name, "must be finite"))
    }
}

fn integer(params: &Value, name: &str, default: usize) -> Result<usize, PluginError> {
    let value = match params.get(name) {
        None => default,
        Some(value) => value
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| invalid(name, "must be a non-negative integer"))?,
    };
    Ok(value)
}

fn parse_settings(params: &Value) -> Result<Settings, PluginError> {
    let settings = Settings {
        thickness: number(params, "thickness_mm", 3.0)?,
        youngs_modulus: number(params, "youngs_modulus_mpa", 70_000.0)?,
        poisson_ratio: number(params, "poisson_ratio", 0.33)?,
        force: number(params, "force_n", 100.0)?,
        force_angle: number(params, "force_angle_deg", -90.0)?.to_radians(),
        volume_fraction: number(params, "volume_fraction", 0.4)?,
        nx: integer(params, "elements_x", 32)?,
        ny: integer(params, "elements_y", 20)?,
        iterations: integer(params, "iterations", 40)?,
        filter_radius: number(params, "filter_radius_elements", 1.5)?,
        density_threshold: number(params, "density_threshold", 0.35)?,
    };
    if !(0.01..=100.0).contains(&settings.thickness)
        || !(1.0..=10_000_000.0).contains(&settings.youngs_modulus)
        || !(0.01..=0.49).contains(&settings.poisson_ratio)
        || !(-std::f64::consts::TAU..=std::f64::consts::TAU).contains(&settings.force_angle)
        || !(0.001..=100_000_000.0).contains(&settings.force)
        || !(0.1..=0.9).contains(&settings.volume_fraction)
        || !(8..=80).contains(&settings.nx)
        || !(8..=80).contains(&settings.ny)
        || !(5..=100).contains(&settings.iterations)
        || !(1.0..=6.0).contains(&settings.filter_radius)
        || !(0.05..=0.95).contains(&settings.density_threshold)
    {
        return Err(invalid(
            "settings",
            "one or more settings are outside their supported ranges",
        ));
    }
    if settings.nx.saturating_mul(settings.ny) > 4096 {
        return Err(invalid(
            "elements_x",
            "the structured mesh may contain at most 4096 cells",
        ));
    }
    Ok(settings)
}

fn selection<'a>(params: &'a Value, key: &str, count: usize) -> Result<&'a Value, PluginError> {
    let values = params
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| invalid(key, "pick geometry in this field"))?;
    if values.len() < count || (key == "face" && values.len() != 1) {
        return Err(invalid(
            key,
            if key == "face" {
                "pick exactly one face"
            } else {
                "pick at least one edge"
            },
        ));
    }
    values
        .first()
        .ok_or_else(|| invalid(key, "pick geometry in this field"))
}

fn selection_body(selection: &Value) -> Result<&str, PluginError> {
    selection
        .get("body")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("selection", "picked geometry has no body reference"))
}

fn selection_index(selection: &Value) -> Result<usize, PluginError> {
    selection
        .get("index")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| invalid("selection", "picked geometry has no valid index"))
}

fn selection_point(selection: &Value) -> Result<[f64; 3], PluginError> {
    parse_point3(selection.get("point")).ok_or_else(|| invalid("face", "picked face has no point"))
}

fn parse_point3(value: Option<&Value>) -> Option<[f64; 3]> {
    let values = value?.as_array()?;
    if values.len() != 3 {
        return None;
    }
    Some([
        values[0].as_f64()?,
        values[1].as_f64()?,
        values[2].as_f64()?,
    ])
}

fn vector3(value: &Value, key: &str) -> Result<[f64; 3], PluginError> {
    parse_point3(value.get(key))
        .ok_or_else(|| invalid("sketch.inspect", format!("missing plane vector `{key}`")))
}

fn plane_from_sketch(reply: &Value) -> Result<Plane, PluginError> {
    let plane = reply
        .get("plane")
        .ok_or_else(|| invalid("sketch.inspect", "missing evaluated plane"))?;
    Ok(Plane {
        origin: vector3(plane, "origin")?,
        x: vector3(plane, "x_dir")?,
        y: vector3(plane, "y_dir")?,
    })
}

fn project(point: [f64; 3], plane: Plane) -> Point2 {
    let delta = [
        point[0] - plane.origin[0],
        point[1] - plane.origin[1],
        point[2] - plane.origin[2],
    ];
    Point2 {
        x: delta[0] * plane.x[0] + delta[1] * plane.x[1] + delta[2] * plane.x[2],
        y: delta[0] * plane.y[0] + delta[1] * plane.y[1] + delta[2] * plane.y[2],
    }
}

fn face_edges<'a>(edges: &'a [Value], face_name: &str) -> Vec<&'a Value> {
    edges
        .iter()
        .filter(|edge| {
            edge.get("name")
                .and_then(Value::as_str)
                .is_some_and(|name| name.split('|').any(|part| part == face_name))
        })
        .collect()
}

fn edge_polyline(edge: &Value, field: &str) -> Result<Vec<[f64; 3]>, PluginError> {
    let start =
        parse_point3(edge.get("start")).ok_or_else(|| invalid(field, "edge has no start point"))?;
    let end =
        parse_point3(edge.get("end")).ok_or_else(|| invalid(field, "edge has no end point"))?;
    let length = edge
        .get("length")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.)
        .ok_or_else(|| invalid(field, "edge has no positive length"))?;
    let delta = std::array::from_fn(|i| end[i] - start[i]);
    if (dot3(delta, delta).sqrt() - length).abs() <= length.max(1.) * 1e-6 && start != end {
        return Ok(vec![start, end]);
    }
    let points = edge
        .get("polyline")
        .and_then(Value::as_array)
        .filter(|points| (3..=1024).contains(&points.len()))
        .ok_or_else(|| {
            invalid(
                field,
                "curved edge requires bounded edge sampling from the updated SolidCraft build",
            )
        })?;
    let mut points = points
        .iter()
        .map(|p| {
            parse_point3(Some(p))
                .filter(|p| p.iter().all(|v| v.is_finite()))
                .ok_or_else(|| invalid(field, "invalid sampled edge point"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if points.first() != Some(&start) || points.last() != Some(&end) {
        return Err(invalid(field, "edge samples do not match its endpoints"));
    }
    points.dedup();
    if points.len() < 3 || (start == end && points.len() < 4) {
        return Err(invalid(field, "curved edge samples are degenerate"));
    }
    Ok(points)
}

fn edge_segments(edge: &Value, plane: Plane, field: &str) -> Result<Vec<Segment>, PluginError> {
    Ok(edge_polyline(edge, field)?
        .windows(2)
        .map(|p| Segment {
            a: project(p[0], plane),
            b: project(p[1], plane),
        })
        .collect())
}

fn point_vertex(vertices: &mut Vec<Point2>, point: Point2, tolerance: f64) -> usize {
    if let Some(index) = vertices
        .iter()
        .position(|existing| existing.distance(point) <= tolerance)
    {
        index
    } else {
        vertices.push(point);
        vertices.len() - 1
    }
}

fn boundary_polygons(edges: &[&Value], plane: Plane) -> Result<Vec<Vec<Point2>>, PluginError> {
    let mut raw = Vec::new();
    let mut scale: f64 = 1.0;
    for edge in edges {
        for segment in edge_segments(edge, plane, "face")? {
            scale = scale
                .max(segment.a.x.abs())
                .max(segment.a.y.abs())
                .max(segment.b.x.abs())
                .max(segment.b.y.abs());
            raw.push(segment);
        }
        if raw.len() > 4096 {
            return Err(invalid(
                "face",
                "face boundary exceeds the analysis sampling budget",
            ));
        }
    }
    if raw.len() < 3 {
        return Err(invalid(
            "face",
            "the selected face boundary could not be resolved",
        ));
    }
    let tolerance = scale * 1e-8;
    let mut vertices = Vec::with_capacity(raw.len());
    let mut pairs = Vec::with_capacity(raw.len());
    for segment in raw {
        let a = point_vertex(&mut vertices, segment.a, tolerance);
        let b = point_vertex(&mut vertices, segment.b, tolerance);
        pairs.push((a, b));
    }
    let mut incident = vec![Vec::<usize>::new(); vertices.len()];
    for (edge_index, (a, b)) in pairs.iter().copied().enumerate() {
        incident[a].push(edge_index);
        incident[b].push(edge_index);
    }
    if incident.iter().any(|connected| connected.len() != 2) {
        return Err(invalid(
            "face",
            "only simple polygonal face boundaries are supported",
        ));
    }
    let mut used = vec![false; pairs.len()];
    let mut polygons = Vec::new();
    for first_edge in 0..pairs.len() {
        if used[first_edge] {
            continue;
        }
        let (start, mut current) = pairs[first_edge];
        let mut previous_edge = first_edge;
        let mut polygon = vec![vertices[start]];
        used[first_edge] = true;
        let mut closed = false;
        for _ in 0..=pairs.len() {
            polygon.push(vertices[current]);
            if current == start {
                closed = true;
                break;
            }
            let next_edge = incident[current]
                .iter()
                .copied()
                .find(|candidate| *candidate != previous_edge && !used[*candidate]);
            let Some(next_edge) = next_edge else { break };
            let (a, b) = pairs[next_edge];
            current = if a == current { b } else { a };
            previous_edge = next_edge;
            used[next_edge] = true;
        }
        if !closed || polygon.len() < 4 {
            return Err(invalid(
                "face",
                "the selected face boundary is open or degenerate",
            ));
        }
        polygon.pop();
        polygons.push(polygon);
    }
    Ok(polygons)
}

fn inside_domain(point: Point2, polygons: &[Vec<Point2>]) -> bool {
    let mut inside = false;
    for polygon in polygons {
        let mut previous = polygon.len().saturating_sub(1);
        for current in 0..polygon.len() {
            let a = polygon[current];
            let b = polygon[previous];
            if (a.y > point.y) != (b.y > point.y) {
                let crossing_x = (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x;
                if point.x < crossing_x {
                    inside = !inside;
                }
            }
            previous = current;
        }
    }
    inside
}

fn build_grid(polygons: &[Vec<Point2>], nx: usize, ny: usize) -> Result<Grid, PluginError> {
    let mut points = polygons.iter().flatten();
    let first = points
        .next()
        .ok_or_else(|| invalid("face", "the selected face has no boundary"))?;
    let (mut x_min, mut x_max, mut y_min, mut y_max) = (first.x, first.x, first.y, first.y);
    for point in points {
        x_min = x_min.min(point.x);
        x_max = x_max.max(point.x);
        y_min = y_min.min(point.y);
        y_max = y_max.max(point.y);
    }
    let hx = (x_max - x_min) / nx as f64;
    let hy = (y_max - y_min) / ny as f64;
    if !hx.is_finite() || !hy.is_finite() || hx <= 1e-9 || hy <= 1e-9 {
        return Err(invalid(
            "face",
            "the selected face has a degenerate planar extent",
        ));
    }
    let node_width = nx + 1;
    let node_count = node_width.saturating_mul(ny + 1);
    let mut elements = Vec::new();
    let mut element_at = vec![None; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let center = Point2 {
                x: x_min + (i as f64 + 0.5) * hx,
                y: y_min + (j as f64 + 0.5) * hy,
            };
            if !inside_domain(center, polygons) {
                continue;
            }
            let id = elements.len();
            let lower_left = j * node_width + i;
            elements.push(Element {
                id,
                i,
                j,
                nodes: [
                    lower_left,
                    lower_left + 1,
                    lower_left + node_width + 1,
                    lower_left + node_width,
                ],
            });
            element_at[j * nx + i] = Some(id);
        }
    }
    if elements.is_empty() {
        return Err(invalid(
            "face",
            "the face is too small for the selected mesh resolution",
        ));
    }
    let mut active_nodes = vec![false; node_count];
    for element in &elements {
        for node in element.nodes {
            active_nodes[node] = true;
        }
    }
    Ok(Grid {
        nx,
        ny,
        x_min,
        y_min,
        hx,
        hy,
        elements,
        element_at,
        node_count,
        active_nodes,
    })
}

fn point_segment_distance(point: Point2, segment: Segment) -> (f64, f64) {
    let dx = segment.b.x - segment.a.x;
    let dy = segment.b.y - segment.a.y;
    let length_squared = dx * dx + dy * dy;
    if length_squared <= f64::EPSILON {
        return (point.distance(segment.a), 0.0);
    }
    let along = (((point.x - segment.a.x) * dx + (point.y - segment.a.y) * dy) / length_squared)
        .clamp(0.0, 1.0);
    (
        point.distance(Point2 {
            x: segment.a.x + along * dx,
            y: segment.a.y + along * dy,
        }),
        along,
    )
}

fn nodes_near_segments(grid: &Grid, segments: &[Segment]) -> Vec<usize> {
    let node_width = grid.nx + 1;
    let tolerance = 0.75 * grid.hx.min(grid.hy);
    let mut nodes = Vec::new();
    for j in 0..=grid.ny {
        for i in 0..=grid.nx {
            let point = Point2 {
                x: grid.x_min + i as f64 * grid.hx,
                y: grid.y_min + j as f64 * grid.hy,
            };
            let node = j * node_width + i;
            if grid.active_nodes[node]
                && segments
                    .iter()
                    .any(|segment| point_segment_distance(point, *segment).0 <= tolerance)
            {
                nodes.push(node);
            }
        }
    }
    nodes
}

fn material_stiffness(hx: f64, hy: f64, poisson: f64, scale: f64) -> [f64; 64] {
    let mut stiffness = [0.0; 64];
    let factor = scale / (1.0 - poisson * poisson);
    let constitutive = [
        [factor, factor * poisson, 0.0],
        [factor * poisson, factor, 0.0],
        [0.0, 0.0, factor * (1.0 - poisson) * 0.5],
    ];
    let gauss = 1.0 / 3.0_f64.sqrt();
    for xi in [-gauss, gauss] {
        for eta in [-gauss, gauss] {
            let dxi = [
                -0.25 * (1.0 - eta),
                0.25 * (1.0 - eta),
                0.25 * (1.0 + eta),
                -0.25 * (1.0 + eta),
            ];
            let deta = [
                -0.25 * (1.0 - xi),
                -0.25 * (1.0 + xi),
                0.25 * (1.0 + xi),
                0.25 * (1.0 - xi),
            ];
            let mut b = [[0.0; 8]; 3];
            for node in 0..4 {
                let dx = dxi[node] * 2.0 / hx;
                let dy = deta[node] * 2.0 / hy;
                b[0][node * 2] = dx;
                b[1][node * 2 + 1] = dy;
                b[2][node * 2] = dy;
                b[2][node * 2 + 1] = dx;
            }
            let det_jacobian = hx * hy * 0.25;
            for row in 0..8 {
                for column in 0..8 {
                    for a in 0..3 {
                        for c in 0..3 {
                            stiffness[row * 8 + column] +=
                                b[a][row] * constitutive[a][c] * b[c][column] * det_jacobian;
                        }
                    }
                }
            }
        }
    }
    stiffness
}

fn element_scale(density: f64) -> f64 {
    1e-9 + (1.0 - 1e-9) * density.powi(3)
}

fn precompute_element_stiffness(
    grid: &Grid,
    density: &[f64],
    protected_nodes: &[bool],
    factors: &mut [f64],
    active_elements: &mut Vec<usize>,
) {
    active_elements.clear();
    for element in &grid.elements {
        let factor = element_scale(density[element.id]);
        factors[element.id] = factor;
        if factor > VOID_STIFFNESS_THRESHOLD
            || element.nodes.iter().any(|node| protected_nodes[*node])
        {
            active_elements.push(element.id);
        }
    }
}

fn multiply(
    grid: &Grid,
    stiffness: &[f64; 64],
    factors: &[f64],
    active_elements: &[usize],
    constrained: &[bool],
    vector: &[f64],
    result: &mut [f64],
) {
    result.fill(0.0);
    for element_id in active_elements {
        let element = &grid.elements[*element_id];
        let factor = factors[element.id];
        for local_row in 0..8 {
            let global_row = element.nodes[local_row / 2] * 2 + local_row % 2;
            if constrained[global_row] {
                continue;
            }
            let mut value = 0.0;
            for local_column in 0..8 {
                let global_column = element.nodes[local_column / 2] * 2 + local_column % 2;
                value += stiffness[local_row * 8 + local_column] * vector[global_column];
            }
            result[global_row] += factor * value;
        }
    }
    for dof in 0..result.len() {
        if constrained[dof] {
            result[dof] = vector[dof];
        }
    }
}

fn solve_displacements<'a>(
    grid: &Grid,
    stiffness: &[f64; 64],
    factors: &[f64],
    active_elements: &[usize],
    fixed: &[bool],
    rhs: &[f64],
    workspace: &'a mut SolverWorkspace,
) -> Result<&'a [f64], PluginError> {
    let dof_count = grid.node_count * 2;
    workspace.constrained.copy_from_slice(fixed);
    workspace.used_nodes.fill(false);
    for element_id in active_elements {
        for node in grid.elements[*element_id].nodes {
            workspace.used_nodes[node] = true;
        }
    }
    for (node, used) in workspace.used_nodes.iter().copied().enumerate() {
        if !used {
            workspace.constrained[node * 2] = true;
            workspace.constrained[node * 2 + 1] = true;
        }
    }
    workspace.diagonal.fill(0.0);
    for element_id in active_elements {
        let element = &grid.elements[*element_id];
        let factor = factors[element.id];
        for local in 0..8 {
            let dof = element.nodes[local / 2] * 2 + local % 2;
            if !workspace.constrained[dof] {
                workspace.diagonal[dof] += factor * stiffness[local * 8 + local];
            }
        }
    }
    for (dof, is_constrained) in workspace.constrained.iter().copied().enumerate() {
        if is_constrained {
            workspace.diagonal[dof] = 1.0;
        } else if !workspace.diagonal[dof].is_finite() || workspace.diagonal[dof] <= 0.0 {
            return Err(invalid(
                "face",
                "an active mesh node has no stiffness; increase the mesh resolution",
            ));
        }
    }
    workspace.solution.fill(0.0);
    workspace.residual.copy_from_slice(rhs);
    for (dof, is_constrained) in workspace.constrained.iter().copied().enumerate() {
        if is_constrained {
            workspace.residual[dof] = 0.0;
        }
    }
    for dof in 0..dof_count {
        workspace.preconditioned[dof] = workspace.residual[dof] / workspace.diagonal[dof];
    }
    workspace
        .direction
        .copy_from_slice(&workspace.preconditioned);
    let mut residual_dot_z = dot(&workspace.residual, &workspace.preconditioned);
    let target = dot(&workspace.residual, &workspace.residual)
        .sqrt()
        .max(1.0)
        * 1e-8;
    let max_steps = (dof_count.saturating_mul(2)).clamp(80, 600);
    for step in 0..max_steps {
        if step % 40 == 0 && cancelled() {
            return Err(PluginError::Cancelled);
        }
        multiply(
            grid,
            stiffness,
            factors,
            active_elements,
            &workspace.constrained,
            &workspace.direction,
            &mut workspace.product,
        );
        let denominator = dot(&workspace.direction, &workspace.product);
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(invalid(
                "load_edges",
                "the boundary conditions do not constrain rigid-body motion",
            ));
        }
        let alpha = residual_dot_z / denominator;
        for dof in 0..dof_count {
            workspace.solution[dof] += alpha * workspace.direction[dof];
            workspace.residual[dof] -= alpha * workspace.product[dof];
        }
        if dot(&workspace.residual, &workspace.residual).sqrt() <= target {
            return Ok(&workspace.solution);
        }
        for dof in 0..dof_count {
            workspace.preconditioned[dof] = workspace.residual[dof] / workspace.diagonal[dof];
        }
        let next_dot = dot(&workspace.residual, &workspace.preconditioned);
        if !next_dot.is_finite() || residual_dot_z.abs() <= f64::MIN_POSITIVE {
            break;
        }
        let beta = next_dot / residual_dot_z;
        for dof in 0..dof_count {
            workspace.direction[dof] =
                workspace.preconditioned[dof] + beta * workspace.direction[dof];
        }
        residual_dot_z = next_dot;
    }
    let residual_norm = dot(&workspace.residual, &workspace.residual).sqrt();
    if residual_norm > target * 20.0 {
        return Err(invalid(
            "elements_x",
            "the finite-element solve did not converge; reduce the mesh resolution",
        ));
    }
    Ok(&workspace.solution)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(left, right)| left * right).sum()
}

fn element_energies(grid: &Grid, stiffness: &[f64; 64], displacement: &[f64]) -> Vec<f64> {
    grid.elements
        .iter()
        .map(|element| {
            let mut local = [0.0; 8];
            for (slot, node) in element.nodes.iter().copied().enumerate() {
                local[slot * 2] = displacement[node * 2];
                local[slot * 2 + 1] = displacement[node * 2 + 1];
            }
            let mut energy = 0.0;
            for row in 0..8 {
                for column in 0..8 {
                    energy += local[row] * stiffness[row * 8 + column] * local[column];
                }
            }
            energy.max(0.0)
        })
        .collect()
}

fn filter_sensitivities(
    grid: &Grid,
    density: &[f64],
    sensitivities: &[f64],
    radius: f64,
) -> Vec<f64> {
    let mut filtered = vec![0.0; density.len()];
    let range = radius.ceil() as isize;
    for element in &grid.elements {
        let mut sum = 0.0;
        let mut weight_sum = 0.0;
        for dj in -range..=range {
            for di in -range..=range {
                let neighbor_i = element.i as isize + di;
                let neighbor_j = element.j as isize + dj;
                if neighbor_i < 0
                    || neighbor_j < 0
                    || neighbor_i >= grid.nx as isize
                    || neighbor_j >= grid.ny as isize
                {
                    continue;
                }
                let Some(neighbor) =
                    grid.element_at[neighbor_j as usize * grid.nx + neighbor_i as usize]
                else {
                    continue;
                };
                let weight = radius - ((di * di + dj * dj) as f64).sqrt();
                if weight > 0.0 {
                    sum += weight * density[neighbor] * sensitivities[neighbor];
                    weight_sum += weight;
                }
            }
        }
        filtered[element.id] =
            sum / weight_sum.max(f64::MIN_POSITIVE) / density[element.id].max(1e-3);
    }
    filtered
}

fn update_density(density: &[f64], sensitivities: &[f64], volume_fraction: f64) -> Vec<f64> {
    let mut lower = 0.0;
    let mut upper = 1e9;
    let move_limit = 0.2;
    let mut updated = density.to_vec();
    for _ in 0..55 {
        let multiplier = (lower + upper) * 0.5;
        for index in 0..density.len() {
            let sensitivity = sensitivities[index].min(-1e-12);
            let trial = density[index] * (-sensitivity / multiplier).sqrt();
            updated[index] = trial.clamp(
                (density[index] - move_limit).max(0.001),
                (density[index] + move_limit).min(1.0),
            );
        }
        let average = updated.iter().sum::<f64>() / updated.len().max(1) as f64;
        if average > volume_fraction {
            lower = multiplier;
        } else {
            upper = multiplier;
        }
    }
    updated
}

fn optimize(
    grid: &Grid,
    settings: &Settings,
    fixed_nodes: &[usize],
    load_nodes: &[usize],
) -> Result<OptimizationResult, PluginError> {
    if fixed_nodes.is_empty() || load_nodes.is_empty() {
        return Err(invalid(
            "fixed_edges",
            "picked edges must intersect nodes of the face mesh; try increasing the mesh resolution",
        ));
    }
    let dof_count = grid.node_count * 2;
    let mut fixed = vec![false; dof_count];
    for node in fixed_nodes {
        fixed[node * 2] = true;
        fixed[node * 2 + 1] = true;
    }
    let mut protected_nodes = vec![false; grid.node_count];
    for node in fixed_nodes.iter().chain(load_nodes) {
        protected_nodes[*node] = true;
    }
    let mut rhs = vec![0.0; dof_count];
    let fx = settings.force * settings.force_angle.cos() / load_nodes.len() as f64;
    let fy = settings.force * settings.force_angle.sin() / load_nodes.len() as f64;
    for node in load_nodes {
        rhs[node * 2] += fx;
        rhs[node * 2 + 1] += fy;
    }
    let stiffness = material_stiffness(
        grid.hx,
        grid.hy,
        settings.poisson_ratio,
        settings.youngs_modulus * settings.thickness,
    );
    let mut density = vec![1.0; grid.elements.len()];
    let mut factors = vec![0.0; grid.elements.len()];
    let mut active_elements = Vec::with_capacity(grid.elements.len());
    let mut workspace = SolverWorkspace::new(grid.node_count);
    let mut completed = 0;
    for iteration in 0..settings.iterations {
        if cancelled() {
            return Err(PluginError::Cancelled);
        }
        precompute_element_stiffness(
            grid,
            &density,
            &protected_nodes,
            &mut factors,
            &mut active_elements,
        );
        let displacement = solve_displacements(
            grid,
            &stiffness,
            &factors,
            &active_elements,
            &fixed,
            &rhs,
            &mut workspace,
        )?;
        let energies = element_energies(grid, &stiffness, displacement);
        let sensitivities: Vec<f64> = density
            .iter()
            .zip(&energies)
            .map(|(rho, energy)| -3.0 * (1.0 - 1e-9) * rho.powi(2) * energy)
            .collect();
        let filtered = filter_sensitivities(grid, &density, &sensitivities, settings.filter_radius);
        let next = update_density(&density, &filtered, settings.volume_fraction);
        let change = density
            .iter()
            .zip(&next)
            .map(|(old, new)| (old - new).abs())
            .fold(0.0, f64::max);
        density = next;
        completed = iteration + 1;
        report_progress(
            (completed as f32) / (settings.iterations as f32),
            &format!("SIMP iteration {completed}/{}", settings.iterations),
        );
        if change < 0.01 {
            break;
        }
    }
    precompute_element_stiffness(
        grid,
        &density,
        &protected_nodes,
        &mut factors,
        &mut active_elements,
    );
    let displacement = solve_displacements(
        grid,
        &stiffness,
        &factors,
        &active_elements,
        &fixed,
        &rhs,
        &mut workspace,
    )?;
    let final_compliance = dot(&rhs, displacement);
    if !final_compliance.is_finite() || final_compliance <= 0.0 {
        return Err(invalid(
            "load_edges",
            "the model has no positive finite compliance; check the selected edges and force",
        ));
    }
    Ok(OptimizationResult {
        density,
        compliance: final_compliance,
        iterations: completed,
    })
}

fn is_domain_boundary(grid: &Grid, element: Element) -> bool {
    let neighbors = [
        (element.i.checked_sub(1), Some(element.j)),
        (
            element.i.checked_add(1).filter(|i| *i < grid.nx),
            Some(element.j),
        ),
        (Some(element.i), element.j.checked_sub(1)),
        (
            Some(element.i),
            element.j.checked_add(1).filter(|j| *j < grid.ny),
        ),
    ];
    neighbors.iter().any(|(i, j)| match (i, j) {
        (Some(i), Some(j)) => grid.element_at[*j * grid.nx + *i].is_none(),
        _ => true,
    })
}

fn cut_mask(
    grid: &Grid,
    result: &OptimizationResult,
    threshold: f64,
    fixed_nodes: &[usize],
    load_nodes: &[usize],
) -> Vec<bool> {
    let mut protected_nodes = vec![false; grid.node_count];
    for node in fixed_nodes.iter().chain(load_nodes) {
        protected_nodes[*node] = true;
    }
    grid.elements
        .iter()
        .map(|element| {
            let touches_boundary = is_domain_boundary(grid, *element);
            let touches_constraint = element.nodes.iter().any(|node| protected_nodes[*node]);
            result.density[element.id] < threshold && !touches_boundary && !touches_constraint
        })
        .collect()
}

fn components(grid: &Grid, mask: &[bool]) -> Vec<Vec<usize>> {
    let mut seen = vec![false; mask.len()];
    let mut result = Vec::new();
    for element in &grid.elements {
        if !mask[element.id] || seen[element.id] {
            continue;
        }
        let mut component = Vec::new();
        let mut pending = vec![element.id];
        seen[element.id] = true;
        while let Some(id) = pending.pop() {
            component.push(id);
            let current = grid.elements[id];
            let neighbors = [
                current.i.checked_sub(1).map(|i| current.j * grid.nx + i),
                current
                    .i
                    .checked_add(1)
                    .filter(|i| *i < grid.nx)
                    .map(|i| current.j * grid.nx + i),
                current.j.checked_sub(1).map(|j| j * grid.nx + current.i),
                current
                    .j
                    .checked_add(1)
                    .filter(|j| *j < grid.ny)
                    .map(|j| j * grid.nx + current.i),
            ];
            for slot in neighbors.into_iter().flatten() {
                if let Some(neighbor) = grid.element_at[slot]
                    && mask[neighbor]
                    && !seen[neighbor]
                {
                    seen[neighbor] = true;
                    pending.push(neighbor);
                }
            }
        }
        result.push(component);
    }
    result
}

#[derive(Clone, Copy)]
struct GridEdge {
    start: (usize, usize),
    end: (usize, usize),
}

fn component_loops(grid: &Grid, component: &[usize]) -> Result<Vec<Vec<Point2>>, PluginError> {
    let member: HashMap<usize, ()> = component.iter().copied().map(|id| (id, ())).collect();
    let mut edges = Vec::new();
    for id in component {
        let element = grid.elements[*id];
        let i = element.i;
        let j = element.j;
        let neighbors = [
            (
                i.checked_sub(1).map(|x| j * grid.nx + x),
                GridEdge {
                    start: (i, j),
                    end: (i, j + 1),
                },
            ),
            (
                i.checked_add(1)
                    .filter(|x| *x < grid.nx)
                    .map(|x| j * grid.nx + x),
                GridEdge {
                    start: (i + 1, j + 1),
                    end: (i + 1, j),
                },
            ),
            (
                j.checked_sub(1).map(|y| y * grid.nx + i),
                GridEdge {
                    start: (i + 1, j),
                    end: (i, j),
                },
            ),
            (
                j.checked_add(1)
                    .filter(|y| *y < grid.ny)
                    .map(|y| y * grid.nx + i),
                GridEdge {
                    start: (i, j + 1),
                    end: (i + 1, j + 1),
                },
            ),
        ];
        for (neighbor_slot, edge) in neighbors {
            let connected = neighbor_slot
                .and_then(|slot| grid.element_at[slot])
                .is_some_and(|neighbor| member.contains_key(&neighbor));
            if !connected {
                edges.push(edge);
            }
        }
    }
    let mut outgoing: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (index, edge) in edges.iter().enumerate() {
        outgoing.entry(edge.start).or_default().push(index);
    }
    let mut used = vec![false; edges.len()];
    let mut loops = Vec::new();
    for first in 0..edges.len() {
        if used[first] {
            continue;
        }
        let start = edges[first].start;
        let mut current = first;
        let mut points = Vec::new();
        let mut closed = false;
        for _ in 0..=edges.len() {
            let edge = edges[current];
            if used[current] {
                break;
            }
            used[current] = true;
            points.push(Point2 {
                x: grid.x_min + edge.start.0 as f64 * grid.hx,
                y: grid.y_min + edge.start.1 as f64 * grid.hy,
            });
            if edge.end == start {
                closed = true;
                break;
            }
            let next = outgoing.get(&edge.end).and_then(|candidates| {
                candidates
                    .iter()
                    .copied()
                    .find(|candidate| !used[*candidate])
            });
            let Some(next) = next else { break };
            current = next;
        }
        if !closed || points.len() < 4 {
            return Err(invalid(
                "density_threshold",
                "the cut pattern has a non-simple boundary; change the threshold or mesh resolution",
            ));
        }
        loops.push(points);
    }
    Ok(loops)
}

fn cut_loops(grid: &Grid, mask: &[bool]) -> Result<Vec<Vec<Point2>>, PluginError> {
    let mut loops = Vec::new();
    for component in components(grid, mask) {
        loops.extend(component_loops(grid, &component)?);
        if loops.len() > 256 {
            return Err(invalid(
                "density_threshold",
                "the cut pattern has more than 256 separate loops; lower the mesh resolution",
            ));
        }
    }
    Ok(loops)
}

fn selected_edges(
    selections: &Value,
    edge_replies: &[Value],
    body_name: &str,
    face_name: &str,
    plane: Plane,
    field: &str,
) -> Result<Vec<Segment>, PluginError> {
    let picks = selections
        .get(field)
        .and_then(Value::as_array)
        .ok_or_else(|| invalid(field, "pick one or more edges"))?;
    if picks.is_empty() {
        return Err(invalid(field, "pick one or more edges"));
    }
    let mut result = Vec::with_capacity(picks.len());
    for pick in picks {
        if selection_body(pick)? != body_name {
            return Err(invalid(
                field,
                "picked edges must belong to the selected face's body",
            ));
        }
        let index = selection_index(pick)?;
        let edge = edge_replies
            .iter()
            .find(|edge| edge.get("index").and_then(Value::as_u64) == Some(index as u64))
            .ok_or_else(|| invalid(field, "a picked edge no longer exists on the selected body"))?;
        let name = edge.get("name").and_then(Value::as_str).unwrap_or_default();
        if !name.split('|').any(|part| part == face_name) {
            return Err(invalid(
                field,
                "fixed and load edges must border the selected face",
            ));
        }
        result.extend(edge_segments(edge, plane, field)?);
    }
    Ok(result)
}

fn matched_thickness(faces: &[Value], face: &Value, expected: f64) -> Result<f64, PluginError> {
    let normal = parse_point3(face.get("plane_normal"))
        .ok_or_else(|| invalid("face", "select a planar face"))?;
    let point = parse_point3(face.get("point"))
        .ok_or_else(|| invalid("face", "the selected face has no point"))?;
    let area = face
        .get("area")
        .and_then(Value::as_f64)
        .ok_or_else(|| invalid("face", "the selected face has no area"))?;
    let mut opposing: Option<(f64, f64)> = None;
    for candidate in faces {
        let Some(candidate_normal) = parse_point3(candidate.get("plane_normal")) else {
            continue;
        };
        let alignment = (0..3)
            .map(|axis| normal[axis] * candidate_normal[axis])
            .sum::<f64>();
        if alignment > -0.999 {
            continue;
        }
        let candidate_area = candidate.get("area").and_then(Value::as_f64).unwrap_or(0.0);
        if candidate_area < area * 0.5 {
            continue;
        }
        let Some(candidate_point) = parse_point3(candidate.get("point")) else {
            continue;
        };
        let separation = (0..3)
            .map(|axis| (candidate_point[axis] - point[axis]) * normal[axis])
            .sum::<f64>()
            .abs();
        if separation <= 1e-6 {
            continue;
        }
        if opposing.is_none_or(|(best_area, best_separation)| {
            candidate_area > best_area
                || (candidate_area == best_area && separation < best_separation)
        }) {
            opposing = Some((candidate_area, separation));
        }
    }
    let measured = opposing.map(|(_, separation)| separation).ok_or_else(|| {
        invalid(
            "face",
            "no opposing planar face of comparable area was found",
        )
    })?;
    let tolerance = (expected * 0.02).max(0.02);
    if (measured - expected).abs() > tolerance {
        return Err(invalid(
            "thickness_mm",
            format!(
                "the selected face's measured thickness is {measured:.4} mm, not {expected:.4} mm"
            ),
        ));
    }
    Ok(measured)
}

fn optimize_entry(params: &Value) -> Result<Value, PluginError> {
    let settings = parse_settings(params)?;
    let face_pick = selection(params, "face", 1)?;
    let body_name = selection_body(face_pick)?.to_owned();
    let face_index = selection_index(face_pick)?;
    let face_point = selection_point(face_pick)?;
    let faces = command("model.faces", json!({"body": body_name}))?;
    let face_list = faces
        .get("faces")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("face", "the selected body returned no faces"))?;
    let face = face_list
        .iter()
        .find(|face| face.get("index").and_then(Value::as_u64) == Some(face_index as u64))
        .ok_or_else(|| invalid("face", "the picked face no longer exists"))?;
    let face_name = face
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("face", "the selected face has no stable name"))?;
    if face.get("plane_normal").and_then(Value::as_array).is_none() {
        return Err(invalid("face", "select a planar face"));
    }
    let measured_thickness = matched_thickness(face_list, face, settings.thickness)?;
    let edges_reply = command("model.edges", json!({"body": body_name}))?;
    let edge_replies = edges_reply
        .get("edges")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("face", "the selected body returned no edges"))?;
    let create = command(
        "sketch.create",
        json!({"plane":{"face":face_point,"body":body_name,"index":face_index},"project_edges":false,"name":"Topology Optimization"}),
    )?;
    let sketch_id = create
        .get("sketch")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("sketch.create", "the host did not return the new sketch id"))?;
    let sketch = command("sketch.inspect", json!({"sketch": sketch_id}))?;
    let plane = plane_from_sketch(&sketch)?;
    let boundary_edges = face_edges(edge_replies, face_name);
    let polygons = boundary_polygons(&boundary_edges, plane)?;
    let grid = build_grid(&polygons, settings.nx, settings.ny)?;
    let fixed_segments = selected_edges(
        params,
        edge_replies,
        &body_name,
        face_name,
        plane,
        "fixed_edges",
    )?;
    let load_segments = selected_edges(
        params,
        edge_replies,
        &body_name,
        face_name,
        plane,
        "load_edges",
    )?;
    let fixed_nodes = nodes_near_segments(&grid, &fixed_segments);
    let load_nodes = nodes_near_segments(&grid, &load_segments);
    let result = optimize(&grid, &settings, &fixed_nodes, &load_nodes)?;
    let mask = cut_mask(
        &grid,
        &result,
        settings.density_threshold,
        &fixed_nodes,
        &load_nodes,
    );
    let removed = mask.iter().filter(|removed| **removed).count();
    if removed == 0 {
        return Err(invalid(
            "density_threshold",
            "no cells fell below this cut threshold; raise it or reduce the target volume fraction",
        ));
    }
    let loops = cut_loops(&grid, &mask)?;
    let mut curve_count = 0usize;
    for (loop_index, points) in loops.iter().enumerate() {
        if cancelled() {
            return Err(PluginError::Cancelled);
        }
        let coordinates: Vec<[f64; 2]> = points.iter().map(|point| [point.x, point.y]).collect();
        curve_count += points.len();
        if curve_count > 20_000 {
            return Err(invalid(
                "elements_x",
                "the cut pattern is too detailed; reduce the mesh resolution",
            ));
        }
        command(
            "sketch.line",
            json!({"sketch":sketch_id,"points":coordinates,"closed":true,"ids":(0..points.len()).map(|point|format!("TO{loop_index}_{point}")).collect::<Vec<_>>()}),
        )?;
    }
    command("sketch.finish", json!({"restore_marker": true}))?;
    let cut = command(
        "solid.extrude",
        json!({"sketch":sketch_id,"through_all":true,"direction":"symmetric","operation":"cut","targets":[body_name],"name":"Topology Optimization Cut"}),
    )?;
    let actual_fraction = result.density.iter().sum::<f64>() / result.density.len() as f64;
    Ok(json!({
        "body": body_name,
        "face": face_index,
        "elements": grid.elements.len(),
        "iterations": result.iterations,
        "compliance_n_mm": result.compliance,
        "target_volume_fraction": settings.volume_fraction,
        "optimized_density_fraction": actual_fraction,
        "thresholded_grid_solid_fraction": 1.0 - removed as f64 / grid.elements.len() as f64,
        "removed_cells": removed,
        "cut_loops": loops.len(),
        "thickness_mm": settings.thickness,
        "measured_thickness_mm": measured_thickness,
        "youngs_modulus_mpa": settings.youngs_modulus,
        "cut": cut
    }))
}

fn parse_settings_3d(params: &Value) -> Result<Settings3d, PluginError> {
    let settings = Settings3d {
        youngs_modulus: number(params, "youngs_modulus_mpa", 70_000.0)?,
        poisson_ratio: number(params, "poisson_ratio", 0.3)?,
        force: number(params, "force_n", 100.0)?,
        volume_fraction: number(params, "volume_fraction", 0.4)?,
        nx: integer(params, "elements_x", 10)?,
        ny: integer(params, "elements_y", 10)?,
        nz: integer(params, "elements_z", 10)?,
        iterations: integer(params, "iterations", 20)?,
        filter_radius: number(params, "filter_radius_elements", 1.5)?,
        density_threshold: number(params, "density_threshold", 0.35)?,
    };
    let cell_count = settings
        .nx
        .checked_mul(settings.ny)
        .and_then(|count| count.checked_mul(settings.nz));
    if !(1.0..=10_000_000.0).contains(&settings.youngs_modulus)
        || !(0.01..0.49).contains(&settings.poisson_ratio)
        || !(0.001..=100_000_000.0).contains(&settings.force)
        || !(0.1..=0.9).contains(&settings.volume_fraction)
        || !(3..=32).contains(&settings.nx)
        || !(3..=32).contains(&settings.ny)
        || !(3..=32).contains(&settings.nz)
        || !(1..=50).contains(&settings.iterations)
        || !(1.0..=4.0).contains(&settings.filter_radius)
        || !(0.05..=0.95).contains(&settings.density_threshold)
        || cell_count.is_none_or(|count| count > 4096)
    {
        return Err(invalid(
            "settings",
            "one or more 3D settings are outside their supported ranges",
        ));
    }
    Ok(settings)
}

fn subtract3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn ray_hits_triangle(point: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    let direction = [1.0, 0.3713906763541037, 0.6947465906068658];
    let edge1 = subtract3(b, a);
    let edge2 = subtract3(c, a);
    let cross = cross3(direction, edge2);
    let determinant = dot3(edge1, cross);
    if determinant.abs() < 1e-12 {
        return false;
    }
    let inverse = 1.0 / determinant;
    let offset = subtract3(point, a);
    let u = inverse * dot3(offset, cross);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = cross3(offset, edge1);
    let v = inverse * dot3(direction, q);
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    inverse * dot3(edge2, q) > 1e-9
}

fn inside_triangle_mesh(point: [f64; 3], positions: &[[f64; 3]], triangles: &[[usize; 3]]) -> bool {
    triangles
        .iter()
        .filter(|triangle| {
            ray_hits_triangle(
                point,
                positions[triangle[0]],
                positions[triangle[1]],
                positions[triangle[2]],
            )
        })
        .count()
        % 2
        == 1
}

fn build_voxel_grid(mesh: &Value, settings: &Settings3d) -> Result<VoxelGrid, PluginError> {
    let position_values = mesh
        .get("positions")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("model.mesh", "mesh has no positions"))?;
    let triangle_values = mesh
        .get("triangles")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("model.mesh", "mesh has no triangles"))?;
    let mut positions = Vec::with_capacity(position_values.len());
    for point in position_values {
        positions.push(
            parse_point3(Some(point))
                .ok_or_else(|| invalid("model.mesh", "mesh contains an invalid vertex"))?,
        );
    }
    let mut triangles = Vec::with_capacity(triangle_values.len());
    for triangle in triangle_values {
        let indices = triangle
            .as_array()
            .ok_or_else(|| invalid("model.mesh", "mesh contains an invalid triangle"))?;
        if indices.len() != 3 {
            return Err(invalid("model.mesh", "mesh contains an invalid triangle"));
        }
        let mut parsed = [0usize; 3];
        for (slot, value) in indices.iter().enumerate() {
            parsed[slot] = value
                .as_u64()
                .and_then(|index| usize::try_from(index).ok())
                .filter(|index| *index < positions.len())
                .ok_or_else(|| invalid("model.mesh", "mesh triangle index is out of range"))?;
        }
        triangles.push(parsed);
    }
    if positions.len() < 4 || triangles.len() < 4 {
        return Err(invalid(
            "model.mesh",
            "a closed solid mesh is required for 3D optimization",
        ));
    }
    let first = *positions
        .first()
        .ok_or_else(|| invalid("model.mesh", "mesh has no positions"))?;
    let mut minimum = first;
    let mut maximum = first;
    for point in &positions {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(point[axis]);
            maximum[axis] = maximum[axis].max(point[axis]);
        }
    }
    let dimensions = [settings.nx, settings.ny, settings.nz];
    let mut step = [0.0; 3];
    for axis in 0..3 {
        step[axis] = (maximum[axis] - minimum[axis]) / dimensions[axis] as f64;
        if !step[axis].is_finite() || step[axis] <= 1e-9 {
            return Err(invalid("model.mesh", "body has a degenerate 3D extent"));
        }
    }
    let node_count = (settings.nx + 1)
        .checked_mul(settings.ny + 1)
        .and_then(|count| count.checked_mul(settings.nz + 1))
        .ok_or_else(|| invalid("settings", "3D mesh dimensions overflow"))?;
    let cell_count = settings.nx * settings.ny * settings.nz;
    let mut elements = Vec::with_capacity(cell_count);
    let mut element_at = vec![None; cell_count];
    let node = |i: usize, j: usize, k: usize| {
        i * (settings.ny + 1) * (settings.nz + 1) + j * (settings.nz + 1) + k
    };
    for k in 0..settings.nz {
        for j in 0..settings.ny {
            for i in 0..settings.nx {
                let center = [
                    minimum[0] + (i as f64 + 0.5) * step[0],
                    minimum[1] + (j as f64 + 0.5) * step[1],
                    minimum[2] + (k as f64 + 0.5) * step[2],
                ];
                if !inside_triangle_mesh(center, &positions, &triangles) {
                    continue;
                }
                let id = elements.len();
                elements.push(VoxelElement {
                    id,
                    i,
                    j,
                    k,
                    nodes: [
                        node(i, j, k),
                        node(i + 1, j, k),
                        node(i + 1, j + 1, k),
                        node(i, j + 1, k),
                        node(i, j, k + 1),
                        node(i + 1, j, k + 1),
                        node(i + 1, j + 1, k + 1),
                        node(i, j + 1, k + 1),
                    ],
                });
                element_at[i + j * settings.nx + k * settings.nx * settings.ny] = Some(id);
            }
        }
    }
    if elements.is_empty() {
        return Err(invalid(
            "model.mesh",
            "the surface mesh enclosed no cells at this resolution",
        ));
    }
    Ok(VoxelGrid {
        nx: settings.nx,
        ny: settings.ny,
        nz: settings.nz,
        minimum,
        maximum,
        step,
        elements,
        element_at,
        node_count,
    })
}

fn hexahedral_stiffness(
    hx: f64,
    hy: f64,
    hz: f64,
    poisson: f64,
    youngs_modulus: f64,
) -> [f64; 576] {
    let mut stiffness = [0.0; 576];
    let factor = youngs_modulus / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let mut constitutive = [[0.0; 6]; 6];
    for (axis, row) in constitutive.iter_mut().take(3).enumerate() {
        row[axis] = factor * (1.0 - poisson);
        for (other, value) in row.iter_mut().take(3).enumerate() {
            if axis != other {
                *value = factor * poisson;
            }
        }
    }
    for (shear, row) in constitutive.iter_mut().enumerate().skip(3) {
        row[shear] = factor * (1.0 - 2.0 * poisson) * 0.5;
    }
    let signs = [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ];
    let gauss = 1.0 / 3.0_f64.sqrt();
    for xi in [-gauss, gauss] {
        for eta in [-gauss, gauss] {
            for zeta in [-gauss, gauss] {
                let mut b = [[0.0; 24]; 6];
                for (node, (sx, sy, sz)) in signs.iter().copied().enumerate() {
                    let derivative_x = sx * (1.0 + sy * eta) * (1.0 + sz * zeta) / (4.0 * hx);
                    let derivative_y = sy * (1.0 + sx * xi) * (1.0 + sz * zeta) / (4.0 * hy);
                    let derivative_z = sz * (1.0 + sx * xi) * (1.0 + sy * eta) / (4.0 * hz);
                    let column = node * 3;
                    b[0][column] = derivative_x;
                    b[1][column + 1] = derivative_y;
                    b[2][column + 2] = derivative_z;
                    b[3][column] = derivative_y;
                    b[3][column + 1] = derivative_x;
                    b[4][column + 1] = derivative_z;
                    b[4][column + 2] = derivative_y;
                    b[5][column] = derivative_z;
                    b[5][column + 2] = derivative_x;
                }
                let mut cb = [[0.0; 24]; 6];
                for row in 0..6 {
                    for column in 0..24 {
                        for inner in 0..6 {
                            cb[row][column] += constitutive[row][inner] * b[inner][column];
                        }
                    }
                }
                let integration = hx * hy * hz * 0.125;
                for row in 0..24 {
                    for column in 0..24 {
                        for strain in 0..6 {
                            stiffness[row * 24 + column] +=
                                b[strain][row] * cb[strain][column] * integration;
                        }
                    }
                }
            }
        }
    }
    stiffness
}

fn element_factor(density: f64) -> f64 {
    1e-9 + (1.0 - 1e-9) * density.powi(3)
}

fn prepare_voxel_stiffness(
    grid: &VoxelGrid,
    density: &[f64],
    protected: &[bool],
    factors: &mut [f64],
    active: &mut Vec<usize>,
) {
    active.clear();
    for element in &grid.elements {
        let factor = element_factor(density[element.id]);
        factors[element.id] = factor;
        if factor > VOID_STIFFNESS_THRESHOLD || protected[element.id] {
            active.push(element.id);
        }
    }
}

fn multiply_voxels(
    grid: &VoxelGrid,
    stiffness: &[f64; 576],
    factors: &[f64],
    active: &[usize],
    constrained: &[bool],
    vector: &[f64],
    result: &mut [f64],
) {
    result.fill(0.0);
    for element_id in active {
        let element = &grid.elements[*element_id];
        let factor = factors[element.id];
        for local_row in 0..24 {
            let global_row = element.nodes[local_row / 3] * 3 + local_row % 3;
            if constrained[global_row] {
                continue;
            }
            let mut value = 0.0;
            for local_column in 0..24 {
                let global_column = element.nodes[local_column / 3] * 3 + local_column % 3;
                value += stiffness[local_row * 24 + local_column] * vector[global_column];
            }
            result[global_row] += factor * value;
        }
    }
    for dof in 0..result.len() {
        if constrained[dof] {
            result[dof] = vector[dof];
        }
    }
}

fn solve_displacements_3d<'a>(
    grid: &VoxelGrid,
    stiffness: &[f64; 576],
    factors: &[f64],
    active: &[usize],
    fixed: &[bool],
    rhs: &[f64],
    workspace: &'a mut SolverWorkspace3d,
) -> Result<&'a [f64], PluginError> {
    workspace.constrained.copy_from_slice(fixed);
    workspace.used_nodes.fill(false);
    for element_id in active {
        for node in grid.elements[*element_id].nodes {
            workspace.used_nodes[node] = true;
        }
    }
    for (node, used) in workspace.used_nodes.iter().copied().enumerate() {
        if !used {
            workspace.constrained[node * 3..node * 3 + 3].fill(true);
        }
    }
    workspace.diagonal.fill(0.0);
    for element_id in active {
        let element = &grid.elements[*element_id];
        let factor = factors[element.id];
        for local in 0..24 {
            let dof = element.nodes[local / 3] * 3 + local % 3;
            if !workspace.constrained[dof] {
                workspace.diagonal[dof] += factor * stiffness[local * 24 + local];
            }
        }
    }
    for (dof, constrained) in workspace.constrained.iter().copied().enumerate() {
        if constrained {
            workspace.diagonal[dof] = 1.0;
        } else if !workspace.diagonal[dof].is_finite() || workspace.diagonal[dof] <= 0.0 {
            return Err(invalid("mesh", "an active 3D mesh node has no stiffness"));
        }
    }
    workspace.solution.fill(0.0);
    workspace.residual.copy_from_slice(rhs);
    for (dof, constrained) in workspace.constrained.iter().copied().enumerate() {
        if constrained {
            workspace.residual[dof] = 0.0;
        }
    }
    for dof in 0..rhs.len() {
        workspace.preconditioned[dof] = workspace.residual[dof] / workspace.diagonal[dof];
    }
    workspace
        .direction
        .copy_from_slice(&workspace.preconditioned);
    let mut residual_dot_z = dot(&workspace.residual, &workspace.preconditioned);
    let target = dot(&workspace.residual, &workspace.residual)
        .sqrt()
        .max(1e-12)
        * 1e-8;
    let max_steps = (rhs.len() * 2).clamp(100, 600);
    for step in 0..max_steps {
        if step % 40 == 0 && cancelled() {
            return Err(PluginError::Cancelled);
        }
        multiply_voxels(
            grid,
            stiffness,
            factors,
            active,
            &workspace.constrained,
            &workspace.direction,
            &mut workspace.product,
        );
        let denominator = dot(&workspace.direction, &workspace.product);
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(invalid(
                "load_face",
                "the boundary conditions do not constrain 3D rigid-body motion",
            ));
        }
        let alpha = residual_dot_z / denominator;
        for dof in 0..rhs.len() {
            workspace.solution[dof] += alpha * workspace.direction[dof];
            workspace.residual[dof] -= alpha * workspace.product[dof];
        }
        if dot(&workspace.residual, &workspace.residual).sqrt() <= target {
            return Ok(&workspace.solution);
        }
        for dof in 0..rhs.len() {
            workspace.preconditioned[dof] = workspace.residual[dof] / workspace.diagonal[dof];
        }
        let next_dot = dot(&workspace.residual, &workspace.preconditioned);
        if !next_dot.is_finite() || residual_dot_z.abs() <= f64::MIN_POSITIVE {
            break;
        }
        let beta = next_dot / residual_dot_z;
        for dof in 0..rhs.len() {
            workspace.direction[dof] =
                workspace.preconditioned[dof] + beta * workspace.direction[dof];
        }
        residual_dot_z = next_dot;
    }
    if dot(&workspace.residual, &workspace.residual).sqrt() > target * 20.0 {
        return Err(invalid(
            "mesh",
            "the 3D finite-element solve did not converge; reduce the voxel resolution",
        ));
    }
    Ok(&workspace.solution)
}

fn voxel_element_energies(
    grid: &VoxelGrid,
    stiffness: &[f64; 576],
    displacement: &[f64],
) -> Vec<f64> {
    grid.elements
        .iter()
        .map(|element| {
            let mut local = [0.0; 24];
            for (slot, node) in element.nodes.iter().copied().enumerate() {
                local[slot * 3..slot * 3 + 3]
                    .copy_from_slice(&displacement[node * 3..node * 3 + 3]);
            }
            let mut energy = 0.0;
            for row in 0..24 {
                for column in 0..24 {
                    energy += local[row] * stiffness[row * 24 + column] * local[column];
                }
            }
            energy.max(0.0)
        })
        .collect()
}

fn filter_voxel_sensitivities(
    grid: &VoxelGrid,
    density: &[f64],
    sensitivities: &[f64],
    radius: f64,
) -> Vec<f64> {
    let span = radius.ceil() as isize;
    let mut filtered = vec![0.0; grid.elements.len()];
    for element in &grid.elements {
        let mut weighted = 0.0;
        let mut total_weight = 0.0;
        for dz in -span..=span {
            for dy in -span..=span {
                for dx in -span..=span {
                    let distance = ((dx * dx + dy * dy + dz * dz) as f64).sqrt();
                    let weight = (radius - distance).max(0.0);
                    if weight <= 0.0 {
                        continue;
                    }
                    let i = element.i as isize + dx;
                    let j = element.j as isize + dy;
                    let k = element.k as isize + dz;
                    if i < 0
                        || j < 0
                        || k < 0
                        || i >= grid.nx as isize
                        || j >= grid.ny as isize
                        || k >= grid.nz as isize
                    {
                        continue;
                    }
                    let slot = i as usize + j as usize * grid.nx + k as usize * grid.nx * grid.ny;
                    let Some(neighbor) = grid.element_at[slot] else {
                        continue;
                    };
                    weighted += weight * density[neighbor] * sensitivities[neighbor];
                    total_weight += weight;
                }
            }
        }
        filtered[element.id] = weighted / (total_weight * density[element.id].max(1e-3));
    }
    filtered
}

fn update_voxel_density(
    density: &[f64],
    sensitivities: &[f64],
    protected: &[bool],
    volume_fraction: f64,
) -> Vec<f64> {
    let mut lower = 0.0;
    let mut upper = 1e9;
    let mut updated = vec![0.0; density.len()];
    for _ in 0..50 {
        let multiplier = (lower + upper) * 0.5;
        let mut sum = 0.0;
        for index in 0..density.len() {
            if protected[index] {
                updated[index] = 1.0;
            } else {
                let sensitivity = sensitivities[index].min(-1e-12);
                let trial = density[index] * (-sensitivity / multiplier).sqrt();
                updated[index] = trial.clamp(
                    (density[index] - 0.2).max(0.001),
                    (density[index] + 0.2).min(1.0),
                );
            }
            sum += updated[index];
        }
        if sum > volume_fraction * density.len() as f64 {
            lower = multiplier;
        } else {
            upper = multiplier;
        }
    }
    updated
}

fn voxel_is_boundary(grid: &VoxelGrid, element: &VoxelElement) -> bool {
    let neighbors = [
        element
            .i
            .checked_sub(1)
            .map(|i| i + element.j * grid.nx + element.k * grid.nx * grid.ny),
        element
            .i
            .checked_add(1)
            .filter(|i| *i < grid.nx)
            .map(|i| i + element.j * grid.nx + element.k * grid.nx * grid.ny),
        element
            .j
            .checked_sub(1)
            .map(|j| element.i + j * grid.nx + element.k * grid.nx * grid.ny),
        element
            .j
            .checked_add(1)
            .filter(|j| *j < grid.ny)
            .map(|j| element.i + j * grid.nx + element.k * grid.nx * grid.ny),
        element
            .k
            .checked_sub(1)
            .map(|k| element.i + element.j * grid.nx + k * grid.nx * grid.ny),
        element
            .k
            .checked_add(1)
            .filter(|k| *k < grid.nz)
            .map(|k| element.i + element.j * grid.nx + k * grid.nx * grid.ny),
    ];
    neighbors
        .iter()
        .any(|slot| slot.and_then(|slot| grid.element_at[slot]).is_none())
}

fn optimize_voxels(
    grid: &VoxelGrid,
    settings: &Settings3d,
    fixed: &[bool],
    rhs: &[f64],
    protected: &[bool],
) -> Result<OptimizationResult, PluginError> {
    let stiffness = hexahedral_stiffness(
        grid.step[0],
        grid.step[1],
        grid.step[2],
        settings.poisson_ratio,
        settings.youngs_modulus,
    );
    let mut density = vec![1.0; grid.elements.len()];
    let mut factors = vec![0.0; grid.elements.len()];
    let mut active = Vec::with_capacity(grid.elements.len());
    let mut workspace = SolverWorkspace3d::new(grid.node_count);
    let mut completed = 0;
    for iteration in 0..settings.iterations {
        if cancelled() {
            return Err(PluginError::Cancelled);
        }
        prepare_voxel_stiffness(grid, &density, protected, &mut factors, &mut active);
        let displacement = solve_displacements_3d(
            grid,
            &stiffness,
            &factors,
            &active,
            fixed,
            rhs,
            &mut workspace,
        )?;
        let energies = voxel_element_energies(grid, &stiffness, displacement);
        let sensitivities: Vec<f64> = density
            .iter()
            .zip(&energies)
            .map(|(rho, energy)| -3.0 * (1.0 - 1e-9) * rho.powi(2) * energy)
            .collect();
        let filtered =
            filter_voxel_sensitivities(grid, &density, &sensitivities, settings.filter_radius);
        let next = update_voxel_density(&density, &filtered, protected, settings.volume_fraction);
        let change = density
            .iter()
            .zip(&next)
            .map(|(old, new)| (old - new).abs())
            .fold(0.0, f64::max);
        density = next;
        completed = iteration + 1;
        report_progress(
            completed as f32 / settings.iterations as f32,
            &format!("3D SIMP iteration {completed}/{}", settings.iterations),
        );
        if change < 0.01 {
            break;
        }
    }
    prepare_voxel_stiffness(grid, &density, protected, &mut factors, &mut active);
    let displacement = solve_displacements_3d(
        grid,
        &stiffness,
        &factors,
        &active,
        fixed,
        rhs,
        &mut workspace,
    )?;
    let compliance = dot(rhs, displacement);
    if !compliance.is_finite() || compliance <= 0.0 {
        return Err(invalid(
            "load_face",
            "the model has no positive finite compliance; check the selected faces and force",
        ));
    }
    Ok(OptimizationResult {
        density,
        compliance,
        iterations: completed,
    })
}

fn selected_face<'a>(
    faces: &'a [Value],
    selection: &Value,
    field: &str,
) -> Result<&'a Value, PluginError> {
    let index = selection_index(selection)?;
    faces
        .iter()
        .find(|face| face.get("index").and_then(Value::as_u64) == Some(index as u64))
        .ok_or_else(|| {
            invalid(
                field,
                "the picked face no longer exists on the selected body",
            )
        })
}

fn slice_grid(grid: &VoxelGrid, layer: usize) -> Grid {
    let mut elements = Vec::new();
    let mut element_at = vec![None; grid.nx * grid.ny];
    for voxel in &grid.elements {
        if voxel.k != layer {
            continue;
        }
        let id = elements.len();
        let node = |i: usize, j: usize| j * (grid.nx + 1) + i;
        elements.push(Element {
            id,
            i: voxel.i,
            j: voxel.j,
            nodes: [
                node(voxel.i, voxel.j),
                node(voxel.i + 1, voxel.j),
                node(voxel.i + 1, voxel.j + 1),
                node(voxel.i, voxel.j + 1),
            ],
        });
        element_at[voxel.i + voxel.j * grid.nx] = Some(id);
    }
    Grid {
        nx: grid.nx,
        ny: grid.ny,
        x_min: grid.minimum[0],
        y_min: grid.minimum[1],
        hx: grid.step[0],
        hy: grid.step[1],
        elements,
        element_at,
        node_count: (grid.nx + 1) * (grid.ny + 1),
        active_nodes: vec![false; (grid.nx + 1) * (grid.ny + 1)],
    }
}

fn emit_voxel_cuts(
    grid: &VoxelGrid,
    settings: &Settings3d,
    density: &[f64],
    protected: &[bool],
    body: &str,
) -> Result<(usize, usize, Vec<Value>), PluginError> {
    let mut removed = 0;
    let mut total_loops = 0;
    let mut total_curves = 0;
    let mut cuts = Vec::new();
    for layer in 1..grid.nz.saturating_sub(1) {
        if cancelled() {
            return Err(PluginError::Cancelled);
        }
        let layer_grid = slice_grid(grid, layer);
        let mut mask = vec![false; layer_grid.elements.len()];
        for element in &layer_grid.elements {
            let voxel_slot = element.i + element.j * grid.nx + layer * grid.nx * grid.ny;
            if let Some(voxel_id) = grid.element_at[voxel_slot] {
                mask[element.id] =
                    density[voxel_id] < settings.density_threshold && !protected[voxel_id];
            }
        }
        let layer_removed = mask.iter().filter(|value| **value).count();
        if layer_removed == 0 {
            continue;
        }
        let loops = cut_loops(&layer_grid, &mask)?;
        let sketch = command(
            "sketch.create",
            json!({
                "plane": {
                    "origin": [grid.minimum[0], grid.minimum[1], grid.minimum[2] + layer as f64 * grid.step[2]],
                    "x_dir": [1.0, 0.0, 0.0],
                    "y_dir": [0.0, 1.0, 0.0]
                },
                "project_edges": false,
                "name": format!("Topology Optimization Slice {}", layer + 1)
            }),
        )?;
        let sketch_id = sketch
            .get("sketch")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("sketch.create", "the host did not return the new sketch id"))?;
        for (loop_index, points) in loops.iter().enumerate() {
            total_curves += points.len();
            if total_curves > 20_000 || total_loops + loops.len() > 512 {
                return Err(invalid(
                    "density_threshold",
                    "the slice cut pattern is too detailed; reduce the voxel resolution",
                ));
            }
            let coordinates: Vec<[f64; 2]> = points
                .iter()
                .map(|point| [point.x - grid.minimum[0], point.y - grid.minimum[1]])
                .collect();
            command(
                "sketch.line",
                json!({"sketch":sketch_id,"points":coordinates,"closed":true,"ids":(0..points.len()).map(|point|format!("T3_{layer}_{loop_index}_{point}")).collect::<Vec<_>>()}),
            )?;
        }
        command("sketch.finish", json!({"restore_marker": true}))?;
        let cut = command(
            "solid.extrude",
            json!({
                "sketch": sketch_id,
                "distance": grid.step[2],
                "direction": "positive",
                "operation": "cut",
                "targets": [body],
                "name": format!("Topology Optimization Cut {}", layer + 1)
            }),
        )?;
        removed += layer_removed;
        total_loops += loops.len();
        cuts.push(cut);
    }
    Ok((removed, total_loops, cuts))
}

fn optimize_3d_entry(params: &Value) -> Result<Value, PluginError> {
    let settings = parse_settings_3d(params)?;
    let fixed_pick = selection(params, "fixed_face", 1)?;
    let load_pick = selection(params, "load_face", 1)?;
    let body = selection_body(fixed_pick)?.to_owned();
    if selection_body(load_pick)? != body {
        return Err(invalid(
            "load_face",
            "fixed and load faces must belong to the same body",
        ));
    }
    let faces_reply = command("model.faces", json!({"body": body}))?;
    let faces = faces_reply
        .get("faces")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("fixed_face", "the selected body returned no faces"))?;
    let fixed_face = selected_face(faces, fixed_pick, "fixed_face")?;
    let load_face = selected_face(faces, load_pick, "load_face")?;
    let fixed_index = selection_index(fixed_pick)?;
    let load_index = selection_index(load_pick)?;
    let fixed_normal = parse_point3(fixed_face.get("plane_normal"))
        .ok_or_else(|| invalid("fixed_face", "select a planar bottom face"))?;
    let load_normal = parse_point3(load_face.get("plane_normal"))
        .ok_or_else(|| invalid("load_face", "select a planar top face"))?;
    if fixed_normal[2] > -0.999 || load_normal[2] < 0.999 {
        return Err(invalid(
            "fixed_face",
            "3D optimization currently requires a horizontal bottom support face and top load face",
        ));
    }
    let mesh = command("model.mesh", json!({"body": body, "tolerance": 0.1}))?;
    let grid = build_voxel_grid(&mesh, &settings)?;
    let fixed_point = parse_point3(fixed_face.get("point"))
        .ok_or_else(|| invalid("fixed_face", "the selected support face has no point"))?;
    let load_point = parse_point3(load_face.get("point"))
        .ok_or_else(|| invalid("load_face", "the selected load face has no point"))?;
    let face_tolerance = (grid.step[2] * 1e-5).max(1e-6);
    if (fixed_point[2] - grid.minimum[2]).abs() > face_tolerance
        || (load_point[2] - grid.maximum[2]).abs() > face_tolerance
    {
        return Err(invalid(
            "fixed_face",
            "select the bottom and top faces at the mesh bounds",
        ));
    }
    let mut fixed = vec![false; grid.node_count * 3];
    let mut loaded = vec![false; grid.node_count];
    let mut protected = vec![false; grid.elements.len()];
    for element in &grid.elements {
        if voxel_is_boundary(&grid, element) || element.k == 0 || element.k + 1 == grid.nz {
            protected[element.id] = true;
        }
        if element.k == 0 {
            for node in element.nodes.iter().take(4) {
                fixed[node * 3..node * 3 + 3].fill(true);
            }
        }
        if element.k + 1 == grid.nz {
            for node in element.nodes.iter().skip(4) {
                loaded[*node] = true;
            }
        }
    }
    let loaded_count = loaded.iter().filter(|value| **value).count();
    if loaded_count == 0 || !fixed.iter().any(|value| *value) {
        return Err(invalid(
            "fixed_face",
            "the selected faces do not overlap the voxelized solid",
        ));
    }
    let mut rhs = vec![0.0; grid.node_count * 3];
    for (node, is_loaded) in loaded.iter().copied().enumerate() {
        if is_loaded {
            rhs[node * 3 + 2] = -settings.force / loaded_count as f64;
        }
    }
    report_progress(
        0.0,
        "Voxelizing solid and assembling 3D boundary conditions",
    );
    let result = optimize_voxels(&grid, &settings, &fixed, &rhs, &protected)?;
    let (removed, cut_loops_count, cuts) =
        emit_voxel_cuts(&grid, &settings, &result.density, &protected, &body)?;
    if removed == 0 {
        return Err(invalid(
            "density_threshold",
            "no interior cells fell below this cut threshold; raise it or reduce the target volume fraction",
        ));
    }
    let actual_fraction = result.density.iter().sum::<f64>() / result.density.len() as f64;
    Ok(json!({
        "body": body,
        "fixed_face": fixed_index,
        "load_face": load_index,
        "elements": grid.elements.len(),
        "grid": [grid.nx, grid.ny, grid.nz],
        "iterations": result.iterations,
        "compliance_n_mm": result.compliance,
        "target_volume_fraction": settings.volume_fraction,
        "optimized_density_fraction": actual_fraction,
        "thresholded_grid_solid_fraction": 1.0 - removed as f64 / grid.elements.len() as f64,
        "removed_cells": removed,
        "cut_loops": cut_loops_count,
        "cuts": cuts
    }))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn closed_sampled_edges_form_an_outline_and_a_hole() {
        let plane = Plane {
            origin: [0.; 3],
            x: [1., 0., 0.],
            y: [0., 1., 0.],
        };
        let edge = |radius: f64| {
            let points: Vec<_> = [[1., 0.], [0., 1.], [-1., 0.], [0., -1.], [1., 0.]]
                .into_iter()
                .map(|[x, y]| [x * radius, y * radius, 0.])
                .collect();
            json!({"start":points[0],"end":points[0],"length":std::f64::consts::TAU * radius,"polyline":points})
        };
        let outer = edge(5.);
        let hole = edge(1.);
        let loops = boundary_polygons(&[&outer, &hole], plane).unwrap();
        assert_eq!(loops.len(), 2);
        assert!(inside_domain(Point2 { x: 2., y: 0. }, &loops));
        assert!(!inside_domain(Point2 { x: 0., y: 0. }, &loops));
        let mut legacy = outer;
        legacy.as_object_mut().unwrap().remove("polyline");
        assert!(edge_polyline(&legacy, "face").is_err());
    }

    #[test]
    fn malformed_settings_are_rejected_instead_of_using_defaults() {
        for value in [json!(null), json!("16"), json!(-1), json!(1.5), json!([])] {
            assert!(integer(&json!({"elements_x": value}), "elements_x", 32).is_err());
        }
        for value in [json!(null), json!("100"), json!([]), json!(false)] {
            assert!(number(&json!({"force_n": value}), "force_n", 100.0).is_err());
        }
        assert!(parse_settings(&json!({"elements_x": 80, "elements_y": 80})).is_err());
        assert!(parse_settings(&json!({"force_angle_deg": 361})).is_err());
        assert!(parse_settings(&json!({})).is_ok());
        assert!(parse_settings_3d(&json!({})).is_ok());
    }

    fn cube_mesh() -> Value {
        json!({
            "positions": [
                [0,0,0], [10,0,0], [10,10,0], [0,10,0],
                [0,0,10], [10,0,10], [10,10,10], [0,10,10]
            ],
            "triangles": [
                [0,2,1], [0,3,2], [4,5,6], [4,6,7],
                [0,4,7], [0,7,3], [1,2,6], [1,6,5],
                [0,1,5], [0,5,4], [3,7,6], [3,6,2]
            ]
        })
    }

    #[test]
    fn ten_millimeter_cube_voxelizes_to_one_thousand_elements() {
        let settings = parse_settings_3d(&json!({"elements_x":10,"elements_y":10,"elements_z":10}))
            .expect("settings validate");
        let grid = build_voxel_grid(&cube_mesh(), &settings).expect("closed cube voxelizes");
        assert_eq!(grid.elements.len(), 1000);
        assert_eq!(grid.node_count, 1331);
        assert_eq!(grid.minimum, [0.0, 0.0, 0.0]);
        assert_eq!(grid.maximum, [10.0, 10.0, 10.0]);
    }

    #[test]
    fn three_dimensional_hex_stiffness_is_symmetric_and_positive() {
        let stiffness = hexahedral_stiffness(1.0, 1.0, 1.0, 0.3, 70_000.0);
        for row in 0..24 {
            for column in 0..24 {
                assert!((stiffness[row * 24 + column] - stiffness[column * 24 + row]).abs() < 1e-8);
            }
        }
        assert!(stiffness.iter().step_by(25).all(|value| *value > 0.0));
    }

    #[test]
    fn three_dimensional_solver_handles_bottom_support_and_top_load() {
        let params = json!({"elements_x":4,"elements_y":4,"elements_z":4,"iterations":1});
        let settings = parse_settings_3d(&params).expect("settings validate");
        let grid = build_voxel_grid(&cube_mesh(), &settings).expect("closed cube voxelizes");
        let mut fixed = vec![false; grid.node_count * 3];
        let mut loaded = vec![false; grid.node_count];
        let mut protected = vec![false; grid.elements.len()];
        for element in &grid.elements {
            protected[element.id] =
                voxel_is_boundary(&grid, element) || element.k == 0 || element.k + 1 == grid.nz;
            if element.k == 0 {
                for node in element.nodes.iter().take(4) {
                    fixed[node * 3..node * 3 + 3].fill(true);
                }
            }
            if element.k + 1 == grid.nz {
                for node in element.nodes.iter().skip(4) {
                    loaded[*node] = true;
                }
            }
        }
        let loaded_count = loaded.iter().filter(|value| **value).count();
        let mut rhs = vec![0.0; grid.node_count * 3];
        for (node, is_loaded) in loaded.iter().copied().enumerate() {
            if is_loaded {
                rhs[node * 3 + 2] = -settings.force / loaded_count as f64;
            }
        }
        let result = optimize_voxels(&grid, &settings, &fixed, &rhs, &protected)
            .expect("3D SIMP solve converges");
        assert!(result.compliance.is_finite() && result.compliance > 0.0);
        assert_eq!(result.iterations, 1);
        assert!(
            result
                .density
                .iter()
                .zip(protected)
                .all(|(density, protected)| !protected || *density == 1.0)
        );
    }

    #[test]
    fn rectangular_face_boundary_builds_a_complete_domain() {
        let polygons = vec![vec![
            Point2 { x: 0.0, y: 0.0 },
            Point2 { x: 4.0, y: 0.0 },
            Point2 { x: 4.0, y: 2.0 },
            Point2 { x: 0.0, y: 2.0 },
        ]];
        let grid = build_grid(&polygons, 8, 8).expect("grid builds");
        assert_eq!(grid.elements.len(), 64);
        assert!(inside_domain(Point2 { x: 2.0, y: 1.0 }, &polygons));
        assert!(!inside_domain(Point2 { x: 5.0, y: 1.0 }, &polygons));
    }

    #[test]
    fn material_stiffness_is_symmetric_and_positive_on_a_simple_mode() {
        let stiffness = material_stiffness(2.0, 1.0, 0.3, 10.0);
        for row in 0..8 {
            for column in 0..8 {
                assert!((stiffness[row * 8 + column] - stiffness[column * 8 + row]).abs() < 1e-10);
            }
        }
        let trial = [0.0, 0.0, 1.0, 0.2, 0.8, 1.0, -0.1, 0.9];
        let energy: f64 = (0..8)
            .flat_map(|row| (0..8).map(move |column| (row, column)))
            .map(|(row, column)| trial[row] * stiffness[row * 8 + column] * trial[column])
            .sum();
        assert!(energy > 0.0);
    }

    #[test]
    fn density_update_respects_move_bounds_and_reduces_the_average() {
        let density = vec![1.0; 20];
        let sensitivities = (0..20).map(|index| -(index + 1) as f64).collect::<Vec<_>>();
        let updated = update_density(&density, &sensitivities, 0.4);
        assert!(updated.iter().all(|value| (0.8..=1.0).contains(value)));
        assert!(updated.iter().sum::<f64>() / (updated.len() as f64) < 1.0);
    }

    #[test]
    fn stiffness_precomputation_skips_voids_but_retains_protected_elements() {
        let polygons = vec![vec![
            Point2 { x: 0.0, y: 0.0 },
            Point2 { x: 3.0, y: 0.0 },
            Point2 { x: 3.0, y: 1.0 },
            Point2 { x: 0.0, y: 1.0 },
        ]];
        let grid = build_grid(&polygons, 3, 1).expect("grid builds");
        let density = vec![0.0, 0.0, 1.0];
        let mut protected_nodes = vec![false; grid.node_count];
        protected_nodes[0] = true;
        let mut factors = vec![0.0; grid.elements.len()];
        let mut active_elements = Vec::new();

        precompute_element_stiffness(
            &grid,
            &density,
            &protected_nodes,
            &mut factors,
            &mut active_elements,
        );

        assert_eq!(active_elements, vec![0, 2]);
        assert_eq!(factors[1], element_scale(0.0));
    }

    #[test]
    fn cell_boundary_loops_are_closed_and_preserve_grid_coordinates() {
        let polygons = vec![vec![
            Point2 { x: 0.0, y: 0.0 },
            Point2 { x: 2.0, y: 0.0 },
            Point2 { x: 2.0, y: 2.0 },
            Point2 { x: 0.0, y: 2.0 },
        ]];
        let grid = build_grid(&polygons, 2, 2).expect("grid builds");
        let loops = component_loops(&grid, &[0, 1, 2, 3]).expect("loop traces");
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].len(), 8);
    }

    #[test]
    fn cantilever_solve_has_finite_compliance_and_removes_material() {
        let polygons = vec![vec![
            Point2 { x: 0.0, y: 0.0 },
            Point2 { x: 8.0, y: 0.0 },
            Point2 { x: 8.0, y: 4.0 },
            Point2 { x: 0.0, y: 4.0 },
        ]];
        let grid = build_grid(&polygons, 16, 8).expect("grid builds");
        let fixed_segment = Segment {
            a: Point2 { x: 0.0, y: 0.0 },
            b: Point2 { x: 0.0, y: 4.0 },
        };
        let load_segment = Segment {
            a: Point2 { x: 8.0, y: 0.0 },
            b: Point2 { x: 8.0, y: 4.0 },
        };
        let fixed_nodes = nodes_near_segments(&grid, &[fixed_segment]);
        let load_nodes = nodes_near_segments(&grid, &[load_segment]);
        let settings = Settings {
            thickness: 3.0,
            youngs_modulus: 70_000.0,
            poisson_ratio: 0.33,
            force: 100.0,
            force_angle: -std::f64::consts::FRAC_PI_2,
            volume_fraction: 0.4,
            nx: 16,
            ny: 8,
            iterations: 8,
            filter_radius: 1.5,
            density_threshold: 0.35,
        };
        let result =
            optimize(&grid, &settings, &fixed_nodes, &load_nodes).expect("cantilever solves");
        assert!(result.compliance.is_finite() && result.compliance > 0.0);
        assert!(result.iterations > 0);
        assert!(
            result
                .density
                .iter()
                .all(|density| (0.001..=1.0).contains(density))
        );
        assert!(result.density.iter().sum::<f64>() / (result.density.len() as f64) < 0.95);
    }

    #[test]
    fn plate_with_polygonal_hole_solves_without_bounding_box_orphans() {
        let polygons = vec![
            vec![
                Point2 { x: 0.0, y: 0.0 },
                Point2 { x: 8.0, y: 0.0 },
                Point2 { x: 8.0, y: 8.0 },
                Point2 { x: 0.0, y: 8.0 },
            ],
            vec![
                Point2 { x: 3.0, y: 3.0 },
                Point2 { x: 5.0, y: 3.0 },
                Point2 { x: 5.0, y: 5.0 },
                Point2 { x: 3.0, y: 5.0 },
            ],
        ];
        let grid = build_grid(&polygons, 8, 8).expect("annular grid builds");
        let hole_center_node = 4 * (grid.nx + 1) + 4;
        assert!(!grid.active_nodes[hole_center_node]);

        let fixed_segment = Segment {
            a: Point2 { x: 0.0, y: 0.0 },
            b: Point2 { x: 0.0, y: 8.0 },
        };
        let load_segment = Segment {
            a: Point2 { x: 8.0, y: 0.0 },
            b: Point2 { x: 8.0, y: 8.0 },
        };
        let fixed_nodes = nodes_near_segments(&grid, &[fixed_segment]);
        let load_nodes = nodes_near_segments(&grid, &[load_segment]);
        let mut fixed = vec![false; grid.node_count * 2];
        let mut rhs = vec![0.0; grid.node_count * 2];
        for node in fixed_nodes.iter().copied() {
            fixed[node * 2] = true;
            fixed[node * 2 + 1] = true;
        }
        for node in load_nodes.iter().copied() {
            rhs[node * 2 + 1] -= 100.0 / load_nodes.len() as f64;
        }
        let density = vec![1.0; grid.elements.len()];
        let stiffness = material_stiffness(grid.hx, grid.hy, 0.33, 70_000.0 * 3.0);
        let mut protected_nodes = vec![false; grid.node_count];
        for node in fixed_nodes.iter().chain(load_nodes.iter()) {
            protected_nodes[*node] = true;
        }
        let mut factors = vec![0.0; grid.elements.len()];
        let mut active_elements = Vec::new();
        precompute_element_stiffness(
            &grid,
            &density,
            &protected_nodes,
            &mut factors,
            &mut active_elements,
        );
        let mut workspace = SolverWorkspace::new(grid.node_count);
        let displacement = solve_displacements(
            &grid,
            &stiffness,
            &factors,
            &active_elements,
            &fixed,
            &rhs,
            &mut workspace,
        )
        .expect("plate with hole solves");
        assert!(dot(&rhs, displacement).is_finite() && dot(&rhs, displacement) > 0.0);
    }

    #[test]
    fn thickness_requires_a_comparable_opposing_face() {
        let faces = vec![
            json!({"area":6000.0,"plane_normal":[0.0,0.0,1.0],"point":[20.0,20.0,3.0]}),
            json!({"area":6000.0,"plane_normal":[0.0,0.0,-1.0],"point":[20.0,20.0,0.0]}),
        ];
        assert_eq!(
            matched_thickness(&faces, &faces[0], 3.0).expect("thickness matches"),
            3.0
        );
        assert!(matched_thickness(&faces, &faces[0], 4.0).is_err());
    }
}
