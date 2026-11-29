//! View-only FE contour meshes using SolidCraft's existing embedded-mesh feature.
use crate::craft::plugin::types::PluginError;
use crate::{command, cross3, dot3, invalid, parse_point3};
use fieldcraft_model::{ElementKind, Model};
use fieldcraft_solver::StaticResult;
use serde_json::{Value, json};
use std::collections::BTreeMap;

const MARKER: &str = "topology-optimization:fea-results:v1:";
const BANDS: usize = 8;
// Original scientific data colours, independent of the application's UI theme.
const COLORS: [[f64; 3]; BANDS] = [
    [0.10, 0.16, 0.75],
    [0.05, 0.40, 0.95],
    [0.00, 0.70, 0.85],
    [0.05, 0.75, 0.45],
    [0.55, 0.85, 0.10],
    [0.98, 0.85, 0.05],
    [1.00, 0.42, 0.03],
    [0.85, 0.06, 0.08],
];

fn flag(params: &Value, key: &str, default: bool) -> Result<bool, PluginError> {
    match params.get(key) {
        None => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| invalid(key, "must be a boolean")),
    }
}
pub(crate) fn enabled(params: &Value) -> Result<bool, PluginError> {
    flag(params, "visualize", true)
}

#[derive(Clone, Copy, Debug)]
struct Vertex {
    p: [f64; 3],
    value: f64,
}
#[derive(Default)]
pub(crate) struct Mesh {
    positions: Vec<f64>,
    triangles: Vec<u32>,
}
impl Mesh {
    pub(crate) fn triangle(
        &mut self,
        a: [f64; 3],
        b: [f64; 3],
        c: [f64; 3],
    ) -> Result<(), PluginError> {
        if self.triangles.len() > 90_000 {
            return Err(invalid(
                "visualize",
                "result surface is too detailed; reduce the grid",
            ));
        }
        let base = u32::try_from(self.positions.len() / 3).map_err(|e| invalid("visualize", e))?;
        self.positions.extend(a);
        self.positions.extend(b);
        self.positions.extend(c);
        self.triangles.extend([base, base + 1, base + 2]);
        Ok(())
    }
    fn rectangle(
        &mut self,
        frame: &Frame,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        z: f64,
    ) -> Result<(), PluginError> {
        let a = frame.at([x, y, z]);
        let b = frame.at([x + w, y, z]);
        let c = frame.at([x + w, y + h, z]);
        let d = frame.at([x, y + h, z]);
        self.triangle(a, b, c)?;
        self.triangle(a, c, d)
    }
    pub(crate) fn json(&self, name: String, color: [f64; 3]) -> Value {
        json!({"name":name,"positions":self.positions,"triangles":self.triangles,"color":color})
    }
}
#[derive(Clone, Copy)]
struct Frame {
    origin: [f64; 3],
    x: [f64; 3],
    y: [f64; 3],
    normal: [f64; 3],
}
impl Frame {
    fn at(&self, p: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| {
            self.origin[i] + p[0] * self.x[i] + p[1] * self.y[i] + p[2] * self.normal[i]
        })
    }
}

fn clip(input: &[Vertex], bound: f64, above: bool) -> Vec<Vertex> {
    let mut out = Vec::new();
    let Some(mut a) = input.last().copied() else {
        return out;
    };
    let inside = |v: Vertex| {
        if above {
            v.value >= bound
        } else {
            v.value <= bound
        }
    };
    for &b in input {
        if inside(a) != inside(b) {
            let t = ((bound - a.value) / (b.value - a.value)).clamp(0.0, 1.0);
            out.push(Vertex {
                p: std::array::from_fn(|i| a.p[i] + t * (b.p[i] - a.p[i])),
                value: bound,
            });
        }
        if inside(b) {
            out.push(b);
        }
        a = b;
    }
    out
}

fn contours(triangles: &[[Vertex; 3]], maximum: f64) -> Result<[Mesh; BANDS], PluginError> {
    let mut meshes = std::array::from_fn(|_| Mesh::default());
    if !maximum.is_finite() || maximum < 0.0 {
        return Err(invalid("visualize", "non-finite contour range"));
    }
    for triangle in triangles {
        if maximum == 0.0 {
            meshes[0].triangle(triangle[0].p, triangle[1].p, triangle[2].p)?;
            continue;
        }
        for (band, mesh) in meshes.iter_mut().enumerate() {
            let low = maximum * band as f64 / BANDS as f64;
            let high = maximum * (band + 1) as f64 / BANDS as f64;
            // A constant face exactly on a boundary belongs to one band only.
            if triangle.iter().all(|v| v.value == low) && band > 0 {
                continue;
            }
            let polygon = clip(&clip(triangle, low, true), high, false);
            if let Some(a) = polygon.first() {
                for edge in polygon.get(1..).unwrap_or_default().windows(2) {
                    let ab = std::array::from_fn(|i| edge[0].p[i] - a.p[i]);
                    let ac = std::array::from_fn(|i| edge[1].p[i] - a.p[i]);
                    let normal = cross3(ab, ac);
                    if dot3(normal, normal) > 1e-24 {
                        mesh.triangle(a.p, edge[0].p, edge[1].p)?;
                    }
                }
            }
        }
    }
    Ok(meshes)
}

fn surface(model: &Model) -> Result<Vec<[u32; 3]>, PluginError> {
    let mut faces: BTreeMap<Vec<u32>, (usize, Vec<u32>)> = BTreeMap::new();
    for e in model.elements().values() {
        if !matches!(
            e.kind,
            ElementKind::Quad4 | ElementKind::Hex8 | ElementKind::Tet4 | ElementKind::Tet10
        ) {
            return Err(invalid("visualize", "unsupported result element"));
        }
        let count = if e.kind == ElementKind::Quad4 {
            1
        } else {
            e.kind.faces().len()
        };
        for local in e.kind.faces().iter().take(count) {
            let face = local
                .iter()
                .map(|i| {
                    e.nodes
                        .get(*i)
                        .copied()
                        .ok_or_else(|| invalid("visualize", "invalid element connectivity"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut key = face.clone();
            key.sort_unstable();
            let entry = faces.entry(key).or_insert((0, face));
            entry.0 += 1;
        }
    }
    let mut triangles = Vec::new();
    for (count, face) in faces.into_values() {
        if count == 1 && face.len() == 6 {
            for local in [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]] {
                triangles.push(local.map(|i| face[i]));
            }
        } else if count == 1
            && let Some(first) = face.first()
        {
            for edge in face.get(1..).unwrap_or_default().windows(2) {
                triangles.push([*first, edge[0], edge[1]]);
            }
        }
    }
    Ok(triangles)
}

// Original 5x7 bitmap lettering, built as geometry, so the legend needs no fonts/files/UI API.
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [30, 1, 1, 14, 1, 1, 30],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 16, 30, 1, 1, 30],
        '6' => [14, 16, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 1, 14],
        '.' => [0, 0, 0, 0, 0, 6, 6],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        '+' => [0, 4, 4, 31, 4, 4, 0],
        'e' => [0, 0, 14, 17, 31, 16, 14],
        'a' => [0, 0, 14, 1, 15, 17, 15],
        'm' => [0, 0, 26, 21, 21, 21, 21],
        'x' => [0, 0, 17, 10, 4, 10, 17],
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        _ => [0; 7],
    }
}
fn text(
    mesh: &mut Mesh,
    frame: &Frame,
    label: &str,
    x: f64,
    y: f64,
    pixel: f64,
    z: f64,
) -> Result<(), PluginError> {
    for (index, c) in label.chars().enumerate() {
        for (row, bits) in glyph(c).into_iter().enumerate() {
            let mut column = 0;
            while column < 5 {
                if bits & (1 << (4 - column)) == 0 {
                    column += 1;
                    continue;
                }
                let start = column;
                while column < 5 && bits & (1 << (4 - column)) != 0 {
                    column += 1;
                }
                mesh.rectangle(
                    frame,
                    x + (index * 6 + start) as f64 * pixel,
                    y + (6 - row) as f64 * pixel,
                    (column - start) as f64 * pixel,
                    pixel,
                    z,
                )?;
            }
        }
    }
    Ok(())
}

pub(crate) fn clear() -> Result<Value, PluginError> {
    let doc = command("document.inspect", json!({"timeline":"summary"}))?;
    let timeline = doc
        .get("timeline")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("clear-results", "missing timeline"))?;
    let bodies = doc
        .get("bodies")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("clear-results", "missing body list"))?;
    let mut remove = Vec::new();
    let mut restore = BTreeMap::new();
    for feature in timeline {
        if feature.get("type").and_then(Value::as_str) != Some("MeshFeature") {
            continue;
        }
        let Some(id) = feature.get("id").and_then(Value::as_u64) else {
            continue;
        };
        let detail = command("timeline.inspect", json!({"feature":id}))?;
        if let Some(file) = detail.pointer("/definition/file").and_then(Value::as_str)
            && let Some(data) = file.strip_prefix(MARKER)
        {
            let info: Value =
                serde_json::from_str(data).map_err(|e| invalid("clear-results", e))?;
            if let Some(body) = info.get("source").and_then(Value::as_str)
                && info.get("transparent").and_then(Value::as_bool) == Some(true)
            {
                restore.entry(body.to_string()).or_insert(info);
            }
            remove.push(id);
        }
    }
    if !remove.is_empty() {
        command("timeline.delete", json!({"features":remove}))?;
    }
    for (body, info) in restore {
        if bodies
            .iter()
            .any(|b| b.get("name").and_then(Value::as_str) == Some(&body))
        {
            let mut params = info
                .get("appearance")
                .filter(|v| v.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"color":null}));
            params["bodies"] = json!([body]);
            command("appearance.assign", params)?;
            if let Some(faces) = info.get("face_appearances").and_then(Value::as_array) {
                for face in faces {
                    let mut params = face
                        .get("appearance")
                        .cloned()
                        .ok_or_else(|| invalid("clear-results", "missing saved face look"))?;
                    params["faces"] = json!([face.get("point")]);
                    params["body"] = json!(body);
                    command("appearance.assign", params)?;
                }
            }
        }
    }
    Ok(json!({"removed_features":remove.len()}))
}

pub(crate) fn render(
    params: &Value,
    model: &Model,
    result: &StaticResult,
    metadata: &Value,
) -> Result<Value, PluginError> {
    let field = params
        .get("result_field")
        .and_then(Value::as_str)
        .unwrap_or("von_mises");
    if !matches!(field, "von_mises" | "displacement") {
        return Err(invalid("result_field", "choose von_mises or displacement"));
    }
    let deformed = flag(params, "deformed", false)?;
    let hide = flag(params, "hide_source", true)?;
    let requested = crate::number(params, "deformation_scale", 0.0)?;
    if !(0.0..=1_000_000.0).contains(&requested) {
        return Err(invalid(
            "deformation_scale",
            "use 0 for automatic, or a factor up to 1000000",
        ));
    }
    let frame = if let Some(f) = metadata.get("frame") {
        let origin = parse_point3(f.get("origin"))
            .ok_or_else(|| invalid("visualize", "missing analysis origin"))?;
        let x = parse_point3(f.get("x"))
            .ok_or_else(|| invalid("visualize", "missing analysis X direction"))?;
        let y = parse_point3(f.get("y"))
            .ok_or_else(|| invalid("visualize", "missing analysis Y direction"))?;
        Frame {
            origin,
            x,
            y,
            normal: cross3(x, y),
        }
    } else {
        Frame {
            origin: [0.; 3],
            x: [1., 0., 0.],
            y: [0., 1., 0.],
            normal: [0., 0., 1.],
        }
    };
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for node in model.nodes().values() {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(node.xyz[axis] * 1000.0);
            maximum[axis] = maximum[axis].max(node.xyz[axis] * 1000.0);
        }
    }
    let diagonal = minimum
        .iter()
        .zip(maximum)
        .map(|(a, b)| (b - a).powi(2))
        .sum::<f64>()
        .sqrt();
    if !diagonal.is_finite() || diagonal <= 0.0 {
        return Err(invalid("visualize", "invalid analysis bounds"));
    }
    let max_u = result
        .displacement
        .iter()
        .map(|u| dot3(*u, *u).sqrt() * 1000.0)
        .fold(0.0_f64, f64::max);
    let scale = if !deformed {
        0.0
    } else if requested > 0.0 {
        requested
    } else if max_u > 0.0 {
        (0.1 * diagonal / max_u).min(1_000_000.0)
    } else {
        1.0
    };
    let mut nodes = BTreeMap::new();
    let mut high = 0.0_f64;
    for (i, label) in result.nodes.iter().enumerate() {
        let node = model
            .nodes()
            .get(label)
            .ok_or_else(|| invalid("visualize", "missing mesh node"))?;
        let u = *result
            .displacement
            .get(i)
            .ok_or_else(|| invalid("visualize", "missing displacement"))?;
        let value = if field == "von_mises" {
            *result
                .von_mises
                .get(i)
                .ok_or_else(|| invalid("visualize", "missing stress"))?
                / 1e6
        } else {
            dot3(u, u).sqrt() * 1000.0
        };
        if !value.is_finite() || value < 0.0 {
            return Err(invalid("visualize", "invalid contour value"));
        }
        let p = frame.at(std::array::from_fn(|axis| {
            1000.0 * (node.xyz[axis] + scale * u[axis])
        }));
        high = high.max(value);
        nodes.insert(*label, Vertex { p, value });
    }
    let surface = surface(model)?;
    let triangles = surface
        .iter()
        .map(|face| {
            let fetch = |i: usize| {
                nodes
                    .get(&face[i])
                    .copied()
                    .ok_or_else(|| invalid("visualize", "missing surface node"))
            };
            Ok([fetch(0)?, fetch(1)?, fetch(2)?])
        })
        .collect::<Result<Vec<_>, PluginError>>()?;
    let bands = contours(&triangles, high)?;
    #[cfg(not(feature = "solidcraft-compute-mvp"))]
    let mut bands = bands;
    let unit = if field == "von_mises" { "MPa" } else { "mm" };
    let title = if field == "von_mises" {
        "STRESS MPa"
    } else {
        "DISP mm"
    };
    #[cfg(feature = "solidcraft-compute-mvp")]
    crate::panel::results(field, high, unit, scale)?;
    #[cfg(not(feature = "solidcraft-compute-mvp"))]
    let mut ink = Mesh::default();
    #[cfg(not(feature = "solidcraft-compute-mvp"))]
    let mut background = Mesh::default();
    #[cfg(not(feature = "solidcraft-compute-mvp"))]
    {
        // Legend remains in the analysis frame and is genuine labelled model geometry.
        let height = (maximum[1] - minimum[1]).max(diagonal * 0.45);
        let row = height / 11.0;
        let pixel = row / 12.0;
        let x = maximum[0] + diagonal * 0.07;
        let y = minimum[1];
        let z = maximum[2] + diagonal * 1e-5;
        background.rectangle(
            &frame,
            x - row * 0.5,
            y - row * 0.5,
            row * 11.5,
            row * 11.5,
            z,
        )?;
        let unit = if field == "von_mises" { "MPa" } else { "mm" };
        let title = if field == "von_mises" {
            "STRESS MPa"
        } else {
            "DISP mm"
        };
        text(
            &mut ink,
            &frame,
            title,
            x,
            y + row * 9.5,
            pixel,
            z + diagonal * 2e-5,
        )?;
        for (band, mesh) in bands.iter_mut().enumerate() {
            let yy = y + row * band as f64;
            mesh.rectangle(&frame, x, yy, row * 1.3, row * 0.85, z + diagonal * 1e-5)?;
            text(
                &mut ink,
                &frame,
                &format!("{:.2e}", high * (band + 1) as f64 / BANDS as f64),
                x + row * 1.8,
                yy,
                pixel,
                z + diagonal * 2e-5,
            )?;
        }
        text(
            &mut ink,
            &frame,
            "0",
            x + row * 1.8,
            y - row * 0.35,
            pixel * 0.6,
            z + diagonal * 2e-5,
        )?;
        text(
            &mut ink,
            &frame,
            &format!("DEF x{scale:.1e}"),
            x,
            y + row * 8.4,
            pixel,
            z + diagonal * 2e-5,
        )?;
    }
    clear()?;
    let doc = command("document.inspect", json!({"timeline":false}))?;
    let source = metadata
        .get("body")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("visualize", "missing source body"))?;
    let looks = command("appearance.list", json!({"body":source}))?;
    let appearance = looks
        .get("bodies")
        .and_then(|b| b.get(source))
        .cloned()
        .unwrap_or(Value::Null);
    let face_appearances: Vec<Value> = looks
        .get("faces")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|f| f.get("body").and_then(Value::as_str) == Some(source))
        .cloned()
        .collect();
    let suffix = doc
        .get("revision")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("visualize", "missing document revision"))?;
    let mut meshes: Vec<Value> = bands
        .iter()
        .enumerate()
        .map(|(i, m)| m.json(format!("FEA {suffix} {unit} band {}", i + 1), COLORS[i]))
        .collect();
    #[cfg(not(feature = "solidcraft-compute-mvp"))]
    meshes.extend([
        ink.json(format!("FEA {suffix} scale labels"), [0.08; 3]),
        background.json(format!("FEA {suffix} scale background"), [0.94; 3]),
    ]);
    if metadata.get("setup").is_none_or(Value::is_null) && flag(params, "show_markers", true)? {
        meshes.extend(crate::conditions::legacy_markers(
            model, result, metadata, diagonal,
        )?);
    }
    let file = format!(
        "{MARKER}{}",
        json!({"source":source,"transparent":hide,"appearance":appearance,"face_appearances":face_appearances,"field":field,"maximum":high,"unit":unit,"deformation_scale":scale})
    );
    let request = json!({"feature":{"type":"mesh_import","name":format!("FEA {title} x{scale:.2e}"),"file":file,"meshes":meshes}});
    if request.to_string().len() > 900_000 {
        return Err(invalid(
            "visualize",
            "contour geometry exceeds the command limit; use a smaller mesh",
        ));
    }
    let made = command("timeline.add", request)?;
    if made.get("error").is_some_and(|e| !e.is_null()) {
        return Err(invalid("visualize", made["error"].to_string()));
    }
    if hide {
        command(
            "appearance.assign",
            json!({"bodies":[source],"color":"#cccccc","opacity":0.0,"pbr":null}),
        )?;
        for face in &face_appearances {
            command(
                "appearance.assign",
                json!({"body":source,"faces":[face.get("point")],"color":"#cccccc","opacity":0.0,"pbr":null}),
            )?;
        }
    }
    command("view.fit", json!({}))?;
    Ok(
        json!({"feature":made.get("feature"),"field":field,"range":[0,high],"unit":unit,"bands":BANDS,"deformation_scale":scale,
        "surface_triangles":surface.len(),"source_transparent":hide,"clear":"Clear FEA results, or Undo"}),
    )
}

/// A bounded native surface snapshot uses the same cleanup/appearance contract as embedded FEA.
pub(crate) fn native_render(
    params: &Value,
    source: &str,
    preview: &Value,
    record: &Value,
) -> Result<Value, PluginError> {
    let high = preview
        .get("maximum")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0. && *v <= 1e20)
        .ok_or_else(|| invalid("native result", "invalid scale"))?;
    let field = preview
        .get("field")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("native result", "missing contour field"))?;
    if !matches!(field, "von_mises" | "displacement") {
        return Err(invalid("native result", "unsupported contour field"));
    }
    let mut meshes = preview
        .get("meshes")
        .and_then(Value::as_array)
        .filter(|v| v.len() <= 8)
        .cloned()
        .ok_or_else(|| invalid("native result", "invalid preview meshes"))?;
    let mut coordinates = 0;
    let mut indices = 0;
    for m in &meshes {
        let p = m
            .get("positions")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("native result", "missing vertices"))?;
        let t = m
            .get("triangles")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("native result", "missing triangles"))?;
        coordinates += p.len();
        indices += t.len();
        if p.len() % 3 != 0
            || t.len() % 3 != 0
            || p.iter()
                .any(|x| x.as_f64().is_none_or(|x| !x.is_finite() || x.abs() > 2e9))
            || t.iter()
                .any(|x| x.as_u64().is_none_or(|i| i >= p.len() as u64 / 3))
        {
            return Err(invalid("native result", "invalid bounded surface geometry"));
        }
        let c = m
            .get("color")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("native result", "missing band color"))?;
        if c.len() != 3
            || c.iter()
                .any(|x| x.as_f64().is_none_or(|v| !(0.0..=1.0).contains(&v)))
        {
            return Err(invalid("native result", "invalid color"));
        }
    }
    if coordinates > 90000 || indices > 30000 {
        return Err(invalid(
            "native result",
            "preview exceeds its geometry budget",
        ));
    }
    let grid = record
        .get("grid")
        .ok_or_else(|| invalid("native result", "missing queued grid"))?;
    let origin = parse_point3(grid.get("origin_mm"))
        .ok_or_else(|| invalid("native result", "missing grid origin"))?;
    let size = parse_point3(grid.get("size_mm"))
        .ok_or_else(|| invalid("native result", "missing grid size"))?;
    let dim = grid
        .get("dimension")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("native result", "missing grid dimension"))?;
    if !matches!(dim, 2 | 3)
        || origin.iter().any(|v| !v.is_finite() || v.abs() > 1e9)
        || size.iter().any(|v| !v.is_finite() || *v <= 0. || *v > 1e9)
    {
        return Err(invalid("native result", "invalid queued grid"));
    }
    let frame = if let Some(f) = record.get("frame").filter(|f| !f.is_null()) {
        let x =
            parse_point3(f.get("x")).ok_or_else(|| invalid("native result", "invalid frame"))?;
        let y =
            parse_point3(f.get("y")).ok_or_else(|| invalid("native result", "invalid frame"))?;
        Frame {
            origin: parse_point3(f.get("origin"))
                .ok_or_else(|| invalid("native result", "invalid frame"))?,
            x,
            y,
            normal: cross3(x, y),
        }
    } else {
        Frame {
            origin: [0.; 3],
            x: [1., 0., 0.],
            y: [0., 1., 0.],
            normal: [0., 0., 1.],
        }
    };
    let diagonal = size
        .iter()
        .take(dim as usize)
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    let row = size[1].max(diagonal * 0.45) / 11.;
    let pixel = row / 12.;
    let x = origin[0] + size[0] + diagonal * 0.07;
    let y = origin[1];
    let z = if dim == 2 { 0. } else { origin[2] + size[2] } + diagonal * 1e-5;
    let mut ink = Mesh::default();
    let mut background = Mesh::default();
    background.rectangle(
        &frame,
        x - row * 0.5,
        y - row * 0.5,
        row * 11.5,
        row * 11.5,
        z,
    )?;
    let scale = preview
        .get("deformation_scale")
        .and_then(Value::as_f64)
        .unwrap_or(0.);
    let unit = if field == "von_mises" { "MPa" } else { "mm" };
    text(
        &mut ink,
        &frame,
        if field == "von_mises" {
            "STRESS MPa"
        } else {
            "DISP mm"
        },
        x,
        y + row * 9.5,
        pixel,
        z + diagonal * 2e-5,
    )?;
    text(
        &mut ink,
        &frame,
        &format!("DEF x{scale:.1e}"),
        x,
        y + row * 8.4,
        pixel,
        z + diagonal * 2e-5,
    )?;
    for (band, color) in COLORS.iter().enumerate() {
        let yy = y + row * band as f64;
        let mut swatch = Mesh::default();
        swatch.rectangle(&frame, x, yy, row * 1.3, row * 0.85, z + diagonal * 1e-5)?;
        meshes.push(swatch.json(format!("Native scale band {band}"), *color));
        text(
            &mut ink,
            &frame,
            &format!("{:.2e}", high * (band + 1) as f64 / 8.),
            x + row * 1.8,
            yy,
            pixel,
            z + diagonal * 2e-5,
        )?;
    }
    if record.get("saved_setup").and_then(Value::as_bool) == Some(false) {
        let mut forces = Mesh::default();
        let mut fixtures = Mesh::default();
        for marker in preview
            .get("markers")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .take(128)
        {
            let at = parse_point3(marker.get("at"))
                .filter(|p| p.iter().all(|x| x.is_finite() && x.abs() < 2e9))
                .ok_or_else(|| invalid("native result", "invalid marker position"))?;
            if let Some(vector) = parse_point3(marker.get("vector")) {
                if vector.iter().any(|v| !v.is_finite() || v.abs() > 1e9) {
                    return Err(invalid("native result", "invalid force marker"));
                }
                crate::conditions::arrow(&mut forces, at, vector, diagonal * 0.12)?;
            } else {
                crate::conditions::cross(&mut fixtures, at, diagonal * 0.12)?;
            }
        }
        meshes.push(forces.json("Native forces".into(), [0.95, 0.18, 0.05]));
        meshes.push(fixtures.json("Native fixtures".into(), [0.05, 0.7, 0.9]));
    }
    meshes.push(ink.json("Native scale labels".into(), [0.08; 3]));
    meshes.push(background.json("Native scale background".into(), [0.94; 3]));
    clear()?;
    let looks = command("appearance.list", json!({"body":source}))?;
    let appearance = looks
        .get("bodies")
        .and_then(|b| b.get(source))
        .cloned()
        .unwrap_or(Value::Null);
    let faces = looks
        .get("faces")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|f| f.get("body").and_then(Value::as_str) == Some(source))
        .cloned()
        .collect::<Vec<_>>();
    let hide = flag(params, "hide_source", true)?;
    let file = format!(
        "{MARKER}{}",
        json!({"source":source,"transparent":hide,"appearance":appearance,"face_appearances":faces,"field":field,"maximum":high,"unit":unit,"deformation_scale":scale,"native_job":preview.get("job_id"),"lod_stride":preview.get("lod_stride")})
    );
    let request = json!({"feature":{"type":"mesh_import","name":"Native FEA result","file":file,"meshes":meshes}});
    if request.to_string().len() > 900000 {
        return Err(invalid(
            "native result",
            "preview and legend exceed the command size budget",
        ));
    }
    let made = command("timeline.add", request)?;
    if made.get("error").is_some_and(|e| !e.is_null()) {
        return Err(invalid("native result", made["error"].to_string()));
    }
    if hide {
        command(
            "appearance.assign",
            json!({"bodies":[source],"color":"#cccccc","opacity":0.,"pbr":null}),
        )?;
        for face in &faces {
            command(
                "appearance.assign",
                json!({"body":source,"faces":[face.get("point")],"color":"#cccccc","opacity":0.,"pbr":null}),
            )?;
        }
    }
    command("view.fit", json!({}))?;
    Ok(
        json!({"feature":made.get("feature"),"field":field,"range":[0,high],"unit":unit,"deformation_scale":scale,"lod_stride":preview.get("lod_stride"),"preview_triangles":preview.get("preview_triangles"),"analysis_resolution_preserved":true}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clipping_preserves_area_and_interpolates_boundaries() -> Result<(), PluginError> {
        let triangle = [
            Vertex {
                p: [0., 0., 0.],
                value: 0.,
            },
            Vertex {
                p: [2., 0., 0.],
                value: 1.,
            },
            Vertex {
                p: [0., 2., 0.],
                value: 1.,
            },
        ];
        let meshes = contours(&[triangle], 1.)?;
        let mut area = 0.;
        for mesh in meshes {
            for p in mesh.positions.as_chunks::<9>().0 {
                let a = [p[3] - p[0], p[4] - p[1], p[5] - p[2]];
                let b = [p[6] - p[0], p[7] - p[1], p[8] - p[2]];
                let n = cross3(a, b);
                area += dot3(n, n).sqrt() / 2.;
            }
        }
        assert!((area - 2.).abs() < 1e-12);
        Ok(())
    }
    #[test]
    fn shared_hex_faces_are_not_rendered() -> Result<(), PluginError> {
        let deck = "*NODE\n1,0,0,0\n2,1,0,0\n3,1,1,0\n4,0,1,0\n5,0,0,1\n6,1,0,1\n7,1,1,1\n8,0,1,1\n9,0,0,2\n10,1,0,2\n11,1,1,2\n12,0,1,2\n*ELEMENT,TYPE=C3D8\n1,1,2,3,4,5,6,7,8\n2,5,6,7,8,9,10,11,12\n";
        let model = fieldcraft_decks::abaqus::read::read(deck)
            .map_err(|e| invalid("test", e))?
            .model;
        assert_eq!(surface(&model)?.len(), 20);
        Ok(())
    }
    #[test]
    fn frame_maps_displacement_into_world_coordinates() {
        let f = Frame {
            origin: [10., 20., 30.],
            x: [0., 1., 0.],
            y: [0., 0., 1.],
            normal: [1., 0., 0.],
        };
        assert_eq!(f.at([2., 3., 0.]), [10., 22., 33.]);
    }
}
