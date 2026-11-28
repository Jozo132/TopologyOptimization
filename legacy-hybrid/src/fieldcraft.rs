//! Bounded FE mesh handoff to the released FieldCraft engine, through a folder grant.
use super::*;
use std::fmt::Write;

const GRANT: &str = "fieldcraft";

fn job_id(params: &Value) -> Result<&str, PluginError> {
    let id = params
        .get("job_id")
        .and_then(Value::as_str)
        .unwrap_or("analysis");
    if id.is_empty() || id.len() > 48 || !id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')
    {
        return Err(invalid("job_id", "use 1–48 letters, digits or dashes"));
    }
    Ok(id)
}

pub(super) fn status(params: &Value) -> Result<Value, PluginError> {
    let id = job_id(params)?;
    let data = craft::plugin::files::read_file(GRANT, &format!("{id}.status.json"))?;
    serde_json::from_slice(&data).map_err(|e| invalid("status", e))
}

fn queue(
    params: &Value,
    deck: String,
    force: [f64; 3],
    metadata: Value,
) -> Result<Value, PluginError> {
    let id = job_id(params)?;
    let path = format!("{id}.request.json");
    match craft::plugin::files::read_file(GRANT, &path) {
        Ok(_) => {
            return Err(invalid(
                "job_id",
                "this analysis name exists; choose a new one",
            ));
        }
        Err(PluginError::InvalidInput(field)) if field.reason.contains("no such file") => {}
        Err(e) => return Err(e),
    }
    let request = json!({"protocol":1,"job_id":id,"deck":deck,"force_n":force,"metadata":metadata});
    let bytes = serde_json::to_vec(&request).map_err(|e| invalid("request", e))?;
    if bytes.len() > 900_000 {
        return Err(invalid(
            "elements_x",
            "the analysis exceeds the handoff size limit; reduce the grid",
        ));
    }
    craft::plugin::files::write_file(
        GRANT,
        &format!("{id}.status.json"),
        &serde_json::to_vec(&json!({"protocol":1,"job_id":id,"state":"queued"}))
            .map_err(|e| invalid("status", e))?,
    )?;
    // The host publishes staged files only when this plugin call succeeds.
    craft::plugin::files::write_file(GRANT, &path, &bytes)?;
    Ok(
        json!({"job_id":id,"state":"queued","backend":"FieldCraft 0.8.1","metadata":metadata,
        "next":"The native companion solves this job and opens its FieldCraft results UI. Use fieldcraft-status to check it."}),
    )
}

fn line(deck: &mut String, text: std::fmt::Arguments<'_>) -> Result<(), PluginError> {
    deck.write_fmt(text).map_err(|e| invalid("deck", e))?;
    deck.push('\n');
    Ok(())
}

fn node_set(deck: &mut String, name: &str, nodes: &[usize]) -> Result<(), PluginError> {
    if nodes.is_empty() {
        return Err(invalid(name, "no analysis nodes were selected"));
    }
    line(deck, format_args!("*NSET,NSET={name}"))?;
    for chunk in nodes.chunks(12) {
        line(
            deck,
            format_args!(
                "{}",
                chunk
                    .iter()
                    .map(|n| (n + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        )?;
    }
    Ok(())
}

fn finish_deck(
    deck: &mut String,
    young: f64,
    poisson: f64,
    thickness: Option<f64>,
    fixed: &[usize],
    loaded: &[usize],
) -> Result<(), PluginError> {
    if fixed.iter().any(|n| loaded.contains(n)) {
        return Err(invalid("load", "support and load analysis nodes overlap"));
    }
    node_set(deck, "Fixed", fixed)?;
    node_set(deck, "Loaded", loaded)?;
    line(
        deck,
        format_args!(
            "*MATERIAL,NAME=Material\n*ELASTIC\n{young},{poisson}\n*SOLID SECTION,ELSET=Domain,MATERIAL=Material"
        ),
    )?;
    if let Some(t) = thickness {
        line(deck, format_args!("{t}"))?;
    } else {
        deck.push_str(",\n");
    }
    Ok(())
}

pub(super) fn submit_2d(params: &Value) -> Result<Value, PluginError> {
    let settings = parse_settings(params)?;
    let pick = selection(params, "face", 1)?;
    let body = selection_body(pick)?;
    let faces_reply = command("model.faces", json!({"body":body}))?;
    let faces = faces_reply
        .get("faces")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("face", "missing faces"))?;
    let face = selected_face(faces, pick, "face")?;
    matched_thickness(faces, face, settings.thickness)?;
    let normal = parse_point3(face.get("plane_normal"))
        .ok_or_else(|| invalid("face", "select a planar face"))?;
    let face_name = face
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("face", "face has no stable name"))?;
    // A deterministic face-local frame, with no temporary sketch or design edit.
    let seed = if normal[2].abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let raw_y = cross3(normal, seed);
    let length = dot3(raw_y, raw_y).sqrt();
    if !length.is_finite() || length < 1e-12 {
        return Err(invalid("face", "invalid face normal"));
    }
    let y = raw_y.map(|v| v / length);
    let x = cross3(y, normal);
    let plane = Plane {
        origin: selection_point(pick)?,
        x,
        y,
    };
    let edges_reply = command("model.edges", json!({"body":body}))?;
    let edges = edges_reply
        .get("edges")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("face", "missing edges"))?;
    let polygons = boundary_polygons(&face_edges(edges, face_name), plane)?;
    let grid = build_grid(&polygons, settings.nx, settings.ny)?;
    let fixed = nodes_near_segments(
        &grid,
        &selected_edges(params, edges, body, face_name, plane, "fixed_edges")?,
    );
    let loaded = nodes_near_segments(
        &grid,
        &selected_edges(params, edges, body, face_name, plane, "load_edges")?,
    );
    let mut deck = String::from("*NODE\n");
    for (node, active) in grid.active_nodes.iter().enumerate() {
        if *active {
            let px = grid.x_min + (node % (grid.nx + 1)) as f64 * grid.hx;
            let py = grid.y_min + (node / (grid.nx + 1)) as f64 * grid.hy;
            line(&mut deck, format_args!("{},{px},{py},0", node + 1))?;
        }
    }
    deck.push_str("*ELEMENT,TYPE=CPS4,ELSET=Domain\n");
    for e in &grid.elements {
        line(
            &mut deck,
            format_args!(
                "{},{},{},{},{}",
                e.id + 1,
                e.nodes[0] + 1,
                e.nodes[1] + 1,
                e.nodes[2] + 1,
                e.nodes[3] + 1
            ),
        )?;
    }
    finish_deck(
        &mut deck,
        settings.youngs_modulus,
        settings.poisson_ratio,
        Some(settings.thickness),
        &fixed,
        &loaded,
    )?;
    queue(
        params,
        deck,
        [
            settings.force * settings.force_angle.cos(),
            settings.force * settings.force_angle.sin(),
            0.0,
        ],
        json!({"body":body,"dimension":2,"elements":grid.elements.len(),"nodes":grid.active_nodes.iter().filter(|a|**a).count(),
            "frame":{"origin":plane.origin,"x":x,"y":y},"approximation":"structured cell-centre plate mesh; in-plane force uses this frame"}),
    )
}

pub(super) fn submit_3d(params: &Value) -> Result<Value, PluginError> {
    let settings = parse_settings_3d(params)?;
    let fixed_pick = selection(params, "fixed_face", 1)?;
    let load_pick = selection(params, "load_face", 1)?;
    let body = selection_body(fixed_pick)?;
    if selection_body(load_pick)? != body {
        return Err(invalid("load_face", "select faces on the same body"));
    }
    let reply = command("model.faces", json!({"body":body}))?;
    let faces = reply
        .get("faces")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("face", "missing faces"))?;
    let fixed_face = selected_face(faces, fixed_pick, "fixed_face")?;
    let load_face = selected_face(faces, load_pick, "load_face")?;
    let a = parse_point3(fixed_face.get("plane_normal"))
        .ok_or_else(|| invalid("fixed_face", "select a bottom plane"))?;
    let b = parse_point3(load_face.get("plane_normal"))
        .ok_or_else(|| invalid("load_face", "select a top plane"))?;
    if a[2] > -0.999 || b[2] < 0.999 {
        return Err(invalid(
            "face",
            "select horizontal bottom support and top load faces",
        ));
    }
    let mesh = command("model.mesh", json!({"body":body,"tolerance":0.1}))?;
    let grid = build_voxel_grid(&mesh, &settings)?;
    let fp = parse_point3(fixed_face.get("point"))
        .ok_or_else(|| invalid("fixed_face", "missing face point"))?;
    let lp = parse_point3(load_face.get("point"))
        .ok_or_else(|| invalid("load_face", "missing face point"))?;
    let tol = (grid.step[2] * 1e-5).max(1e-6);
    if (fp[2] - grid.minimum[2]).abs() > tol || (lp[2] - grid.maximum[2]).abs() > tol {
        return Err(invalid(
            "face",
            "select the body's lowest and highest faces",
        ));
    }
    let mut active = vec![false; grid.node_count];
    let mut fixed = std::collections::BTreeSet::new();
    let mut loaded = std::collections::BTreeSet::new();
    for e in &grid.elements {
        for n in e.nodes {
            active[n] = true;
        }
        if e.k == 0 {
            fixed.extend(e.nodes.iter().take(4).copied());
        }
        if e.k + 1 == grid.nz {
            loaded.extend(e.nodes.iter().skip(4).copied());
        }
    }
    let mut deck = String::from("*NODE\n");
    for (node, on) in active.iter().enumerate() {
        if *on {
            let i = node / ((grid.ny + 1) * (grid.nz + 1));
            let j = (node / (grid.nz + 1)) % (grid.ny + 1);
            let k = node % (grid.nz + 1);
            let p = [
                grid.minimum[0] + i as f64 * grid.step[0],
                grid.minimum[1] + j as f64 * grid.step[1],
                grid.minimum[2] + k as f64 * grid.step[2],
            ];
            line(
                &mut deck,
                format_args!("{},{},{},{}", node + 1, p[0], p[1], p[2]),
            )?;
        }
    }
    deck.push_str("*ELEMENT,TYPE=C3D8,ELSET=Domain\n");
    for e in &grid.elements {
        line(
            &mut deck,
            format_args!(
                "{},{}",
                e.id + 1,
                e.nodes
                    .iter()
                    .map(|n| (n + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        )?;
    }
    finish_deck(
        &mut deck,
        settings.youngs_modulus,
        settings.poisson_ratio,
        None,
        &fixed.into_iter().collect::<Vec<_>>(),
        &loaded.into_iter().collect::<Vec<_>>(),
    )?;
    queue(
        params,
        deck,
        [0.0, 0.0, -settings.force],
        json!({"body":body,"dimension":3,"elements":grid.elements.len(),
        "nodes":active.iter().filter(|a|**a).count(),"approximation":"voxel analysis mesh; entire bottom and top node layers supported and loaded"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn job_paths_cannot_escape_the_grant() {
        for id in ["../x", "/tmp/x", "a.b", "a/b", "a\\b", ""] {
            assert!(job_id(&json!({"job_id":id})).is_err());
        }
        assert!(job_id(&json!({"job_id":"beam-01"})).is_ok());
    }
    #[test]
    fn empty_and_overlapping_load_sets_are_refused() {
        assert!(finish_deck(&mut String::new(), 70000.0, 0.3, None, &[], &[1]).is_err());
        assert!(finish_deck(&mut String::new(), 70000.0, 0.3, None, &[1], &[1]).is_err());
    }
}
