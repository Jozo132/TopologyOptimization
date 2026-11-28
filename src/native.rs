//! Small, asynchronous data handoff to the native worker through an explicit folder grant.
use crate::*;
use craft::plugin::files;
const GRANT: &str = "compute";
fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 48 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}
fn mesh(body: &str) -> Result<Value, PluginError> {
    command("model.mesh", json!({"body":body,"tolerance":0.1}))
}
fn key(value: &Value) -> Result<String, PluginError> {
    let bytes = serde_json::to_vec(value).map_err(|e| invalid("source", e))?;
    let hash = bytes.iter().fold(14695981039346656037u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(1099511628211)
    });
    Ok(format!("{hash:016x}"))
}
fn geometry_key(mesh: &Value) -> Result<String, PluginError> {
    key(&json!({"positions":mesh.get("positions"),"triangles":mesh.get("triangles")}))
}

fn read(path: &str) -> Result<Value, PluginError> {
    let bytes = files::read_file(GRANT, path)?;
    if bytes.len() > 900000 {
        return Err(invalid(
            "native result",
            "response exceeds the handoff size limit",
        ));
    }
    serde_json::from_slice(&bytes).map_err(|e| invalid("native result", e))
}
fn exists(path: &str) -> Result<bool, PluginError> {
    match files::read_file(GRANT, path) {
        Ok(_) => Ok(true),
        Err(PluginError::InvalidInput(f))
            if f.reason.to_lowercase().contains("no such file")
                || f.reason.to_lowercase().contains("not found") =>
        {
            Ok(false)
        }
        Err(e) => Err(e),
    }
}
fn pending(params: &Value) -> Result<(String, Value), PluginError> {
    let data = command("storage.get", json!({}))?;
    let id = params
        .get("job_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            data.pointer("/document/native_last")
                .and_then(Value::as_str)
        })
        .ok_or_else(|| invalid("job_id", "queue a native job first"))?;
    if !valid_id(id) {
        return Err(invalid("job_id", "invalid native job name"));
    }
    let record = data
        .pointer("/document/native_jobs")
        .and_then(|j| j.get(id))
        .cloned()
        .ok_or_else(|| invalid("job_id", "this design has no matching native job"))?;
    Ok((id.to_string(), record))
}
pub(crate) fn status(params: &Value) -> Result<Value, PluginError> {
    let (id, _) = pending(params)?;
    read(&format!("{id}.status.json"))
}
pub(crate) fn cancel(params: &Value) -> Result<Value, PluginError> {
    let (id, _) = pending(params)?;
    files::write_file(GRANT, &format!("{id}.cancel"), b"cancel\n")?;
    Ok(json!({"job_id":id,"state":"cancel_requested"}))
}
pub(crate) fn import(params: &Value) -> Result<Value, PluginError> {
    let (id, record) = pending(params)?;
    let state = read(&format!("{id}.status.json"))?;
    if state.get("state").and_then(Value::as_str) != Some("complete") {
        return Err(invalid(
            "native job",
            format!("job is not complete: {}", state),
        ));
    }
    let body = record
        .get("body")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("native job", "missing source body"))?;
    if Some(geometry_key(&mesh(body)?)?.as_str())
        != record.get("source_key").and_then(Value::as_str)
    {
        return Err(invalid(
            "native job",
            "source geometry changed; queue a new job before importing results",
        ));
    }
    let data = command("storage.get", json!({}))?;
    let setup_key = key(data.pointer("/document/setup").unwrap_or(&Value::Null))?;
    if record.get("setup_data_key").and_then(Value::as_str) != Some(setup_key.as_str()) {
        return Err(invalid(
            "native job",
            "fixtures or forces changed; queue a new job before importing results",
        ));
    }
    if record.get("saved_setup").and_then(Value::as_bool) == Some(true) {
        let plane = record
            .get("frame")
            .filter(|f| !f.is_null())
            .map(|f| -> Result<Plane, PluginError> {
                Ok(Plane {
                    origin: parse_point3(f.get("origin"))
                        .ok_or_else(|| invalid("native job", "invalid frame"))?,
                    x: parse_point3(f.get("x"))
                        .ok_or_else(|| invalid("native job", "invalid frame"))?,
                    y: parse_point3(f.get("y"))
                        .ok_or_else(|| invalid("native job", "invalid frame"))?,
                })
            })
            .transpose()?;
        let current = key(&json!(conditions::native_conditions(body, plane)?))?;
        if record.get("conditions_key").and_then(Value::as_str) != Some(current.as_str()) {
            return Err(invalid(
                "native job",
                "a fixture or force location moved; queue a new job before importing",
            ));
        }
    }
    let preview = read(&format!("{id}.preview.json"))?;
    if preview.get("job_id").and_then(Value::as_str) != Some(&id)
        || preview.get("source_key") != record.get("source_key")
    {
        return Err(invalid(
            "native job",
            "result does not match the queued design",
        ));
    }
    let display = crate::results::native_render(params, body, &preview, &record)?;
    Ok(json!({"job_id":id,"result":state.get("result"),"visualization":display}))
}

pub(crate) fn queue(
    params: &Value,
    dimension: usize,
    optimize: bool,
) -> Result<Value, PluginError> {
    let saved = conditions::saved(params)?;
    let setup = if saved {
        Some(conditions::load()?)
    } else {
        None
    };
    let body = if dimension == 2 {
        selection_body(selection(params, "face", 1)?)?.to_string()
    } else if let Some(setup) = &setup {
        conditions::body(setup)?.to_string()
    } else {
        selection_body(selection(params, "fixed_face", 1)?)?.to_string()
    };
    let source = mesh(&body)?;
    let source_key = geometry_key(&source)?;
    let nx = integer(params, "elements_x", if dimension == 3 { 64 } else { 50 })?;
    let ny = integer(params, "elements_y", if dimension == 3 { 64 } else { 50 })?;
    let nz = if dimension == 3 {
        integer(params, "elements_z", 64)?
    } else {
        1
    };
    if [nx, ny, nz].iter().any(|n| *n == 0 || *n > 512)
        || nx.saturating_mul(ny).saturating_mul(nz) > 8_000_000
    {
        return Err(invalid(
            "mesh",
            "native jobs support 1–512 cells per axis and at most 8 million cells",
        ));
    }
    let young = number(params, "youngs_modulus_mpa", 70000.)?;
    let poisson = number(params, "poisson_ratio", 0.3)?;
    let thickness = number(params, "thickness_mm", 3.)?;
    if !(1.0..=1e7).contains(&young)
        || !(0.0..0.499).contains(&poisson)
        || !(0.000001..=1e6).contains(&thickness)
    {
        return Err(invalid("material", "invalid native material"));
    }
    let (frame, origin, size, domain) = if dimension == 2 {
        let pick = selection(params, "face", 1)?;
        let faces = command("model.faces", json!({"body":body}))?;
        let face = selected_face(
            faces
                .get("faces")
                .and_then(Value::as_array)
                .ok_or_else(|| invalid("face", "missing faces"))?,
            pick,
            "face",
        )?;
        matched_thickness(
            faces
                .get("faces")
                .and_then(Value::as_array)
                .ok_or_else(|| invalid("face", "missing faces"))?,
            face,
            thickness,
        )?;
        let normal = parse_point3(face.get("plane_normal"))
            .ok_or_else(|| invalid("face", "choose a planar face"))?;
        let seed = if normal[2].abs() > 0.9 {
            [1., 0., 0.]
        } else {
            [0., 0., 1.]
        };
        let raw = cross3(normal, seed);
        let length = dot3(raw, raw).sqrt();
        if length < 1e-12 {
            return Err(invalid("face", "invalid face normal"));
        }
        let y = raw.map(|x| x / length);
        let x = cross3(y, normal);
        let plane = Plane {
            origin: selection_point(pick)?,
            x,
            y,
        };
        let edges = command("model.edges", json!({"body":body}))?;
        let name = face
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("face", "missing face name"))?;
        let polygons = boundary_polygons(
            &face_edges(
                edges
                    .get("edges")
                    .and_then(Value::as_array)
                    .ok_or_else(|| invalid("face", "missing edges"))?,
                name,
            ),
            plane,
        )?;
        let mut low = [f64::INFINITY; 2];
        let mut high = [f64::NEG_INFINITY; 2];
        for p in polygons.iter().flatten() {
            low[0] = low[0].min(p.x);
            low[1] = low[1].min(p.y);
            high[0] = high[0].max(p.x);
            high[1] = high[1].max(p.y);
        }
        (
            Some(plane),
            [low[0], low[1], 0.],
            [high[0] - low[0], high[1] - low[1], thickness],
            json!({"type":"plate","polygons":polygons.iter().map(|p|p.iter().map(|p|[p.x,p.y]).collect::<Vec<_>>()).collect::<Vec<_>>()}),
        )
    } else {
        let points = source
            .get("positions")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("body", "missing surface positions"))?;
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for p in points {
            let p =
                parse_point3(Some(p)).ok_or_else(|| invalid("body", "invalid surface point"))?;
            for a in 0..3 {
                low[a] = low[a].min(p[a]);
                high[a] = high[a].max(p[a]);
            }
        }
        (
            None,
            low,
            std::array::from_fn(|a| high[a] - low[a]),
            json!({"type":"mesh","positions":points,"triangles":source.get("triangles")}),
        )
    };
    if size.iter().any(|n| !n.is_finite() || *n <= 0.) {
        return Err(invalid("body", "empty or degenerate analysis domain"));
    }
    let conditions = if saved {
        conditions::native_conditions(&body, frame)?
    } else {
        let fixed = conditions::native_regions(
            &body,
            params
                .get(if dimension == 2 {
                    "fixed_edges"
                } else {
                    "fixed_face"
                })
                .ok_or_else(|| invalid("support", "missing support picks"))?,
            frame,
        )?;
        let loaded = conditions::native_regions(
            &body,
            params
                .get(if dimension == 2 {
                    "load_edges"
                } else {
                    "load_face"
                })
                .ok_or_else(|| invalid("load", "missing load picks"))?,
            frame,
        )?;
        let force = number(params, "force_n", 100.)?;
        let angle = number(params, "force_angle_deg", -90.)?.to_radians();
        let vector = if dimension == 2 {
            [force * angle.cos(), force * angle.sin(), 0.]
        } else {
            [0., 0., -force]
        };
        vec![
            json!({"name":"Quick fixed","locations":fixed,"kind":{"type":"fixture","restraints":(0..dimension).map(|a|{let mut n=[0.;3];n[a]=1.;json!({"normal":n,"displacement_mm":0.})}).collect::<Vec<_>>()}}),
            json!({"name":"Quick force","locations":loaded,"kind":{"type":"force","vector_n":vector,"per_location":false}}),
        ]
    };
    let data = command("storage.get", json!({}))?;
    let mut counter = data
        .pointer("/document/native_counter")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut id = String::new();
    for _ in 0..100 {
        counter = counter
            .checked_add(1)
            .ok_or_else(|| invalid("native job", "job counter exhausted"))?;
        id = format!("native-{source_key}-{counter}");
        if !exists(&format!("{id}.status.json"))? {
            break;
        }
    }
    if exists(&format!("{id}.status.json"))? {
        return Err(invalid(
            "native job",
            "choose a different exchange folder; too many conflicting job names",
        ));
    }
    let frame_json = frame.map(|f| json!({"origin":f.origin,"x":f.x,"y":f.y}));
    let grid = json!({"dimension":dimension,"cells":[nx,ny,nz],"origin_mm":origin,"size_mm":size});
    let options = if optimize {
        Some(
            json!({"iterations":integer(params,"iterations",30)?,"volume_fraction":number(params,"volume_fraction",0.5)?,"filter_radius":number(params,"filter_radius_elements",1.5)?,"density_threshold":number(params,"density_threshold",0.35)?,"density_tolerance":number(params,"convergence_tolerance",0.01)?}),
        )
    } else {
        None
    };
    let request = json!({"protocol":1,"job_id":id,"source_key":source_key,"body":body,"grid":grid,"material":{"young_mpa":young,"poisson":poisson,"thickness_mm":thickness},"domain":domain,"conditions":conditions,"optimize":options,
        "display":{"field":params.get("result_field").and_then(Value::as_str).unwrap_or("von_mises"),"markers":!saved,"deformed":params.get("deformed").and_then(Value::as_bool).unwrap_or(false),"deformation_scale":number(params,"deformation_scale",0.)?},"solver":{"relative_tolerance":number(params,"native_residual_tolerance",1e-7)?,"max_iterations":integer(params,"native_cg_iterations",500)?},"frame":frame_json,"max_memory_mib":integer(params,"native_memory_mib",4096)?});
    let bytes = serde_json::to_vec(&request).map_err(|e| invalid("native job", e))?;
    if bytes.len() > 900000 {
        return Err(invalid(
            "native job",
            "source geometry exceeds the 900 KB request limit; use a simpler source surface",
        ));
    }
    let mut jobs = data
        .pointer("/document/native_jobs")
        .cloned()
        .unwrap_or_else(|| json!({}));
    if !jobs.is_object() {
        return Err(invalid("native job", "damaged native job history"));
    }
    if jobs.as_object().is_some_and(|o| o.len() >= 32) {
        return Err(invalid(
            "native job",
            "this design stores 32 native jobs; clear job history before queueing more",
        ));
    }
    jobs[&id] = json!({"body":body,"source_key":source_key,"grid":grid,"frame":frame_json,"saved_setup":saved,"visualize":params.get("visualize").and_then(Value::as_bool).unwrap_or(true),"setup_data_key":key(data.pointer("/document/setup").unwrap_or(&Value::Null))?,"conditions_key":key(&json!(conditions))?});
    command(
        "storage.patch",
        json!({"patch":{"native_jobs":jobs,"native_counter":counter,"native_last":id}}),
    )?;
    files::write_file(
        GRANT,
        &format!("{id}.status.json"),
        &serde_json::to_vec(&json!({"protocol":1,"job_id":id,"state":"queued"}))
            .map_err(|e| invalid("native job", e))?,
    )?;
    files::write_file(GRANT, &format!("{id}.request.json"), &bytes)?;
    Ok(
        json!({"job_id":id,"state":"queued","grid":grid,"backend":"native matrix-free Galerkin MGPCG","next":"The managed engine processes this job. With automatic import enabled, results appear on the matching open model. Otherwise use Job Status and Import Results. Open Topology Setup if the engine is stopped."}),
    )
}

pub(crate) fn clear_history() -> Result<Value, PluginError> {
    let data = command("storage.get", json!({}))?;
    let mut jobs = data
        .pointer("/document/native_jobs")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut removed = Vec::new();
    for id in jobs.keys() {
        if !valid_id(id) {
            return Err(invalid("native job", "damaged native history"));
        }
        let state = read(&format!("{id}.status.json"))?;
        if matches!(
            state.get("state").and_then(Value::as_str),
            Some("complete" | "failed" | "cancelled" | "timed_out")
        ) {
            removed.push(id.clone());
        }
    }
    for id in &removed {
        jobs.remove(id);
    }
    let last = data
        .pointer("/document/native_last")
        .and_then(Value::as_str)
        .filter(|id| jobs.contains_key(*id));
    command(
        "storage.patch",
        json!({"patch":{"native_jobs":jobs,"native_last":last}}),
    )?;
    Ok(
        json!({"forgotten_completed_jobs":removed.len(),"remaining_jobs":jobs.len(),"files_preserved":true}),
    )
}
