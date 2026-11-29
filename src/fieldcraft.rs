//! FieldCraft structural FEA executed inside the SolidCraft Wasm sandbox.
use super::*;
use std::fmt::Write;

pub(crate) fn solve_analysis(
    params: &Value,
    deck: String,
    force: [f64; 3],
    metadata: Value,
) -> Result<Value, PluginError> {
    let include_nodes = match params.get("include_nodal_results") {
        None => false,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| invalid("include_nodal_results", "must be a boolean"))?,
    };
    if cancelled() {
        return Err(PluginError::Cancelled);
    }
    report_progress(0.25, "FieldCraft: validating the analysis model");
    let imported = fieldcraft_decks::abaqus::read::read_limited(
        &deck,
        fieldcraft_model::units::Preset::MmTonneS,
        fieldcraft_decks::abaqus::read::Limits {
            nodes: 32768,
            elements: 65536,
            members: 30000,
        },
    )
    .map_err(|e| invalid("analysis", e))?;
    if imported.unknown_count != 0 {
        return Err(invalid(
            "analysis",
            "unsupported model data in the internal FE deck",
        ));
    }
    let mut model = imported.model;
    let (step, nodal_force, mapped) = if let Some(setup) =
        metadata.get("setup").filter(|s| !s.is_null())
    {
        let applied = crate::conditions::apply(&mut model, setup, &metadata)?;
        (applied.step, applied.nodal_force, applied.mapped)
    } else {
        model
            .add_boundary_condition(
                "Clamp",
                serde_json::from_value(json!({"type":"fixed","target":{"set":"Fixed"}}))
                    .map_err(|e| invalid("support", e))?,
            )
            .map_err(|e| invalid("support", e))?;
        model.add_load("Force",serde_json::from_value(json!({"type":"force","target":{"set":"Loaded"},"vector":force,"distribution":"total"})).map_err(|e|invalid("load",e))?).map_err(|e|invalid("load",e))?;
        let mut step =
            fieldcraft_model::Step::new("Static", fieldcraft_model::Procedure::Static {});
        step.boundary_conditions.insert("Clamp".into());
        step.loads.insert("Force".into());
        let set = model
            .set("Loaded")
            .ok_or_else(|| invalid("load", "missing load set"))?;
        if set.nodes.is_empty() {
            return Err(invalid("load", "the load set is empty"));
        }
        let nodal = set
            .nodes
            .iter()
            .map(|n| (*n, force.map(|v| v / set.nodes.len() as f64)))
            .collect::<std::collections::BTreeMap<_, _>>();
        (step, nodal, Vec::new())
    };
    model
        .add_step(step, None)
        .map_err(|e| invalid("analysis", e))?;
    let limits = fieldcraft_solver::Limits {
        max_dofs: 98304,
        max_factor_entries: 5_000_000,
        max_lanczos_vectors: 1,
        max_newton_iterations: 1,
    };
    report_progress(0.4, "FieldCraft: assembling and solving linear static FEA");
    let (result, optimization) = if crate::topology::enabled(params)? {
        let optimized = crate::topology::run(params, &model, &nodal_force, &limits)?;
        model = optimized.model;
        (optimized.result, Some(optimized.summary))
    } else {
        (
            fieldcraft_solver::solve_static(&model, Some("Static"), &limits)
                .map_err(|e| invalid("solver", e))?,
            None,
        )
    };
    if cancelled() {
        return Err(PluginError::Cancelled);
    }
    let max_displacement = result
        .displacement
        .iter()
        .enumerate()
        .map(|(i, u)| (i, u.iter().map(|v| v * v).sum::<f64>().sqrt()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .ok_or_else(|| invalid("solver", "the solver returned no displacement"))?;
    let max_stress = result
        .von_mises
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .ok_or_else(|| invalid("solver", "the solver returned no stress"))?;
    let compliance = result
        .nodes
        .iter()
        .zip(&result.displacement)
        .map(|(n, u)| {
            nodal_force
                .get(n)
                .map_or(0.0, |f| u.iter().zip(f).map(|(u, f)| u * f).sum::<f64>())
        })
        .sum::<f64>()
        * 1000.0;
    let imbalance =
        std::array::from_fn::<_, 3, _>(|i| result.applied_total[i] + result.reaction_total[i]);
    let mut reply = json!({"backend":"FieldCraft 0.8.1 embedded","state":"complete","metadata":metadata,
        "nodes":result.nodes.len(),"elements":model.elements().len(),"compliance_n_mm":compliance,
        "max_displacement_mm":max_displacement.1*1000.0,"max_displacement_node":result.nodes.get(max_displacement.0),
        "max_von_mises_mpa":max_stress.1/1_000_000.0,"max_von_mises_node":result.nodes.get(max_stress.0),
        "applied_force_n":result.applied_total,"reaction_force_n":result.reaction_total,"force_imbalance_n":imbalance,
        "mapped_conditions":mapped,"warnings":result.warnings,"units":{"length":"mm","force":"N","stress":"MPa"}});
    if let Some(optimization) = optimization {
        reply["optimization"] = optimization;
    }
    if include_nodes {
        let mut nodes = Vec::with_capacity(result.nodes.len());
        for (i, label) in result.nodes.iter().enumerate() {
            let point = model
                .nodes()
                .get(label)
                .ok_or_else(|| invalid("solver", "missing solved node"))?;
            let displacement = result
                .displacement
                .get(i)
                .ok_or_else(|| invalid("solver", "missing nodal displacement"))?;
            let stress = result
                .von_mises
                .get(i)
                .ok_or_else(|| invalid("solver", "missing nodal stress"))?;
            let reaction = result
                .reaction
                .get(i)
                .ok_or_else(|| invalid("solver", "missing nodal reaction"))?;
            nodes.push(json!({"node":label,"position_mm":point.xyz.map(|v|v*1000.0),"displacement_mm":displacement.map(|v|v*1000.0),
                "von_mises_mpa":stress/1_000_000.0,"reaction_n":reaction}));
        }
        reply["nodal_results"] = json!(nodes);
        if reply.to_string().len() > 900_000 {
            return Err(invalid(
                "include_nodal_results",
                "results exceed the reply limit; use summary results or reduce the grid",
            ));
        }
    }
    if crate::results::enabled(params)? {
        reply["visualization"] =
            crate::results::render(params, &model, &result, &reply["metadata"])?;
    }
    report_progress(1.0, "FieldCraft analysis complete");
    Ok(reply)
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
    let saved = crate::conditions::saved(params)?;
    let setup = if saved {
        Some(crate::conditions::load()?)
    } else {
        None
    };
    if let Some(setup) = &setup
        && crate::conditions::body(setup)? != body
    {
        return Err(invalid(
            "face",
            "the analysis face must belong to the saved setup body",
        ));
    }
    let fixed = if saved {
        Vec::new()
    } else {
        nodes_near_segments(
            &grid,
            &selected_edges(params, edges, body, face_name, plane, "fixed_edges")?,
        )
    };
    let loaded = if saved {
        Vec::new()
    } else {
        nodes_near_segments(
            &grid,
            &selected_edges(params, edges, body, face_name, plane, "load_edges")?,
        )
    };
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
    if saved {
        material(
            &mut deck,
            settings.youngs_modulus,
            settings.poisson_ratio,
            Some(settings.thickness),
        )?;
    } else {
        finish_deck(
            &mut deck,
            settings.youngs_modulus,
            settings.poisson_ratio,
            Some(settings.thickness),
            &fixed,
            &loaded,
        )?;
    }
    solve_analysis(
        params,
        deck,
        [
            settings.force * settings.force_angle.cos(),
            settings.force * settings.force_angle.sin(),
            0.0,
        ],
        json!({"body":body,"dimension":2,"elements":grid.elements.len(),"nodes":grid.active_nodes.iter().filter(|a|**a).count(),
            "frame":{"origin":plane.origin,"x":x,"y":y},"setup":setup,"approximation":"structured cell-centre plate mesh; in-plane force uses this frame"}),
    )
}

pub(super) fn submit_3d(params: &Value) -> Result<Value, PluginError> {
    if params.get("mesh_source").and_then(Value::as_str) == Some("prepared") {
        return crate::meshing::analyze(params);
    }
    let settings = parse_settings_3d(params)?;
    if crate::conditions::saved(params)? {
        return submit_saved_3d(params, &settings);
    }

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
    solve_analysis(
        params,
        deck,
        [0.0, 0.0, -settings.force],
        json!({"body":body,"dimension":3,"elements":grid.elements.len(),
        "nodes":active.iter().filter(|a|**a).count(),"approximation":"voxel analysis mesh; entire bottom and top node layers supported and loaded"}),
    )
}

pub(crate) fn material(
    deck: &mut String,
    young: f64,
    poisson: f64,
    thickness: Option<f64>,
) -> Result<(), PluginError> {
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
fn submit_saved_3d(params: &Value, settings: &Settings3d) -> Result<Value, PluginError> {
    let setup = crate::conditions::load()?;
    let body = crate::conditions::body(&setup)?;
    if let Some(pick) = params
        .get("design_body")
        .and_then(Value::as_array)
        .and_then(|p| p.first())
        && pick.get("name").and_then(Value::as_str) != Some(body)
    {
        return Err(invalid(
            "design_body",
            "the picked body differs from the saved setup",
        ));
    }
    let mesh = command("model.mesh", json!({"body":body,"tolerance":0.1}))?;
    let grid = build_voxel_grid(&mesh, settings)?;
    let mut active = vec![false; grid.node_count];
    for e in &grid.elements {
        for n in e.nodes {
            active[n] = true;
        }
    }
    let mut deck = String::from("*NODE\n");
    for (node, on) in active.iter().enumerate() {
        if *on {
            let i = node / ((grid.ny + 1) * (grid.nz + 1));
            let j = (node / (grid.nz + 1)) % (grid.ny + 1);
            let k = node % (grid.nz + 1);
            line(
                &mut deck,
                format_args!(
                    "{},{},{},{}",
                    node + 1,
                    grid.minimum[0] + i as f64 * grid.step[0],
                    grid.minimum[1] + j as f64 * grid.step[1],
                    grid.minimum[2] + k as f64 * grid.step[2]
                ),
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
    material(
        &mut deck,
        settings.youngs_modulus,
        settings.poisson_ratio,
        None,
    )?;
    solve_analysis(
        params,
        deck,
        [0.; 3],
        json!({"body":body,"dimension":3,"elements":grid.elements.len(),"nodes":active.iter().filter(|a|**a).count(),"setup":setup,"approximation":"voxel analysis mesh; saved regions and points are mapped to mesh nodes"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quadratic_tetrahedral_mesh_projects_cylinder_boundary_nodes() -> Result<(), PluginError> {
        let count = 8usize;
        let points = (0..2)
            .flat_map(|z| {
                (0..count).map(move |i| {
                    let angle = std::f64::consts::TAU * i as f64 / count as f64;
                    [5. * angle.cos(), 5. * angle.sin(), z as f64 * 10.]
                })
            })
            .collect::<Vec<_>>();
        let mut triangles = Vec::new();
        for i in 1..count - 1 {
            triangles.push([0, i + 1, i]);
            triangles.push([count, count + i, count + i + 1]);
        }
        for i in 0..count {
            let j = (i + 1) % count;
            triangles.push([i, j, count + j]);
            triangles.push([i, count + j, count + i]);
        }
        let input = json!({"positions":points,"triangles":triangles,"analytic_faces":[
            {"plane_normal":[0,0,-1],"point":[0,0,0]}, {"plane_normal":[0,0,1],"point":[0,0,10]},
            {"cylinder":{"origin":[0,0,0],"axis":[0,0,1],"radius":5}}
        ]});
        let mesh = crate::meshing::generate(&input, Some(5.), true)?;
        assert!(
            mesh.points
                .iter()
                .any(|p| (p[0].hypot(p[1]) - 5.).abs() < 1e-6 && p[2] > 0.1 && p[2] < 9.9)
        );
        assert_eq!(mesh.kind, fieldcraft_model::ElementKind::Tet10);
        Ok(())
    }
    #[test]
    fn generated_tet4_and_tet10_meshes_solve_a_clamped_cube() -> Result<(), PluginError> {
        let surface = json!({"positions":[[0,0,0],[10,0,0],[10,10,0],[0,10,0],[0,0,10],[10,0,10],[10,10,10],[0,10,10]],
            "triangles":[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]});
        for quadratic in [false, true] {
            let mesh = crate::meshing::generate(&surface, Some(10.), quadratic)?;
            assert!(!mesh.elements.is_empty());
            assert!(
                mesh.elements
                    .iter()
                    .all(|e| e.len() == if quadratic { 10 } else { 4 })
            );
            let mut deck = String::from("*NODE\n");
            let mut fixed = Vec::new();
            let mut loaded = Vec::new();
            for (i, p) in mesh.points.iter().enumerate() {
                line(
                    &mut deck,
                    format_args!("{},{},{},{}", i + 1, p[0], p[1], p[2]),
                )?;
                if p[2].abs() < 1e-7 {
                    fixed.push(i + 1);
                }
                if (p[2] - 10.).abs() < 1e-7 {
                    loaded.push(i + 1);
                }
            }
            line(
                &mut deck,
                format_args!(
                    "*ELEMENT,TYPE={},ELSET=Domain",
                    if quadratic { "C3D10" } else { "C3D4" }
                ),
            )?;
            for (i, e) in mesh.elements.iter().enumerate() {
                line(
                    &mut deck,
                    format_args!(
                        "{},{}",
                        i + 1,
                        e.iter()
                            .map(|n| (n + 1).to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    ),
                )?;
            }
            finish_deck(&mut deck, 70000., 0., None, &fixed, &loaded)?;
            let reply = solve_analysis(
                &json!({"visualize":false}),
                deck,
                [0., 0., -100.],
                json!({}),
            )?;
            let imbalance = reply["force_imbalance_n"][2]
                .as_f64()
                .ok_or_else(|| invalid("test", "missing balance"))?;
            assert!(imbalance.abs() < 1e-6);
            assert!(
                reply["max_displacement_mm"]
                    .as_f64()
                    .is_some_and(|v| v.is_finite() && v > 0.)
            );
        }
        Ok(())
    }
    #[test]
    fn empty_and_overlapping_load_sets_are_refused() {
        assert!(finish_deck(&mut String::new(), 70000.0, 0.3, None, &[], &[1]).is_err());
        assert!(finish_deck(&mut String::new(), 70000.0, 0.3, None, &[1], &[1]).is_err());
    }
    fn cube_deck() -> String {
        "*NODE\n1,0,0,0\n2,10,0,0\n3,10,10,0\n4,0,10,0\n5,0,0,10\n6,10,0,10\n7,10,10,10\n8,0,10,10\n*ELEMENT,TYPE=C3D8,ELSET=Domain\n1,1,2,3,4,5,6,7,8\n*NSET,NSET=Fixed\n1,2,3,4\n*NSET,NSET=Loaded\n5,6,7,8\n*MATERIAL,NAME=Material\n*ELASTIC\n70000,0\n*SOLID SECTION,ELSET=Domain,MATERIAL=Material\n,\n".into()
    }
    #[test]
    fn embedded_cube_matches_uniaxial_theory_and_linear_scaling() -> Result<(), PluginError> {
        // nu=0 removes lateral clamp effects: delta=FL/(EA), sigma=F/A.
        let a = solve_analysis(
            &json!({"include_nodal_results":true,"visualize":false}),
            cube_deck(),
            [0.0, 0.0, -100.0],
            json!({}),
        )?;
        let b = solve_analysis(
            &json!({"visualize":false}),
            cube_deck(),
            [0.0, 0.0, -200.0],
            json!({}),
        )?;
        let number = |v: &Value, key: &str| {
            v.get(key)
                .and_then(Value::as_f64)
                .ok_or_else(|| invalid(key, "missing test result"))
        };
        assert!(
            (number(&a, "max_displacement_mm")? - 100.0 * 10.0 / (70000.0 * 100.0)).abs() < 1e-12
        );
        assert!((number(&a, "max_von_mises_mpa")? - 1.0).abs() < 1e-10);
        assert!(
            (number(&b, "max_displacement_mm")? - 2.0 * number(&a, "max_displacement_mm")?).abs()
                < 1e-12
        );
        assert!(
            (number(&b, "compliance_n_mm")? - 4.0 * number(&a, "compliance_n_mm")?).abs() < 1e-10
        );
        assert_eq!(a["nodal_results"].as_array().map(Vec::len), Some(8));
        assert!(
            (a["reaction_force_n"][2]
                .as_f64()
                .ok_or_else(|| invalid("reaction", "missing"))?
                - 100.0)
                .abs()
                < 1e-10
        );
        Ok(())
    }
    #[test]
    fn an_unconstrained_analysis_is_refused() {
        let deck = cube_deck().replace("*NSET,NSET=Fixed\n1,2,3,4\n", "");
        assert!(
            solve_analysis(
                &json!({"visualize":false}),
                deck,
                [0.0, 0.0, -100.0],
                json!({})
            )
            .is_err()
        );
    }
}
