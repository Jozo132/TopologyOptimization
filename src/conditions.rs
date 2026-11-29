//! Named, design-local FE boundary conditions and original 3D force/fixture glyphs.
use crate::*;
use fieldcraft_model::{Model, Step};
use std::collections::{BTreeMap, BTreeSet};

const MARKER: &str = "topology-optimization:boundary-markers:v1";
const MAX_GROUPS: usize = 32;

fn text<'a>(v: &'a Value, key: &str, default: &'a str) -> Result<&'a str, PluginError> {
    match v.get(key) {
        None => Ok(default),
        Some(v) => v.as_str().ok_or_else(|| invalid(key, "must be text")),
    }
}
fn flag(v: &Value, key: &str, default: bool) -> Result<bool, PluginError> {
    match v.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| invalid(key, "must be a checkbox")),
    }
}
fn point(v: &Value) -> Result<[f64; 3], PluginError> {
    let p = parse_point3(Some(v)).ok_or_else(|| invalid("point", "expected three coordinates"))?;
    if p.iter().any(|x| !x.is_finite() || x.abs() > 1e9) {
        return Err(invalid(
            "point",
            "coordinates must be finite and within 1000000000 mm",
        ));
    }
    Ok(p)
}
fn unit(v: [f64; 3]) -> Result<[f64; 3], PluginError> {
    let n = dot3(v, v).sqrt();
    if !n.is_finite() || n < 1e-12 {
        return Err(invalid("direction", "direction has zero length"));
    }
    Ok(v.map(|x| x / n))
}
pub(crate) fn load() -> Result<Value, PluginError> {
    let reply = command("storage.get", json!({}))?;
    let setup = reply
        .pointer("/document/setup")
        .cloned()
        .unwrap_or_else(|| json!({"version":1,"body":null,"groups":[]}));
    if setup.get("version").and_then(Value::as_u64) != Some(1)
        || setup.get("groups").and_then(Value::as_array).is_none()
    {
        return Err(invalid("setup", "unsupported or damaged FEA setup"));
    }
    validate(&setup)?;
    Ok(setup)
}
fn groups(setup: &Value) -> Result<&[Value], PluginError> {
    let g = setup
        .get("groups")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("setup", "missing setup items"))?;
    if g.len() > MAX_GROUPS {
        return Err(invalid(
            "setup",
            "at most 32 fixture/force groups are supported",
        ));
    }
    Ok(g)
}
fn validate(setup: &Value) -> Result<(), PluginError> {
    if setup.to_string().len() > 48_000 {
        return Err(invalid("setup", "saved setup exceeds the supported size"));
    }
    let mut names = BTreeSet::new();
    for item in groups(setup)? {
        let name = text(item, "name", "")?;
        if name.is_empty()
            || name.len() > 48
            || name.chars().any(char::is_control)
            || !names.insert(name)
        {
            return Err(invalid("setup", "invalid or duplicate saved item name"));
        }
        let refs = item
            .get("locations")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("setup", "missing saved picks"))?;
        if refs.is_empty() || refs.len() > 64 {
            return Err(invalid("setup", "invalid saved selection count"));
        }
        let size = number(item, "symbol_size_mm", 0.)?;
        if !(0.0..=1e6).contains(&size) {
            return Err(invalid("setup", "invalid saved marker size"));
        }
        match text(item, "kind", "")? {
            "force" => {
                let v = point(&item["vector_n"])?;
                if v.iter().any(|x| x.abs() > 1e8)
                    || dot3(v, v) < 1e-18
                    || !matches!(text(item, "distribution", "")?, "total" | "per_location")
                {
                    return Err(invalid("setup", "invalid saved force"));
                }
            }
            "fixture" => {
                let f = &item["fixture"];
                if !matches!(
                    text(f, "type", "")?,
                    "fixed"
                        | "roller-x"
                        | "roller-y"
                        | "roller-z"
                        | "roller-normal"
                        | "custom"
                        | "displacement"
                ) {
                    return Err(invalid("setup", "unknown saved fixture type"));
                }
                let holds = f
                    .get("hold")
                    .and_then(Value::as_array)
                    .ok_or_else(|| invalid("setup", "missing saved restraints"))?;
                if holds.len() != 3 || holds.iter().any(|v| !v.is_boolean()) {
                    return Err(invalid("setup", "invalid saved restraint mask"));
                }
                if matches!(text(f, "type", "")?, "custom" | "displacement")
                    && !holds.iter().any(|v| v.as_bool() == Some(true))
                {
                    return Err(invalid("setup", "saved fixture restrains no axes"));
                }
                let values = point(&f["values_mm"])?;
                if values.iter().any(|v| v.abs() > 1e6) {
                    return Err(invalid("setup", "invalid saved displacement"));
                }
            }
            _ => return Err(invalid("setup", "unknown saved item kind")),
        }
    }
    Ok(())
}
pub(crate) fn saved(params: &Value) -> Result<bool, PluginError> {
    match params.get("setup_mode").and_then(Value::as_str) {
        Some("saved") => Ok(true),
        Some("quick") => Ok(false),
        Some(_) => Err(invalid("setup_mode", "choose saved or quick")),
        None => Ok(params.get("fixed_face").is_none() && params.get("fixed_edges").is_none()),
    }
}
pub(crate) fn body(setup: &Value) -> Result<&str, PluginError> {
    setup
        .get("body")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("setup", "add fixtures and forces first"))
}
fn store(setup: &Value) -> Result<(), PluginError> {
    if setup.to_string().len() > 48_000 {
        return Err(invalid(
            "setup",
            "setup exceeds 48 KB; reduce the number of picks",
        ));
    }
    command("storage.patch", json!({"patch":{"setup":setup}}))?;
    Ok(())
}

struct Geometry {
    faces: Vec<Value>,
    edges: Vec<Value>,
}
impl Geometry {
    fn read(body: &str) -> Result<Self, PluginError> {
        let f = command("model.faces", json!({"body":body}))?;
        let e = command("model.edges", json!({"body":body}))?;
        Ok(Self {
            faces: f
                .get("faces")
                .and_then(Value::as_array)
                .cloned()
                .ok_or_else(|| invalid("body", "missing faces"))?,
            edges: e
                .get("edges")
                .and_then(Value::as_array)
                .cloned()
                .ok_or_else(|| invalid("body", "missing edges"))?,
        })
    }
    fn capture(&self, pick: &Value, placement: &str) -> Result<Value, PluginError> {
        let kind = pick
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("locations", "invalid selection"))?;
        if kind == "external_sketch_point" {
            let sketch = pick
                .get("sketch")
                .and_then(Value::as_u64)
                .ok_or_else(|| invalid("locations", "missing sketch"))?;
            let id = pick
                .get("id")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("locations", "missing sketch point"))?;
            return Ok(json!({"kind":"sketch_point","sketch":sketch,"id":id}));
        }
        if !matches!(kind, "face" | "edge") {
            return Err(invalid("locations", "pick faces, edges or sketch points"));
        }
        let list = if kind == "face" {
            &self.faces
        } else {
            &self.edges
        };
        let index = selection_index(pick)?;
        let entity = list
            .iter()
            .find(|v| v.get("index").and_then(Value::as_u64) == Some(index as u64))
            .ok_or_else(|| invalid("locations", "picked geometry no longer exists"))?;
        let name = entity
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("locations", "picked geometry has no persistent name"))?;
        Ok(json!({"kind":kind,"name":name,"point":selection_point(pick)?,"placement":placement}))
    }
    fn location(&self, reference: &Value) -> Result<Location, PluginError> {
        let kind = text(reference, "kind", "")?;
        if kind == "point" {
            return Ok(Location {
                at: point(&reference["point"])?,
                normal: None,
                region: None,
            });
        }
        if kind == "sketch_point" {
            let reply = command("sketch.inspect", json!({"sketch":reference.get("sketch")}))?;
            let id = text(reference, "id", "")?;
            let p = reply
                .get("points")
                .and_then(Value::as_array)
                .and_then(|p| {
                    p.iter()
                        .find(|p| p.get("id").and_then(Value::as_str) == Some(id))
                })
                .ok_or_else(|| {
                    invalid("locations", format!("sketch point {id} no longer exists"))
                })?;
            let at = if let Some(world) = p.get("world") {
                point(world)?
            } else {
                let plane = plane_from_sketch(&reply)?;
                let xy = p
                    .get("pos")
                    .or_else(|| p.get("at"))
                    .and_then(Value::as_array)
                    .ok_or_else(|| invalid("locations", "sketch point coordinates are missing"))?;
                let x = xy
                    .first()
                    .and_then(Value::as_f64)
                    .ok_or_else(|| invalid("locations", "invalid sketch X"))?;
                let y = xy
                    .get(1)
                    .and_then(Value::as_f64)
                    .ok_or_else(|| invalid("locations", "invalid sketch Y"))?;
                std::array::from_fn(|i| plane.origin[i] + x * plane.x[i] + y * plane.y[i])
            };
            return Ok(Location {
                at,
                normal: None,
                region: None,
            });
        }
        if !matches!(kind, "face" | "edge") {
            return Err(invalid("locations", "unknown saved location kind"));
        }
        let name = text(reference, "name", "")?;
        let list = if kind == "face" {
            &self.faces
        } else {
            &self.edges
        };
        let entity = list
            .iter()
            .find(|e| e.get("name").and_then(Value::as_str) == Some(name))
            .ok_or_else(|| {
                invalid(
                    "locations",
                    format!("geometry {name} is stale; edit this setup item and pick it again"),
                )
            })?;
        let at = point(&reference["point"])?;
        let normal = if kind == "face" {
            parse_point3(entity.get("plane_normal"))
        } else {
            None
        };
        if text(reference, "placement", "region")? == "points" {
            return Ok(Location {
                at,
                normal,
                region: None,
            });
        }
        if kind == "edge" {
            return Ok(Location {
                at,
                normal: None,
                region: Some(Region::Edge(edge_polyline(entity, "locations")?)),
            });
        }
        let n=normal.ok_or_else(||invalid("locations","distributed face regions currently require planar faces; use Point picks on curved faces"))?;
        let origin = point(&entity["point"])?;
        let seed = if n[2].abs() > 0.9 {
            [1., 0., 0.]
        } else {
            [0., 0., 1.]
        };
        let y = unit(cross3(n, seed))?;
        let x = cross3(y, n);
        let plane = Plane { origin, x, y };
        let loops = boundary_polygons(&face_edges(&self.edges, name), plane)?;
        let delta = std::array::from_fn(|i| at[i] - origin[i]);
        let at = if dot3(delta, n).abs() > 1e-6 || !inside_domain(project(at, plane), &loops) {
            origin
        } else {
            at
        };
        Ok(Location {
            at,
            normal: Some(n),
            region: Some(Region::Face(plane, loops, n)),
        })
    }
}
enum Region {
    Edge(Vec<[f64; 3]>),
    Face(Plane, Vec<Vec<Point2>>, [f64; 3]),
}
struct Location {
    at: [f64; 3],
    normal: Option<[f64; 3]>,
    region: Option<Region>,
}

fn native_location(location: &Location, frame: Option<Plane>) -> Value {
    let vector = |v| local_vector(v, frame);
    let position =
        |p: [f64; 3]| frame.map_or(p, |f| vector(std::array::from_fn(|i| p[i] - f.origin[i])));
    match &location.region {
        None => json!({"type":"point","at":position(location.at)}),
        Some(Region::Edge(points)) if points.len() == 2 => {
            json!({"type":"edge","a":position(points[0]),"b":position(points[1])})
        }
        Some(Region::Edge(points)) => {
            json!({"type":"polyline","points":points.iter().copied().map(position).collect::<Vec<_>>()})
        }
        Some(Region::Face(f, loops, _)) => {
            json!({"type":"face","origin":position(f.origin),"x":vector(f.x),"y":vector(f.y),"polygons":loops.iter().map(|p|p.iter().map(|p|[p.x,p.y]).collect::<Vec<_>>()).collect::<Vec<_>>()})
        }
    }
}
pub(crate) fn native_regions(
    body: &str,
    picks: &Value,
    frame: Option<Plane>,
) -> Result<Vec<Value>, PluginError> {
    let geometry = Geometry::read(body)?;
    picks
        .as_array()
        .ok_or_else(|| invalid("selection", "expected picks"))?
        .iter()
        .map(|p| {
            if p.get("body")
                .and_then(Value::as_str)
                .is_some_and(|b| b != body)
            {
                return Err(invalid(
                    "selection",
                    "all picks must belong to the same body",
                ));
            }
            let reference = geometry.capture(p, "region")?;
            Ok(native_location(&geometry.location(&reference)?, frame))
        })
        .collect()
}
pub(crate) fn native_conditions(
    body: &str,
    frame: Option<Plane>,
) -> Result<Vec<Value>, PluginError> {
    let setup = load()?;
    if self::body(&setup)? != body {
        return Err(invalid(
            "setup",
            "the selected body differs from the saved setup",
        ));
    }
    let geometry = Geometry::read(body)?;
    let mut output = Vec::new();
    for item in groups(&setup)? {
        let locations = locations(item, &geometry)?;
        let kind = if text(item, "kind", "")? == "force" {
            json!({"type":"force","vector_n":local_vector(point(&item["vector_n"])?,frame),"per_location":text(item,"distribution","")?=="per_location"})
        } else {
            let fixture = &item["fixture"];
            let kind = text(fixture, "type", "")?;
            let mut restraints = Vec::new();
            if kind == "roller-normal" {
                let normal = locations
                    .first()
                    .and_then(|l| l.normal)
                    .ok_or_else(|| invalid("fixture", "normal roller needs planar faces"))?;
                if locations
                    .iter()
                    .any(|l| l.normal.is_none_or(|v| dot3(normal, v).abs() < 0.999999))
                {
                    return Err(invalid("fixture", "normal roller faces must be parallel"));
                }
                restraints.push(json!({"normal":local_vector(normal,frame),"displacement_mm":0.}));
            } else {
                for axis in 0..3 {
                    let held = match kind {
                        "fixed" => true,
                        "roller-x" => axis == 0,
                        "roller-y" => axis == 1,
                        "roller-z" => axis == 2,
                        _ => fixture["hold"]
                            .get(axis)
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                    };
                    if held {
                        let mut normal = [0.; 3];
                        normal[axis] = 1.;
                        let value = if kind == "displacement" {
                            fixture["values_mm"]
                                .get(axis)
                                .and_then(Value::as_f64)
                                .unwrap_or(0.)
                        } else {
                            0.
                        };
                        restraints.push(
                            json!({"normal":local_vector(normal,frame),"displacement_mm":value}),
                        );
                    }
                }
            }
            json!({"type":"fixture","restraints":restraints})
        };
        output.push(json!({"name":item.get("name"),"locations":locations.iter().map(|l|native_location(l,frame)).collect::<Vec<_>>(),"kind":kind}));
    }
    Ok(output)
}
fn locations(group: &Value, geometry: &Geometry) -> Result<Vec<Location>, PluginError> {
    let refs = group
        .get("locations")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("locations", "missing picks"))?;
    if refs.is_empty() || refs.len() > 64 {
        return Err(invalid("locations", "use 1 to 64 picks per group"));
    }
    refs.iter().map(|r| geometry.location(r)).collect()
}
pub(crate) fn direction(params: &Value) -> Result<[f64; 3], PluginError> {
    let v = match text(params, "direction", "angles")? {
        "angles" => {
            let magnitude = number(params, "force_n", 100.)?;
            let az = number(params, "azimuth_deg", 0.)?;
            let el = number(params, "elevation_deg", -90.)?;
            if !(0.000001..=1e8).contains(&magnitude)
                || !(-360.0..=360.0).contains(&az)
                || !(-90.0..=90.0).contains(&el)
            {
                return Err(invalid("direction", "force/angle outside supported ranges"));
            }
            let (a, e) = (az.to_radians(), el.to_radians());
            [
                magnitude * e.cos() * a.cos(),
                magnitude * e.cos() * a.sin(),
                magnitude * e.sin(),
            ]
        }
        "components" => [
            number(params, "force_x_n", 0.)?,
            number(params, "force_y_n", 0.)?,
            number(params, "force_z_n", -100.)?,
        ],
        _ => return Err(invalid("direction", "choose angles or components")),
    };
    if v.iter().any(|x| !x.is_finite() || x.abs() > 1e8) || dot3(v, v) < 1e-18 {
        return Err(invalid(
            "force",
            "use a nonzero finite force up to 100 MN per component",
        ));
    }
    Ok(v)
}
fn fixture(params: &Value) -> Result<Value, PluginError> {
    let kind = text(params, "fixture_type", "fixed")?;
    if !matches!(
        kind,
        "fixed"
            | "roller-x"
            | "roller-y"
            | "roller-z"
            | "roller-normal"
            | "custom"
            | "displacement"
    ) {
        return Err(invalid("fixture_type", "unknown fixture type"));
    }
    let hold = [
        flag(params, "hold_x", true)?,
        flag(params, "hold_y", true)?,
        flag(params, "hold_z", true)?,
    ];
    if matches!(kind, "custom" | "displacement") && !hold.iter().any(|v| *v) {
        return Err(invalid("fixture_type", "restrain at least one axis"));
    }
    let values = [
        number(params, "displacement_x_mm", 0.)?,
        number(params, "displacement_y_mm", 0.)?,
        number(params, "displacement_z_mm", 0.)?,
    ];
    if values.iter().any(|v| !v.is_finite() || v.abs() > 1e6) {
        return Err(invalid(
            "displacement",
            "displacements must be finite and within 1000000 mm",
        ));
    }
    Ok(json!({"type":kind,"hold":hold,"values_mm":values}))
}

pub(crate) fn put(params: &Value, kind: &str) -> Result<Value, PluginError> {
    let mut setup = load()?;
    let mut items = groups(&setup)?.to_vec();
    let picks = params
        .get("locations")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let selected = params
        .get("design_body")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|p| p.get("name"))
        .and_then(Value::as_str);
    let picked = picks
        .iter()
        .find_map(|p| p.get("body").and_then(Value::as_str));
    let target = selected
        .or(picked)
        .or_else(|| setup.get("body").and_then(Value::as_str))
        .ok_or_else(|| invalid("design_body", "pick a body, or pick a face/edge on it"))?
        .to_string();
    if let Some(old) = setup.get("body").and_then(Value::as_str)
        && old != target
    {
        return Err(invalid(
            "design_body",
            "clear the setup before changing its design body",
        ));
    }
    if picks.iter().any(|p| {
        p.get("body")
            .and_then(Value::as_str)
            .is_some_and(|b| b != target)
    }) {
        return Err(invalid(
            "locations",
            "every pick must belong to the design body",
        ));
    }
    let geometry = Geometry::read(&target)?;
    let placement = text(params, "placement", "region")?;
    let refs = if placement == "coordinates" {
        vec![
            json!({"kind":"point","point":[number(params,"point_x_mm",0.)?,number(params,"point_y_mm",0.)?,number(params,"point_z_mm",0.)?]}),
        ]
    } else if matches!(placement, "region" | "points") {
        picks
            .iter()
            .map(|p| geometry.capture(p, placement))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        return Err(invalid(
            "placement",
            "choose regions, point picks or XYZ coordinates",
        ));
    };
    let requested = text(params, "name", "")?.trim();
    if requested.len() > 48 || requested.chars().any(char::is_control) {
        return Err(invalid("name", "use a name of at most 48 characters"));
    }
    let name = if requested.is_empty() {
        (1..=MAX_GROUPS + 1)
            .map(|i| format!("{} {i}", if kind == "force" { "Force" } else { "Fixture" }))
            .find(|n| {
                !items
                    .iter()
                    .any(|i| i.get("name").and_then(Value::as_str) == Some(n))
            })
            .ok_or_else(|| invalid("setup", "too many items"))?
    } else {
        requested.to_string()
    };
    let size = number(params, "symbol_size_mm", 0.)?;
    if !(0.0..=1e6).contains(&size) {
        return Err(invalid(
            "symbol_size_mm",
            "use 0 for automatic, or a positive size up to 1000000 mm",
        ));
    }
    let mut item = json!({"name":name,"kind":kind,"locations":refs,"symbol_size_mm":size});
    if kind == "force" {
        let distribution = text(params, "distribution", "total")?;
        if !matches!(distribution, "total" | "per_location") {
            return Err(invalid("distribution", "unknown force distribution"));
        }
        item["vector_n"] = json!(direction(params)?);
        item["distribution"] = json!(distribution);
    } else {
        item["fixture"] = fixture(params)?;
    }
    let resolved = locations(&item, &geometry)?;
    if kind == "fixture"
        && item.pointer("/fixture/type").and_then(Value::as_str) == Some("roller-normal")
    {
        let n = resolved
            .first()
            .and_then(|l| l.normal)
            .ok_or_else(|| invalid("fixture_type", "normal rollers require planar face picks"))?;
        if resolved
            .iter()
            .any(|l| l.normal.is_none_or(|v| dot3(n, v).abs() < 0.999999))
        {
            return Err(invalid(
                "fixture_type",
                "use separate normal-roller items for faces with different normals",
            ));
        }
    }
    if let Some(i) = items
        .iter()
        .position(|i| i.get("name").and_then(Value::as_str) == Some(&name))
    {
        items[i] = item;
    } else {
        items.push(item);
    }
    setup["body"] = json!(target);
    setup["groups"] = json!(items);
    let _ = groups(&setup)?;
    crate::results::clear()?;
    store(&setup)?;
    draw(&setup)?;
    Ok(json!({"name":name,"body":target,"groups":groups(&setup)?.len(),"saved":true}))
}
pub(crate) fn remove(params: &Value) -> Result<Value, PluginError> {
    let mut setup = load()?;
    let name = text(params, "name", "")?;
    let mut g = groups(&setup)?.to_vec();
    let before = g.len();
    g.retain(|i| i.get("name").and_then(Value::as_str) != Some(name));
    if g.len() == before {
        return Err(invalid("name", "no setup item has that name"));
    }
    setup["groups"] = json!(g);
    crate::results::clear()?;
    store(&setup)?;
    draw(&setup)?;
    Ok(json!({"removed":name}))
}
fn clear_markers() -> Result<(), PluginError> {
    let doc = command(
        "document.inspect",
        json!({"timeline":"summary","bodies":false}),
    )?;
    let mut ids = Vec::new();
    if let Some(timeline) = doc.get("timeline").and_then(Value::as_array) {
        for row in timeline {
            if row.get("type").and_then(Value::as_str) == Some("MeshFeature")
                && let Some(id) = row.get("id").and_then(Value::as_u64)
            {
                let detail = command("timeline.inspect", json!({"feature":id}))?;
                if detail.pointer("/definition/file").and_then(Value::as_str) == Some(MARKER) {
                    ids.push(id);
                }
            }
        }
    }
    if !ids.is_empty() {
        command("timeline.delete", json!({"features":ids}))?;
    }
    Ok(())
}
pub(crate) fn clear() -> Result<Value, PluginError> {
    crate::results::clear()?;
    clear_markers()?;
    command("storage.patch", json!({"patch":{"setup":null}}))?;
    Ok(json!({"cleared":true}))
}
pub(crate) fn show() -> Result<Value, PluginError> {
    let setup = load()?;
    draw(&setup)?;
    Ok(setup)
}

pub(crate) fn bar(
    mesh: &mut crate::results::Mesh,
    a: [f64; 3],
    b: [f64; 3],
    radius: f64,
) -> Result<(), PluginError> {
    let axis = unit(std::array::from_fn(|i| b[i] - a[i]))?;
    let seed = if axis[2].abs() < 0.9 {
        [0., 0., 1.]
    } else {
        [1., 0., 0.]
    };
    let x = unit(cross3(axis, seed))?;
    let y = cross3(axis, x);
    let ring = |p: [f64; 3], i: usize| {
        let angle = i as f64 * std::f64::consts::TAU / 6.;
        std::array::from_fn(|k| p[k] + radius * (angle.cos() * x[k] + angle.sin() * y[k]))
    };
    for i in 0..6 {
        let j = (i + 1) % 6;
        mesh.triangle(ring(a, i), ring(b, i), ring(b, j))?;
        mesh.triangle(ring(a, i), ring(b, j), ring(a, j))?;
    }
    Ok(())
}
pub(crate) fn arrow(
    mesh: &mut crate::results::Mesh,
    tip: [f64; 3],
    vector: [f64; 3],
    size: f64,
) -> Result<(), PluginError> {
    let n = unit(vector)?;
    let tail = std::array::from_fn(|i| tip[i] - n[i] * size);
    let base = std::array::from_fn(|i| tip[i] - n[i] * size * 0.3);
    bar(mesh, tail, base, size * 0.035)?;
    let seed = if n[2].abs() < 0.9 {
        [0., 0., 1.]
    } else {
        [1., 0., 0.]
    };
    let x = unit(cross3(n, seed))?;
    let y = cross3(n, x);
    for i in 0..8 {
        let p = |j: usize| {
            let t = j as f64 * std::f64::consts::TAU / 8.;
            std::array::from_fn(|k| base[k] + size * 0.14 * (t.cos() * x[k] + t.sin() * y[k]))
        };
        mesh.triangle(p(i), p((i + 1) % 8), tip)?;
    }
    Ok(())
}
pub(crate) fn cross(
    mesh: &mut crate::results::Mesh,
    at: [f64; 3],
    size: f64,
) -> Result<(), PluginError> {
    for d in [[1., 1., 0.], [1., -1., 0.], [0., 0., 1.]] {
        let a = std::array::from_fn(|i| at[i] - d[i] * size * 0.2);
        let b = std::array::from_fn(|i| at[i] + d[i] * size * 0.2);
        bar(mesh, a, b, size * 0.035)?;
    }
    Ok(())
}
fn symbol_scale(geometry: &Geometry) -> f64 {
    let points: Vec<_> = geometry
        .edges
        .iter()
        .filter_map(|e| parse_point3(e.get("start")))
        .collect();
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for p in points {
        for i in 0..3 {
            low[i] = low[i].min(p[i]);
            high[i] = high[i].max(p[i]);
        }
    }
    let d = low
        .iter()
        .zip(high)
        .map(|(a, b)| (b - a).powi(2))
        .sum::<f64>()
        .sqrt();
    if d.is_finite() && d > 0. {
        d * 0.14
    } else {
        5.
    }
}
// Keep the display bounded while covering the selected face, including holes.
fn marker_points(location: &Location, size: f64) -> Vec<[f64; 3]> {
    let Some(Region::Face(plane, loops, _)) = &location.region else {
        return vec![location.at];
    };
    let mut low = [f64::INFINITY; 2];
    let mut high = [f64::NEG_INFINITY; 2];
    for p in loops.iter().flatten() {
        low[0] = low[0].min(p.x);
        low[1] = low[1].min(p.y);
        high[0] = high[0].max(p.x);
        high[1] = high[1].max(p.y);
    }
    let spacing = (size * 1.8).max(1e-6);
    let nx = ((high[0] - low[0]) / spacing).ceil().clamp(1., 8.) as usize;
    let ny = ((high[1] - low[1]) / spacing).ceil().clamp(1., 8.) as usize;
    let mut points = Vec::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let p = Point2 {
                x: low[0] + (ix as f64 + 0.5) * (high[0] - low[0]) / nx as f64,
                y: low[1] + (iy as f64 + 0.5) * (high[1] - low[1]) / ny as f64,
            };
            if inside_domain(p, loops) {
                points.push(std::array::from_fn(|i| {
                    plane.origin[i] + plane.x[i] * p.x + plane.y[i] * p.y
                }));
            }
        }
    }
    if points.is_empty() {
        points.push(location.at);
    }
    points
}
fn draw(setup: &Value) -> Result<(), PluginError> {
    let g = groups(setup)?;
    if g.is_empty() {
        clear_markers()?;
        return Ok(());
    }
    let geometry = Geometry::read(body(setup)?)?;
    let scale = symbol_scale(&geometry);
    let mut meshes = Vec::new();
    for item in g {
        let mut mesh = crate::results::Mesh::default();
        let size = item
            .get("symbol_size_mm")
            .and_then(Value::as_f64)
            .filter(|s| *s > 0.)
            .unwrap_or(scale);
        let force = item.get("kind").and_then(Value::as_str) == Some("force");
        for location in locations(item, &geometry)? {
            for at in marker_points(&location, size) {
                if force {
                    let vector = point(&item["vector_n"])?;
                    let n = unit(vector)?;
                    let tip = if location.normal.is_some_and(|normal| dot3(normal, n) > 0.0) {
                        std::array::from_fn(|i| at[i] + n[i] * size)
                    } else {
                        at
                    };
                    arrow(&mut mesh, tip, vector, size)?;
                } else {
                    let fixture = &item["fixture"];
                    let kind = text(fixture, "type", "fixed")?;
                    cross(
                        &mut mesh,
                        at,
                        if kind == "fixed" { size } else { size * 0.55 },
                    )?;
                    let axes: Vec<[f64; 3]> = if kind == "roller-normal" {
                        vec![location.normal.ok_or_else(|| {
                            invalid("fixture", "normal fixture requires a planar face")
                        })?]
                    } else {
                        (0..3)
                            .filter(|axis| match kind {
                                "fixed" => false,
                                "roller-x" => *axis == 0,
                                "roller-y" => *axis == 1,
                                "roller-z" => *axis == 2,
                                _ => fixture
                                    .get("hold")
                                    .and_then(Value::as_array)
                                    .and_then(|a| a.get(*axis))
                                    .and_then(Value::as_bool)
                                    .unwrap_or(false),
                            })
                            .map(|axis| {
                                let mut v = [0.; 3];
                                v[axis] = 1.;
                                v
                            })
                            .collect()
                    };
                    for n in axes {
                        bar(
                            &mut mesh,
                            std::array::from_fn(|i| at[i] - n[i] * size * 0.4),
                            std::array::from_fn(|i| at[i] + n[i] * size * 0.4),
                            size * 0.045,
                        )?;
                    }
                }
            }
        }
        meshes.push(mesh.json(
            format!(
                "FEA {} {}",
                if force { "force" } else { "fixture" },
                text(item, "name", "")?
            ),
            if force {
                [0.95, 0.16, 0.05]
            } else {
                [0., 0.7, 0.85]
            },
        ));
    }
    clear_markers()?;
    let request = json!({"feature":{"type":"mesh_import","name":"FEA forces and fixtures","file":MARKER,"meshes":meshes}});
    if request.to_string().len() > 900_000 {
        return Err(invalid(
            "locations",
            "too many marker vertices; reduce the number of picks",
        ));
    }
    let result = command("timeline.add", request)?;
    if result.get("error").is_some_and(|e| !e.is_null()) {
        return Err(invalid("markers", result["error"].to_string()));
    }
    Ok(())
}

pub(crate) struct Applied {
    pub step: Step,
    pub nodal_force: BTreeMap<u32, [f64; 3]>,
    pub mapped: Vec<Value>,
}
fn frame(metadata: &Value) -> Result<Option<Plane>, PluginError> {
    metadata
        .get("frame")
        .map(|f| {
            Ok(Plane {
                origin: point(&f["origin"])?,
                x: point(&f["x"])?,
                y: point(&f["y"])?,
            })
        })
        .transpose()
}
fn local_vector(v: [f64; 3], plane: Option<Plane>) -> [f64; 3] {
    plane.map_or(v, |p| {
        [dot3(v, p.x), dot3(v, p.y), dot3(v, cross3(p.x, p.y))]
    })
}
fn world(p: [f64; 3], plane: Option<Plane>) -> [f64; 3] {
    plane.map_or(p, |f| {
        std::array::from_fn(|i| f.origin[i] + p[0] * f.x[i] + p[1] * f.y[i])
    })
}
// Region matching must not span several layers on thin, anisotropic cells.
// Point snapping instead uses half the cell diagonal, including all axes.
fn snap_distances(model: &Model) -> (f64, f64) {
    let mut shortest = f64::INFINITY;
    let mut diagonal = 0.0_f64;
    for element in model.elements().values() {
        let Some(a) = element.nodes.first().and_then(|n| model.nodes().get(n)) else {
            continue;
        };
        for label in element.nodes.iter().skip(1) {
            if let Some(b) = model.nodes().get(label) {
                let d = dot3(
                    std::array::from_fn(|i| a.xyz[i] - b.xyz[i]),
                    std::array::from_fn(|i| a.xyz[i] - b.xyz[i]),
                )
                .sqrt()
                    * 1000.;
                if d > 1e-12 {
                    shortest = shortest.min(d);
                    diagonal = diagonal.max(d);
                }
            }
        }
    }
    (
        if shortest.is_finite() {
            shortest * 0.55
        } else {
            0.
        },
        diagonal * 0.55,
    )
}
fn node_labels(
    location: &Location,
    nodes: &BTreeMap<u32, [f64; 3]>,
    tolerance: f64,
) -> Result<Vec<u32>, PluginError> {
    if location.region.is_none() {
        let nearest = nodes
            .iter()
            .map(|(n, p)| {
                (
                    *n,
                    dot3(
                        std::array::from_fn(|i| p[i] - location.at[i]),
                        std::array::from_fn(|i| p[i] - location.at[i]),
                    )
                    .sqrt(),
                )
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or_else(|| invalid("locations", "mesh has no nodes"))?;
        if nearest.1 > tolerance {
            return Err(invalid(
                "locations",
                "point is too far from the analysis mesh; refine the mesh or correct the point",
            ));
        }
        return Ok(vec![nearest.0]);
    }
    let mut labels = Vec::new();
    for (label, p) in nodes {
        let matches = match &location.region {
            Some(Region::Edge(points)) => points.windows(2).any(|edge| {
                let [a, b] = [edge[0], edge[1]];
                let ab = std::array::from_fn(|i| b[i] - a[i]);
                let ap = std::array::from_fn(|i| p[i] - a[i]);
                let t = (dot3(ap, ab) / dot3(ab, ab)).clamp(0., 1.);
                let d = std::array::from_fn(|i| ap[i] - t * ab[i]);
                dot3(d, d).sqrt() <= tolerance
            }),
            Some(Region::Face(plane, loops, normal)) => {
                let d = std::array::from_fn(|i| p[i] - plane.origin[i]);
                let xy = project(*p, *plane);
                dot3(d, *normal).abs() <= tolerance
                    && (inside_domain(xy, loops)
                        || loops.iter().any(|poly| {
                            poly.iter()
                                .copied()
                                .zip(poly.iter().copied().cycle().skip(1))
                                .take(poly.len())
                                .any(|(a, b)| {
                                    point_segment_distance(xy, Segment { a, b }).0
                                        <= tolerance * 0.25
                                })
                        }))
            }
            None => false,
        };
        if matches {
            labels.push(*label);
        }
    }
    if labels.is_empty() {
        return Err(invalid(
            "locations",
            "this region reaches no analysis nodes; refine the mesh",
        ));
    }
    Ok(labels)
}
pub(crate) fn apply(
    model: &mut Model,
    setup: &Value,
    metadata: &Value,
) -> Result<Applied, PluginError> {
    let geometry = Geometry::read(body(setup)?)?;
    let plane = frame(metadata)?;
    let (region_tolerance, point_tolerance) = snap_distances(model);
    let nodes = model
        .nodes()
        .iter()
        .map(|(n, p)| (*n, world(p.xyz.map(|x| x * 1000.), plane)))
        .collect::<BTreeMap<_, _>>();
    let mut step = Step::new("Static", fieldcraft_model::Procedure::Static {});
    let mut nodal_force = BTreeMap::new();
    let mut mapped = Vec::new();
    let mut counts = [0; 2];
    for (group_index, item) in groups(setup)?.iter().enumerate() {
        let is_force = text(item, "kind", "")? == "force";
        let loc = locations(item, &geometry)?;
        let selections = loc
            .iter()
            .map(|l| {
                node_labels(
                    l,
                    &nodes,
                    if l.region.is_some() {
                        region_tolerance
                    } else {
                        point_tolerance
                    },
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let per_location = is_force && text(item, "distribution", "total")? == "per_location";
        let parts = if per_location {
            selections
        } else {
            vec![
                selections
                    .into_iter()
                    .flatten()
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect(),
            ]
        };
        let mut affected = BTreeSet::new();
        for (part_index, labels) in parts.into_iter().enumerate() {
            let set = format!("G{group_index}P{part_index}");
            affected.extend(labels.iter().copied());
            model
                .add_set(
                    &set,
                    fieldcraft_model::Set {
                        nodes: labels.clone(),
                        ..Default::default()
                    },
                )
                .map_err(|e| invalid("setup", e))?;
            if is_force {
                let vector = local_vector(point(&item["vector_n"])?, plane);
                if plane.is_some() && vector[2].abs() > 1e-8 * dot3(vector, vector).sqrt().max(1.) {
                    return Err(invalid(
                        "force",
                        "2D loads must lie in the analysis face plane",
                    ));
                }
                let vector = [
                    vector[0],
                    vector[1],
                    if plane.is_some() { 0. } else { vector[2] },
                ];
                model.add_load(&set,serde_json::from_value(json!({"type":"force","target":{"set":set},"vector":vector,"distribution":"total"})).map_err(|e|invalid("force",e))?).map_err(|e|invalid("force",e))?;
                for n in &labels {
                    let f = nodal_force.entry(*n).or_insert([0.; 3]);
                    for i in 0..3 {
                        f[i] += vector[i] / labels.len() as f64;
                    }
                }
                step.loads.insert(set);
            } else {
                let f = &item["fixture"];
                let kind = text(f, "type", "fixed")?;
                if kind == "fixed" {
                    model
                        .add_boundary_condition(
                            &set,
                            fieldcraft_model::BoundaryCondition::Fixed {
                                target: fieldcraft_model::Target::Set(set.clone()),
                            },
                        )
                        .map_err(|e| invalid("fixture", e))?;
                    step.boundary_conditions.insert(set);
                } else {
                    let mut axes = Vec::new();
                    if kind == "roller-normal" {
                        let n = loc.first().and_then(|l| l.normal).ok_or_else(|| {
                            invalid("fixture", "normal roller needs planar face picks")
                        })?;
                        if loc
                            .iter()
                            .any(|l| l.normal.is_none_or(|v| dot3(n, v).abs() < 0.999999))
                        {
                            return Err(invalid(
                                "fixture",
                                "use separate normal-roller groups for faces with different normals",
                            ));
                        }
                        axes.push((n, 0.));
                    } else {
                        for axis in 0..3 {
                            let held = match kind {
                                "roller-x" => axis == 0,
                                "roller-y" => axis == 1,
                                "roller-z" => axis == 2,
                                _ => f
                                    .get("hold")
                                    .and_then(Value::as_array)
                                    .and_then(|v| v.get(axis))
                                    .and_then(Value::as_bool)
                                    .unwrap_or(false),
                            };
                            if held {
                                let mut n = [0.; 3];
                                n[axis] = 1.;
                                let value = if kind == "displacement" {
                                    f.get("values_mm")
                                        .and_then(Value::as_array)
                                        .and_then(|v| v.get(axis))
                                        .and_then(Value::as_f64)
                                        .ok_or_else(|| invalid("fixture", "missing displacement"))?
                                        / 1000.
                                } else {
                                    0.
                                };
                                axes.push((n, value));
                            }
                        }
                    }
                    for (index, (n, value)) in axes.into_iter().enumerate() {
                        let n = local_vector(n, plane);
                        let length = dot3(
                            [n[0], n[1], if plane.is_some() { 0. } else { n[2] }],
                            [n[0], n[1], if plane.is_some() { 0. } else { n[2] }],
                        )
                        .sqrt();
                        if length < 1e-10 {
                            if value != 0. {
                                return Err(invalid(
                                    "fixture",
                                    "prescribed displacement direction is outside the 2D analysis plane",
                                ));
                            }
                            continue;
                        }
                        if value != 0. && (length - 1.).abs() > 1e-6 {
                            return Err(invalid(
                                "fixture",
                                "prescribed displacement direction must lie in the 2D analysis plane",
                            ));
                        }
                        let n = unit([n[0], n[1], if plane.is_some() { 0. } else { n[2] }])?;
                        let name = format!("{set}A{index}");
                        let condition = if value == 0. {
                            fieldcraft_model::BoundaryCondition::Symmetry {
                                target: fieldcraft_model::Target::Set(set.clone()),
                                plane: fieldcraft_model::Symmetry::Normal(n),
                            }
                        } else {
                            let axis = (0..3)
                                .max_by(|a, b| n[*a].abs().total_cmp(&n[*b].abs()))
                                .ok_or_else(|| invalid("fixture", "missing direction"))?;
                            if n[axis].abs() < 0.999999 {
                                return Err(invalid(
                                    "fixture",
                                    "prescribed displacement on a rotated 2D face must align with its local axes",
                                ));
                            }
                            let mut values = [None; 6];
                            values[axis] = Some(value / n[axis]);
                            fieldcraft_model::BoundaryCondition::Displacement {
                                target: fieldcraft_model::Target::Set(set.clone()),
                                values,
                            }
                        };
                        model
                            .add_boundary_condition(&name, condition)
                            .map_err(|e| invalid("fixture", e))?;
                        step.boundary_conditions.insert(name);
                    }
                }
            }
        }
        counts[usize::from(is_force)] += 1;
        mapped
            .push(json!({"name":item.get("name"),"kind":item.get("kind"),"nodes":affected.len()}));
    }
    if counts[0] == 0 || counts[1] == 0 {
        return Err(invalid(
            "setup",
            "add at least one fixture and one force before solving",
        ));
    }
    Ok(Applied {
        step,
        nodal_force,
        mapped,
    })
}

pub(crate) fn legacy_markers(
    model: &Model,
    result: &fieldcraft_solver::StaticResult,
    metadata: &Value,
    diagonal: f64,
) -> Result<Vec<Value>, PluginError> {
    let plane = frame(metadata)?;
    let mut fixtures = crate::results::Mesh::default();
    let mut forces = crate::results::Mesh::default();
    let size = diagonal * 0.12;
    for name in ["Fixed", "Loaded"] {
        let Some(set) = model.set(name) else { continue };
        let mut center = [0.; 3];
        let mut count = 0;
        for node in &set.nodes {
            if let Some(p) = model.nodes().get(node) {
                let p = world(p.xyz.map(|x| x * 1000.), plane);
                for i in 0..3 {
                    center[i] += p[i];
                }
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        center = center.map(|x| x / count as f64);
        if name == "Fixed" {
            cross(&mut fixtures, center, size)?;
        } else {
            let f = result.applied_total;
            let vector = plane.map_or(f, |p| {
                std::array::from_fn(|i| f[0] * p.x[i] + f[1] * p.y[i])
            });
            if dot3(vector, vector) > 1e-12 {
                arrow(&mut forces, center, vector, size)?;
            }
        }
    }
    Ok(vec![
        fixtures.json("FEA fixture markers".into(), [0., 0.7, 0.85]),
        forces.json("FEA force arrows".into(), [0.95, 0.16, 0.05]),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn thin_cells_do_not_apply_surface_conditions_to_interior_layers() -> Result<(), PluginError> {
        let deck = "*NODE\n1,0,0,0\n2,10,0,0\n3,10,10,0\n4,0,10,0\n5,0,0,0.1\n6,10,0,0.1\n7,10,10,0.1\n8,0,10,0.1\n*ELEMENT,TYPE=C3D8,ELSET=Domain\n1,1,2,3,4,5,6,7,8\n";
        let imported = fieldcraft_decks::abaqus::read::read_in(
            deck,
            fieldcraft_model::units::Preset::MmTonneS,
        )
        .map_err(|e| invalid("test", e))?;
        let (region, point) = snap_distances(&imported.model);
        assert!((region - 0.055).abs() < 1e-9);
        assert!(point > 7. && point < 8.);
        Ok(())
    }
    #[test]
    fn force_angles_and_components_agree() -> Result<(), PluginError> {
        let f = direction(&json!({"force_n":100.,"azimuth_deg":90.,"elevation_deg":0.}))?;
        assert!(f[0].abs() < 1e-10 && (f[1] - 100.).abs() < 1e-10 && f[2].abs() < 1e-10);
        assert!(
            direction(
                &json!({"direction":"components","force_x_n":0.,"force_y_n":0.,"force_z_n":0.})
            )
            .is_err()
        );
        Ok(())
    }
    #[test]
    fn point_mapping_is_bounded_and_regions_are_not_bottom_top_specific() -> Result<(), PluginError>
    {
        let nodes = BTreeMap::from([(1, [0., 0., 0.]), (2, [10., 0., 0.]), (3, [10., 10., 0.])]);
        let p = Location {
            at: [10., 10., 0.],
            normal: None,
            region: None,
        };
        assert_eq!(node_labels(&p, &nodes, 1.)?, vec![3]);
        let far = Location {
            at: [100., 0., 0.],
            normal: None,
            region: None,
        };
        assert!(node_labels(&far, &nodes, 1.).is_err());
        let edge = Location {
            at: [10., 5., 0.],
            normal: None,
            region: Some(Region::Edge(vec![[10., 0., 0.], [10., 10., 0.]])),
        };
        assert_eq!(node_labels(&edge, &nodes, 0.1)?, vec![2, 3]);
        Ok(())
    }
}
