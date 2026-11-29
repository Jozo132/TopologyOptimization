use crate::craft::plugin::{
    types::{Datum, PluginError, Value},
    ui::*,
};

pub(crate) fn declarations() -> Declarations {
    Declarations {
        ui_version: 1,
        panels: vec![PanelSpec {
            id: "results".into(),
            title: "Topology Optimization".into(),
            zones: vec![DockZone::Right, DockZone::Left, DockZone::Bottom],
            layout: Layout {
                root: 0,
                nodes: vec![
                    Node {
                        widget: Widget::Group(vec![3, 4, 1, 2]),
                    },
                    Node {
                        widget: Widget::Form(FormSpec {
                            bind: "/results".into(),
                            fields: [
                                ("field", "Result"),
                                ("range", "Range"),
                                ("deformation", "Deformation scale"),
                                ("legend", "Contour bands, low to high"),
                            ]
                            .into_iter()
                            .map(|(key, label)| Field {
                                key: key.into(),
                                label: label.into(),
                                kind: FieldKind::Text,
                                choices: vec![],
                                on_change: None,
                            })
                            .collect(),
                        }),
                    },
                    Node {
                        widget: Widget::Button(ButtonSpec {
                            label: "Clear results".into(),
                            icon: None,
                            entry: "clear-results".into(),
                        }),
                    },
                    Node {
                        widget: Widget::Form(FormSpec {
                            bind: "/mesh".into(),
                            fields: [
                                ("status", "Analysis mesh"),
                                ("quality", "Element quality"),
                                ("counts", "Mesh size"),
                                ("geometry", "Boundary geometry"),
                            ]
                            .into_iter()
                            .map(|(key, label)| Field {
                                key: key.into(),
                                label: label.into(),
                                kind: FieldKind::Text,
                                choices: vec![],
                                on_change: None,
                            })
                            .collect(),
                        }),
                    },
                    Node {
                        widget: Widget::Toolbar(vec![
                            ButtonSpec {
                                label: "Show mesh".into(),
                                icon: None,
                                entry: "show-mesh".into(),
                            },
                            ButtonSpec {
                                label: "Hide mesh".into(),
                                icon: None,
                                entry: "hide-mesh".into(),
                            },
                        ]),
                    },
                ],
            },
        }],
        workspaces: vec![],
    }
}
impl crate::exports::craft::plugin::ui_provider::Guest for crate::Plugin {
    fn describe() -> Declarations {
        declarations()
    }
    fn on_event(_: UiEvent) -> Result<(), PluginError> {
        Ok(())
    }
    fn on_enter(_: String) -> Result<(), PluginError> {
        Ok(())
    }
    fn on_exit(_: String) -> Result<(), PluginError> {
        Ok(())
    }
}
pub(crate) fn results(
    field: &str,
    maximum: f64,
    unit: &str,
    scale: f64,
) -> Result<(), PluginError> {
    set_data(
        "results",
        &[
            Datum {
                path: "/results/field".into(),
                value: Value::Text(
                    if field == "von_mises" {
                        "Von Mises stress"
                    } else {
                        "Displacement magnitude"
                    }
                    .into(),
                ),
            },
            Datum {
                path: "/results/range".into(),
                value: Value::Text(format!("0 – {maximum:.3e} {unit}")),
            },
            Datum {
                path: "/results/deformation".into(),
                value: Value::Text(format!("×{scale:.3e}")),
            },
        ],
    )?;
    set_data(
        "results",
        &[Datum {
            path: "/results/legend".into(),
            value: Value::Text(
                (1..=8)
                    .map(|band| format!("{:.2e}", maximum * band as f64 / 8.))
                    .collect::<Vec<_>>()
                    .join(" · "),
            ),
        }],
    )?;
    show_panel("results", true)
}

pub(crate) fn mesh_info(mesh: &serde_json::Value) -> Result<(), PluginError> {
    let nodes = mesh["points"].as_array().map_or(0, Vec::len);
    let elements = mesh["elements"].as_array().map_or(0, Vec::len);
    set_data(
        "results",
        &[
            Datum {
                path: "/mesh/status".into(),
                value: Value::Text("Ready".into()),
            },
            Datum {
                path: "/mesh/quality".into(),
                value: Value::Text(
                    if mesh["quality"] == "high" {
                        "High Quality — Tet10"
                    } else {
                        "Draft Quality — Tet4"
                    }
                    .into(),
                ),
            },
            Datum {
                path: "/mesh/counts".into(),
                value: Value::Text(format!("{nodes} nodes, {elements} elements")),
            },
            Datum {
                path: "/mesh/geometry".into(),
                value: Value::Text(mesh["geometry"].as_str().unwrap_or("").into()),
            },
        ],
    )?;
    show_panel("results", true)
}
