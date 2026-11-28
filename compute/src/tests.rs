use super::*;
use std::fmt::Write;

fn problem(dim: usize, cells: [usize; 3]) -> (Grid, Material, Boundary, Vec<f64>) {
    let grid = Grid {
        dimension: dim,
        cells,
        size_mm: [10., 4., if dim == 3 { 3. } else { 1. }],
        origin_mm: [0.; 3],
    };
    let material = Material {
        young_mpa: 70000.,
        poisson: 0.3,
        thickness_mm: 3.,
    };
    let mut boundary = Boundary::free(&grid);
    for node in 0..grid.node_count() {
        if grid.node_xyz(node)[0] == 0 {
            for a in 0..dim {
                let mut n = [0.; 3];
                n[a] = 1.;
                boundary.hold(node, n, 0., dim).unwrap();
            }
        }
    }
    let mut force = vec![0.; grid.dofs()];
    let tip = grid.node([
        cells[0],
        cells[1] / 2,
        if dim == 3 { cells[2] / 2 } else { 0 },
    ]);
    force[tip * dim + dim - 1] = -100.;
    (grid, material, boundary, force)
}

#[test]
fn solves_match_fieldcraft_for_odd_grids_and_heterogeneous_density() {
    for (dim, cells) in [(2, [7, 5, 1]), (3, [5, 4, 3])] {
        let (grid, material, boundary, force) = problem(dim, cells);
        let density = (0..grid.cell_count())
            .map(|i| 0.3 + 0.07 * (i % 10) as f64)
            .collect::<Vec<_>>();
        let operator = Operator::new(
            grid.clone(),
            material,
            &vec![true; grid.cell_count()],
            &density,
            boundary,
            1e-6,
        )
        .unwrap();
        let mut events = Vec::new();
        let mut control = |e: Event| {
            events.push(e);
            Ok(())
        };
        let solved = solve(
            operator,
            &force,
            None,
            SolveOptions {
                relative_tolerance: 1e-8,
                max_iterations: 300,
            },
            &mut control,
        )
        .unwrap();
        let mut deck = String::from("*NODE\n");
        for n in 0..grid.node_count() {
            let p = grid.position(n);
            writeln!(deck, "{},{},{},{}", n + 1, p[0], p[1], p[2]).unwrap();
        }
        for (cell, rho) in density.iter().enumerate() {
            writeln!(
                deck,
                "*ELEMENT,TYPE={},ELSET=E{cell}\n{},{}",
                if dim == 3 { "C3D8" } else { "CPS4" },
                cell + 1,
                grid.cell_nodes(cell)
                    .iter()
                    .take(grid.corners())
                    .map(|n| (n + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            )
            .unwrap();
            writeln!(deck,"*MATERIAL,NAME=M{cell}\n*ELASTIC\n{},0.3\n*SOLID SECTION,ELSET=E{cell},MATERIAL=M{cell}\n3",material.young_mpa*(1e-6+(1.-1e-6)*rho.powi(3))).unwrap();
        }
        deck.push_str("*NSET,NSET=Fixed\n");
        for n in 0..grid.node_count() {
            if grid.node_xyz(n)[0] == 0 {
                writeln!(deck, "{}", n + 1).unwrap();
            }
        }
        let tip = force.iter().position(|f| *f != 0.).unwrap() / dim;
        writeln!(deck, "*NSET,NSET=Loaded\n{}", tip + 1).unwrap();
        let mut model = fieldcraft_decks::abaqus::read::read_in(
            &deck,
            fieldcraft_model::units::Preset::MmTonneS,
        )
        .unwrap()
        .model;
        model
            .add_boundary_condition(
                "Fixed",
                fieldcraft_model::BoundaryCondition::Fixed {
                    target: fieldcraft_model::Target::Set("Fixed".into()),
                },
            )
            .unwrap();
        let mut vector = [0.; 3];
        vector[dim - 1] = -100.;
        model.add_load("Force",serde_json::from_value(serde_json::json!({"type":"force","target":{"set":"Loaded"},"vector":vector,"distribution":"total"})).unwrap()).unwrap();
        let mut step =
            fieldcraft_model::Step::new("Static", fieldcraft_model::Procedure::Static {});
        step.boundary_conditions.insert("Fixed".into());
        step.loads.insert("Force".into());
        model.add_step(step, None).unwrap();
        let reference = fieldcraft_solver::solve_static(
            &model,
            Some("Static"),
            &fieldcraft_solver::Limits {
                max_dofs: 10000,
                max_factor_entries: 1_000_000,
                max_lanczos_vectors: 1,
                max_newton_iterations: 1,
            },
        )
        .unwrap();
        let max = solved
            .displacement
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        for (slot, label) in reference.nodes.iter().enumerate() {
            for a in 0..dim {
                assert!(
                    (solved.displacement[(*label as usize - 1) * dim + a]
                        - reference.displacement[slot][a] * 1000.)
                        .abs()
                        < max * 1e-6
                );
            }
        }
        let mut reaction = [0.; 3];
        for values in solved.reaction.chunks_exact(dim) {
            for a in 0..dim {
                reaction[a] += values[a];
            }
        }
        assert!((reaction[dim - 1] - 100.).abs() < 1e-4);
        assert!(solved.relative_residual <= 1e-8);
        assert!(events.last().unwrap().stage == "verified_residual");
    }
}

#[test]
fn constraints_are_consistent_and_hostile_grids_are_rejected() {
    let (mut grid, _, mut boundary, _) = problem(3, [3, 2, 2]);
    assert!(boundary.hold(0, [1., 0., 0.], 1., 3).is_err());
    assert!(boundary.hold(999999, [1., 0., 0.], 0., 3).is_err());
    grid.cells = [usize::MAX; 3];
    assert!(grid.validate().is_err());
}

#[test]
fn native_simp_preserves_conditions_and_verifies_the_removed_cell_mesh() {
    let (grid, material, boundary, force) = problem(2, [16, 8, 1]);
    let mut last = None;
    let mut control = |e: Event| {
        last = Some(e);
        Ok(())
    };
    let result = optimize(
        grid.clone(),
        material,
        &vec![true; grid.cell_count()],
        boundary,
        &force,
        OptimizeOptions {
            iterations: 12,
            volume_fraction: 0.6,
            density_threshold: 0.25,
            ..Default::default()
        },
        SolveOptions {
            relative_tolerance: 1e-7,
            max_iterations: 300,
        },
        &mut control,
    )
    .unwrap();
    assert!(result.retained.iter().any(|r| !*r));
    assert!(
        result
            .protected
            .iter()
            .zip(&result.retained)
            .all(|(p, r)| !*p || *r)
    );
    assert!((result.density.iter().sum::<f64>() / grid.cell_count() as f64 - 0.6).abs() < 1e-6);
    assert!(result.history.last().unwrap().compliance < result.history[0].compliance);
    assert!(result.solution.relative_residual < 1e-7);
    let reaction = result
        .solution
        .reaction
        .as_chunks::<2>()
        .0
        .iter()
        .map(|r| r[1])
        .sum::<f64>();
    assert!((reaction - 100.).abs() < 1e-3);
    assert_eq!(last.unwrap().stage, "verified_residual");
    let stress = von_mises(
        &grid,
        material,
        &result.retained,
        &result.solution.displacement,
    )
    .unwrap();
    assert!(stress.iter().all(|v| v.is_finite()));
    assert!(stress.iter().copied().fold(0.0_f32, f32::max) > 0.);
}

#[test]
fn progress_callback_cancels_before_unbounded_work() {
    let (grid, material, bc, force) = problem(3, [8, 8, 8]);
    let op = Operator::new(
        grid.clone(),
        material,
        &vec![true; grid.cell_count()],
        &vec![1.; grid.cell_count()],
        bc,
        1e-6,
    )
    .unwrap();
    let mut control = |_: Event| Err("cancelled".into());
    assert!(
        matches!(solve(op,&force,None,SolveOptions::default(),&mut control),Err(e) if e=="cancelled")
    );
}

#[test]
fn galerkin_transfer_is_adjoint_and_vcycle_is_symmetric() {
    let (grid, material, mut boundary, _) = problem(3, [7, 5, 3]);
    let tip = grid.node([7, 2, 1]);
    boundary.hold(tip, [0.6, 0., 0.8], 0., 3).unwrap();
    let density = (0..grid.cell_count())
        .map(|i| 0.2 + 0.07 * (i % 11) as f64)
        .collect::<Vec<_>>();
    let op = Operator::new(
        grid.clone(),
        material,
        &vec![true; grid.cell_count()],
        &density,
        boundary,
        1e-6,
    )
    .unwrap();
    let mut control = |_: Event| Ok(());
    let mut mg = crate::multigrid::Multigrid::new(op, &mut control).unwrap();
    let fine = &mg.levels[0];
    let coarse = &mg.levels[1];
    let mut x = (0..coarse.grid.dofs())
        .map(|i| (i as f64 * 0.17).sin())
        .collect::<Vec<_>>();
    coarse.boundary.project(3, &mut x);
    let mut px = vec![0.; fine.grid.dofs()];
    crate::multigrid::prolong(fine, coarse, &x, &mut px);
    let mut ap = vec![0.; px.len()];
    fine.apply(&px, &mut ap).unwrap();
    let mut rap = vec![0.; x.len()];
    crate::multigrid::restrict(fine, coarse, &ap, &mut rap);
    let mut ac = vec![0.; x.len()];
    coarse.apply(&x, &mut ac).unwrap();
    let scale = ac.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(
        ac.iter()
            .zip(rap)
            .all(|(a, b)| (a - b).abs() < scale * 1e-10)
    );
    let mut a = (0..grid.dofs())
        .map(|i| (i as f64 * 0.13).cos())
        .collect::<Vec<_>>();
    let mut b = (0..grid.dofs())
        .map(|i| (i as f64 * 0.23).sin())
        .collect::<Vec<_>>();
    fine.boundary.project(3, &mut a);
    fine.boundary.project(3, &mut b);
    let mut ma = vec![0.; a.len()];
    let mut mb = vec![0.; b.len()];
    mg.precondition(&a, &mut ma).unwrap();
    mg.precondition(&b, &mut mb).unwrap();
    let ab = crate::dot4(&a, &mb);
    let ba = crate::dot4(&b, &ma);
    assert!((ab - ba).abs() < ab.abs().max(ba.abs()) * 1e-10);
    assert!(crate::dot4(&a, &ma) > 0.);
}

#[test]
fn native_threads_and_warm_starts_preserve_the_physical_solution() {
    let (grid, material, boundary, force) = problem(3, [12, 12, 8]);
    let build = || {
        Operator::new(
            grid.clone(),
            material,
            &vec![true; grid.cell_count()],
            &vec![0.6; grid.cell_count()],
            boundary.clone(),
            1e-6,
        )
        .unwrap()
    };
    let one = fieldcraft_parallel::with_threads(1, || {
        solve(
            build(),
            &force,
            None,
            SolveOptions::default(),
            &mut |_: Event| Ok(()),
        )
        .unwrap()
    });
    let many = fieldcraft_parallel::with_threads(4, || {
        solve(
            build(),
            &force,
            None,
            SolveOptions::default(),
            &mut |_: Event| Ok(()),
        )
        .unwrap()
    });
    assert_eq!(one.displacement, many.displacement);
    let warm = solve(
        build(),
        &force,
        Some(&one.displacement),
        SolveOptions::default(),
        &mut |_: Event| Ok(()),
    )
    .unwrap();
    assert_eq!(warm.iterations, 0);
    assert!(warm.relative_residual < 1e-7);
}

#[test]
fn stress_units_and_prescribed_motion_match_uniaxial_theory() {
    let grid = Grid {
        dimension: 3,
        cells: [4, 1, 1],
        size_mm: [10., 4., 3.],
        origin_mm: [0.; 3],
    };
    let material = Material {
        young_mpa: 70000.,
        poisson: 0.,
        thickness_mm: 1.,
    };
    let mut boundary = Boundary::free(&grid);
    let mut force = vec![0.; grid.dofs()];
    for n in 0..grid.node_count() {
        let p = grid.node_xyz(n);
        if p[0] == 0 {
            for a in 0..3 {
                let mut axis = [0.; 3];
                axis[a] = 1.;
                boundary.hold(n, axis, 0., 3).unwrap();
            }
        }
        if p[0] == 4 {
            force[n * 3] = -25.;
        }
    }
    let op = || {
        Operator::new(
            grid.clone(),
            material,
            &[true; 4],
            &[1.; 4],
            boundary.clone(),
            0.,
        )
        .unwrap()
    };
    let solution = solve(
        op(),
        &force,
        None,
        SolveOptions {
            relative_tolerance: 1e-9,
            max_iterations: 300,
        },
        &mut |_: Event| Ok(()),
    )
    .unwrap();
    let expected = 100. * 10. / (70000. * 12.);
    let tip = grid.node([4, 0, 0]);
    assert!((solution.displacement[tip * 3] + expected).abs() < expected * 1e-7);
    let stress = von_mises(&grid, material, &[true; 4], &solution.displacement).unwrap();
    assert!(stress.iter().all(|s| (*s as f64 - 100. / 12.).abs() < 1e-5));
    for n in 0..grid.node_count() {
        if grid.node_xyz(n)[0] == 4 {
            boundary.hold(n, [1., 0., 0.], 0.01, 3).unwrap();
        }
    }
    let moved = solve(
        Operator::new(grid.clone(), material, &[true; 4], &[1.; 4], boundary, 0.).unwrap(),
        &vec![0.; grid.dofs()],
        None,
        SolveOptions::default(),
        &mut |_: Event| Ok(()),
    )
    .unwrap();
    assert!((moved.displacement[tip * 3] - 0.01).abs() < 1e-12);
    let reaction = (0..grid.node_count())
        .filter(|n| grid.node_xyz(*n)[0] == 4)
        .map(|n| moved.reaction[n * 3])
        .sum::<f64>();
    assert!((reaction - 840.).abs() < 1e-3);
}

#[test]
fn floating_islands_are_not_accepted_as_verified_solid() {
    let grid = Grid {
        dimension: 3,
        cells: [4, 1, 1],
        size_mm: [4., 1., 1.],
        origin_mm: [0.; 3],
    };
    let material = Material {
        young_mpa: 1000.,
        poisson: 0.3,
        thickness_mm: 1.,
    };
    let mut boundary = Boundary::free(&grid);
    for n in 0..grid.node_count() {
        if grid.node_xyz(n)[0] == 0 {
            for a in 0..3 {
                let mut normal = [0.; 3];
                normal[a] = 1.;
                boundary.hold(n, normal, 0., 3).unwrap();
            }
        }
    }
    let mut active = vec![true, false, false, true];
    assert!(
        Operator::new(
            grid.clone(),
            material,
            &active,
            &[1.; 4],
            boundary.clone(),
            0.
        )
        .is_err()
    );
    let mut force = vec![0.; grid.dofs()];
    force[grid.node([1, 0, 0]) * 3] = -1.;
    assert_eq!(
        crate::support::prune(&grid, &mut active, &boundary, &force).unwrap(),
        1
    );
    assert_eq!(active, vec![true, false, false, false]);
    let mut loaded = vec![true, false, false, true];
    force[grid.node([4, 0, 0]) * 3] = -1.;
    assert!(crate::support::prune(&grid, &mut loaded, &boundary, &force).is_err());
}

#[test]
fn parallel_vector_reductions_are_deterministic() {
    let x = (0..20000)
        .map(|i| (i as f64 * 0.3).sin())
        .collect::<Vec<_>>();
    let y = (0..20000)
        .map(|i| (i as f64 * 0.1).cos())
        .collect::<Vec<_>>();
    let a = fieldcraft_parallel::with_threads(1, || crate::solve::dot(&x, &y));
    let b = fieldcraft_parallel::with_threads(4, || crate::solve::dot(&x, &y));
    assert_eq!(a, b);
    let reference = x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    assert!((a - reference).abs() < 1e-10);
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[test]
#[allow(clippy::panic)]
fn portable_gpu_shaders_validate_without_a_device() {
    let text = include_str!("gpu.wgsl");
    let module = wgpu::naga::front::wgsl::parse_str(text)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(text)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{}", error.emit_to_string(text)));
}

#[test]
fn retained_verification_preserves_cancellation_and_deadline_status() {
    for error in ["cancelled", "job deadline exceeded"] {
        let (grid, material, boundary, force) = problem(2, [16, 8, 1]);
        let mut verifying = false;
        let result = optimize(
            grid,
            material,
            &[true; 128],
            boundary,
            &force,
            OptimizeOptions {
                iterations: 12,
                volume_fraction: 0.6,
                density_threshold: 0.25,
                ..Default::default()
            },
            SolveOptions::default(),
            &mut |event: Event| {
                if event.stage == "retained_verification" {
                    verifying = true;
                }
                if verifying && event.stage == "pcg" {
                    Err(error.to_string())
                } else {
                    Ok(())
                }
            },
        );
        assert!(matches!(result,Err(reason) if reason==error));
    }
}
