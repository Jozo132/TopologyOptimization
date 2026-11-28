//! Standalone native CPU compute worker. The SolidCraft plugin exchanges bounded data files.
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod geometry;
mod output;
use serde_json::{Value, json};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use topology_compute::request::Request;
use topology_compute::{Boundary, Control, Event, Grid, Material, Operator, Result, SolveOptions};

struct JobControl<'a> {
    folder: &'a Path,
    id: &'a str,
    started: Instant,
    last_write: Instant,
    seconds: u64,
    last: Value,
}
impl Control for JobControl<'_> {
    fn event(&mut self, event: Event) -> Result<()> {
        let elapsed = self.started.elapsed();
        self.last = json!({"progress":event,"elapsed_seconds":elapsed.as_secs_f64()});
        if self.folder.join(format!("{}.cancel", self.id)).exists() {
            return Err("cancelled".into());
        }
        if elapsed.as_secs() >= self.seconds {
            return Err("job deadline exceeded".into());
        }
        if self.last_write.elapsed() > Duration::from_millis(200) || event.stage != "pcg" {
            let state = json!({"protocol":1,"job_id":self.id,"state":"running","worker_pid":std::process::id(),"updated_unix_seconds":SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e|e.to_string())?.as_secs(),"checkpoint":self.last});
            output::checkpoint(
                &self.folder.join(format!("{}.status.json", self.id)),
                &serde_json::to_vec(&state).map_err(|e| e.to_string())?,
            )?;
            println!("{}", json!({"job_id":self.id,"checkpoint":self.last}));
            self.last_write = Instant::now();
        }
        Ok(())
    }
}
fn process(folder: &Path, path: &Path, seconds: u64) -> Result<()> {
    if std::fs::symlink_metadata(path)
        .map_err(|e| e.to_string())?
        .file_type()
        .is_symlink()
    {
        return Err("request symlinks are not accepted".into());
    }
    let mut data = Vec::new();
    std::fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    if data.len() > 16 * 1024 * 1024 {
        return Err("job request exceeds 16 MiB".into());
    }
    let request: Request = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    request.validate()?;
    if let Ok(info) = std::fs::read_to_string("/proc/meminfo")
        && let Some(available) = info
            .lines()
            .find(|l| l.starts_with("MemAvailable:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<usize>().ok())
        && request.estimated_memory_bytes()
            > available
                .saturating_mul(1024)
                .saturating_sub(256 * 1024 * 1024)
    {
        return Err("not enough currently available RAM for this job".into());
    }
    let id = &request.job_id;
    if path
        .file_name()
        .and_then(|p| p.to_str())
        .is_none_or(|p| p != format!("{id}.request.json") && p != format!("{id}.running.json"))
    {
        return Err("job filename and identity do not match".into());
    }
    let start = Instant::now();
    let mut control = JobControl {
        folder,
        id,
        started: start,
        last_write: start - Duration::from_secs(1),
        seconds,
        last: Value::Null,
    };
    let result = (|| -> Result<Value> {
        let active = geometry::rasterize(&request, &mut control)?;
        let (boundary, force, mapped) = geometry::conditions(&request, &active, &mut control)?;
        let (solution, density, retained, optimization) = if let Some(options) = request.optimize {
            let result = topology_compute::optimize(
                request.grid.clone(),
                request.material,
                &active,
                boundary,
                &force,
                options,
                request.solver,
                &mut control,
            )?;
            let metadata = json!({"method":"native matrix-free Galerkin MGPCG SIMP","baseline_compliance_n_mm":result.baseline_compliance,"converged":result.converged,"history":result.history,
                "pruned_unloaded_cells":result.pruned_cells,"protected_cells":result.protected.iter().filter(|p|**p).count(),"density_fraction":result.density.iter().sum::<f64>()/active.iter().filter(|a|**a).count() as f64});
            (result.solution, result.density, result.retained, metadata)
        } else {
            let density = active
                .iter()
                .map(|a| if *a { 1. } else { 0. })
                .collect::<Vec<_>>();
            let solution = topology_compute::solve(
                Operator::new(
                    request.grid.clone(),
                    request.material,
                    &active,
                    &density,
                    boundary,
                    0.,
                )?,
                &force,
                None,
                request.solver,
                &mut control,
            )?;
            (solution, density, active.clone(), Value::Null)
        };
        control.event(Event::stage(
            "stress_recovery",
            solution.iterations,
            solution.relative_residual,
        ))?;
        let stress = topology_compute::von_mises(
            &request.grid,
            request.material,
            &retained,
            &solution.displacement,
        )?;
        let d = request.grid.dimension;
        let mut applied = [0.; 3];
        let mut reaction = [0.; 3];
        for values in force.chunks_exact(d) {
            for a in 0..d {
                applied[a] += values[a];
            }
        }
        for values in solution.reaction.chunks_exact(d) {
            for a in 0..d {
                reaction[a] += values[a];
            }
        }
        let imbalance = std::array::from_fn::<_, 3, _>(|a| applied[a] + reaction[a]);
        let max_displacement = solution
            .displacement
            .chunks_exact(d)
            .map(|v| v.iter().map(|x| x * x).sum::<f64>().sqrt())
            .fold(0.0_f64, f64::max);
        let summary = json!({"backend":"native matrix-free Galerkin MGPCG","state":"complete","frame":request.frame,"units":{"length":"mm","force":"N","stress":"MPa"},"cells":request.grid.cell_count(),"active_cells":active.iter().filter(|a|**a).count(),"retained_cells":retained.iter().filter(|a|**a).count(),
            "compute_device":solution.compute_device,"dofs":request.grid.dofs(),"estimated_memory_bytes":request.estimated_memory_bytes(),"levels":solution.levels,"pcg_iterations":solution.iterations,"relative_residual":solution.relative_residual,
            "compliance_n_mm":solution.compliance,"max_displacement_mm":max_displacement,"max_von_mises_mpa":stress.iter().copied().fold(0.0_f32,f32::max),
            "applied_force_n":applied,"reaction_force_n":reaction,"force_imbalance_n":imbalance,"mapped_conditions":mapped,"optimization":optimization});
        control.event(Event::stage(
            "writing_fields",
            solution.iterations,
            solution.relative_residual,
        ))?;
        output::fields(
            &folder.join(format!("{id}.fields.bin")),
            &request,
            &solution,
            &density,
            &retained,
            &stress,
        )?;
        let preview = output::preview(
            &request,
            &retained,
            &stress,
            &solution.displacement,
            &summary,
        )?;
        output::atomic(
            &folder.join(format!("{id}.preview.json")),
            &serde_json::to_vec(&preview).map_err(|e| e.to_string())?,
        )?;
        Ok(
            json!({"protocol":1,"job_id":id,"source_key":request.source_key,"state":"complete","elapsed_seconds":start.elapsed().as_secs_f64(),"result":summary,"preview":format!("{id}.preview.json"),"fields":format!("{id}.fields.bin")}),
        )
    })();
    let state = match result {
        Ok(value) => value,
        Err(error) => {
            json!({"protocol":1,"job_id":id,"state":if error=="cancelled"{"cancelled"}else if error=="job deadline exceeded"{"timed_out"}else{"failed"},"error":error,"checkpoint":control.last,"elapsed_seconds":start.elapsed().as_secs_f64()})
        }
    };
    output::atomic(
        &folder.join(format!("{id}.status.json")),
        &serde_json::to_vec(&state).map_err(|e| e.to_string())?,
    )?;
    println!("{state}");
    Ok(())
}
fn scan(folder: &Path, seconds: u64) -> Result<()> {
    let mut paths = std::fs::read_dir(folder)
        .map_err(|e| e.to_string())?
        .filter_map(|p| p.ok().map(|p| p.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".request.json"))
        })
        .collect::<Vec<_>>();
    paths.sort();
    if paths.len() > 1024 {
        return Err("exchange folder contains more than 1024 pending jobs".into());
    }
    for path in paths {
        let name = path
            .file_name()
            .and_then(|p| p.to_str())
            .ok_or("invalid job filename")?;
        let id = name
            .strip_suffix(".request.json")
            .ok_or("invalid job filename")?;
        if !topology_compute::request::valid_id(id) {
            continue;
        }
        let running = folder.join(format!("{id}.running.json"));
        if folder.join(format!("{id}.done.json")).exists() {
            return Err(format!("job {id} already completed; choose a new job name"));
        }
        match std::fs::hard_link(&path, &running) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("could not claim job in exchange folder: {e}")),
        }
        std::fs::remove_file(&path).map_err(|e| e.to_string())?;
        if let Err(error) = process(folder, &running, seconds) {
            let state = json!({"protocol":1,"job_id":id,"state":"failed","error":error});
            output::atomic(
                &folder.join(format!("{id}.status.json")),
                &serde_json::to_vec(&state).map_err(|e| e.to_string())?,
            )?;
        }
        let done = folder.join(format!("{id}.done.json"));
        if !done.exists() {
            std::fs::rename(running, done).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
fn benchmark(n: usize) -> Result<()> {
    let start = Instant::now();
    let grid = Grid {
        dimension: 3,
        cells: [n; 3],
        size_mm: [3. * n as f64, n as f64, n as f64],
        origin_mm: [0.; 3],
    };
    grid.validate()?;
    let estimate = topology_compute::request::estimated_memory_bytes(&grid);
    if estimate > 4096usize.saturating_mul(1024 * 1024) {
        return Err(
            "benchmark exceeds the 4 GiB default budget; use a job with an explicit memory budget"
                .into(),
        );
    }
    let material = Material {
        young_mpa: 70000.,
        poisson: 0.3,
        thickness_mm: 1.,
    };
    let mut bc = Boundary::free(&grid);
    let mut force = vec![0.; grid.dofs()];
    let count = (n + 1) * (n + 1);
    println!(
        "{}",
        json!({"state":"preparing","cells":grid.cell_count(),"threads":fieldcraft_parallel::current_threads()})
    );
    for node in 0..grid.node_count() {
        let p = grid.node_xyz(node);
        if p[0] == 0 {
            for a in 0..3 {
                let mut normal = [0.; 3];
                normal[a] = 1.;
                bc.hold(node, normal, 0., 3)?;
            }
        }
        if p[0] == n {
            force[node * 3 + 2] = -100. / count as f64;
        }
    }
    let op = Operator::new(
        grid.clone(),
        material,
        &vec![true; grid.cell_count()],
        &vec![0.6; grid.cell_count()],
        bc,
        1e-6,
    )?;
    let mut control = |event: Event| {
        println!(
            "{}",
            json!({"elapsed_s":start.elapsed().as_secs_f64(),"progress":event})
        );
        Ok(())
    };
    let solution = topology_compute::solve(
        op,
        &force,
        None,
        SolveOptions {
            relative_tolerance: 1e-6,
            max_iterations: 300,
        },
        &mut control,
    )?;
    println!(
        "{}",
        json!({"state":"complete","cells":grid.cell_count(),"compute_device":solution.compute_device,"dofs":grid.dofs(),"seconds":start.elapsed().as_secs_f64(),"pcg_iterations":solution.iterations,"relative_residual":solution.relative_residual,"compliance":solution.compliance,"levels":solution.levels})
    );
    Ok(())
}
fn physical_threads() -> usize {
    let available = fieldcraft_parallel::available();
    let mut cores = std::collections::BTreeSet::new();
    if let Ok(cpus) = std::fs::read_dir("/sys/devices/system/cpu") {
        for entry in cpus.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name
                .strip_prefix("cpu")
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            {
                let dir = entry.path().join("topology");
                if let (Ok(package), Ok(core)) = (
                    std::fs::read_to_string(dir.join("physical_package_id")),
                    std::fs::read_to_string(dir.join("core_id")),
                ) {
                    cores.insert((package, core));
                }
            }
        }
    }
    if cores.is_empty() {
        available
    } else {
        cores.len().min(available).max(1)
    }
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut device = String::from("auto");
    let mut folder = None;
    let mut once = false;
    let mut threads = physical_threads();
    let mut seconds = 3600;
    let mut bench = None;
    let mut direct = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--version" => {
                println!("topology-worker {} protocol 1", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "--help" | "-h" => {
                println!(
                    "topology-worker --watch FOLDER [--once] [--threads N] [--job-timeout-seconds N]\n topology-worker --rerun FOLDER/JOB.running.json (restarts computation)\n topology-worker benchmark CELLS_PER_AXIS [--threads N]\nNo FieldCraft desktop application is required. Requests and results stay in the chosen folder."
                );
                return Ok(());
            }
            "--watch" => folder = Some(PathBuf::from(args.next().ok_or("--watch needs a folder")?)),
            "--once" => once = true,
            "--rerun" | "--resume" => {
                direct = Some(PathBuf::from(
                    args.next().ok_or("--rerun needs a running request file")?,
                ))
            }
            "--device" => device = args.next().ok_or("--device needs auto, cpu or gpu")?,
            "--threads" => {
                threads = args
                    .next()
                    .ok_or("--threads needs a count")?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?
            }
            "--job-timeout-seconds" => {
                seconds = args
                    .next()
                    .ok_or("missing timeout")?
                    .parse::<u64>()
                    .map_err(|e| e.to_string())?
            }
            "benchmark" => {
                bench = Some(
                    args.next()
                        .ok_or("benchmark needs a grid size")?
                        .parse::<usize>()
                        .map_err(|e| e.to_string())?,
                )
            }
            _ => return Err(format!("unknown argument: {arg}")),
        }
    }
    if !(1..=256).contains(&threads) || !(1..=86400).contains(&seconds) {
        return Err("invalid thread count or job timeout".into());
    }
    topology_compute::gpu::configure(&device)?;
    fieldcraft_parallel::with_threads(threads, || {
        if let Some(n) = bench {
            return benchmark(n);
        }
        if let Some(path) = direct {
            let path = path.canonicalize().map_err(|e| e.to_string())?;
            return process(
                path.parent().ok_or("missing exchange folder")?,
                &path,
                seconds,
            );
        }
        let folder = folder
            .ok_or("use --watch FOLDER or --help")?
            .canonicalize()
            .map_err(|e| e.to_string())?;
        loop {
            scan(&folder, seconds)?;
            if once {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    })
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
