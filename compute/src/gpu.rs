//! Portable GPU MGPCG with FP64 true-residual iterative refinement on the CPU.
#![allow(clippy::too_many_arguments)]
use crate::operator::Storage;
use crate::{Control, Event, Operator, Result, SolveOptions};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use wgpu::util::DeviceExt;
static DEVICE: AtomicU8 = AtomicU8::new(0);
/// CPU is the library default; a native host explicitly selects auto (1) or GPU (2).
pub fn configure(device: &str) -> Result<()> {
    DEVICE.store(
        match device {
            "cpu" => 0,
            "auto" => 1,
            "gpu" => 2,
            _ => return Err("device must be auto, cpu or gpu".into()),
        },
        Ordering::Relaxed,
    );
    Ok(())
}
pub(crate) fn policy() -> u8 {
    DEVICE.load(Ordering::Relaxed)
}
fn bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn words(data: &[u32]) -> Vec<u8> {
    data.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn floats(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
        .collect()
}
fn u32_len(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| "GPU address space exceeded".into())
}
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
    pub name: String,
    errors: Arc<Mutex<Option<String>>>,
}
struct Buffers {
    coef: wgpu::Buffer,
    meta: wgpu::Buffer,
    v: wgpu::Buffer,
    partial: wgpu::Buffer,
    scalars: wgpu::Buffer,
    desc: Vec<[u32; 16]>,
    scale: f64,
    total: usize,
}
#[derive(Default)]
struct Batch {
    params: Vec<u32>,
    dispatches: Vec<(usize, u32)>,
}
impl Batch {
    fn step(
        &mut self,
        pipeline: usize,
        level: usize,
        op: u32,
        a: u32,
        b: u32,
        c: u32,
        count: u32,
        mode: u32,
        omega: f32,
        groups: u32,
    ) {
        self.params
            .extend_from_slice(&[op, level as u32, a, b, c, count, mode, omega.to_bits()]);
        self.params.resize(self.params.len() + 56, 0);
        self.dispatches.push((pipeline, groups));
    }
    fn nodes(
        &mut self,
        b: &Buffers,
        l: usize,
        op: u32,
        a: u32,
        dst: u32,
        c: u32,
        mode: u32,
        omega: f32,
    ) {
        self.step(
            0,
            l,
            op,
            a,
            dst,
            c,
            0,
            mode,
            omega,
            b.desc[l][4].div_ceil(128),
        );
    }
    fn dot(&mut self, b: &Buffers, a: u32, c: u32, mode: u32) {
        let n = b.desc[0][5];
        self.step(1, 0, 0, a, c, 0, n, 0, 0., n.div_ceil(128));
        self.step(2, 0, 0, 0, 0, 0, n.div_ceil(128), mode, 0., 1);
    }
    fn cycle(&mut self, b: &Buffers, l: usize) {
        let d = b.desc[l];
        let (x, r, t) = (d[12], d[13], d[14]);
        self.nodes(b, l, 4, 0, x, 0, 0, 0.);
        if l + 1 == b.desc.len() {
            self.nodes(b, l, 5, r, x, 0, 0, 0.);
            return;
        }
        self.smooth(b, l, false);
        self.nodes(b, l, 0, x, t, 0, 0, 0.);
        self.nodes(b, l, 4, r, t, t, 2, 0.);
        self.nodes(b, l + 1, 2, t, b.desc[l + 1][13], 0, 0, 0.);
        self.cycle(b, l + 1);
        self.nodes(b, l, 3, b.desc[l + 1][12], x, 0, 0, 0.);
        self.smooth(b, l, true);
    }
    fn smooth(&mut self, b: &Buffers, l: usize, reverse: bool) {
        let d = b.desc[l];
        let (x, r, t) = (d[12], d[13], d[14]);
        let upper = if d[0] == 3 { 8. } else { 4. };
        let theta = upper * 0.55;
        let delta = upper * 0.45;
        for s in 0..3 {
            let step = if reverse { 2 - s } else { s };
            let omega =
                1. / (theta - delta * ((2 * step + 1) as f64 * std::f64::consts::PI / 6.).cos());
            if !reverse && s == 0 {
                self.nodes(b, l, 4, 0, t, 0, 0, 0.);
            } else {
                self.nodes(b, l, 0, x, t, 0, 0, 0.);
            }
            self.nodes(b, l, 1, x, r, t, 0, omega as f32);
        }
    }
}
impl Gpu {
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::open())
    }
    async fn open() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no GPU adapter: {e}"))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err("only software GPU adapters are available".into());
        }
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Topology compute"),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("GPU device: {e}"))?;
        let errors = Arc::new(Mutex::new(None));
        let captured = Arc::clone(&errors);
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            if let Ok(mut first) = captured.lock()
                && first.is_none()
            {
                *first = Some(error.to_string());
            }
        }));
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Topology buffers"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(32),
                    },
                    count: None,
                },
                entry(1, true),
                entry(2, true),
                entry(3, false),
                entry(4, false),
                entry(5, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Topology MGPCG"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()),
        });
        let pipelines = ["nodes", "dots", "reduce"]
            .iter()
            .map(|entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        if let Some(error) = error_scope.pop().await {
            return Err(format!("GPU pipeline: {error}"));
        }
        Ok(Self {
            device,
            queue,
            layout,
            pipelines,
            name: format!("{} ({:?})", info.name, info.backend),
            errors,
        })
    }
    fn check_errors(&self) -> Result<()> {
        let error = self
            .errors
            .lock()
            .map_err(|_| "GPU error state is unavailable")?;
        if let Some(error) = error.as_ref() {
            Err(format!("GPU device failure: {error}"))
        } else {
            Ok(())
        }
    }
    fn buffer(&self, name: &str, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: data,
                usage,
            })
    }
    fn pack(&self, levels: &[Operator]) -> Result<Buffers> {
        self.check_errors()?;
        let fine = levels.first().ok_or("empty GPU hierarchy")?;
        let scale = match &fine.storage {
            Storage::Uniform { matrix, .. } => matrix.iter().map(|v| v.abs()).fold(0., f64::max),
            _ => return Err("GPU requires a structured fine operator".into()),
        };
        if !scale.is_finite() || scale <= 0. {
            return Err("invalid GPU stiffness scale".into());
        }
        let mut coef = Vec::<f32>::new();
        let mut meta = vec![0u32; levels.len() * 16];
        let mut desc = Vec::new();
        let mut total = 0;
        for (l, op) in levels.iter().enumerate() {
            let mut d = [0u32; 16];
            d[0] = op.grid.dimension as u32;
            for a in 0..3 {
                d[a + 1] = op.grid.cells[a] as u32;
            }
            d[4] = u32_len(op.grid.node_count())?;
            d[5] = u32_len(op.grid.dofs())?;
            d[6] = u32_len(coef.len())?;
            d[7] = u32::MAX;
            match &op.storage {
                Storage::Uniform { matrix, factors } => {
                    coef.extend(matrix.iter().map(|x| (x / scale) as f32));
                    d[7] = u32_len(coef.len())?;
                    coef.extend(factors.iter().map(|x| *x as f32));
                }
                Storage::Dense(k) => coef.extend(k.iter().map(|x| (x / scale) as f32)),
            }
            d[8] = u32_len(coef.len())?;
            coef.extend(op.inverse.iter().map(|x| (x * scale) as f32));
            d[9] = u32_len(coef.len())?;
            coef.extend(op.boundary.table.iter().flatten().map(|x| *x as f32));
            d[10] = u32_len(meta.len())?;
            meta.extend(op.boundary.ids.iter().map(|x| u32::from(*x)));
            d[11] = u32_len(coef.len())?;
            if l + 1 == levels.len() {
                let n = op.grid.dofs();
                let factor = crate::multigrid::coarse_factor(op)?;
                let start = coef.len();
                coef.resize(start + n * n, 0.);
                let mut rhs = vec![0.; n];
                for j in 0..n {
                    rhs.fill(0.);
                    rhs[j] = 1.;
                    factor.solve(&mut rhs);
                    for i in 0..n {
                        coef[start + i * n + j] = (rhs[i] * scale) as f32;
                    }
                }
            }
            d[12] = u32_len(total)?;
            d[13] = u32_len(total + op.grid.dofs())?;
            d[14] = u32_len(total + 2 * op.grid.dofs())?;
            total += 3 * op.grid.dofs();
            desc.push(d);
        }
        for (l, d) in desc.iter().enumerate() {
            meta[l * 16..l * 16 + 16].copy_from_slice(d);
        }
        total += 3 * fine.grid.dofs();
        let limit = self.device.limits().max_storage_buffer_binding_size as usize;
        if coef.len() * 4 > limit
            || total * 4 > limit
            || meta.len() * 4 > limit
            || coef.iter().any(|x| !x.is_finite())
        {
            return Err(
                "job exceeds GPU buffer limits or precision range; use CPU or a smaller grid"
                    .into(),
            );
        }
        let flags = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let buffers = Buffers {
            coef: self.buffer("stiffness", &bytes(&coef), flags),
            meta: self.buffer("grid", &words(&meta), flags),
            v: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iteration vectors"),
                size: (total * 4) as u64,
                usage: flags,
                mapped_at_creation: false,
            }),
            partial: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (fine.grid.dofs().div_ceil(128) * 4) as u64,
                usage: flags,
                mapped_at_creation: false,
            }),
            scalars: self.buffer("PCG scalars", &[0; 40], flags),
            desc,
            scale,
            total,
        };
        self.check_errors()?;
        Ok(buffers)
    }
    fn submit(&self, b: &Buffers, batch: Batch) -> Result<()> {
        let params = self.buffer(
            "dispatch parameters",
            &words(&batch.params),
            wgpu::BufferUsages::UNIFORM,
        );
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &params,
                        offset: 0,
                        size: wgpu::BufferSize::new(32),
                    }),
                },
                binding(1, &b.coef),
                binding(2, &b.meta),
                binding(3, &b.v),
                binding(4, &b.partial),
                binding(5, &b.scalars),
            ],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("MGPCG batch"),
                timestamp_writes: None,
            });
            for (i, (pipeline, groups)) in batch.dispatches.iter().enumerate() {
                pass.set_pipeline(&self.pipelines[*pipeline]);
                pass.set_bind_group(0, &group, &[u32_len(i * 256)?]);
                pass.dispatch_workgroups(*groups, 1, 1);
            }
        }
        self.queue.submit([encoder.finish()]);
        self.check_errors()
    }
    fn read(&self, src: &wgpu::Buffer, offset: u64, size: u64) -> Result<Vec<f32>> {
        let read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(src, offset, &read, 0, size);
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                timeout: Some(Duration::from_secs(10)),
                submission_index: None,
            })
            .map_err(|e| format!("GPU wait: {e}"))?;
        rx.recv_timeout(Duration::from_secs(1))
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        self.check_errors()?;
        let values = floats(
            &read
                .slice(..)
                .get_mapped_range()
                .map_err(|e| e.to_string())?,
        );
        read.unmap();
        Ok(values)
    }
    pub(crate) fn solve(
        &self,
        levels: &[Operator],
        force: &[f64],
        warm: Option<&[f64]>,
        options: SolveOptions,
        control: &mut dyn Control,
    ) -> Result<(Vec<f64>, usize)> {
        let fine = levels.first().ok_or("empty GPU hierarchy")?;
        let n = fine.grid.dofs();
        if force.len() != n || force.iter().any(|x| !x.is_finite()) {
            return Err("invalid GPU force vector".into());
        }
        if warm.is_some_and(|w| w.len() != n || w.iter().any(|x| !x.is_finite())) {
            return Err("invalid GPU warm start".into());
        }
        control.event(Event::stage("gpu_upload", 0, 0.))?;
        let b = self.pack(levels)?;
        let mut imposed = vec![0.; n];
        fine.apply_raw(&fine.boundary.prescribed, &mut imposed)?;
        let mut rhs: Vec<_> = force.iter().zip(imposed).map(|(f, k)| f - k).collect();
        fine.boundary.project(fine.grid.dimension, &mut rhs);
        let norm = crate::solve::dot(&rhs, &rhs).sqrt();
        let mut u = warm
            .map(|w| {
                w.iter()
                    .zip(&fine.boundary.prescribed)
                    .map(|(u, p)| u - p)
                    .collect()
            })
            .unwrap_or_else(|| vec![0.; n]);
        fine.boundary.project(fine.grid.dimension, &mut u);
        let mut ku = vec![0.; n];
        let mut iterations = 0;
        for outer in 0..8 {
            fine.apply(&u, &mut ku)?;
            let residual: Vec<_> = rhs.iter().zip(&ku).map(|(b, a)| b - a).collect();
            let relative = crate::solve::dot(&residual, &residual).sqrt() / norm.max(1e-30);
            control.event(Event::stage("gpu_verified_residual", iterations, relative))?;
            if relative <= options.relative_tolerance {
                for (x, p) in u.iter_mut().zip(&fine.boundary.prescribed) {
                    *x += p;
                }
                return Ok((u, iterations));
            }
            let magnitude = residual.iter().map(|x| x.abs()).fold(0., f64::max);
            if !magnitude.is_finite() || magnitude <= 0. {
                return Err("invalid GPU residual".into());
            }
            let r: Vec<f32> = residual.iter().map(|x| (x / magnitude) as f32).collect();
            let rr = r.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
            let base = u32_len(b.total - 3 * n)?;
            let p = base + n as u32;
            let ap = p + n as u32;
            self.queue.write_buffer(&b.v, 0, &vec![0u8; b.total * 4]);
            self.queue
                .write_buffer(&b.v, (b.desc[0][13] * 4) as u64, &bytes(&r));
            self.queue.write_buffer(
                &b.scalars,
                0,
                &bytes(&[
                    0.,
                    0.,
                    0.,
                    rr as f32,
                    0.,
                    0.,
                    (rr * 1e-6) as f32,
                    0.,
                    0.,
                    0.,
                ]),
            );
            let mut done = false;
            for inner in (0..options.max_iterations).step_by(5) {
                let mut batch = Batch::default();
                for _ in 0..5.min(options.max_iterations - inner) {
                    batch.cycle(&b, 0);
                    batch.dot(&b, b.desc[0][13], b.desc[0][12], 0);
                    batch.nodes(&b, 0, 7, b.desc[0][12], p, 0, 0, 0.);
                    batch.nodes(&b, 0, 0, p, ap, 0, 0, 0.);
                    batch.dot(&b, p, ap, 1);
                    batch.nodes(&b, 0, 8, base, p, ap, 0, 0.);
                    batch.dot(&b, b.desc[0][13], b.desc[0][13], 2);
                }
                self.submit(&b, batch)?;
                let scalars = self.read(&b.scalars, 0, 40)?;
                control.event(Event::stage(
                    "gpu_pcg",
                    iterations + scalars[9] as usize,
                    relative * ((scalars[3] as f64 / rr).max(0.)).sqrt(),
                ))?;
                if scalars[8] != 0. {
                    return Err(format!("GPU PCG breakdown during refinement {outer}"));
                }
                if scalars[7] != 0. {
                    iterations += scalars[9] as usize;
                    done = true;
                    break;
                }
            }
            if !done {
                return Err("GPU inner solve did not converge".into());
            }
            let correction = self.read(&b.v, (base * 4) as u64, (n * 4) as u64)?;
            for (x, c) in u.iter_mut().zip(correction) {
                *x += c as f64 * magnitude / b.scale;
            }
        }
        Err("GPU refinement did not reach the requested true residual".into())
    }
}
fn entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}
