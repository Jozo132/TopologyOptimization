# Topology compute engine 0.8.0

Use the bundled **Topology Setup** GUI for normal installation. Open stock SolidCraft,
click Install / Update, and leave the plugin's backend on Automatic. Setup chooses
and grants the folder, starts this engine, and can arrange login startup and automatic
result import. No FieldCraft desktop installation or SolidCraft source build is needed.

This separate worker archive is for advanced/manual operation:

```sh
./topology-worker --watch /absolute/path/to/folder --device auto
```

`--device auto|gpu|cpu` selects portable wgpu compute or CPU. Automatic prefers CPU
for small jobs and reports the actual device in results. `--threads N` overrides
physical-core selection. `--once` drains queued jobs and exits. Production deadlines
use `--job-timeout-seconds N` (default 3600, maximum 86400). Tests always cap each
process at 60 seconds, independently of production deadlines.

Interrupted JOB.running.json inputs can be rerun with `--rerun FILE`; numerical solver
state is not restored. Remove a prior JOB.cancel marker when deliberately retrying a
cancelled job. Full binary fields and bounded display previews stay in the folder.
Units: mm, N, MPa. Details: repository `docs/native-compute.md`.

MIT OR Apache-2.0; dependency notices accompany this archive. Releases are manual.
