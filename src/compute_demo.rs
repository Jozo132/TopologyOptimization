//! End-to-end probe for SolidCraft's in-process resident compute capability.

use crate::{PluginError, Value, command, craft, invalid, json};
use craft::compute::buffers::{self, Axpy};

pub fn run(params: &Value) -> Result<Value, PluginError> {
    let elements = crate::integer(params, "gpu_elements", 65_536)?;
    let rounds = crate::integer(params, "gpu_iterations", 32)?;
    if !(2..=262_144).contains(&elements) || !(2..=64).contains(&rounds) {
        return Err(invalid(
            "gpu-compute",
            "Use 2–262144 elements and 2–64 iterations",
        ));
    }
    // The probe is read-only with respect to modelling, but avoid running a GPU
    // workload for each intermediate dialog preview.
    if command("plugin.preview", json!({}))?
        .get("preview")
        .and_then(Value::as_bool)
        == Some(true)
    {
        return Ok(json!({"state":"preview"}));
    }
    if !buffers::available() {
        return Err(invalid(
            "gpu-compute",
            "Open the compute-enabled SolidCraft build and approve GPU compute when installing this ZIP",
        ));
    }
    let size = (elements * 4) as u64;
    let operation_error =
        |error: buffers::ComputeError| invalid("gpu-compute", format!("{error:?}"));
    let source = buffers::allocate(size).map_err(operation_error)?;
    let destination = buffers::allocate(size).map_err(operation_error)?;
    let input: Vec<u8> = (0..elements)
        .flat_map(|i| ((i % 17) as f32).to_le_bytes())
        .collect();
    buffers::upload(source, 0, &input).map_err(operation_error)?;
    let operation = Axpy {
        source,
        destination,
        elements: elements as u32,
        alpha: 0.5,
    };
    let batch = vec![operation; 8];
    for offset in (0..rounds).step_by(batch.len()) {
        buffers::submit_axpy(&batch[..batch.len().min(rounds - offset)])
            .map_err(operation_error)?;
    }
    let result = buffers::download(destination, 0, size).map_err(operation_error)?;
    let matches = result.len() == input.len()
        && result.chunks_exact(4).enumerate().all(|(i, data)| {
            let expected = (i % 17) as f32 * rounds as f32 * 0.5;
            data == expected.to_le_bytes()
        });
    if !matches {
        return Err(invalid(
            "gpu-compute",
            "Resident GPU vector result did not match the CPU reference",
        ));
    }
    buffers::release(destination).map_err(operation_error)?;
    buffers::release(source).map_err(operation_error)?;
    let message = format!(
        "GPU compute verified: {elements} values × {rounds} resident iterations, one readback."
    );
    craft::plugin::log::log(craft::plugin::log::Level::Info, &message);
    Ok(
        json!({"state":"verified","elements":elements,"iterations":rounds,"uploads":1,"readbacks":1,"message":message}),
    )
}
