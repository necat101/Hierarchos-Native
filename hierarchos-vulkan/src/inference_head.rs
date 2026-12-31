//! Forward-only out_norm and tied projection. The training head owns the loss tape.
use crate::{
    vulkan::{BindingAccess::*, ComputeBatch, ComputeKernel},
    GpuBuffer, SharedLmHeadParameter, VulkanDevice,
};
use anyhow::{ensure, Context, Result};

pub(crate) struct InferenceHead {
    pub lm_head: SharedLmHeadParameter,
    weight: Vec<f32>,
    bias: Vec<f32>,
    limit: f32,
    vocab: usize,
    device: Option<DeviceHead>,
}

struct DeviceHead {
    weight: GpuBuffer,
    bias: GpuBuffer,
    normalized: GpuBuffer,
    logits: GpuBuffer,
    norm: ComputeKernel,
    portable: bool,
    project: ComputeKernel,
}

impl InferenceHead {
    pub fn new(
        device: &VulkanDevice,
        lm_head: SharedLmHeadParameter,
        weight: &[f32],
        bias: &[f32],
        vocab: usize,
        rows: usize,
        limit: f32,
    ) -> Result<Self> {
        ensure!(limit.is_finite() && limit > 0.0, "invalid output clamp");
        let gpu = if device.supports_storage_buffer_bindings(8) {
            Some(DeviceHead {
                weight: GpuBuffer::from_f32(device, weight)?,
                bias: GpuBuffer::from_f32(device, bias)?,
                normalized: GpuBuffer::zeros_f32(
                    device,
                    rows.checked_mul(weight.len()).context("norm overflow")?,
                )?,
                logits: GpuBuffer::zeros_f32(
                    device,
                    rows.checked_mul(vocab).context("logit overflow")?,
                )?,
                norm: ComputeKernel::new_with_access(
                    device,
                    include_bytes!("../shaders/out_norm_inference.spv"),
                    &[ReadOnly, ReadOnly, ReadOnly, WriteOnly],
                    16,
                )?,
                portable: false,
                project: ComputeKernel::new_with_access(
                    device,
                    include_bytes!("../shaders/linear_forward.spv"),
                    &[ReadOnly, ReadOnly, WriteOnly],
                    12,
                )?,
            })
        } else {
            None
        };
        Ok(Self {
            lm_head,
            weight: weight.to_vec(),
            bias: bias.to_vec(),
            limit,
            vocab,
            device: gpu,
        })
    }

    #[cfg(target_os = "android")]
    pub(crate) fn enable_portable_dot(&mut self, device: &VulkanDevice) -> Result<()> {
        ensure!(device.ordered_inference(), "portable dot needs an ordered inference graph");
        let gpu = self.device.as_mut().context("missing device projection")?;
        gpu.project = ComputeKernel::new_with_access(device, include_bytes!("../shaders/android_dot.spv"),
            &[ReadOnly, ReadOnly, WriteOnly], 12)?;
        gpu.portable = true;
        Ok(())
    }

    pub fn parameters(&self) -> (Vec<f32>, Vec<f32>) {
        (self.weight.clone(), self.bias.clone())
    }

    pub fn run(
        &self,
        device: &VulkanDevice,
        x: &GpuBuffer,
        rows: usize,
        capture: bool,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let gpu = self
            .device
            .as_ref()
            .context("experimental head requires eight storage bindings")?;
        let width = self.weight.len();
        let n = rows.checked_mul(width).context("norm overflow")?;
        let m = rows.checked_mul(self.vocab).context("logit overflow")?;
        ensure!(
            rows > 0
                && n <= x.f32_capacity()
                && n <= gpu.normalized.f32_capacity()
                && m <= gpu.logits.f32_capacity(),
            "invalid inference rows"
        );
        // Only diagnostics write a statistics tail after the normalized rows.
        let len = if capture { n + 10 * rows } else { n };
        let scratch = capture
            .then(|| GpuBuffer::zeros_f32(device, len))
            .transpose()?;
        let normalized = scratch.as_ref().unwrap_or(&gpu.normalized);
        let mut commands = ComputeBatch::new(device)?;
        gpu.norm.record_dispatch(
            &mut commands,
            &[x, &gpu.weight, &gpu.bias, normalized],
            bytemuck::cast_slice(&[
                width as u32,
                1e-5f32.to_bits(),
                self.limit.to_bits(),
                if capture { n as u32 } else { 0 },
            ]),
            [rows as u32, 1, 1],
        )?;
        gpu.project.record_dispatch(
            &mut commands,
            &[normalized, self.lm_head.weight_buffer()?, &gpu.logits],
            bytemuck::cast_slice(&[rows as u32, width as u32, self.vocab as u32]),
            if gpu.portable {
                [self.vocab.div_ceil(64) as u32, rows as u32, 1]
            } else {
                [self.vocab.div_ceil(16) as u32, rows.div_ceil(16) as u32, 1]
            },
        )?;
        let logits = GpuBuffer::zeros_host_f32(device, m)?;
        commands.readback_f32(&gpu.logits, &logits, m)?;
        let norm = capture
            .then(|| GpuBuffer::zeros_host_f32(device, len))
            .transpose()?;
        if let Some(row) = &norm {
            commands.readback_f32(normalized, row, len)?;
        }
        commands.submit()?;
        let logits = logits.read_f32(m)?;
        let mut normalized = norm
            .map(|row| row.read_f32(len))
            .transpose()?
            .unwrap_or_default();
        let stats = if capture {
            normalized.split_off(n)
        } else {
            Vec::new()
        };
        ensure!(
            logits.iter().chain(&normalized).all(|v| v.is_finite()),
            "nonfinite device head"
        );
        Ok((normalized, logits, stats))
    }
}
