//! Vulkan implementation of the pinned PyTorch single-tensor CPU AdamW policy.
//!
//! The FP32 sqrt schedule is part of the reference-oracle contract, not a
//! model or fixture property. `CpuAdamW::new` selects it from the device's
//! declared oracle contract (`VulkanDevice::android_avx2_oracle`): the
//! projected matrix oracle (AVX2) uses the correctly rounded FP32 sqrt, while
//! the AVX-512 full-training, PEFT and joint-image oracles use the MKL VML
//! vsSqrt Newton schedule. The desktop default retains the original rounded kernel.
use crate::{vulkan, AdamWHyperParams, GpuBuffer, VulkanDevice};
use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CpuAdamWHyperParams {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}
impl CpuAdamWHyperParams {
    pub fn validate(self) -> Result<()> {
        if !self.lr.is_finite()
            || self.lr < 0.
            || !self.eps.is_finite()
            || self.eps < 0.
            || !self.weight_decay.is_finite()
            || self.weight_decay < 0.
            || !(0.0..1.0).contains(&self.beta1)
            || !(0.0..1.0).contains(&self.beta2)
        {
            bail!("invalid CPU-policy AdamW hyperparameters");
        }
        self.as_f32().validate()
    }
    pub fn as_f32(self) -> AdamWHyperParams {
        AdamWHyperParams {
            lr: self.lr as f32,
            beta1: self.beta1 as f32,
            beta2: self.beta2 as f32,
            eps: self.eps as f32,
            weight_decay: self.weight_decay as f32,
        }
    }
}
impl From<AdamWHyperParams> for CpuAdamWHyperParams {
    fn from(h: AdamWHyperParams) -> Self {
        Self {
            lr: h.lr as f64,
            beta1: h.beta1 as f64,
            beta2: h.beta2 as f64,
            eps: h.eps as f64,
            weight_decay: h.weight_decay as f64,
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Push {
    len: u32,
    vector_end: u32,
    weight: f32,
    beta2: f32,
    complement2: f32,
    step_size: f32,
    bias2_sqrt: f32,
    eps: f32,
    decay: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DefaultPush {
    len: u32,
    step: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
}

/// The graph's default FP32 AdamW kernel, exposed for the optimizer probe.
///
/// This is the same `vendor::adamw_kernel` that `TransformerKernels::adamw`
/// holds, with the same push layout and f32 hyperparameters. It is used by
/// the diagnostic `optimizer_probe` job to compare the default update path
/// against the exact CPU-coefficient policy on supplied operand bits.
pub struct DefaultAdamW {
    device: VulkanDevice,
    kernel: vulkan::ComputeKernel,
}
impl DefaultAdamW {
    pub fn new(device: &VulkanDevice) -> Result<Self> {
        Ok(Self {
            device: device.clone(),
            kernel: crate::vendor::adamw_kernel(device)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        parameter: &GpuBuffer,
        gradient: &GpuBuffer,
        moment: &GpuBuffer,
        square: &GpuBuffer,
        len: usize,
        step: u32,
        hyper: AdamWHyperParams,
        decay: bool,
    ) -> Result<()> {
        hyper.validate()?;
        if step == 0
            || len == 0
            || len > u32::MAX as usize
            || [parameter, gradient, moment, square]
                .iter()
                .any(|b| b.f32_capacity() < len)
        {
            bail!("invalid default AdamW step or buffer geometry");
        }
        let push = DefaultPush {
            len: len as u32,
            step,
            lr: hyper.lr,
            beta1: hyper.beta1,
            beta2: hyper.beta2,
            eps: hyper.eps,
            weight_decay: if decay { hyper.weight_decay } else { 0.0 },
        };
        let mut commands = vulkan::ComputeBatch::new(&self.device)?;
        self.kernel.record_dispatch(
            &mut commands,
            &[parameter, gradient, moment, square],
            bytemuck::bytes_of(&push),
            [len.div_ceil(256) as u32, 1, 1],
        )?;
        commands.submit()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OffsetPush {
    len: u32,
    vector_end: u32,
    weight: f32,
    beta2: f32,
    complement2: f32,
    step_size: f32,
    bias2_sqrt: f32,
    eps: f32,
    decay: f32,
    offset: u32,
}

/// FP32 sqrt schedule of a CPU-policy AdamW instance.
///
/// PyTorch's CPU `sqrt` kernel calls MKL VML `vsSqrt` with `VML_HA |
/// VML_FTZDAZ_OFF`. That library's host dispatch differs between the two
/// frozen reference environments: the AVX2 matrix oracle's optimizer
/// arithmetic is reproduced by a correctly rounded FP32 sqrt, while the
/// AVX-512 full-training/PEFT/joint-image oracles reproduce the MKL VML
/// vsSqrt Newton schedule from the qualified host. Selecting the schedule
/// from the declared oracle contract keeps both reference contracts explicit
/// and avoids fixture-name or shape-based exceptions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuAdamWSqrtSchedule {
    /// Correctly rounded FP32 sqrt (AVX2 matrix reference oracle).
    CorrectlyRounded,
    /// MKL VML vsSqrt Newton schedule (AVX-512 reference oracles).
    MklVmlVsSqrt,
}

pub struct CpuAdamW {
    device: VulkanDevice,
    kernel: vulkan::ComputeKernel,
    offset_kernel: Option<vulkan::ComputeKernel>,
    rdna3_seeds: Option<GpuBuffer>,
    sqrt_schedule: CpuAdamWSqrtSchedule,
}
impl CpuAdamW {
    /// Qualified Windows Zen4/MKL schedule, RDNA3 only.
    pub(crate) fn new_rdna3_avx512(device: &VulkanDevice) -> Result<Self> {
        if !crate::vendor::rdna3_avx512_variants(device, crate::transformer::aten_vector_width())
            || !crate::vendor::rdna3_zen4_cpu_profile()
        {
            bail!("RDNA3 AVX512 AdamW requires the qualified hardware profile");
        }
        Ok(Self {
            device: device.clone(),
            rdna3_seeds: Some(GpuBuffer::from_f32(
                device,
                &include_bytes!("../shaders/rdna3_zen4_rsqrt_seed.bin")
                    .chunks_exact(4)
                    .map(|b| f32::from_bits(u32::from_le_bytes(b.try_into().unwrap())))
                    .collect::<Vec<_>>(),
            )?),
            kernel: vulkan::ComputeKernel::new(
                device,
                include_bytes!("../shaders/image_text_adamw_avx512_amd_rdna3.spv"),
                5,
                std::mem::size_of::<Push>() as u32,
            )?,
            offset_kernel: None,
            sqrt_schedule: CpuAdamWSqrtSchedule::MklVmlVsSqrt,
        })
    }

    /// Build the CPU-policy AdamW kernels for the device's declared reference
    /// oracle contract (AVX2 projected matrix oracle vs AVX-512 training
    /// oracle). The arithmetic policy is chosen once here; callers do not
    /// select kernels per model, profile, tensor, or step.
    pub fn new(device: &VulkanDevice) -> Result<Self> {
        // Main's portable rounded module also serves the projected Android
        // AVX2 contract. The AVX-512 Android graph alone uses the VML variant.
        // new_rdna3_avx512 retains its independent, hardware-qualified policy.
        let rounded: (CpuAdamWSqrtSchedule, &[u8], &[u8]) = (
            CpuAdamWSqrtSchedule::CorrectlyRounded,
            include_bytes!("../shaders/adamw_cpu_single_tensor.spv"),
            include_bytes!("../shaders/adamw_cpu_single_tensor_offset_avx2.spv"),
        );
        #[cfg(not(target_os = "android"))]
        let (sqrt_schedule, kernel_spv, offset_spv) = rounded;
        #[cfg(target_os = "android")]
        let (sqrt_schedule, kernel_spv, offset_spv): (_, &[u8], &[u8]) =
            if device.android_avx2_oracle() {
                rounded
            } else {
                (
                    CpuAdamWSqrtSchedule::MklVmlVsSqrt,
                    include_bytes!("../shaders/android_adamw_cpu_single_tensor.spv"),
                    include_bytes!("../shaders/adamw_cpu_single_tensor_offset.spv"),
                )
            };
        Ok(Self {
            device: device.clone(),
            rdna3_seeds: None,
            sqrt_schedule,
            kernel: vulkan::ComputeKernel::new(
                device,
                kernel_spv,
                4,
                std::mem::size_of::<Push>() as u32,
            )?,
            offset_kernel: Some(vulkan::ComputeKernel::new(
                device,
                offset_spv,
                4,
                std::mem::size_of::<OffsetPush>() as u32,
            )?),
        })
    }

    /// Arithmetic contract currently selected for this instance.
    pub fn sqrt_schedule(&self) -> CpuAdamWSqrtSchedule {
        self.sqrt_schedule
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_step(
        &self,
        commands: &mut vulkan::ComputeBatch,
        parameter: &GpuBuffer,
        gradient: &GpuBuffer,
        moment: &GpuBuffer,
        square: &GpuBuffer,
        len: usize,
        step: u32,
        hyper: CpuAdamWHyperParams,
        decay: bool,
    ) -> Result<()> {
        hyper.validate()?;
        let exponent = i32::try_from(step).context("CPU AdamW step exceeds coefficient range")?;
        if step == 0
            || len == 0
            || len > u32::MAX as usize
            || [parameter, gradient, moment, square]
                .iter()
                .any(|b| b.f32_capacity() < len)
        {
            bail!("invalid CPU AdamW step or buffer geometry");
        }
        let block = if self.rdna3_seeds.is_some() {
            16
        } else {
            2 * crate::transformer::aten_vector_width() as usize
        };
        let push = Push {
            len: len as u32,
            vector_end: (len / block * block) as u32,
            weight: (1. - hyper.beta1) as f32,
            beta2: hyper.beta2 as f32,
            complement2: (1. - hyper.beta2) as f32,
            step_size: (hyper.lr / (1. - hyper.beta1.powi(exponent))) as f32,
            bias2_sqrt: (1. - hyper.beta2.powi(exponent)).sqrt() as f32,
            eps: hyper.eps as f32,
            decay: if decay {
                (1. - hyper.lr * hyper.weight_decay) as f32
            } else {
                1.
            },
        };
        if let Some(seeds) = self.rdna3_seeds.as_ref() {
            return self.kernel.record_dispatch(
                commands,
                &[parameter, gradient, moment, square, seeds],
                bytemuck::bytes_of(&push),
                [((len + 255) / 256) as u32, 1, 1],
            );
        }
        self.kernel.record_dispatch(
            commands,
            &[parameter, gradient, moment, square],
            bytemuck::bytes_of(&push),
            [((len + 255) / 256) as u32, 1, 1],
        )
    }
    /// Record one CPU-policy AdamW slice at `offset..offset+len` inside a
    /// packed parameter. The offset shader uses identical arithmetic and the
    /// same per-slice vector/scalar tail boundary as `record_step`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_step_offset(
        &self,
        commands: &mut vulkan::ComputeBatch,
        parameter: &GpuBuffer,
        gradient: &GpuBuffer,
        moment: &GpuBuffer,
        square: &GpuBuffer,
        offset: usize,
        len: usize,
        step: u32,
        hyper: CpuAdamWHyperParams,
        decay: bool,
    ) -> Result<()> {
        let kernel = self.offset_kernel.as_ref().context(
            "packed per-slice weight decay requires the FP32 AdamW kernel; the CPU AdamW policy carries one decay class per parameter",
        )?;
        hyper.validate()?;
        let exponent = i32::try_from(step).context("CPU AdamW step exceeds coefficient range")?;
        let end = offset
            .checked_add(len)
            .context("CPU AdamW slice offset overflow")?;
        if step == 0
            || len == 0
            || offset > u32::MAX as usize
            || len > u32::MAX as usize
            || [parameter, gradient, moment, square]
                .iter()
                .any(|b| b.f32_capacity() < end)
        {
            bail!("invalid CPU AdamW slice step or buffer geometry");
        }
        let block = 2 * crate::transformer::aten_vector_width() as usize;
        let push = OffsetPush {
            len: len as u32,
            vector_end: (len / block * block) as u32,
            weight: (1. - hyper.beta1) as f32,
            beta2: hyper.beta2 as f32,
            complement2: (1. - hyper.beta2) as f32,
            step_size: (hyper.lr / (1. - hyper.beta1.powi(exponent))) as f32,
            bias2_sqrt: (1. - hyper.beta2.powi(exponent)).sqrt() as f32,
            eps: hyper.eps as f32,
            decay: if decay {
                (1. - hyper.lr * hyper.weight_decay) as f32
            } else {
                1.
            },
            offset: offset as u32,
        };
        kernel.record_dispatch(
            commands,
            &[parameter, gradient, moment, square],
            bytemuck::bytes_of(&push),
            [((len + 255) / 256) as u32, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        parameter: &GpuBuffer,
        gradient: &GpuBuffer,
        moment: &GpuBuffer,
        square: &GpuBuffer,
        len: usize,
        step: u32,
        hyper: CpuAdamWHyperParams,
        decay: bool,
    ) -> Result<()> {
        let mut commands = vulkan::ComputeBatch::new(&self.device)?;
        self.record_step(
            &mut commands,
            parameter,
            gradient,
            moment,
            square,
            len,
            step,
            hyper,
            decay,
        )?;
        commands.submit()
    }
}
