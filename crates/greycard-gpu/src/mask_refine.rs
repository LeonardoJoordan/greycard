//! Resize and refine a learned mask with the photo's luma as its guide.

use super::{Context, Error, Result, scoped, wait_for, wgpu};
use std::sync::{Arc, atomic::AtomicBool};

/// A filter on the export's device. Reuse the working buffers across
/// photos and read back only the final mask bytes.
pub struct MaskRefiner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    lost: Arc<AtomicBool>,
    layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 6],
    work: Option<Work>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    width: u32,
    height: u32,
    radius: u32,
    eps: f32,
    mask_size: [u32; 2],
    output_size: [u32; 2],
    mask_scale: [f32; 2],
    output_scale: [f32; 2],
}

#[derive(Clone, Copy)]
struct Sizes {
    guide: u64,
    mask: u64,
    output: u64,
}

impl Sizes {
    fn fits(self, needed: Self) -> bool {
        self.guide >= needed.guide && self.mask >= needed.mask && self.output >= needed.output
    }
}

struct Work {
    sizes: Sizes,
    params: wgpu::Buffer,
    guide: wgpu::Buffer,
    mask: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    group: wgpu::BindGroup,
}

impl Work {
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, sizes: Sizes) -> Self {
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = buffer(
            "mask refine parameters",
            size_of::<Params>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let guide = buffer(
            "mask refine guide",
            sizes.guide * 4,
            U::STORAGE | U::COPY_DST,
        );
        let mask = buffer(
            "mask refine input",
            sizes.mask * 4,
            U::STORAGE | U::COPY_DST,
        );
        let rows = buffer("mask refine rows", sizes.guide * 16, U::STORAGE);
        let coefficients = buffer("mask refine coefficients", sizes.guide * 8, U::STORAGE);
        let aligned = buffer("mask refine aligned", sizes.guide * 4, U::STORAGE);
        let output = buffer("mask refine output", sizes.output, U::STORAGE | U::COPY_SRC);
        let readback = buffer(
            "mask refine readback",
            sizes.output,
            U::MAP_READ | U::COPY_DST,
        );
        let entries = [
            &params,
            &guide,
            &mask,
            &rows,
            &coefficients,
            &output,
            &aligned,
        ]
        .into_iter()
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mask refine"),
            layout,
            entries: &entries,
        });
        Self {
            sizes,
            params,
            guide,
            mask,
            output,
            readback,
            group,
        }
    }
}

impl MaskRefiner {
    pub fn new(ctx: &Context) -> Result<Self> {
        let device = ctx.device().clone();
        let (layout, pipelines) = scoped(&device, "building the mask filter", || {
            let entries = (0..7)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: if binding == 0 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage {
                                read_only: binding < 3,
                            }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mask refine"),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mask refine"),
                bind_group_layouts: &[Some(&layout)],
                ..Default::default()
            });
            let shader = device.create_shader_module(wgpu::include_wgsl!("mask_refine.wgsl"));
            let pipelines = [
                "align_mask",
                "stats_rows",
                "stats_cols",
                "coefficient_rows",
                "finish",
                "pack_output",
            ]
            .map(|entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            });
            Ok((layout, pipelines))
        })?;
        Ok(Self {
            device,
            queue: ctx.queue().clone(),
            lost: ctx.lost.clone(),
            layout,
            pipelines,
            work: None,
        })
    }

    /// Align the model mask to the guide, filter it, then resize and
    /// quantize it to the final raster.
    pub fn refine(
        &mut self,
        guide: (&[f32], (usize, usize)),
        mask: (&[f32], (usize, usize)),
        output: (usize, usize),
        radius: usize,
        eps: f32,
    ) -> Result<Vec<u8>> {
        let (guide, (width, height)) = guide;
        let (mask, (mask_width, mask_height)) = mask;
        let (out_width, out_height) = output;
        let area = |w: usize, h: usize| (w as u64).saturating_mul(h as u64);
        let output_pixels = area(out_width, out_height);
        let sizes = Sizes {
            guide: area(width, height),
            mask: area(mask_width, mask_height),
            output: output_pixels.div_ceil(4).saturating_mul(4),
        };
        let limits = self.device.limits();
        let max_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let max_groups = u64::from(limits.max_compute_workgroups_per_dimension);
        let pack_groups = sizes.output.div_ceil(4 * 256);
        // The widest scratch buffer holds four floats per texel.
        if sizes.guide != guide.len() as u64
            || sizes.mask != mask.len() as u64
            || sizes.guide == 0
            || sizes.mask == 0
            || sizes.output == 0
            || sizes.guide > max_bytes / 16
            || sizes.mask > max_bytes / 4
            || sizes.output > max_bytes
            || width.div_ceil(16) as u64 > max_groups
            || height.div_ceil(8) as u64 > max_groups
            || pack_groups > max_groups
        {
            return Err(Error::Unsupported(format!(
                "a {width}x{height} mask filter"
            )));
        }
        let params = Params {
            width: width as u32,
            height: height as u32,
            radius: radius.min(width.max(height)) as u32,
            eps,
            mask_size: [mask_width as u32, mask_height as u32],
            output_size: [out_width as u32, out_height as u32],
            mask_scale: [
                mask_width as f32 / width as f32,
                mask_height as f32 / height as f32,
            ],
            output_scale: [
                width as f32 / out_width as f32,
                height as f32 / out_height as f32,
            ],
        };
        scoped(&self.device, "refining a mask", || {
            if self
                .work
                .as_ref()
                .is_none_or(|work| !work.sizes.fits(sizes))
            {
                self.work = Some(Work::new(&self.device, &self.layout, sizes));
            }
            let work = self.work.as_ref().expect("mask filter buffers");
            self.queue
                .write_buffer(&work.params, 0, bytemuck::bytes_of(&params));
            self.queue
                .write_buffer(&work.guide, 0, bytemuck::cast_slice(guide));
            self.queue
                .write_buffer(&work.mask, 0, bytemuck::cast_slice(mask));
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mask refine"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_bind_group(0, &work.group, &[]);
                let (pack, spatial) = self.pipelines.split_last().expect("mask refine pipelines");
                for pipeline in spatial {
                    pass.set_pipeline(pipeline);
                    pass.dispatch_workgroups(
                        params.width.div_ceil(16),
                        params.height.div_ceil(8),
                        1,
                    );
                }
                pass.set_pipeline(pack);
                pass.dispatch_workgroups(pack_groups as u32, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&work.output, 0, &work.readback, 0, sizes.output);
            let submitted = self.queue.submit(Some(encoder.finish()));
            let slice = work.readback.slice(..sizes.output);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            wait_for(&self.device, &self.lost, Some(submitted))?;
            rx.recv()
                .map_err(|e| Error::ReadBack(e.to_string()))?
                .map_err(|e| Error::ReadBack(e.to_string()))?;
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| Error::ReadBack(e.to_string()))?;
            let data = mapped[..output_pixels as usize].to_vec();
            drop(mapped);
            work.readback.unmap();
            Ok(data)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_shader_validates() {
        let shader = naga::front::wgsl::parse_str(include_str!("mask_refine.wgsl")).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&shader)
        .unwrap();
    }

    fn resize(plane: &[f32], from: (usize, usize), to: (usize, usize)) -> Vec<f32> {
        let span = |at: usize, input: usize, output: usize| {
            let scale = input as f32 / output as f32;
            let at = ((at as f32 + 0.5) * scale - 0.5).max(0.0);
            let lo = (at as usize).min(input - 1);
            (lo, (lo + 1).min(input - 1), at - lo as f32)
        };
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        (0..to.0 * to.1)
            .map(|k| {
                let (x0, x1, tx) = span(k % to.0, from.0, to.0);
                let (y0, y1, ty) = span(k / to.0, from.1, to.1);
                let top = lerp(plane[y0 * from.0 + x0], plane[y0 * from.0 + x1], tx);
                let bottom = lerp(plane[y1 * from.0 + x0], plane[y1 * from.0 + x1], tx);
                lerp(top, bottom, ty)
            })
            .collect()
    }

    #[test]
    fn resized_and_packed_mask_matches_the_cpu_at_edges() {
        let Ok(ctx) = Context::for_export(false) else {
            return;
        };
        let mut filter = MaskRefiner::new(&ctx).unwrap();
        let model = (37usize, 25usize);
        let mask: Vec<_> = (0..model.0 * model.1)
            .map(|k| (k % model.0 + k / model.0) as f32 / (model.0 + model.1 - 2) as f32)
            .collect();
        for ((width, height), output) in [
            ((173, 111), (205, 117)),
            ((111, 173), (57, 89)),
            ((14, 11), (1, 1)),
        ] {
            let guide: Vec<_> = (0..width * height)
                .map(|k| if k % width < width / 2 { 0.2 } else { 0.8 })
                .collect();
            let size = (width, height);
            let aligned = resize(&mask, model, size);
            let mut cpu =
                greycard_core::guided::filter(&guide, Some(&aligned), width, height, 5, 1e-3);
            cpu.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
            let cpu: Vec<_> = resize(&cpu, size, output)
                .into_iter()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect();
            let gpu = filter
                .refine((&guide, size), (&mask, model), output, 5, 1e-3)
                .unwrap();
            assert_eq!(gpu.len(), cpu.len());
            let worst = gpu
                .iter()
                .zip(cpu)
                .map(|(&a, b)| a.abs_diff(b))
                .max()
                .unwrap();
            assert!(worst <= 1, "difference at {width}x{height}: {worst}");
        }
    }
}
