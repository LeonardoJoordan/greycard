//! The model preview's two Lanczos passes. The caller supplies the
//! exact coefficients used by the CPU resize.

use super::{Context, Error, Result, scoped, wait_on, wgpu};
use greycard_core::image::WorkingImage;
use std::collections::VecDeque;
use std::sync::{Arc, atomic::AtomicBool};
use wgpu::util::DeviceExt;

pub struct PreviewResizer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    lost: Arc<AtomicBool>,
    layout: wgpu::BindGroupLayout,
    passes: [wgpu::ComputePipeline; 2],
    work: Option<Work>,
    axes: VecDeque<((usize, usize), Axis)>,
}

struct Axis {
    taps: wgpu::Buffer,
    weights: wgpu::Buffer,
}

struct Work {
    sizes: [u64; 3],
    params: wgpu::Buffer,
    input: wgpu::Buffer,
    tall: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
}

impl Work {
    fn new(device: &wgpu::Device, sizes: [u64; 3]) -> Self {
        use wgpu::BufferUsages as U;

        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            sizes,
            params: buffer("preview resize dimensions", 16, U::UNIFORM | U::COPY_DST),
            input: buffer("preview resize input", sizes[0], U::STORAGE | U::COPY_DST),
            tall: buffer("preview resize columns", sizes[1], U::STORAGE),
            output: buffer("preview resize output", sizes[2], U::STORAGE | U::COPY_SRC),
            readback: buffer(
                "preview resize readback",
                sizes[2],
                U::MAP_READ | U::COPY_DST,
            ),
        }
    }
}

impl PreviewResizer {
    pub fn new(ctx: &Context) -> Result<Self> {
        let device = ctx.device().clone();
        let (layout, passes) = scoped(&device, "building the preview resize", || {
            let entries = (0..8)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: if binding == 0 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage {
                                read_only: !matches!(binding, 2 | 3),
                            }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("preview resize"),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("preview resize"),
                bind_group_layouts: &[Some(&layout)],
                ..Default::default()
            });
            let shader = device.create_shader_module(wgpu::include_wgsl!("preview_resize.wgsl"));
            let passes = ["columns", "rows"].map(|entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            });
            Ok((layout, passes))
        })?;
        Ok(Self {
            device,
            queue: ctx.queue().clone(),
            lost: ctx.lost.clone(),
            layout,
            passes,
            work: None,
            axes: VecDeque::new(),
        })
    }

    fn axis(
        &mut self,
        key: (usize, usize),
        taps_of: impl Fn(usize, usize) -> Vec<(usize, Vec<f32>)>,
    ) -> Result<usize> {
        if let Some(at) = self.axes.iter().position(|(cached, _)| *cached == key) {
            return Ok(at);
        }
        let taps = taps_of(key.0, key.1);
        if taps.len() != key.1
            || taps.iter().any(|(first, weights)| {
                weights.is_empty() || first.saturating_add(weights.len()) > key.0
            })
        {
            return Err(Error::Unsupported("invalid preview resize weights".into()));
        }
        let mut weights = Vec::new();
        let taps = taps
            .into_iter()
            .map(|(first, taps)| {
                let row = [first as u32, weights.len() as u32, taps.len() as u32];
                weights.extend(taps);
                row
            })
            .collect::<Vec<_>>();
        let buffer = |label, bytes| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let axis = Axis {
            taps: buffer("preview resize taps", bytemuck::cast_slice(&taps)),
            weights: buffer("preview resize weights", bytemuck::cast_slice(&weights)),
        };
        // Camera pictures normally reuse two axes, swapping in portrait.
        self.axes.push_back((key, axis));
        Ok(self.axes.len() - 1)
    }

    /// Downsize a linear RGB image with the same separable weights as the CPU.
    pub fn resize(
        &mut self,
        image: &WorkingImage,
        output: (u32, u32),
        taps_of: impl Fn(usize, usize) -> Vec<(usize, Vec<f32>)>,
    ) -> Result<WorkingImage> {
        let (width, height) = (image.width, image.height);
        let (out_w, out_h) = (output.0 as usize, output.1 as usize);
        let limits = self.device.limits();
        let max = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let bytes = |w: usize, h: usize| (w as u64).saturating_mul(h as u64).saturating_mul(12);
        let sizes = [
            bytes(width, height),
            bytes(width, out_h),
            bytes(out_w, out_h),
        ];
        if sizes[0] / 4 != image.data.len() as u64
            || sizes.into_iter().any(|s| s == 0 || s > max)
            || width.div_ceil(16) > limits.max_compute_workgroups_per_dimension as usize
            || out_w.div_ceil(16) > limits.max_compute_workgroups_per_dimension as usize
            || out_h.div_ceil(8) > limits.max_compute_workgroups_per_dimension as usize
        {
            return Err(Error::Unsupported(format!(
                "preview resize of a {width}x{height} picture"
            )));
        }
        // Keep both entries alive while the run uses them.
        while self.axes.len() > 6 {
            self.axes.pop_front();
        }
        let device = self.device.clone();
        scoped(&device, "resizing the model preview", || {
            let down = self.axis((height, out_h), &taps_of)?;
            let across = self.axis((width, out_w), taps_of)?;
            let down = &self.axes[down].1;
            let across = &self.axes[across].1;
            if self
                .work
                .as_ref()
                .is_none_or(|w| w.sizes.into_iter().zip(sizes).any(|(a, b)| a < b))
            {
                let capacity = self
                    .work
                    .as_ref()
                    .map_or(sizes, |w| std::array::from_fn(|i| w.sizes[i].max(sizes[i])));
                self.work = Some(Work::new(&self.device, capacity));
            }
            let work = self.work.as_ref().expect("preview resize buffers");
            let entries = [
                &work.params,
                &work.input,
                &work.tall,
                &work.output,
                &down.taps,
                &down.weights,
                &across.taps,
                &across.weights,
            ]
            .into_iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("preview resize"),
                layout: &self.layout,
                entries: &entries,
            });
            self.queue.write_buffer(
                &work.params,
                0,
                bytemuck::cast_slice(&[width as u32, output.0, output.1, 0]),
            );
            self.queue
                .write_buffer(&work.input, 0, bytemuck::cast_slice(&image.data));
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("preview resize"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_bind_group(0, &group, &[]);
                for (pipeline, width) in self.passes.iter().zip([width as u32, output.0]) {
                    pass.set_pipeline(pipeline);
                    pass.dispatch_workgroups(width.div_ceil(16), output.1.div_ceil(8), 1);
                }
            }
            encoder.copy_buffer_to_buffer(&work.output, 0, &work.readback, 0, sizes[2]);
            self.queue.submit(Some(encoder.finish()));
            let slice = work.readback.slice(..sizes[2]);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            wait_on(&self.device, &self.lost)?;
            rx.recv()
                .map_err(|e| Error::ReadBack(e.to_string()))?
                .map_err(|e| Error::ReadBack(e.to_string()))?;
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| Error::ReadBack(e.to_string()))?;
            let data = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
            drop(mapped);
            work.readback.unmap();
            Ok(WorkingImage {
                width: out_w,
                height: out_h,
                data,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_resize_shader_validates() {
        let module = naga::front::wgsl::parse_str(include_str!("preview_resize.wgsl")).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }

    #[test]
    fn preview_resize_keeps_signed_floats_and_uses_both_axes() {
        let Ok(ctx) = Context::for_export(false) else {
            return;
        };
        let mut resizer = PreviewResizer::new(&ctx).unwrap();
        let data = (0..5 * 3)
            .flat_map(|v| [v as f32, v as f32 + 1.0, -2.0 * v as f32])
            .collect();
        let image = WorkingImage::from_data(5, 3, data).unwrap();
        let output = resizer
            .resize(&image, (2, 1), |from, to| match (from, to) {
                (3, 1) => vec![(0, vec![0.25, 0.5, 0.25])],
                (5, 2) => vec![(0, vec![0.25, 0.75]), (3, vec![0.75, 0.25])],
                _ => unreachable!(),
            })
            .unwrap();
        assert_eq!(output.data, [5.75, 6.75, -11.5, 8.25, 9.25, -16.5]);
    }

    #[test]
    fn preview_resize_rounds_each_product_before_the_sum() {
        let Ok(ctx) = Context::for_export(false) else {
            return;
        };
        let mut resizer = PreviewResizer::new(&ctx).unwrap();
        let mut state = 23u32;
        let data = (0..37 * 29 * 3)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / 3_927_823.0) - 1.2
            })
            .collect();
        let input = WorkingImage::from_data(37, 29, data).unwrap();
        let weights = [0.0341f32, -0.0749, 0.1617, 0.7496, 0.1924, -0.0629];
        let taps = |from, to| {
            (0..to)
                .map(|i: usize| ((i * 2).min(from - weights.len()), weights.to_vec()))
                .collect::<Vec<_>>()
        };
        let output = resizer.resize(&input, (15, 12), taps).unwrap();
        let expected: Vec<_> = taps(29, 12)
            .iter()
            .flat_map(|(top, down)| {
                let tall: Vec<_> = (0..37 * 3)
                    .map(|x| {
                        down.iter().enumerate().fold(0.0, |sum, (y, w)| {
                            sum + input.data[(top + y) * 37 * 3 + x] * w
                        })
                    })
                    .collect();
                taps(37, 15).into_iter().flat_map(move |(left, across)| {
                    let tall = &tall;
                    (0..3)
                        .map(move |c| {
                            across
                                .iter()
                                .enumerate()
                                .fold(0.0, |sum, (x, w)| sum + tall[(left + x) * 3 + c] * w)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        assert_eq!(output.data, expected);
    }
}
