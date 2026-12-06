# §772. A batch's finish on the viewport's shader

2026-12-06

With the Subject on TensorRT (§771), a batch of 6 MP camera JPEGs with
Subject and Background masks was bound by the processor: 85% busy, the
card 8%. Most of it was the finish, about a second a frame with nine
frames at once, which the viewport's shader already does on the card
and is held to (`viewport.wgsl` against `finish.rs`, the random parity
check over 400 edits).

**The finish.** The batch export (the pipelined JPEG path, §761) draws
each frame with the viewport's renderer on the export's own device: at
the frame's own size, a texel a pixel, read back as the file's eight
bits (`greycard_viewport::export`). It is set up as
`export::render` sets up the CPU's: the locals, the look table and the
guide come from the same functions (`export::locals_of`, `look_of`,
`guide_read`, taken out of the CPU's finish for it). It takes a frame
only where the draw is the CPU's:

- no geometry, and written at its own size (a resize and the sharpen
  after it are the CPU's);
- eight bits of color under the sRGB curve: sRGB, Display P3 or
  Rec.2020 in a JPEG, PNG or WebP (Adobe RGB is recoded from the sRGB
  curve before it is rounded, on the CPU);
- within the device's textures, and not a model's input, whose curves
  keep the round trip §769 left them.

Anything else, or a device that fails, finishes on the CPU, and
`GREYCARD_EXPORT_CPU_FINISH` sends every frame there. The frames
prepare their draw side by side (the picture in half floats, the
locals refined) and take turns at the device for the draw alone.

**The encode.** With the finish off the processor, the writer was the
next bound: one thread encoding each file in order, 151 ms a frame,
36 of the batch's 43 s. A pipelined frame now encodes its file on its
own thread (`Unwritten::encode_ahead`; nothing of the file hangs on
its name, which the set resolves later), and the writer only writes
it. The file is the same to the byte. With the writer free, nine
frames at once in place of six took the batch 9% further; twelve did
no better.

**What it measured** (5950X, RTX 5070, the batch's edit):

| 240 frames | Batch | Processor | Card |
|---|---|---|---|
| Finish on the CPU | 67.8 s | 85% | 8%, 47 W |
| On the GPU | 42.9 s | 50% | 26%, 71 W |
| And the encode ahead | 36.2 s | 59% | 28%, 78 W |
| And nine in flight | 32.9 s | 64% | 31%, 81 W |

The whole batch, 3145 frames: 366 s, where it was 1013 s before §769;
485 to 530 frames a minute from first to last, every frame on the
card, the worker under 4.3 GB.

**What it changes in the files.** The card reads the picture in half
floats and rounds its own way, so a sample moves, at no bias: +0.01
of a level a channel on average. At JPEG quality 100, 0.31 of a level
on average, 7 at the most, four values in ten million past 4. At the
batch's quality 77, 0.21 on average, where a block's quantization
tips up to 32; the encoding itself moves the picture 1.67 levels on
average and up to 71. The CPU's finish in this build writes the files
of the build before it, pixel for pixel.

**Left open.** The card is the bound again, its work in one line: the
finish's draw (39 ms alone, 63 among nine frames), the Subject's
preview resize and the mask refine wait for each other on one device.
The preview a learned mask is made from is still finished on the CPU,
since the model answers its last bit (§769). A faster JPEG encoder
(jpeg-encoder, 4:4:4, the same tables) saves 30 ms of a frame's 3 s of
processor time and was left out.
