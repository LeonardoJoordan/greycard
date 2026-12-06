# §769. The finish skips what does nothing (2026-12-06)

An export batch of small camera JPEGs with Subject and Background
masks was bound by the CPU, and a profile put about four fifths of it
in the finish's per-pixel arithmetic: 6 MP frames (3024×2016), three
masks each with a look of its own, a vibrance slider, every curve
straight, JPEG out. A fifth of the CPU was in the maths library, `powf`
the largest part, half of that in the point curves' round trip.

**What the finish now leaves out.**

- **Straight curves.** A curve set bakes a flag beside its tables,
  `CurveLut::identity`, when every entry is within a millionth of its
  input. Where the picture's curves and every mask's at a pixel are
  straight, the point curves are the clamp alone, without the round
  trip into the encoding the tables are read in: six powers a pixel.
- **A mixer with no band moved.** The Oklab pass runs for a color
  slider alone, and read the hue the bands would read and its
  confidence at every pixel. With no band moved and the black and white
  off, `Mixer::at_with` gives no shift, a scale of one and a gain of
  2⁰ whatever the hue, so neither is read.
- **A tint at no amount** gives the zero vector without its sine and
  cosine; the finish asks it of the picture's and of every mask's at
  each pixel.
- **The exposure's gain** is held from the pixel before on each thread,
  and computed by the same `powf` when the exposure changes.

The last three are the same picture bit for bit: 240 frames exported
before and after, the image data of every JPEG identical.

**The curves are not, quite.** The round trip's rounding is gone, so a
channel moves by one 8-bit level where it sat on a rounding edge: on
lossless output, 2 values in 100,000, never more than one level.

**What a model sees stays the round trip's.** A first build skipped it
in the preview a learned mask is made from too, and the Subject model
answered that last bit: 0.3 to 1.5% of a mask's pixels moved where it
was unsure of an edge, some by a third of the range, and a mask's look
moved with them, up to 10 levels over a patch of a few thousand pixels.
Neither mask was the better one, but a mask made today should be the
one made yesterday, and the cache keys them by the develop, not by the
build. `export::Settings::model_input`, set by the render the models
read, keeps the round trip there; with it the masks of six frames came
out identical and the lossless output as above.

**What it saves** (5950X, RTX 5070, the batch's first 240 frames, one
run each after two of the baseline):

| | Batch | Finish a frame |
|---|---|---|
| Before | 83.6, 84.4 s | 926, 985 ms |
| Mixer, tint, exposure | 79.3 s | 765 ms |
| And straight curves | 74.7 s | 379 ms |

The batch is now bound by the Subject model, about 290 ms a frame on
the GPU, which was busy 68 s of the 74.7. The finish's further costs,
the masks' sampling (a tenth of the CPU) and the gamut op, are left:
they would lower the CPU's load but not the time, until the model is
quicker.

Over a JPEG at quality 78 the change is 0.005 of a level on average,
against 1.8 for the encoding itself; one value in 270 differs, by one
level at the 99.9th percentile, more where a block's quantization tips.

**Not measured:** a picture with a curve moved, the mixer's bands
moved, or the black and white on (each takes the path it took before);
raws; other machines; the editor's own finish, which is the same
function.

The scene vignette's golden hash (`the_scene_vignette_renders_as_before`)
was taken again for this: with the curves' skip turned off it holds the
old one, so the skip's rounding is the only change.
