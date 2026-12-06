# §770. A camera's stars pick the highlights

2026-12-06

An export job grouped by game copies each rated frame into
`destaque` as well. Every job so far had gone out with none: the
stars had been set on the back of the camera (a Nikon Z 6II, two
frames of 4751 at one star), and the camera keeps them in the
JPEG's own XMP packet (`<xmp:Rating>1</xmp:Rating>` in APP1). We
read a rating only from the `.gcd` and from an `.xmp` beside the
frame, never from inside the picture.

**Where it is read.** In the export's worker, when a frame is
written (`export_selection`), not when the job is made: the window
would otherwise open the head of every frame of a job before it
starts, thousands on a card, on its own thread. The worker has just
decoded the file, so its head is in the page cache. Each frame is
read once (`greycard_core::exif::jpeg_xmp`, the segments before the
scan only; `greycard_edit_io::xmp::embedded_rating` over it).

**Who wins.** A frame rated here at any time keeps the rating it has
here, no stars included: a frame the camera starred and that was
taken back to none here is not a highlight. The job carries those
frames (`rated_here`: stars now, or a rating stamp in `meta_at`);
for every other frame the camera's rating stands. A job written
before this has none, so the camera speaks for every frame without
stars here.

**Not done.** The grid, the filters and the sort still show only the
stars given here; the camera's are not read into the frame's meta.
That would be the next step, and it touches the index and the
sidecar's merge, so it waits for its own section.
