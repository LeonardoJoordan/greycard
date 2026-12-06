//! The meta section in an XMP sidecar, for the tools that read one.
//!
//! The `.gcd` is still the truth (§72, §117): one file beside the
//! frame holding the edit, its history and the meta together. This
//! module is the interop layer over the meta half of it, so a folder
//! shared with Lightroom, Bridge, darktable, digiKam or exiftool
//! shows the same stars, the same label and the same keywords.
//!
//! **The fields.** `xmp:Rating` (0 to 5), `xmp:Label` (the color's
//! English name, capitalized, as Lightroom writes it), `dc:subject`
//! (the keywords, an `rdf:Bag`), `dc:title` and `dc:description`
//! (`rdf:Alt` with an `x-default`). The pick flag has no standard
//! field — Adobe never gave the pick one, and Lightroom does not
//! export a pick to XMP at all — so it goes under greycard's own
//! namespace as `greycard:Flag`, which every other tool will ignore
//! and this one reads back.
//!
//! **The orientation.** `tiff:Orientation` is the EXIF tag by
//! another name, 1 to 8, and it is the one field here that is not
//! part of the meta: the `.gcd` keeps a frame's quarter turns
//! ([`greycard_edit::Sidecar::turn`]) as turns *on top of* the camera's own
//! tag, and the XMP has to carry what the frame shows as, which is
//! the two composed. So a write takes the camera's tag and steps it
//! along by the turn ([`greycard_core::raw::Orientation::turned`]),
//! and a read takes the value back apart: the quarter turns that
//! carry the camera's tag to the packet's, or none when no quarter
//! turn does, which is a packet claiming a mirror the frame has not
//! got. Storing the turn rather than the composed value is what
//! keeps an edit readable when a later build reads the file's tag
//! differently, and what makes a turn mean the same thing on the
//! frame's own JPEG, whose tag is the same one.
//!
//! The camera's tag is the caller's to supply, since only the
//! caller knows the frame: with none, the property is neither
//! written nor believed, and whatever the file says is left where
//! it is.
//!
//! **The reject.** Bridge, darktable and exiftool spell a reject
//! `xmp:Rating` of -1, and that convention is honored both ways: a
//! frame with no stars and a reject flag writes -1, and a -1 read
//! back is a reject. A frame that is *both* rejected and rated keeps
//! its stars in `xmp:Rating`, since they are the field's own
//! meaning, and its reject in `greycard:Flag`; nothing is lost
//! either way round.
//!
//! **The capture time.** A frame whose camera's clock was off carries
//! a shift in its meta ([`Meta::time_shift`]), and the raw is never
//! rewritten. The shift goes under greycard's namespace as
//! `greycard:TimeShift`, whole seconds, and is read back as the
//! frame's shift. The time it makes goes where every other tool looks
//! for one, as Lightroom's Edit Capture Time puts it: into
//! `exif:DateTimeOriginal`, `xmp:CreateDate` and
//! `photoshop:DateCreated`, as ISO 8601 with no zone (the XMP form of
//! all three; the EXIF tags' colons are for the EXIF block of an
//! export). Those three are written only by a caller that knows the
//! camera's own time ([`save_dated`]), only while the frame is
//! shifted or a shift of ours is being taken off, and never read: the
//! corrected time read back against the camera's would shift the
//! frame a second time. With no shift, another tool's dates are left
//! exactly as they are.
//!
//! **Everything else in the file is kept.** [`write`] does not
//! rebuild a packet: it finds the properties above, rewrites those
//! and splices the rest of the bytes through untouched, so
//! Lightroom's `crs:` block, darktable's history and an `xmpMM:`
//! chain survive a star pressed here. A property already in the
//! file keeps its form — an attribute stays an attribute, and only
//! its value moves — so changing a rating on a Lightroom sidecar is
//! a one-character diff. The one property that is *removed* rather
//! than kept is `lr:hierarchicalSubject`, and only when the keywords
//! change: it is Lightroom's parallel copy of `dc:subject` with the
//! paths spelled out, and a stale copy beside a fresh flat list
//! would contradict it. Lightroom rebuilds it from `dc:subject` on
//! the next read.
//!
//! **What a packet says, and what it is silent about, are different
//! things.** [`read`] reports which of the properties were there, so
//! taking a packet's word ([`Packet::over`]) moves only the fields
//! it carried and leaves the rest of the `.gcd`'s meta alone. A
//! property that is present and empty — an empty `rdf:Bag` — does
//! clear, since that is a statement rather than a silence.
//!
//! **Not written.** A file this build cannot parse is left alone:
//! the XMP is lost, never the `.gcd`, because a packet we cannot
//! read is one we cannot safely rewrite either. And a frame with
//! nothing to say never gets an XMP made for it.

use std::ops::Range;
use std::path::{Path, PathBuf};

use greycard_core::raw::Orientation;

use greycard_edit::meta::{Flag, Label, Meta, STARS};
pub use greycard_edit::xmp::{Adopted, Culled};
use greycard_edit::{Error, Result};

/// The XMP basic namespace: `xmp:Rating` and `xmp:Label`.
const XMP: &str = "http://ns.adobe.com/xap/1.0/";
/// Dublin Core: `dc:subject`, `dc:title`, `dc:description`.
const DC: &str = "http://purl.org/dc/elements/1.1/";
const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
/// Lightroom's own, for the keyword paths it keeps beside the flat
/// list. The meta is read from the flat list; the paths are read for
/// a Lightroom develop taken from the file
/// ([`crate::lightroom::beside`]), and taken out when the flat list
/// changes, so the two cannot disagree.
const LR: &str = "http://ns.adobe.com/lightroom/1.0/";
/// The TIFF namespace, for `tiff:Orientation`: the EXIF tag as XMP
/// spells it, which is what Lightroom, Bridge and exiftool read.
const TIFF: &str = "http://ns.adobe.com/tiff/1.0/";
/// The EXIF namespace, for `exif:DateTimeOriginal`.
const EXIF: &str = "http://ns.adobe.com/exif/1.0/";
/// Photoshop's, for `photoshop:DateCreated`, the one of the three
/// dates IPTC readers look at.
const PHOTOSHOP: &str = "http://ns.adobe.com/photoshop/1.0/";
const HIERARCHICAL: &str = "hierarchicalSubject";
/// Greycard's own, shared with the packet an export carries (§51).
/// The pick flag lives here because standard XMP has nowhere for it.
pub const GREYCARD: &str = greycard_core::exif::NAMESPACE;

/// One property this module owns. Everything else in a packet is
/// somebody else's and is never touched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Prop {
    Rating,
    Label,
    Flag,
    Subject,
    Title,
    Description,
    Orientation,
    /// The capture time's shift, in seconds, under greycard's own
    /// namespace: the one statement about the time this module reads.
    TimeShift,
    /// The three dates the shifted capture time is written to. Never
    /// read: see the module's notes on the capture time.
    DateTimeOriginal,
    CreateDate,
    DateCreated,
}

impl Prop {
    const ALL: [Prop; 11] = [
        Prop::Rating,
        Prop::Label,
        Prop::Flag,
        Prop::Subject,
        Prop::Title,
        Prop::Description,
        Prop::Orientation,
        Prop::TimeShift,
        Prop::DateTimeOriginal,
        Prop::CreateDate,
        Prop::DateCreated,
    ];

    fn ns(self) -> &'static str {
        match self {
            Prop::Rating | Prop::Label | Prop::CreateDate => XMP,
            Prop::Flag | Prop::TimeShift => GREYCARD,
            Prop::Orientation => TIFF,
            Prop::DateTimeOriginal => EXIF,
            Prop::DateCreated => PHOTOSHOP,
            Prop::Subject | Prop::Title | Prop::Description => DC,
        }
    }

    /// The prefix to use when the file binds none for the namespace.
    fn prefix(self) -> &'static str {
        match self.ns() {
            XMP => "xmp",
            GREYCARD => "greycard",
            TIFF => "tiff",
            EXIF => "exif",
            PHOTOSHOP => "photoshop",
            _ => "dc",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Prop::Rating => "Rating",
            Prop::Label => "Label",
            Prop::Flag => "Flag",
            Prop::Subject => "subject",
            Prop::Title => "title",
            Prop::Description => "description",
            Prop::Orientation => "Orientation",
            Prop::TimeShift => "TimeShift",
            Prop::DateTimeOriginal => "DateTimeOriginal",
            Prop::CreateDate => "CreateDate",
            Prop::DateCreated => "DateCreated",
        }
    }

    /// Whether the value is one word, so it can sit in an attribute.
    /// The other three are `rdf:Bag`s and `rdf:Alt`s and cannot.
    fn scalar(self) -> bool {
        !matches!(self, Prop::Subject | Prop::Title | Prop::Description)
    }

    /// One of the three dates the capture time is written to.
    fn is_date(self) -> bool {
        matches!(
            self,
            Prop::DateTimeOriginal | Prop::CreateDate | Prop::DateCreated
        )
    }

    fn index(self) -> usize {
        Prop::ALL.iter().position(|p| *p == self).unwrap_or(0)
    }

    fn bit(self) -> u16 {
        1 << self.index()
    }
}

/// How a frame stands: the tag the camera wrote, and the quarter
/// turns clockwise this build has put on top of it (§117's rule, on
/// the sidecar beside the edit).
///
/// `tiff:Orientation` is the two composed, which is the value every
/// other tool expects to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Turn {
    pub camera: Orientation,
    /// 0 to 3.
    pub quarters: u8,
}

impl Turn {
    pub fn new(camera: Orientation, quarters: u8) -> Self {
        Self {
            camera,
            quarters: quarters % 4,
        }
    }

    /// What the frame shows as: the tag a camera that had held the
    /// body this way up would have written.
    pub fn shown(self) -> Orientation {
        self.camera.turned(i32::from(self.quarters))
    }
}

/// Which property a namespace and a name are, if either is ours.
fn prop_of(ns: Option<&str>, name: &str) -> Option<Prop> {
    Prop::ALL
        .into_iter()
        .find(|p| ns == Some(p.ns()) && p.name() == name)
}

/// Whether a namespace and a name are Lightroom's keyword paths.
fn is_hierarchical(ns: Option<&str>, name: &str) -> bool {
    ns == Some(LR) && name == HIERARCHICAL
}

/// The scalar a property should be written as, or None when the meta
/// says nothing under it. `when` is the capture time to write to the
/// three dates, in EXIF's form, when they are to be written at all
/// ([`dates_for`]).
fn scalar_value(prop: Prop, meta: &Meta, turn: Option<Turn>, when: Option<&str>) -> Option<String> {
    match prop {
        Prop::TimeShift => (meta.time_shift != 0).then(|| meta.time_shift.to_string()),
        Prop::DateTimeOriginal | Prop::CreateDate | Prop::DateCreated => {
            when.map(greycard_core::exif::iso_8601)
        }
        // Always written when the caller knows the frame's tag, turn
        // or no turn: it is the field's own meaning rather than
        // something this build has to say, and leaving a stale one
        // behind after a turn is taken back would be worse than
        // writing the plain truth every time.
        Prop::Orientation => turn.map(|t| t.shown().to_exif().to_string()),
        // The stars when there are stars; -1, the reject every other
        // tool knows, when there are none and the frame is rejected.
        Prop::Rating => match (meta.rating, meta.flag) {
            (0, Flag::Reject) => Some("-1".into()),
            (0, _) => None,
            (stars, _) => Some(stars.to_string()),
        },
        Prop::Label => (meta.label != Label::None).then(|| meta.label.name().to_string()),
        Prop::Flag => match meta.flag {
            Flag::None => None,
            Flag::Pick => Some("pick".into()),
            Flag::Reject => Some("reject".into()),
        },
        _ => None,
    }
}

// -- reading ---------------------------------------------------------

/// What a packet said, and which of the six properties it said
/// anything about at all.
///
/// The difference matters: a tool that adds one property of its own
/// to a sidecar has not thereby cleared the five it never mentions.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Packet {
    /// The fields as the packet gives them; the ones it was silent
    /// about are at their defaults and mean nothing.
    pub meta: Meta,
    /// What `tiff:Orientation` said, when it said anything: the
    /// frame's whole orientation, camera tag and turn together.
    /// [`Packet::turn_over`] takes the turn back out of it.
    orientation: Orientation,
    present: u16,
    /// Lightroom's keyword paths (`lr:hierarchicalSubject`), slashed
    /// as the meta keeps a path, when the packet has them.
    paths: Option<Vec<String>>,
}

impl Packet {
    fn has(&self, prop: Prop) -> bool {
        self.present & prop.bit() != 0
    }

    /// The quarter turns this packet asks for on a frame whose
    /// camera tag is `camera`, when it said anything about the
    /// orientation at all and a quarter turn can get there.
    ///
    /// None when the packet was silent, and none when the value it
    /// carries is the frame mirrored: a mirror is not a turn, and
    /// this build would rather leave the sidecar's turn where it is
    /// than pretend a flip is a quarter of one.
    pub fn turn_over(&self, camera: Orientation) -> Option<u8> {
        self.has(Prop::Orientation)
            .then(|| self.orientation.turns_from(camera))
            .flatten()
    }

    /// What `tiff:Orientation` said, when it said anything: the
    /// orientation the frame is shown at in the tool that wrote it.
    pub fn orientation(&self) -> Option<Orientation> {
        self.has(Prop::Orientation).then_some(self.orientation)
    }

    /// Lightroom's keywords with their whole paths
    /// (`Places/Scotland/Skye`, as a catalog's come), when the packet
    /// keeps them beside the flat list.
    pub fn keyword_paths(&self) -> Option<&[String]> {
        self.paths.as_deref()
    }

    fn mark(&mut self, prop: Prop) {
        self.present |= prop.bit();
    }

    /// Whether the packet carried any of the six at all.
    pub fn says_anything(&self) -> bool {
        self.present != 0
    }

    /// This packet's word laid over `base`: the fields it carried
    /// replace `base`'s, and the ones it was silent about keep
    /// theirs.
    pub fn over(&self, base: &Meta) -> Meta {
        let mut out = base.clone();
        if self.has(Prop::Rating) {
            out.rating = self.meta.rating;
        }
        if self.has(Prop::Label) {
            out.label = self.meta.label;
        }
        if self.has(Prop::Flag) {
            out.flag = self.meta.flag;
        }
        if self.has(Prop::Subject) {
            out.keywords.clone_from(&self.meta.keywords);
        }
        if self.has(Prop::Title) {
            out.title.clone_from(&self.meta.title);
        }
        if self.has(Prop::Description) {
            out.caption.clone_from(&self.meta.caption);
        }
        if self.has(Prop::TimeShift) {
            out.time_shift = self.meta.time_shift;
        }
        out
    }
}

/// The meta an XMP packet holds. Every field falls back to its
/// default, as the `.gcd`'s does (§117): a label spelled a way this
/// build does not know costs that field and nothing else.
pub fn read(xml: &str) -> Result<Packet> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| Error::Xmp(e.to_string()))?;
    Ok(read_doc(&doc))
}

/// [`read`] over a packet already parsed.
fn read_doc(doc: &roxmltree::Document<'_>) -> Packet {
    let mut packet = Packet::default();
    // `greycard:Flag` is the whole truth about the flag, so a -1
    // rating does not set it back to a reject once it is read.
    let mut flag_is_ours = false;
    for desc in descriptions(doc) {
        for a in desc.attributes() {
            if let Some(prop) = prop_of(a.namespace(), a.name()) {
                put(&mut packet, prop, a.value(), &mut flag_is_ours);
            }
        }
        for child in desc.children().filter(|n| n.is_element()) {
            let tag = child.tag_name();
            if is_hierarchical(tag.namespace(), tag.name()) {
                packet.paths = Some(
                    items(&child)
                        .iter()
                        .map(|p| p.trim().replace('|', "/"))
                        .filter(|p| !p.is_empty())
                        .collect(),
                );
                continue;
            }
            let Some(prop) = prop_of(tag.namespace(), tag.name()) else {
                continue;
            };
            match prop {
                // Present and empty clears: an empty `rdf:Bag` is a
                // tool saying there are no keywords, not saying
                // nothing.
                Prop::Subject => {
                    packet.meta.set_keywords(items(&child));
                    packet.mark(prop);
                }
                Prop::Title | Prop::Description => {
                    put(&mut packet, prop, default_text(&child), &mut flag_is_ours);
                }
                _ => {
                    if let Some(text) = child.text() {
                        put(&mut packet, prop, text, &mut flag_is_ours);
                    }
                }
            }
        }
    }
    packet
}

/// One value into the packet, read loosely: what makes no sense here
/// is not counted as having been said.
fn put(packet: &mut Packet, prop: Prop, value: &str, flag_is_ours: &mut bool) {
    let meta = &mut packet.meta;
    let trimmed = value.trim();
    match prop {
        // Read wide, as the `.gcd`'s rating is: a whole number, a
        // "3.0", or a thousand, all land somewhere sensible.
        // A rating that is not a number at all is not a rating that
        // was said, so nothing is taken from it either.
        Prop::Rating => {
            if let Ok(n) = trimmed.parse::<f64>() {
                let n = n.round();
                // -1 is Bridge's, darktable's and exiftool's reject,
                // and it says two things at once.
                if n < 0.0 {
                    meta.rating = 0;
                    if !*flag_is_ours {
                        meta.flag = Flag::Reject;
                    }
                    packet.mark(Prop::Flag);
                } else {
                    meta.set_rating(n.min(STARS as f64) as u8);
                }
                packet.mark(Prop::Rating);
            }
        }
        Prop::Label => {
            meta.label = Label::ALL
                .into_iter()
                .find(|l| l.name().eq_ignore_ascii_case(trimmed))
                .unwrap_or_default();
            packet.mark(prop);
        }
        Prop::Flag => {
            meta.flag = match trimmed.to_ascii_lowercase().as_str() {
                "pick" => Flag::Pick,
                "reject" => Flag::Reject,
                _ => Flag::None,
            };
            *flag_is_ours = true;
            packet.mark(prop);
        }
        // The trimming of these three is Meta's, not this module's,
        // so that a padded caption reads the same from either file
        // and does not churn a save.
        Prop::Subject => {
            meta.set_keywords(vec![value.to_string()]);
            packet.mark(prop);
        }
        Prop::Title => {
            meta.set_title(value);
            packet.mark(prop);
        }
        Prop::Description => {
            meta.set_caption(value);
            packet.mark(prop);
        }
        // 1 to 8, the EXIF tag. Anything else is not an orientation
        // that was said, so nothing is taken from it.
        Prop::Orientation => {
            if let Some(o) = trimmed.parse::<u16>().ok().and_then(Orientation::from_exif) {
                packet.orientation = o;
                packet.mark(prop);
            }
        }
        // Whole seconds, the shift itself and not a time: read as the
        // frame's shift, never added to the one it has, so a packet
        // this module wrote reads back as the shift it was written
        // from. A count that is not one is not a shift that was said.
        Prop::TimeShift => {
            if let Ok(n) = trimmed.parse::<i64>() {
                meta.set_time_shift(n);
                packet.mark(prop);
            }
        }
        // The dates are what the shift wrote, or another tool's word
        // on the time, and neither is a shift: the corrected time read
        // back and taken against the camera's would shift the frame a
        // second time over.
        Prop::DateTimeOriginal | Prop::CreateDate | Prop::DateCreated => {}
    }
}

/// The packet's top-level descriptions: those inside no other. A
/// description within one is the value of some property, a struct,
/// and what it holds is not the frame's. Taken as a top-level one, a
/// property inside another of ours was read, then written over twice
/// with the outer splice dropped (found by fuzzing); and in a
/// Lightroom sidecar a profile's look keeps its own settings in one
/// ([`crate::lightroom::read`]).
pub(crate) fn descriptions<'a, 'input: 'a>(
    doc: &'a roxmltree::Document<'input>,
) -> impl Iterator<Item = roxmltree::Node<'a, 'input>> {
    let is_description = |n: &roxmltree::Node<'_, '_>| {
        n.is_element()
            && n.tag_name().namespace() == Some(RDF)
            && n.tag_name().name() == "Description"
    };
    doc.descendants()
        .filter(move |n| is_description(n) && !n.ancestors().skip(1).any(|a| is_description(&a)))
}

/// The `rdf:li` texts under a property, whichever container it uses.
/// A property written as bare text is one item, which is what a
/// hand-edited file tends to hold.
fn items(node: &roxmltree::Node<'_, '_>) -> Vec<String> {
    let Some(container) = node
        .children()
        .find(|n| n.is_element() && n.tag_name().namespace() == Some(RDF))
    else {
        return node
            .text()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(|t| vec![t.to_string()])
            .unwrap_or_default();
    };
    container
        .children()
        .filter(|n| n.is_element() && n.tag_name().name() == "li")
        .filter_map(|n| n.text())
        .map(str::to_string)
        .collect()
}

/// The `x-default` of an `rdf:Alt`, or the first item it has.
fn default_text<'a, 'input: 'a>(node: &roxmltree::Node<'a, 'input>) -> &'a str {
    let alt = node
        .children()
        .find(|n| n.is_element() && n.tag_name().namespace() == Some(RDF));
    let Some(alt) = alt else {
        return node.text().unwrap_or_default();
    };
    let li = |want: Option<&str>| {
        alt.children()
            .filter(|n| n.is_element() && n.tag_name().name() == "li")
            .find(|n| {
                want.is_none_or(|w| {
                    n.attribute(("http://www.w3.org/XML/1998/namespace", "lang")) == Some(w)
                })
            })
            .map(|n| n.text().unwrap_or_default())
    };
    li(Some("x-default"))
        .or_else(|| li(None))
        .unwrap_or_default()
}

// -- writing ---------------------------------------------------------

/// `meta` put into `xml`, with every byte that is not one of this
/// module's properties left exactly as it was.
///
/// Errors when the packet will not parse or holds no
/// `rdf:Description`: a file that cannot be read cannot be rewritten
/// without losing what is in it, so it is left alone instead.
///
/// The capture time's dates are left as the file has them: see
/// [`write_dated`] for a caller that knows the camera's time.
pub fn write(xml: &str, meta: &Meta, turn: Option<Turn>) -> Result<String> {
    write_dated(xml, meta, turn, || None)
}

/// The capture time the three dates are to say, in EXIF's form, or
/// None when they are to be left as the file has them. `taken` gives
/// the camera's own time, when the caller knows it, and is asked only
/// when the answer needs it; `had_shift` is whether the file already
/// carries a `greycard:TimeShift`. The dates are written when the
/// frame is shifted, and when a shift this module wrote is still in
/// the file and is being taken off, which puts the camera's time back;
/// otherwise they are another tool's (Lightroom writes all three into
/// every sidecar) and are not touched.
fn dates_for(
    meta: &Meta,
    taken: impl FnOnce() -> Option<String>,
    had_shift: bool,
) -> Option<String> {
    if meta.time_shift == 0 && !had_shift {
        return None;
    }
    greycard_core::exif::shifted(&taken()?, meta.time_shift)
}

/// A date's new value written over `existing`, with what `existing`
/// carried past the seconds kept: Lightroom's fraction of a second and
/// its zone are still true of the shifted time, since a shift moves
/// the clock and not the zone.
fn with_tail(prop: Prop, value: String, existing: &str) -> String {
    let existing = existing.trim();
    let tail = existing
        .get(19..)
        .filter(|t| t.starts_with(['.', '+', '-', 'Z']))
        .filter(|_| greycard_core::exif::seconds_of(existing).is_some());
    match tail {
        Some(tail) if prop.is_date() => value + tail,
        _ => value,
    }
}

/// [`write`] knowing when the frame was taken: `taken` gives the
/// camera's own time, in EXIF's form or the index's, asked only when
/// the dates are to move (reading it can mean reading the raw), and
/// with it the three dates (`exif:DateTimeOriginal`, `xmp:CreateDate`,
/// `photoshop:DateCreated`) say the shifted time when the meta carries
/// a shift, as Lightroom's Edit Capture Time writes them. With none,
/// they are left as the file has them.
pub fn write_dated(
    xml: &str,
    meta: &Meta,
    turn: Option<Turn>,
    taken: impl FnOnce() -> Option<String>,
) -> Result<String> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| Error::Xmp(e.to_string()))?;
    let descs: Vec<_> = descriptions(&doc).collect();
    let had_shift = descs.iter().any(|d| {
        d.attributes()
            .any(|a| prop_of(a.namespace(), a.name()) == Some(Prop::TimeShift))
            || d.children().any(|n| {
                n.is_element()
                    && prop_of(n.tag_name().namespace(), n.tag_name().name())
                        == Some(Prop::TimeShift)
            })
    });
    let when = dates_for(meta, taken, had_shift);
    let when = when.as_deref();
    // The one that already carries a property of ours, so a second
    // description with a `crs:` block in it is not where a rating
    // lands.
    let target = descs
        .iter()
        .find(|d| ours(d))
        .or_else(|| descs.first())
        .ok_or_else(|| Error::Xmp("no rdf:Description in the packet".into()))?;

    let mut splices: Vec<(Range<usize>, String)> = Vec::new();
    let mut done = [false; Prop::ALL.len()];
    let mut kept: Vec<usize> = Vec::new();
    // A caller that does not know the frame's tag has nothing to say
    // about which way up it is, so whatever the file says stands.
    if turn.is_none() {
        done[Prop::Orientation.index()] = true;
    }
    // Nor, with no time to write, about when it was taken.
    if when.is_none() {
        for prop in Prop::ALL.into_iter().filter(|p| p.is_date()) {
            done[prop.index()] = true;
        }
    }

    // What the target already has and can keep: a scalar's value
    // moves and its form does not, and a property that already says
    // what the meta says is not touched at all. That is what makes a
    // rating pressed on a Lightroom sidecar a one-character diff.
    for a in target.attributes() {
        let Some(prop) = prop_of(a.namespace(), a.name()) else {
            continue;
        };
        if prop.scalar()
            && !done[prop.index()]
            && let Some(value) = scalar_value(prop, meta, turn, when)
        {
            let value = with_tail(prop, value, a.value());
            splices.push((a.range_value(), escape(&value, true)));
            done[prop.index()] = true;
            kept.push(a.range().start);
        }
    }
    for child in target.children().filter(|n| n.is_element()) {
        let tag = child.tag_name();
        let Some(prop) = prop_of(tag.namespace(), tag.name()) else {
            continue;
        };
        if done[prop.index()] {
            continue;
        }
        let text = child.first_child().filter(|n| n.is_text());
        if !prop.scalar() {
            if unchanged(prop, &child, meta) {
                done[prop.index()] = true;
                kept.push(child.range().start);
            }
        } else if let Some(text) = text
            && child.children().count() == 1
            && let Some(value) = scalar_value(prop, meta, turn, when)
        {
            let value = with_tail(prop, value, text.text().unwrap_or_default());
            splices.push((text.range(), escape(&value, false)));
            done[prop.index()] = true;
            kept.push(child.range().start);
        }
    }
    // Lightroom's keyword paths go when the flat list moves, and
    // stay when it does not: a `Places|Scotland|Skye` left beside a
    // list that no longer holds it is a contradiction, and the one
    // that Lightroom believes.
    let keywords_moved = !done[Prop::Subject.index()];

    // Everything else of ours goes, wherever in the packet it sits.
    let mine = |ns: Option<&str>, name: &str| match prop_of(ns, name) {
        Some(Prop::Orientation) => turn.is_some(),
        Some(p) if p.is_date() => when.is_some(),
        Some(_) => true,
        None => false,
    };
    for desc in &descs {
        for a in desc.attributes() {
            let ours = mine(a.namespace(), a.name())
                || (keywords_moved && is_hierarchical(a.namespace(), a.name()));
            if ours && !kept.contains(&a.range().start) {
                splices.push((back_over_space(xml, a.range()), String::new()));
            }
        }
        for child in desc.children().filter(|n| n.is_element()) {
            let tag = child.tag_name();
            let ours = mine(tag.namespace(), tag.name())
                || (keywords_moved && is_hierarchical(tag.namespace(), tag.name()));
            if ours && !kept.contains(&child.range().start) {
                splices.push((back_over_line(xml, child.range()), String::new()));
            }
        }
    }

    // What is left to write goes in as elements after the children
    // the description already has, with whatever namespace
    // declarations the file does not bind already.
    let range = target.range();
    let (tag_end, slash) = start_tag_end(xml, range.start)
        .ok_or_else(|| Error::Xmp("the rdf:Description has no start tag".into()))?;
    let indent = line_indent(xml, range.start);
    let inner = format!("{indent} ");
    let mut decls: Vec<(String, String)> = Vec::new();
    let mut body = String::new();
    for prop in Prop::ALL {
        if done[prop.index()] {
            continue;
        }
        let mut bind = |uri: &str, want: &str| bound(target, &mut decls, uri, want);
        if let Some(text) = element(prop, meta, turn, when, &mut bind, &inner) {
            body.push('\n');
            body.push_str(&inner);
            body.push_str(&text);
        }
    }
    let decls: String = decls
        .iter()
        .map(|(p, uri)| format!("\n{inner} xmlns:{p}=\"{}\"", escape(uri, true)))
        .collect();
    match slash {
        // `<rdf:Description .../>` has to be opened up first.
        Some(slash) if !decls.is_empty() || !body.is_empty() => splices.push((
            slash..tag_end + 1,
            format!("{decls}>{body}\n{indent}</{}>", qname(xml, range.start)),
        )),
        Some(_) => {}
        None => {
            if !decls.is_empty() {
                splices.push((tag_end..tag_end, decls));
            }
            if !body.is_empty() {
                // After the last child, so what is already in the
                // file keeps its order and a rewrite of a packet
                // this module wrote changes nothing.
                let at = xml[..range.end]
                    .rfind('<')
                    .map(|i| xml[..i].trim_end().len())
                    .unwrap_or(tag_end + 1)
                    .max(tag_end + 1);
                splices.push((at..at, body));
            }
        }
    }

    // Whatever this file ends its lines with, so a packet written on
    // Windows does not end up with both.
    let eol = newline(xml);
    if eol != "\n" {
        for (_, text) in splices.iter_mut() {
            *text = text.replace('\n', eol);
        }
    }
    Ok(apply(xml, splices))
}

/// A whole packet for a meta, with nothing else in it. Written
/// straight out rather than through [`write`]: there is nothing to
/// preserve and nothing to parse, and [`element`] is still the one
/// place a property is rendered. No dates: see [`fresh_dated`].
pub fn fresh(meta: &Meta, turn: Option<Turn>) -> String {
    fresh_dated(meta, turn, || None)
}

/// [`fresh`] knowing when the frame was taken, as [`write_dated`]
/// does: a shifted frame's packet carries the shifted time in the
/// three dates, and an unshifted one's carries none, since a new file
/// has no other tool's dates to keep.
pub fn fresh_dated(
    meta: &Meta,
    turn: Option<Turn>,
    taken: impl FnOnce() -> Option<String>,
) -> String {
    const INDENT: &str = "   ";
    let when = dates_for(meta, taken, false);
    let when = when.as_deref();
    let mut decls: Vec<(String, String)> = Vec::new();
    let mut body = String::new();
    for prop in Prop::ALL {
        let mut bind = |uri: &str, want: &str| {
            if !decls.iter().any(|(_, u)| u == uri) {
                decls.push((want.to_string(), uri.to_string()));
            }
            want.to_string()
        };
        if let Some(text) = element(prop, meta, turn, when, &mut bind, INDENT) {
            body.push('\n');
            body.push_str(INDENT);
            body.push_str(&text);
        }
    }
    // rdf is declared on the RDF element, so it is never one of
    // these; the rest go on the description that uses them.
    let decls: String = decls
        .iter()
        .filter(|(_, uri)| uri != RDF)
        .map(|(p, uri)| format!("\n    xmlns:{p}=\"{}\"", escape(uri, true)))
        .collect();
    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
         <x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"greycard\">\n\
         \x20<rdf:RDF xmlns:rdf=\"{RDF}\">\n\
         \x20 <rdf:Description rdf:about=\"\"{decls}>{body}\n\
         \x20 </rdf:Description>\n\
         \x20</rdf:RDF>\n\
         </x:xmpmeta>\n\
         <?xpacket end=\"w\"?>\n"
    )
}

/// Whether a description carries any property of this module's.
fn ours(desc: &roxmltree::Node<'_, '_>) -> bool {
    desc.attributes()
        .any(|a| prop_of(a.namespace(), a.name()).is_some())
        || desc.children().any(|n| {
            n.is_element() && prop_of(n.tag_name().namespace(), n.tag_name().name()).is_some()
        })
}

/// One property as an element. `bind` hands back the prefix to use
/// for a namespace and records a declaration when the caller has to
/// add one.
fn element(
    prop: Prop,
    meta: &Meta,
    turn: Option<Turn>,
    when: Option<&str>,
    bind: &mut impl FnMut(&str, &str) -> String,
    indent: &str,
) -> Option<String> {
    if prop.scalar() {
        let value = scalar_value(prop, meta, turn, when)?;
        let name = format!("{}:{}", bind(prop.ns(), prop.prefix()), prop.name());
        return Some(format!("<{name}>{}</{name}>", escape(&value, false)));
    }
    let (container, words): (&str, Vec<String>) = match prop {
        Prop::Subject if !meta.keywords.is_empty() => ("Bag", meta.keywords.clone()),
        Prop::Title if !meta.title.is_empty() => ("Alt", vec![meta.title.clone()]),
        Prop::Description if !meta.caption.is_empty() => ("Alt", vec![meta.caption.clone()]),
        _ => return None,
    };
    let name = format!("{}:{}", bind(prop.ns(), prop.prefix()), prop.name());
    let rdf = bind(RDF, "rdf");
    let lang = if container == "Alt" {
        " xml:lang=\"x-default\""
    } else {
        ""
    };
    let items: String = words
        .iter()
        .map(|w| {
            format!(
                "\n{indent}  <{rdf}:li{lang}>{}</{rdf}:li>",
                escape(w, false)
            )
        })
        .collect();
    Some(format!(
        "<{name}>\n{indent} <{rdf}:{container}>{items}\n{indent} </{rdf}:{container}>\n{indent}</{name}>"
    ))
}

/// The prefix the file binds `uri` to, or one this write will bind:
/// `want` when it is free, and `want` with a number when it is not.
fn bound(
    target: &roxmltree::Node<'_, '_>,
    decls: &mut Vec<(String, String)>,
    uri: &str,
    want: &str,
) -> String {
    if let Some(p) = target.lookup_prefix(uri).filter(|p| !p.is_empty()) {
        return p.to_string();
    }
    if let Some((p, _)) = decls.iter().find(|(_, u)| u == uri) {
        return p.clone();
    }
    let taken = |p: &str| {
        target.lookup_namespace_uri(Some(p)).is_some() || decls.iter().any(|(q, _)| q == p)
    };
    let mut prefix = want.to_string();
    for n in 1.. {
        if !taken(&prefix) {
            break;
        }
        prefix = format!("{want}{n}");
    }
    decls.push((prefix.clone(), uri.to_string()));
    prefix
}

/// Whether a property already in the file says what the meta says,
/// and so can be left exactly as it is. Only the three that are not
/// scalars need asking: a scalar's value is rewritten in place
/// whatever it was.
fn unchanged(prop: Prop, node: &roxmltree::Node<'_, '_>, meta: &Meta) -> bool {
    let mut theirs = Meta::default();
    match prop {
        Prop::Subject => {
            theirs.set_keywords(items(node));
            !meta.keywords.is_empty() && theirs.keywords == meta.keywords
        }
        Prop::Title => {
            theirs.set_title(default_text(node));
            !meta.title.is_empty() && theirs.title == meta.title
        }
        Prop::Description => {
            theirs.set_caption(default_text(node));
            !meta.caption.is_empty() && theirs.caption == meta.caption
        }
        _ => false,
    }
}

/// An element's name as the file spells it, prefix and all, read
/// from the source: what a closing tag has to repeat.
fn qname(xml: &str, start: usize) -> &str {
    let from = start + 1;
    let len = xml[from..]
        .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
        .unwrap_or(xml.len() - from);
    &xml[from..from + len]
}

/// What this file ends its lines with, by weight of numbers.
fn newline(xml: &str) -> &'static str {
    let crlf = xml.matches("\r\n").count();
    if crlf * 2 > xml.matches('\n').count() {
        "\r\n"
    } else {
        "\n"
    }
}

/// The `>` that ends an element's start tag, and where its `/` is
/// when it is self-closing. A `>` inside an attribute's value is
/// legal, so the quotes are followed.
fn start_tag_end(xml: &str, start: usize) -> Option<(usize, Option<usize>)> {
    let mut quote = None;
    for (i, c) in xml[start..].char_indices().map(|(i, c)| (start + i, c)) {
        match (quote, c) {
            (Some(q), _) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'') => quote = Some(c),
            (None, '>') => {
                let slash = xml[start..i]
                    .rfind(|c: char| !c.is_whitespace())
                    .map(|j| start + j)
                    .filter(|j| xml.as_bytes()[*j] == b'/');
                return Some((i, slash));
            }
            _ => {}
        }
    }
    None
}

/// A range grown backwards over the whitespace before it: how an
/// attribute is taken out without leaving a double space.
fn back_over_space(xml: &str, range: Range<usize>) -> Range<usize> {
    let start = xml[..range.start]
        .trim_end_matches([' ', '\t', '\n', '\r'])
        .len();
    start..range.end
}

/// A range grown backwards over its indentation and the newline
/// before that: how a child element is taken out with its line.
fn back_over_line(xml: &str, range: Range<usize>) -> Range<usize> {
    let mut start = xml[..range.start].trim_end_matches([' ', '\t']).len();
    if xml[..start].ends_with('\n') {
        start -= 1;
        if xml[..start].ends_with('\r') {
            start -= 1;
        }
    }
    start..range.end
}

/// The whitespace at the start of the line `at` falls on.
fn line_indent(xml: &str, at: usize) -> String {
    let from = xml[..at].rfind('\n').map_or(0, |i| i + 1);
    xml[from..at]
        .chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .collect()
}

/// The splices, applied from the back so the earlier offsets hold.
fn apply(xml: &str, mut splices: Vec<(Range<usize>, String)>) -> String {
    splices.sort_by_key(|(r, _)| std::cmp::Reverse(r.start));
    let mut out = xml.to_string();
    let mut last = xml.len() + 1;
    for (range, text) in splices {
        // By construction nothing overlaps; a packet strange enough
        // to make it happen loses the later splice rather than
        // panicking on a byte index.
        if range.end > last {
            continue;
        }
        last = range.start;
        out.replace_range(range, &text);
    }
    out
}

fn escape(text: &str, attribute: bool) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' if attribute => out.push_str("&quot;"),
            // A parser turns a carriage return written as itself into a
            // line feed, and in an attribute a line feed or a tab into a
            // space: as references they read back as they were.
            '\r' => out.push_str("&#13;"),
            '\n' if attribute => out.push_str("&#10;"),
            '\t' if attribute => out.push_str("&#9;"),
            _ => out.push(c),
        }
    }
    out
}

// -- the files beside a frame ----------------------------------------

/// The most of an XMP beside a frame read: one with many brush strokes
/// or masks runs to some megabytes, and this is read on every open of
/// a folder, from files anyone may have put there (§705).
pub const BESIDE_MOST: usize = 64 << 20;

/// The bytes of the XMP at `path`, the one place an XMP beside a frame
/// is read: no further than a byte past [`BESIDE_MOST`], and a larger
/// one is an error of kind `FileTooLarge`, whatever its size says, so
/// a caller treats it as it treats a file it cannot read.
pub fn bytes_of(path: &Path) -> std::io::Result<Vec<u8>> {
    crate::preset::bytes_at_most(path, BESIDE_MOST)?.ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::FileTooLarge,
            format!("larger than {} MB, not read", BESIDE_MOST >> 20),
        )
    })
}

/// Lightroom's and Bridge's name: `IMG.CR3` keeps its XMP in
/// `IMG.xmp`.
pub fn short_path(frame: &Path) -> PathBuf {
    frame.with_extension("xmp")
}

/// darktable's other name, and the one that cannot collide:
/// `IMG.CR3.xmp`.
pub fn long_path(frame: &Path) -> PathBuf {
    let mut name = frame
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".xmp");
    frame.with_file_name(name)
}

/// The two names that could be this frame's, and whether the short
/// one is its own. `IMG.CR3.xmp` is always this frame's; `IMG.xmp`
/// is only when no other picture in the folder answers to `IMG`
/// ([`stem_sharers`]), since a raw and a JPEG of one shot would
/// otherwise be handed one sidecar between them and each would write
/// over the other. Another program's sidecar or a note of the stem
/// (`IMG.on1`, `IMG.pp3`, `IMG.txt`) is no picture. What a frame
/// owns is what it reads and writes, and what it takes with it when
/// it moves.
///
/// One shared `IMG.xmp` is read without being owned: a culling
/// tool's beside a raw and its JPEGs ([`beside`], [`culled_for`]).
///
/// The folder is only read when the answer can matter: when the
/// short name is already there, or when a file is about to be made.
fn owned(frame: &Path, making: bool) -> (PathBuf, Option<PathBuf>) {
    let short = match short_of(frame, making) {
        Short::Ours(p) => Some(p),
        Short::Shared(..) | Short::Unasked | Short::Theirs => None,
    };
    (long_path(frame), short)
}

/// What the short name is to a frame.
enum Short {
    /// Not there, and nothing about to be made: the folder unread.
    Unasked,
    /// The frame's own: no other picture in the folder has its stem.
    Ours(PathBuf),
    /// Other pictures have the stem; they are named.
    Shared(PathBuf, Vec<PathBuf>),
    /// The frame is a raw that does not own its stem's short names
    /// (`greycard_core::decode::short_names`: an `.ORI`, always, or a
    /// raw beside another it cannot be told from): never read, never
    /// written, never taken along.
    Theirs,
}

fn short_of(frame: &Path, making: bool) -> Short {
    if greycard_core::decode::always_yields(frame) {
        return Short::Theirs;
    }
    let short = short_path(frame);
    if !making && !short.exists() {
        return Short::Unasked;
    }
    match stem_sharers(frame) {
        None => Short::Theirs,
        Some(others) if others.is_empty() => Short::Ours(short),
        Some(others) => Short::Shared(short, others),
    }
}

/// The names given that are there, the long one first.
fn there(long: PathBuf, short: Option<PathBuf>) -> Vec<PathBuf> {
    let mut all = Vec::new();
    if long.exists() {
        all.push(long);
    }
    if let Some(short) = short.filter(|p| p.exists()) {
        all.push(short);
    }
    all
}

/// The newer of the files given, the first of them on a tie: whichever
/// wrote last is the one with something to say.
fn newest(all: Vec<PathBuf>) -> Option<PathBuf> {
    let mut best: Option<(Option<std::time::SystemTime>, PathBuf)> = None;
    for p in all {
        let when = modified(&p);
        if best.as_ref().is_none_or(|(b, _)| when > *b) {
            best = Some((when, p));
        }
    }
    best.map(|(_, p)| p)
}

/// Every XMP beside `frame` that is this frame's and is there: one
/// name usually, both when a folder has been through both tools.
/// What a frame takes with it when it moves.
pub fn paths_of(frame: &Path) -> Vec<PathBuf> {
    let (long, short) = owned(frame, false);
    there(long, short)
}

/// The XMP beside `frame` that is this frame's, for reading and for
/// writing both, so the two cannot drift apart. When both names are
/// ours and both are there, the newer, the long name on a tie.
///
/// A culling tool's shared `IMG.xmp` is not among them; [`beside`]
/// finds it as well.
pub fn path_of(frame: &Path) -> Option<PathBuf> {
    newest(paths_of(frame))
}

/// What is beside a frame to read: its own XMP ([`path_of`]), and a
/// culling tool's `IMG.xmp` it shares with its JPEGs when there is one
/// ([`culled_for`]), read and parsed. One listing of the folder at
/// most, and only when the short name is there.
#[derive(Debug, Clone, Default)]
pub struct Beside {
    pub own: Option<PathBuf>,
    pub shared: Option<Shared>,
}

/// A culling tool's `IMG.xmp` shared by a raw and its JPEGs, as read.
#[derive(Debug, Clone)]
pub struct Shared {
    pub path: PathBuf,
    pub bytes: Vec<u8>,
    packet: Packet,
}

impl Shared {
    /// What the file says now, as its mark keeps it.
    pub fn culled(&self) -> Culled {
        let p = &self.packet;
        Culled {
            rating: p.has(Prop::Rating).then(|| {
                if p.has(Prop::Flag) && p.meta.flag == Flag::Reject {
                    -1
                } else {
                    p.meta.rating as i8
                }
            }),
            label: p.has(Prop::Label).then(|| p.meta.label.name().to_string()),
        }
    }
}

/// The stars a camera put in a JPEG's own XMP, rated on the back of
/// the body: none when the file is not a JPEG, carries no packet, or
/// its packet says nothing of a rating. A reject's -1 is no stars.
/// Never written back, and not part of the frame's meta: what the
/// frame was rated here, once rated, is the truth.
pub fn embedded_rating(frame: &Path) -> Option<u8> {
    let xml = greycard_core::exif::jpeg_xmp(frame).ok()??;
    let packet = read(&xml).ok()?;
    packet.has(Prop::Rating).then_some(packet.meta.rating)
}

/// What [`Beside`] says is beside `frame`.
pub fn beside(frame: &Path) -> Beside {
    let (short, shared) = match short_of(frame, false) {
        Short::Ours(p) => (Some(p), None),
        Short::Shared(p, others) => (None, culled_for(frame, p, &others)),
        Short::Unasked | Short::Theirs => (None, None),
    };
    Beside {
        own: newest(there(long_path(frame), short)),
        shared,
    }
}

/// The shared `short` beside `frame`, read, when it is read as the
/// frame's: the frame is a raw, every other file of its stem is a JPEG
/// (a raw and its camera's JPEGs, as the pairs have it), and the file
/// is a culling tool's ([`culled_only`]). Two raws of one stem share
/// nothing, since either could be the one the rating was for, and any
/// other picture of the stem (a TIFF, a `.PSD`, a clip) refuses too,
/// which costs a read and never a write.
fn culled_for(frame: &Path, short: PathBuf, others: &[PathBuf]) -> Option<Shared> {
    let jpeg = |p: &PathBuf| {
        p.extension()
            .and_then(|x| x.to_str())
            .is_some_and(|x| matches!(x.to_ascii_lowercase().as_str(), "jpg" | "jpeg"))
    };
    if !greycard_core::decode::is_raw_path(frame) || !others.iter().all(jpeg) {
        return None;
    }
    let bytes = bytes_of(&short).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let doc = roxmltree::Document::parse(&text).ok()?;
    let extension = frame.extension().and_then(|x| x.to_str()).unwrap_or("");
    if !culled_only(&doc, extension) {
        return None;
    }
    let packet = read_doc(&doc);
    drop(doc);
    Some(Shared {
        path: short,
        bytes,
        packet,
    })
}

/// The XMP namespace's media management, for the file's identity.
const XMP_MM: &str = "http://ns.adobe.com/xap/1.0/mm/";
/// Photo Mechanic's own, for its color class and tag.
const PHOTO_MECHANIC: &str = "http://ns.camerabits.com/photomechanic/1.0/";

/// Whether a packet is a culling tool's, as FastRawViewer and Photo
/// Mechanic write one: an `xmp:Rating` or an `xmp:Label`, and beside
/// them nothing but the tool's bookkeeping and the shot's facts, which
/// are `xmp:`'s `MetadataDate`, `ModifyDate`, `CreateDate`, and
/// `CreatorTool`, `xmpMM:`'s `DocumentID`, `InstanceID`, and
/// `OriginalDocumentID`, `tiff:Orientation` (a turn FastRawViewer
/// writes, which is not taken), and Photo Mechanic's `ColorClass`,
/// `Tagged`, `Prefs`, and `PMVersion`; `dc:format` unless it is
/// `image/jpeg`; and `photoshop:SidecarForExtension` when it names
/// `extension`, the raw's. Anything else (a `crs:` develop, a keyword,
/// a caption, a field of ours, or a file that names the JPEG) and it
/// is not: a file that says more than a rating could be about the
/// JPEG, and is nobody's to read.
fn culled_only(doc: &roxmltree::Document<'_>, extension: &str) -> bool {
    let mut says = false;
    for desc in descriptions(doc) {
        let attributes = desc
            .attributes()
            .filter(|a| a.namespace() != Some(RDF))
            .map(|a| (a.namespace(), a.name(), Some(a.value())));
        let children = desc
            .children()
            .filter(|n| n.is_element())
            .map(|n| (n.tag_name().namespace(), n.tag_name().name(), n.text()));
        for (ns, name, value) in attributes.chain(children) {
            match (ns, name) {
                (Some(XMP), "Rating" | "Label") => says = true,
                (Some(XMP), "MetadataDate" | "ModifyDate" | "CreateDate" | "CreatorTool")
                | (Some(XMP_MM), "DocumentID" | "InstanceID" | "OriginalDocumentID")
                | (Some(TIFF), "Orientation")
                | (Some(PHOTO_MECHANIC), "ColorClass" | "Tagged" | "Prefs" | "PMVersion") => {}
                // The one fact that says outright the file is the JPEG's.
                (Some(DC), "format")
                    if value.is_none_or(|v| !v.trim().eq_ignore_ascii_case("image/jpeg")) => {}
                (Some(PHOTOSHOP), "SidecarForExtension")
                    if value.is_some_and(|v| v.trim().eq_ignore_ascii_case(extension)) => {}
                _ => return false,
            }
        }
    }
    says
}

/// The XMP beside `frame` to write: the one that is there, so a
/// darktable folder keeps darktable's naming, and otherwise the name
/// [`owned`] says is this frame's. Never a culling tool's `IMG.xmp`
/// shared with a JPEG: the raw and the JPEG would write over each
/// other in it.
///
/// None when `create` is false and there is nothing there: a frame
/// with no meta to say never has an XMP made for it.
pub fn write_path(frame: &Path, create: bool) -> Option<PathBuf> {
    if let Some(there) = path_of(frame) {
        return Some(there);
    }
    if !create {
        return None;
    }
    let (long, short) = owned(frame, true);
    Some(short.unwrap_or(long))
}

/// The extensions of the pictures and clips greycard does not list as
/// frames whose own program may keep its XMP under the short name, as
/// Lightroom and Bridge keep a raw's: raws of kinds the decoder does not
/// take, the layered and newer still formats, and the clips a camera or a
/// phone saves beside a still of one name (a Live Photo's `.MOV`). Beside
/// one of them the short name may be that file's, so it is never a
/// frame's alone. A kind missing here costs that: `IMG.xmp` read and
/// written as the frame's when it is the other file's. A kind that is
/// also a frame's is answered as one, and its entry here is idle.
const OTHER_PICTURES: &[&str] = &[
    // Raws.
    "3fr", "ari", "arq", "bay", "braw", "cap", "crw", "cs1", "dcr", "dcs", "drf", "eip", "erf",
    "fff", "gpr", "iiq", "k25", "kdc", "mdc", "mef", "mos", "mrw", "nrw", "obm", "ptx", "pxn",
    "r3d", "raw", "rwl", "rwz", "sr2", "srf", "srw", "x3f", // Stills.
    "psd", "psb", "heic", "heif", "hif", "avif", "jxl", "webp", "gif", "bmp", "jp2", "j2k", "jpe",
    "exr", "hdr", "mpo", // Clips.
    "mov", "mp4", "m4v", "avi", "mts", "m2ts", "mxf", "mpg", "mpeg", "3gp", "3g2", "wmv", "mkv",
    "webm", "crm", "insv", "insp",
];

/// Whether a file beside a frame, of its stem, shares the stem's short
/// XMP with it: a frame (`greycard_core::decode::is_frame_path`, the
/// library's own test of what it lists) or one of [`OTHER_PICTURES`].
/// Anything else is no picture: another program's sidecar (an `.on1`, a
/// `.pp3`, a `.dop`), a note, a camera's `.THM` or `.WAV`, a file with
/// no extension.
pub fn shares_short_xmp(entry: &Path) -> bool {
    greycard_core::decode::is_frame_path(entry)
        || entry
            .extension()
            .and_then(|x| x.to_str())
            .is_some_and(|x| OTHER_PICTURES.contains(&x.to_ascii_lowercase().as_str()))
}

/// The other pictures in the folder with this frame's stem, compared
/// without case as the pairs compare them ([`shares_short_xmp`]): the
/// raw-plus-JPEG pair, a raw and its edit in another kind, and nothing
/// that is not a picture, so a sidecar of ours or another program's
/// leaves the short name the frame's. None
/// for a raw that does not own its stem's short names among what is
/// there (`greycard_core::decode::owns_short_names`: an `.ORF` gone
/// from beside its `.ORI`; a `.RAF` beside its `.DNG`; an `.ORI` is
/// answered by [`short_of`] before any listing).
/// When the raw owns them beside other raws (an `.ORF` beside its
/// `.ORI`), those share nothing. Names only, so the folder is read and
/// nothing in it is stat'ed: one pass, one folded stem an entry, and
/// the rule asked of the stem's few names.
fn stem_sharers(frame: &Path) -> Option<Vec<PathBuf>> {
    let raw = greycard_core::decode::is_raw_path(frame);
    let (Some(dir), Some(stem), Some(name)) =
        (frame.parent(), frame.file_stem(), frame.file_name())
    else {
        return Some(Vec::new());
    };
    let stem = stem.to_string_lossy().to_lowercase();
    // The stem's pictures, the frame's own name among them.
    let mut same: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| PathBuf::from(e.file_name()))
        .filter(|entry| {
            (entry.as_os_str() == name || shares_short_xmp(entry))
                && entry
                    .file_stem()
                    .is_some_and(|s| s.to_string_lossy().to_lowercase() == stem)
        })
        .collect();
    if raw && !greycard_core::decode::owns_short_names(frame, &same) {
        return None;
    }
    same.retain(|entry| {
        entry.as_os_str() != name && !(raw && greycard_core::decode::is_raw_path(entry))
    });
    Some(same)
}

fn modified(path: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

// -- what was taken from an XMP, and when ----------------------------

/// What an adoption took from a packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Adoption {
    /// The meta moved.
    pub meta: bool,
    /// The quarter turns clockwise `tiff:Orientation` asked for on
    /// top of what the sidecar already had, when it asked for any and
    /// the frame was turned.
    pub turned: Option<i32>,
    /// `tiff:Orientation` asked for a turn and nothing could measure the
    /// frame (the sidecar's shape, its file's header), so it was not
    /// turned ([`greycard_edit::Sidecar::turn_by`]), and is owed
    /// ([`greycard_edit::Sidecar::turn_owed`]).
    pub unmeasured: bool,
}

impl Adoption {
    /// Whether anything at all moved.
    pub fn moved(self) -> bool {
        self.meta || self.turned.is_some()
    }
}

/// Take what the XMP beside `frame` says, if it has anything new to
/// say, into `sidecar`'s meta and its turn; what it took.
///
/// The XMP is read when it differs from what was last adopted, and
/// only the fields it carries are taken: a tool that adds a lens
/// name to the sidecar has not thereby cleared the keywords.
///
/// Nothing is written here. The meta and the mark ride on the
/// sidecar in memory and reach the disk with the frame's next real
/// save, so opening somebody's five-hundred-frame Lightroom folder
/// deposits nothing in it.
///
/// A packet that will not parse is passed over with a warning, and
/// is not marked, so the complaint comes back if it is never fixed.
/// The XMP is what a malformed file costs, never the `.gcd`.
///
/// A turn the packet says, or one owed, is made by the frame's shape:
/// the sidecar's, or failing it the frame's header's
/// ([`crate::on_disk::frame_shape`]), read only for a frame with work
/// placed on it (§724).
pub fn adopt(
    frame: &Path,
    sidecar: &mut greycard_edit::Sidecar,
    camera: impl FnOnce() -> Option<Orientation>,
) -> Adoption {
    let shape = |turn| crate::on_disk::frame_shape(frame, turn);
    adopt_said(frame, sidecar, camera, shape, true)
}

/// [`adopt`], with `say` whether an XMP that will not read or parse is
/// said in the log: not for a reader that only looks ahead
/// (`on_disk::peek_sidecar`), whose frame's own read says it. The
/// frame's shape is said by `shape`, the reader's (see
/// `on_disk::FrameShape`).
pub fn adopt_said(
    frame: &Path,
    sidecar: &mut greycard_edit::Sidecar,
    camera: impl FnOnce() -> Option<Orientation>,
    shape: impl FnMut(u8) -> Option<f32>,
    say: bool,
) -> Adoption {
    adopt_beside_said(&beside(frame), sidecar, camera, shape, say)
}

/// [`adopt`] from what [`beside`] found, for a caller that has it.
///
/// The frame's own XMP first, then a culling tool's shared `IMG.xmp`,
/// each against its own mark ([`greycard_edit::Sidecar::xmp`] and
/// [`greycard_edit::Sidecar::xmp_shared`]), so their clocks are never
/// compared: the shared file's rating, and its label, are each taken
/// only when the file says something else for it than when last
/// taken, whatever its time and whatever else in it changed, and a
/// rating given here stands until the culling tool changes its own.
/// A field the file drops is a field cleared. Its turn, when it has
/// one, is not taken. A shared file that is gone leaves its mark, so
/// one that comes back unchanged (a raw moved away and back) is not
/// taken again.
///
/// With no mark (a `.gcd` from before the mark, one an older build
/// wrote over, or none at all beside our own XMP) a field is taken
/// only where the frame's is still empty, and every field is marked,
/// so a rating given here is never put back by a file it never met.
pub fn adopt_beside(
    found: &Beside,
    sidecar: &mut greycard_edit::Sidecar,
    camera: impl FnOnce() -> Option<Orientation>,
    shape: impl FnMut(u8) -> Option<f32>,
) -> Adoption {
    adopt_beside_said(found, sidecar, camera, shape, true)
}

/// [`adopt_beside`], with `say` as [`adopt_said`] has it.
fn adopt_beside_said(
    found: &Beside,
    sidecar: &mut greycard_edit::Sidecar,
    camera: impl FnOnce() -> Option<Orientation>,
    shape: impl FnMut(u8) -> Option<f32>,
    say: bool,
) -> Adoption {
    let mut took = adopt_own(found.own.as_deref(), sidecar, camera, shape, say);
    if let Some(shared) = &found.shared {
        let now = shared.culled();
        let was = sidecar.xmp_shared.take();
        let meta = taken_over(&sidecar.meta, &shared.packet, &now, was.as_ref());
        sidecar.xmp_shared = Some(now);
        if meta != sidecar.meta {
            sidecar.meta = meta;
            took.meta = true;
        }
    }
    took
}

/// `meta` with what a culling tool's packet `said` taken over it, by
/// [`adopt_beside`]'s rule: `now` is the packet's fields, `was` the
/// mark of what was last taken, none when nothing was.
fn taken_over(meta: &Meta, said: &Packet, now: &Culled, was: Option<&Culled>) -> Meta {
    let mut out = meta.clone();
    let (rating, label) = match was {
        Some(was) => (
            (now.rating != was.rating).then_some(was.rating),
            now.label != was.label,
        ),
        None => (
            (now.rating.is_some() && meta.rating == 0 && meta.flag != Flag::Reject).then_some(None),
            now.label.is_some() && meta.label == Label::None,
        ),
    };
    // `rating` is Some(what the mark said) when the rating moves.
    if let Some(before) = rating {
        let unrejected = before == Some(-1) && out.flag == Flag::Reject;
        match now.rating {
            Some(-1) => {
                out.rating = 0;
                out.flag = Flag::Reject;
            }
            Some(_) => {
                out.rating = said.meta.rating;
                if unrejected {
                    out.flag = Flag::None;
                }
            }
            None => {
                out.rating = 0;
                if unrejected {
                    out.flag = Flag::None;
                }
            }
        }
    }
    if label {
        out.label = if now.label.is_some() {
            said.meta.label
        } else {
            Label::None
        };
    }
    out
}

fn adopt_own(
    path: Option<&Path>,
    sidecar: &mut greycard_edit::Sidecar,
    camera: impl FnOnce() -> Option<Orientation>,
    mut shape: impl FnMut(u8) -> Option<f32>,
    say: bool,
) -> Adoption {
    let mut took = Adoption::default();
    // A turn an earlier packet asked for that nothing could measure the
    // frame to make (§724): made now if it can be, whatever the packet
    // says since, or the file is gone.
    if let Some(by) = sidecar.make_owed_turn(&mut shape)
        && by != 0
    {
        took.turned = Some(by);
    }
    let Some(path) = path else {
        // Nothing there to have a mark about.
        sidecar.xmp = None;
        return took;
    };
    let bytes = match bytes_of(path) {
        Ok(b) => b,
        Err(e) => {
            crate::on_disk::said(
                say,
                module_path!(),
                log::Level::Warn,
                format!("{}: {e}", path.display()),
            );
            return took;
        }
    };
    let mark = Adopted::of(path, &bytes);
    if sidecar.xmp.as_ref() == Some(&mark) {
        return took;
    }
    let packet = match read(&String::from_utf8_lossy(&bytes)) {
        Ok(p) => p,
        Err(e) => {
            crate::on_disk::said(
                say,
                module_path!(),
                log::Level::Warn,
                format!("{}: {e}; the sidecar's meta stands", path.display()),
            );
            return took;
        }
    };
    // The orientation is the one field here that is not the meta's:
    // the camera's tag is wanted to take the turn back out of it, and
    // it is only asked for when the packet said something about the
    // orientation at all, so a folder of XMPs without one costs
    // nothing to open.
    if packet.has(Prop::Orientation)
        && let Some(turn) = camera().and_then(|c| packet.turn_over(c))
    {
        let by = i32::from(turn) - i32::from(sidecar.turn);
        // The turn alone (§724): every state is shown under it from
        // the turn it was placed under, by the frame's shape, which the
        // sidecar knows or `shape` says. A frame nothing can
        // measure is not turned yet: the turn is owed, apart from the
        // mark, and made at a read that can measure it.
        if by == 0 {
            sidecar.turn_owed = None;
        } else if sidecar.turn_by_asking(by, &mut shape).is_some() {
            sidecar.turn_owed = None;
            took.turned = Some(took.turned.unwrap_or(0) + by);
        } else {
            sidecar.turn_owed = Some(turn % 4);
            took.unmeasured = true;
            crate::on_disk::said(
                say,
                module_path!(),
                log::Level::Warn,
                format!(
                    "{}: says the frame is turned, and nothing can measure the frame; \
                     not turned yet",
                    path.display()
                ),
            );
        }
    }
    sidecar.xmp = Some(mark);
    let merged = packet.over(&sidecar.meta);
    if merged != sidecar.meta {
        sidecar.meta = merged;
        took.meta = true;
    }
    took
}

/// Put `meta` into the XMP beside `frame`, making one if there is
/// something to say and none is there; the mark for what is now on
/// disk, or None when there was nothing to write and no file.
///
/// A file whose bytes would not change is left alone, mark and all,
/// so taking a snapshot or renaming a preset does not bump every
/// XMP's modification time.
///
/// The capture time's dates are left as the file has them: see
/// [`save_dated`].
pub fn save(frame: &Path, meta: &Meta, turn: Option<Turn>) -> Result<Option<Adopted>> {
    save_dated(frame, meta, turn, || None)
}

/// [`save`] knowing when the frame was taken (`taken` gives the
/// camera's own time, asked only when the dates are to move), so the
/// three dates carry a shift: see [`write_dated`].
pub fn save_dated(
    frame: &Path,
    meta: &Meta,
    turn: Option<Turn>,
    taken: impl FnOnce() -> Option<String>,
) -> Result<Option<Adopted>> {
    let Some(staged) = stage_dated(frame, meta, turn, taken)? else {
        return Ok(None);
    };
    Ok(Some(staged.commit()?))
}

/// The first half of [`save_dated`]: the XMP read, the new one written
/// and synced under a temporary name beside it, and nothing renamed.
/// None when there is nothing to write and no file.
pub fn stage_dated(
    frame: &Path,
    meta: &Meta,
    turn: Option<Turn>,
    taken: impl FnOnce() -> Option<String>,
) -> Result<Option<Staged>> {
    let says_something = !meta.is_empty() || turn.is_some_and(|t| t.quarters != 0);
    let Some(path) = write_path(frame, says_something) else {
        return Ok(None);
    };
    let existing = match std::fs::read(&path) {
        Ok(b) => Some(b),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    let text = match &existing {
        Some(bytes) => write_dated(&String::from_utf8_lossy(bytes), meta, turn, taken)?,
        None => fresh_dated(meta, turn, taken),
    };
    let mark = Adopted::of(&path, text.as_bytes());
    if existing.as_deref() == Some(text.as_bytes()) {
        return Ok(Some(Staged { file: None, mark }));
    }
    // On the disk before it takes the old one's name: a crash before
    // the filesystem flushes could keep the rename and lose the data,
    // and Lightroom's sidecar would be left empty.
    let file = greycard_edit::Staged::write(&path, text.as_bytes())?;
    Ok(Some(Staged {
        file: Some(file),
        mark,
    }))
}

/// An XMP written and synced beside the frame and not yet renamed into
/// place ([`stage_dated`]), with the mark for what it holds; no file
/// when the one there already holds it.
#[derive(Debug)]
pub struct Staged {
    file: Option<greycard_edit::Staged>,
    mark: Adopted,
}

impl Staged {
    /// The mark for what the XMP will hold once it is renamed.
    pub fn mark(&self) -> &Adopted {
        &self.mark
    }

    /// Rename it into place; the mark for what is now on disk.
    pub fn commit(self) -> std::io::Result<Adopted> {
        if let Some(file) = self.file {
            file.commit()?;
        }
        Ok(self.mark)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> Meta {
        let mut meta = Meta {
            rating: 4,
            flag: Flag::Pick,
            label: Label::Purple,
            title: "Low tide".into(),
            caption: "Third of the morning's set, & the best.".into(),
            ..Meta::default()
        };
        meta.set_keywords(vec!["Sea".into(), "Places/Scotland/Skye".into()]);
        meta
    }

    fn meta_of(xml: &str) -> Meta {
        read(xml).unwrap().meta
    }

    /// Found by fuzzing: a carriage return read from a reference was
    /// written as itself, which a parser reads as a line feed, so a
    /// keyword or a caption with one read back changed.
    #[test]
    fn fuzz_a_carriage_return_reads_back_as_written() {
        let xml = r#"<x:xmpmeta xmlns:x=""><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:subject><rdf:Seq><rdf:li>{&#13;/</rdf:li></rdf:Seq></dc:subject><dc:description><rdf:Alt><rdf:li xml:lang="x-default">one&#13;&#10;two</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>"#;
        let meta = meta_of(xml);
        assert_eq!(meta.keywords, ["{\r/"]);
        assert_eq!(meta.caption, "one\r\ntwo");
        let fresh = fresh(&meta, None);
        assert_eq!(meta_of(&fresh), meta, "{fresh}");
        let written = write(xml, &meta, None).unwrap();
        assert_eq!(meta_of(&written), meta, "{written}");
        assert_eq!(escape("a\tb\nc\rd", true), "a&#9;b&#10;c&#13;d");
    }

    /// Found by fuzzing: a description nested in a property's value
    /// was taken for a top-level one, so a caption with another inside
    /// it was read, written over twice with the outer write dropped,
    /// and read back empty. Only the descriptions inside no other
    /// description are read and written.
    #[test]
    fn fuzz_a_description_inside_a_property_is_not_the_frames() {
        let xml = r#"<x:xmpmeta xmlns:x=""><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description t="" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description>n<x:xmpmeta l=""><rdf:RDF m=""><rdf:Description><dc:description><rdf:Description c=""></rdf:Description></dc:description></rdf:Description></rdf:RDF></x:xmpmeta></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>"#;
        let meta = meta_of(xml);
        assert_eq!(meta.caption, "n");
        let written = write(xml, &meta, None).unwrap();
        assert_eq!(meta_of(&written), meta, "{written}");
    }

    #[test]
    fn every_field_round_trips_through_a_packet() {
        let meta = full();
        let xml = fresh(&meta, None);
        assert_eq!(meta_of(&xml), meta);
        // The properties are the ones the other tools look for.
        assert!(xml.contains("<xmp:Rating>4</xmp:Rating>"), "{xml}");
        assert!(xml.contains("<xmp:Label>Purple</xmp:Label>"), "{xml}");
        assert!(xml.contains("<greycard:Flag>pick</greycard:Flag>"), "{xml}");
        assert!(xml.contains("<rdf:li>Sea</rdf:li>"), "{xml}");
        assert!(xml.contains("<dc:title>"), "{xml}");
        assert!(
            xml.contains("<rdf:li xml:lang=\"x-default\">Low tide</rdf:li>"),
            "{xml}"
        );
        assert!(xml.contains("&amp; the best."), "{xml}");
        // And a second write over the first changes nothing.
        assert_eq!(write(&xml, &meta, None).unwrap(), xml);
    }

    #[test]
    fn a_packet_is_only_the_fields_the_meta_has() {
        let xml = fresh(
            &Meta {
                rating: 2,
                ..Meta::default()
            },
            None,
        );
        assert!(xml.contains("<xmp:Rating>2</xmp:Rating>"), "{xml}");
        assert!(!xml.contains("Label"), "{xml}");
        assert!(!xml.contains("subject"), "{xml}");
        assert!(!xml.contains("Flag"), "{xml}");
        assert_eq!(meta_of(&xml).rating, 2);
    }

    fn shifted_by(seconds: i64) -> Meta {
        Meta {
            rating: 3,
            time_shift: seconds,
            ..Meta::default()
        }
    }

    const TAKEN: &str = "2026-09-01 10:20:30";

    fn taken() -> Option<String> {
        Some(TAKEN.into())
    }

    #[test]
    fn a_shift_writes_the_corrected_time_and_reads_back_as_itself() {
        let meta = shifted_by(300);
        let xml = fresh_dated(&meta, None, taken);
        for line in [
            "<greycard:TimeShift>300</greycard:TimeShift>",
            "<exif:DateTimeOriginal>2026-09-01T10:25:30</exif:DateTimeOriginal>",
            "<xmp:CreateDate>2026-09-01T10:25:30</xmp:CreateDate>",
            "<photoshop:DateCreated>2026-09-01T10:25:30</photoshop:DateCreated>",
        ] {
            assert!(xml.contains(line), "{line}\n{xml}");
        }
        assert!(xml.contains(&format!(r#"xmlns:exif="{EXIF}""#)), "{xml}");
        // Read back, the shift is the one written: not the dates taken
        // against the camera's time, and not added to the frame's own.
        let packet = read(&xml).unwrap();
        assert_eq!(packet.meta, meta);
        assert_eq!(packet.over(&meta).time_shift, 300);
        assert_eq!(packet.over(&Meta::default()).time_shift, 300);
        // A second write over the first changes nothing.
        assert_eq!(write_dated(&xml, &meta, None, taken).unwrap(), xml);
        // A further minute moves all three, and the shift with them.
        let more = write_dated(&xml, &shifted_by(360), None, taken).unwrap();
        assert!(more.contains("<xmp:CreateDate>2026-09-01T10:26:30</xmp:CreateDate>"));
        assert_eq!(meta_of(&more).time_shift, 360);

        // Taken off: the camera's time back in the dates, the shift gone.
        let cleared = write_dated(&more, &shifted_by(0), None, taken).unwrap();
        assert!(!cleared.contains("TimeShift"), "{cleared}");
        assert!(
            cleared.contains("<exif:DateTimeOriginal>2026-09-01T10:20:30</exif:DateTimeOriginal>"),
            "{cleared}"
        );
        assert_eq!(meta_of(&cleared).time_shift, 0);
        // And from then on they are dates like any other tool's.
        assert_eq!(
            write_dated(&cleared, &shifted_by(0), None, taken).unwrap(),
            cleared
        );

        // An unshifted frame's new packet says nothing about the time.
        let plain = fresh_dated(&shifted_by(0), None, taken);
        assert!(
            !plain.contains("Date") && !plain.contains("TimeShift"),
            "{plain}"
        );
        // A caller that does not know the camera's time writes the
        // shift and leaves the dates as the file has them.
        let blind = write(&xml, &shifted_by(-60), None).unwrap();
        assert!(blind.contains("<greycard:TimeShift>-60</greycard:TimeShift>"));
        assert!(blind.contains("<xmp:CreateDate>2026-09-01T10:25:30</xmp:CreateDate>"));
        assert!(!fresh(&meta, None).contains("Date"));
    }

    #[test]
    fn another_tools_dates_stand_until_the_frame_is_shifted() {
        let xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:exif="http://ns.adobe.com/exif/1.0/"
    xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"
   xmp:Rating="2"
   xmp:CreateDate="2026-09-01T10:20:30.45+01:00"
   photoshop:DateCreated="2026-09-01T10:20:30.45+01:00">
   <exif:DateTimeOriginal>2026-09-01T10:20:30.45+01:00</exif:DateTimeOriginal>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"#;
        // A star pressed on an unshifted frame is one character, the
        // dates and their fraction and zone untouched, and the camera's
        // time is not even asked for.
        let rated = write_dated(xml, &shifted_by(0), None, || panic!("not asked")).unwrap();
        assert_eq!(rated, xml.replace(r#"xmp:Rating="2""#, r#"xmp:Rating="3""#));
        // Shifted, each date moves where it sits, in the form it has,
        // keeping what it said past the seconds.
        let moved = write_dated(xml, &shifted_by(300), None, taken).unwrap();
        assert!(
            moved.contains(r#"xmp:CreateDate="2026-09-01T10:25:30.45+01:00""#),
            "{moved}"
        );
        assert!(
            moved.contains(r#"photoshop:DateCreated="2026-09-01T10:25:30.45+01:00""#),
            "{moved}"
        );
        assert!(
            moved.contains(
                "<exif:DateTimeOriginal>2026-09-01T10:25:30.45+01:00</exif:DateTimeOriginal>"
            ),
            "{moved}"
        );
        assert_eq!(moved.matches("DateTimeOriginal>").count(), 2, "{moved}");
        assert_eq!(meta_of(&moved).time_shift, 300);
    }

    /// The whole composition table: every camera tag against every
    /// turn, out to `tiff:Orientation` and back again.
    #[test]
    fn the_orientation_composes_the_camera_tag_with_the_turn_both_ways() {
        for code in 1..=8u16 {
            let camera = Orientation::from_exif(code).unwrap();
            for quarters in 0..4u8 {
                let turn = Turn::new(camera, quarters);
                let xml = fresh(&Meta::default(), Some(turn));
                let shown = camera.turned(i32::from(quarters));
                assert!(
                    xml.contains(&format!(
                        "<tiff:Orientation>{}</tiff:Orientation>",
                        shown.to_exif()
                    )),
                    "{code} + {quarters}: {xml}"
                );
                // And back: the packet read against the same camera
                // tag gives the turn that was put in.
                let packet = read(&xml).unwrap();
                assert_eq!(
                    packet.turn_over(camera),
                    Some(quarters),
                    "{code} + {quarters}"
                );
                // A turn is the four quarters and nothing else: read
                // against a tag on the other side of the mirror, the
                // packet says nothing rather than something wrong.
                let mirrored = Orientation::from_exif(if code <= 4 { 5 } else { 1 }).unwrap();
                let crossed = mirrored.turns_from(camera).is_none();
                assert_eq!(
                    packet.turn_over(mirrored).is_none(),
                    crossed,
                    "{code} + {quarters}"
                );
            }
        }
    }

    #[test]
    fn a_caller_with_no_camera_tag_neither_writes_nor_believes_the_orientation() {
        // Nothing to say: the property is not written.
        let xml = fresh(&full(), None);
        assert!(!xml.contains("Orientation"), "{xml}");
        // And one already in the file is left exactly where it is,
        // rather than being taken for ours and removed.
        let theirs = fresh(&Meta::default(), Some(Turn::new(Orientation::Rotate90, 0)));
        let out = write(&theirs, &full(), None).unwrap();
        assert!(
            out.contains("<tiff:Orientation>6</tiff:Orientation>"),
            "{out}"
        );
        // The property itself is still read, whatever the writing
        // end could say about it; it is `turn_over` that wants a tag
        // to measure it against, and `adopt` that asks for one.
        assert_eq!(
            read(&theirs).unwrap().turn_over(Orientation::Normal),
            Some(1)
        );
    }

    #[test]
    fn an_orientation_that_is_not_a_tag_is_not_an_orientation_that_was_said() {
        for value in ["0", "9", "left", "", "6.5"] {
            let xml = fresh(&Meta::default(), None).replace(
                "<rdf:Description rdf:about=\"\"",
                &format!(
                    "<rdf:Description rdf:about=\"\" xmlns:tiff=\"{TIFF}\" tiff:Orientation=\"{value}\""
                ),
            );
            assert_eq!(
                read(&xml).unwrap().turn_over(Orientation::Normal),
                None,
                "{value}"
            );
        }
    }

    /// An XMP's turn changes the sidecar's turn and no state (§724),
    /// its masks shown turned with the frame by the shape the sidecar
    /// knows; with no shape known and a frame whose file will not say
    /// one, the frame is not turned at all, and the caller is told.
    #[test]
    fn an_xmp_turn_writes_no_state_and_is_made_by_the_frame_s_shape() {
        use greycard_edit::mask::{Component, Mask, Shape, Turned};
        let dir = std::env::temp_dir().join(format!("greycard-xmp-placed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let frame = dir.join("IMG_7001.CR3");
        std::fs::write(&frame, b"raw").unwrap();
        std::fs::write(
            long_path(&frame),
            fresh(&Meta::default(), Some(Turn::new(Orientation::Rotate90, 0))),
        )
        .unwrap();
        let mut placed = greycard_edit::Edit::default();
        placed.geometry.crop = Some(greycard_edit::geometry::Crop::of([0.1, 0.2, 0.5, 0.6]));
        placed.adjustments.push(greycard_edit::Adjustment {
            id: 1,
            mask: Mask {
                components: vec![Component {
                    shape: Shape::Radial {
                        center: [0.3, 0.4],
                        radius: [0.1, 0.05],
                        angle: 10.0,
                        feather: 0.5,
                    },
                    ..Component::default()
                }],
                ..Mask::default()
            },
            ..Default::default()
        });
        // The frame's file says nothing of its shape, and nothing else
        // has: not turned.
        let mut unknown = greycard_edit::Sidecar::default();
        unknown.record(placed.clone());
        let before = unknown.clone();
        let took = adopt(&frame, &mut unknown, || Some(Orientation::Normal));
        assert_eq!(took.turned, None);
        assert!(took.unmeasured);
        assert_eq!(unknown.turn, 0);
        assert_eq!(unknown.line, before.line);
        // Owed, the packet marked as taken: once the frame can be
        // measured, the next read turns it, and the one after has
        // nothing new.
        assert_eq!(unknown.turn_owed, Some(1));
        assert!(unknown.xmp.is_some());
        unknown.frame_known(1.5);
        let took = adopt(&frame, &mut unknown, || Some(Orientation::Normal));
        assert_eq!(took.turned, Some(1));
        assert!(!took.unmeasured);
        assert_eq!(unknown.turn, 1);
        assert_eq!(unknown.turn_owed, None);
        let took = adopt(&frame, &mut unknown, || Some(Orientation::Normal));
        assert!(!took.moved());
        // Known: turned, the state as written where it was.
        let mut sidecar = greycard_edit::Sidecar::default();
        sidecar.record(placed.clone());
        sidecar.frame_known(1.5);
        let took = adopt(&frame, &mut sidecar, || Some(Orientation::Normal));
        assert_eq!(took.turned, Some(1));
        assert!(!took.unmeasured);
        assert_eq!(sidecar.turn, 1);
        assert_eq!(*sidecar.current_written(), placed);
        let mut turned = placed.clone();
        turned.turn(1, Some(Turned::new(1, 1.5)));
        assert_eq!(*sidecar.current(), turned);
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// An XMP turn nothing can measure is owed apart from the packet's
    /// mark: the packet's meta is taken once, so a rating changed here
    /// afterwards stands at every read, and the turn is made at the
    /// first read that can measure the frame, even after this build has
    /// written the packet again with the sidecar's own turn.
    #[test]
    fn an_unmeasured_xmp_turn_is_owed_and_the_meta_is_taken_once() {
        use greycard_edit::mask::{Component, Mask, Shape};
        let dir = std::env::temp_dir().join(format!("greycard-xmp-owed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let frame = dir.join("IMG_7002.CR3");
        std::fs::write(&frame, b"raw").unwrap();
        let said = Meta {
            rating: 3,
            ..Meta::default()
        };
        std::fs::write(
            long_path(&frame),
            fresh(&said, Some(Turn::new(Orientation::Rotate90, 0))),
        )
        .unwrap();
        let mut placed = greycard_edit::Edit::default();
        placed.adjustments.push(greycard_edit::Adjustment {
            id: 1,
            mask: Mask {
                components: vec![Component {
                    shape: Shape::Subject {},
                    ..Component::default()
                }],
                ..Mask::default()
            },
            ..Default::default()
        });
        let mut s = greycard_edit::Sidecar::default();
        s.record(placed);
        let took = adopt(&frame, &mut s, || Some(Orientation::Normal));
        assert!(took.unmeasured);
        assert_eq!((s.turn, s.turn_owed), (0, Some(1)));
        assert_eq!(s.meta.rating, 3);
        assert!(s.xmp.is_some(), "the packet's meta taken");
        // A rating changed here stands at the next read.
        s.meta.rating = 5;
        let took = adopt(&frame, &mut s, || Some(Orientation::Normal));
        assert!(!took.moved());
        assert_eq!((s.meta.rating, s.turn_owed), (5, Some(1)));
        // This build writes the packet with the turn the sidecar says
        // for it: the owed one, so the other program's rotation stays in
        // the packet. The turn is owed still, through the sidecar's file.
        s.xmp = save(
            &frame,
            &s.meta,
            Some(Turn::new(Orientation::Normal, s.xmp_turn())),
        )
        .unwrap();
        let packet = read(&std::fs::read_to_string(long_path(&frame)).unwrap()).unwrap();
        assert_eq!(packet.turn_over(Orientation::Normal), Some(1));
        let mut back =
            greycard_edit::Sidecar::from_json(&s.to_json(), &greycard_edit::Edit::default())
                .unwrap();
        assert_eq!(back.turn_owed, Some(1));
        let mut by_hand = back.clone();
        // Measured: the next read makes it.
        back.frame_known(1.5);
        let took = adopt(&frame, &mut back, || Some(Orientation::Normal));
        assert_eq!(took.turned, Some(1));
        assert_eq!((back.turn, back.turn_owed), (1, None));
        assert_eq!(back.meta.rating, 5);
        // Turned by hand to 3 instead: the next read leaves it there.
        by_hand.frame_known(1.5);
        assert!(by_hand.turn_by(3, None).is_some());
        let took = adopt(&frame, &mut by_hand, || Some(Orientation::Normal));
        assert_eq!(took.turned, None);
        assert_eq!((by_hand.turn, by_hand.turn_owed), (3, None));
        greycard_core::testing::remove_dir_retry(&dir);
    }

    #[test]
    fn an_xmp_turn_is_adopted_against_the_frames_own_tag() {
        let dir = std::env::temp_dir().join(format!("greycard-xmp-turn-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let frame = dir.join("IMG_7000.CR3");
        std::fs::write(&frame, b"raw").unwrap();
        // Somebody else's packet: the frame shows at 8 where the
        // camera said 6, which is a half turn.
        std::fs::write(
            long_path(&frame),
            fresh(&Meta::default(), Some(Turn::new(Orientation::Rotate270, 0))),
        )
        .unwrap();
        let mut sidecar = greycard_edit::Sidecar::default();
        sidecar.frame_known(1.5);
        assert!(adopt(&frame, &mut sidecar, || Some(Orientation::Rotate90)).moved());
        assert_eq!(sidecar.turn, 2);
        // Taken once; the same file says nothing new.
        assert!(!adopt(&frame, &mut sidecar, || Some(Orientation::Rotate90)).moved());
        // A packet claiming a mirror is not a turn, and leaves the
        // sidecar where it is.
        let mut mirrored = greycard_edit::Sidecar::default();
        mirrored.turn_by(1, Some(1.5));
        std::fs::write(
            long_path(&frame),
            fresh(
                &Meta::default(),
                Some(Turn::new(Orientation::FlipHorizontal, 0)),
            ),
        )
        .unwrap();
        adopt(&frame, &mut mirrored, || Some(Orientation::Rotate90));
        assert_eq!(mirrored.turn, 1);
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// An XMP past the most read is not read by the open's adoption:
    /// the sidecar's meta stands, nothing is marked, no panic. One
    /// exactly at the most still reads. Sparse files, so no 64 MB is
    /// written.
    #[test]
    fn an_xmp_past_the_most_is_not_adopted() {
        let dir = tempdir("most");
        let frame = dir.join("IMG_0001.CR3");
        std::fs::write(&frame, b"raw").unwrap();
        let sized = |len: usize| {
            let file = std::fs::File::create(short_path(&frame)).unwrap();
            file.set_len(len as u64).unwrap();
        };
        sized(BESIDE_MOST + 1);
        let err = bytes_of(&short_path(&frame)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::FileTooLarge);
        let mut sidecar = greycard_edit::Sidecar::default();
        sidecar.meta.rating = 2;
        assert!(!adopt(&frame, &mut sidecar, || None).moved());
        assert_eq!(sidecar.meta.rating, 2);
        assert!(sidecar.xmp.is_none());

        sized(BESIDE_MOST);
        assert_eq!(bytes_of(&short_path(&frame)).unwrap().len(), BESIDE_MOST);
        greycard_core::testing::remove_dir_retry(&dir);
    }

    #[test]
    fn a_reject_is_a_rating_of_minus_one_both_ways() {
        let reject = Meta {
            flag: Flag::Reject,
            ..Meta::default()
        };
        let xml = fresh(&reject, None);
        assert!(xml.contains("<xmp:Rating>-1</xmp:Rating>"), "{xml}");
        assert_eq!(meta_of(&xml), reject);
        // Bridge's and darktable's -1, with nothing of ours beside
        // it, is a reject here too, and says so about the flag.
        let theirs = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF
            xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description
            rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
            xmp:Rating="-1"/></rdf:RDF></x:xmpmeta>"#;
        let packet = read(theirs).unwrap();
        assert_eq!(packet.meta, reject);
        assert!(packet.has(Prop::Flag) && packet.has(Prop::Rating));
        // A frame that is rejected and rated keeps both: the stars
        // are the field's own meaning, the reject is ours.
        let both = Meta {
            rating: 3,
            flag: Flag::Reject,
            ..Meta::default()
        };
        let xml = fresh(&both, None);
        assert!(xml.contains("<xmp:Rating>3</xmp:Rating>"), "{xml}");
        assert_eq!(meta_of(&xml), both);
        // And a pick, which no standard field holds, is ours alone.
        let pick = Meta {
            flag: Flag::Pick,
            ..Meta::default()
        };
        assert!(!fresh(&pick, None).contains("Rating"));
        assert_eq!(meta_of(&fresh(&pick, None)), pick);
    }

    #[test]
    fn a_packet_that_says_nothing_about_a_field_leaves_it_alone() {
        let mine = full();
        // A sidecar somebody else wrote that mentions one property
        // and is silent about the rest.
        let theirs = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF
            xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description
            rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
            xmlns:exif="http://ns.adobe.com/exif/1.0/"
            exif:LensModel="RF 50mm F1.2 L USM" xmp:Rating="1"/></rdf:RDF></x:xmpmeta>"#;
        let packet = read(theirs).unwrap();
        let over = packet.over(&mine);
        assert_eq!(over.rating, 1, "the one it spoke about moved");
        assert_eq!(over.keywords, mine.keywords, "the five it did not, did not");
        assert_eq!((over.title, over.caption), (mine.title, mine.caption));
        assert_eq!((over.label, over.flag), (mine.label, mine.flag));
        // A packet with nothing of ours in it at all changes nothing.
        let none =
            read(r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"/>"#).unwrap();
        assert!(!none.says_anything());
        assert_eq!(none.over(&full()), full());
    }

    #[test]
    fn a_property_that_is_there_and_empty_clears() {
        // An empty Bag is a tool saying there are no keywords; a
        // second description's empty Bag has the last word, as the
        // last value of any field does.
        let xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF
            xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
            <rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">
             <dc:subject><rdf:Bag><rdf:li>Skye</rdf:li></rdf:Bag></dc:subject>
            </rdf:Description>
            <rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">
             <dc:subject><rdf:Bag/></dc:subject>
             <dc:title><rdf:Alt><rdf:li xml:lang="x-default"></rdf:li></rdf:Alt></dc:title>
            </rdf:Description></rdf:RDF></x:xmpmeta>"#;
        let packet = read(xml).unwrap();
        assert!(packet.meta.keywords.is_empty() && packet.meta.title.is_empty());
        let over = packet.over(&full());
        assert!(over.keywords.is_empty(), "the empty Bag cleared them");
        assert!(over.title.is_empty());
        assert_eq!(over.rating, 4, "and said nothing about the rating");
    }

    /// What Lightroom Classic writes beside a raw: `crs:` as
    /// attributes, an `xmpMM:` chain, the rating as an attribute.
    fn lightroom() -> String {
        r#"<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000 1.000000, 0000/00/00-00:00:00        ">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:lr="http://ns.adobe.com/lightroom/1.0/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   xmp:ModifyDate="2026-09-19T11:04:22+01:00"
   xmp:Rating="2"
   xmp:Label="Blue"
   xmpMM:DocumentID="xmp.did:4d2ab2c0-8a11-4e0a-9d33-0c5f0a2b1111"
   xmpMM:InstanceID="xmp.iid:4d2ab2c0-8a11-4e0a-9d33-0c5f0a2b2222"
   crs:Version="15.4"
   crs:ProcessVersion="15.4"
   crs:WhiteBalance="As Shot"
   crs:Exposure2012="+0.35"
   crs:Contrast2012="+12"
   crs:HasSettings="True">
   <dc:subject>
    <rdf:Bag>
     <rdf:li>Skye</rdf:li>
    </rdf:Bag>
   </dc:subject>
   <lr:hierarchicalSubject>
    <rdf:Bag>
     <rdf:li>Places|Scotland|Skye</rdf:li>
    </rdf:Bag>
   </lr:hierarchicalSubject>
   <xmpMM:History>
    <rdf:Seq>
     <rdf:li
      stEvt:action="derived"
      stEvt:parameters="converted from image/x-canon-cr3 to image/dng"
      xmlns:stEvt="http://ns.adobe.com/xap/1.0/sType/ResourceEvent#"/>
    </rdf:Seq>
   </xmpMM:History>
   <crs:ToneCurvePV2012>
    <rdf:Seq>
     <rdf:li>0, 0</rdf:li>
     <rdf:li>255, 255</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"#
        .to_string()
    }

    #[test]
    fn a_lightroom_packet_keeps_its_own_blocks_byte_for_byte() {
        let xml = lightroom();
        let mut meta = meta_of(&xml);
        assert_eq!(meta.rating, 2);
        assert_eq!(meta.label, Label::Blue);
        assert_eq!(meta.keywords, ["Skye"]);
        meta.set_rating(5);
        let out = write(&xml, &meta, None).unwrap();

        // Everything that is not ours is where it was.
        for block in [
            r#"crs:Version="15.4""#,
            r#"crs:Exposure2012="+0.35""#,
            r#"crs:HasSettings="True""#,
            r#"xmpMM:DocumentID="xmp.did:4d2ab2c0-8a11-4e0a-9d33-0c5f0a2b1111""#,
            r#"xmp:ModifyDate="2026-09-19T11:04:22+01:00""#,
            "   <xmpMM:History>\n    <rdf:Seq>\n     <rdf:li\n      stEvt:action=\"derived\"",
            "   <crs:ToneCurvePV2012>\n    <rdf:Seq>\n     <rdf:li>0, 0</rdf:li>",
            "<?xpacket end=\"w\"?>",
        ] {
            assert!(out.contains(block), "{block} went missing\n{out}");
        }
        // The rating moved and nothing else did: one character. The
        // keywords did not move, so Lightroom's paths stayed.
        assert_eq!(out, xml.replace(r#"xmp:Rating="2""#, r#"xmp:Rating="5""#));
        assert!(out.contains("Places|Scotland|Skye"), "{out}");
        assert_eq!(meta_of(&out), meta);
    }

    #[test]
    fn a_keyword_moving_takes_lightrooms_paths_with_it() {
        let xml = lightroom();
        let mut meta = meta_of(&xml);
        meta.add_keyword("Tide");
        let out = write(&xml, &meta, None).unwrap();
        // The flat list is rewritten and the paths beside it go, for
        // Lightroom to build again rather than contradict.
        assert!(!out.contains("hierarchicalSubject"), "{out}");
        assert!(!out.contains("Places|Scotland|Skye"), "{out}");
        assert!(out.contains("<rdf:li>Tide</rdf:li>"), "{out}");
        assert!(out.contains(r#"crs:Exposure2012="+0.35""#), "{out}");
        assert_eq!(meta_of(&out).keywords, ["Skye", "Tide"]);
    }

    #[test]
    fn a_field_taken_off_a_lightroom_packet_takes_its_line_with_it() {
        let xml = lightroom();
        let mut meta = meta_of(&xml);
        meta.label = Label::None;
        meta.set_keywords(Vec::new());
        meta.flag = Flag::Pick;
        let out = write(&xml, &meta, None).unwrap();
        assert!(!out.contains("xmp:Label"), "{out}");
        assert!(!out.contains("dc:subject"), "{out}");
        assert!(!out.contains("<rdf:Bag>"), "{out}");
        // No blank line where the keywords were.
        assert!(!out.contains("\n\n"), "{out}");
        // The flag arrived with a namespace the file did not bind.
        assert!(
            out.contains(&format!(r#"xmlns:greycard="{GREYCARD}""#)),
            "{out}"
        );
        assert!(out.contains("<greycard:Flag>pick</greycard:Flag>"), "{out}");
        assert!(out.contains(r#"crs:Contrast2012="+12""#), "{out}");
        assert_eq!(meta_of(&out), meta);
    }

    #[test]
    fn a_packet_written_with_other_prefixes_is_read_and_kept() {
        // darktable's element form, an unusual prefix, and a
        // description with nothing of ours beside one that has.
        let xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:dt="http://ns.adobe.com/xap/1.0/">
   <dt:Rating>1</dt:Rating>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;
        let mut meta = meta_of(xml);
        assert_eq!(meta.rating, 1);
        meta.set_rating(4);
        meta.set_title("Skye");
        let out = write(xml, &meta, None).unwrap();
        // The element form stayed, under the prefix the file chose.
        assert!(out.contains("<dt:Rating>4</dt:Rating>"), "{out}");
        // dc was not bound, so the title brought its own binding.
        assert!(
            out.contains(r#"xmlns:dc="http://purl.org/dc/elements/1.1/""#),
            "{out}"
        );
        assert_eq!(meta_of(&out), meta);
    }

    #[test]
    fn the_lines_a_write_adds_end_the_way_the_file_ends_its_own() {
        let xml = lightroom().replace('\n', "\r\n");
        let mut meta = meta_of(&xml);
        meta.set_title("Low tide");
        let out = write(&xml, &meta, None).unwrap();
        assert!(out.contains("<dc:title>"), "{out}");
        // Every newline in the result is half of a CRLF.
        assert_eq!(out.matches('\n').count(), out.matches("\r\n").count());
        assert_eq!(meta_of(&out), meta);
    }

    #[test]
    fn a_value_a_packet_spells_oddly_costs_that_field_alone() {
        let xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF
          xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description
          rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
          xmp:Rating="lots" xmp:Label="Chartreuse"/></rdf:RDF></x:xmpmeta>"#;
        let packet = read(xml).unwrap();
        assert!(packet.meta.is_empty());
        // A rating that cannot be read is not a rating that was
        // said; the label, which was said, clears.
        assert!(!packet.has(Prop::Rating) && packet.has(Prop::Label));
        // A rating written as a real, and one past the top of the
        // scale, land where the `.gcd`'s loose read puts them.
        let stars = |v: &str| meta_of(&xml.replace(r#""lots""#, v)).rating;
        assert_eq!(stars(r#""3.0""#), 3);
        assert_eq!(stars(r#""4.6""#), 5);
        assert_eq!(stars(r#""9""#), STARS);
        assert_eq!(stars(r#""1e9""#), STARS);
    }

    #[test]
    fn a_packet_that_will_not_parse_is_an_error_and_not_a_rewrite() {
        assert!(read("<x:xmpmeta><unclosed>").is_err());
        assert!(write("<x:xmpmeta><unclosed>", &full(), None).is_err());
        // Well formed, but no description to put anything in.
        assert!(write("<hello/>", &full(), None).is_err());
    }

    #[test]
    fn keywords_come_back_in_order_and_from_either_container() {
        let meta = meta_of(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF
            xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description
            rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">
            <dc:subject><rdf:Seq><rdf:li>sea</rdf:li><rdf:li> rocks </rdf:li>
            <rdf:li>Sea</rdf:li></rdf:Seq></dc:subject>
            <dc:description>  a caption  </dc:description>
            </rdf:Description></rdf:RDF></x:xmpmeta>"#,
        );
        assert_eq!(meta.keywords, ["sea", "rocks"]);
        assert_eq!(meta.caption, "a caption", "trimmed on the way into Meta");
    }

    /// A High Res Shot's `P1.xmp` is the ORF's, never its ORI's: the
    /// ORF reads and moves it, the ORI has only its long name, with
    /// its ORF there or not, and never makes the short one.
    #[test]
    fn the_short_name_is_the_orfs_never_its_oris() {
        let dir = tempdir("ori");
        let (orf, ori) = (dir.join("P1.ORF"), dir.join("P1.ORI"));
        for f in [&orf, &ori] {
            std::fs::write(f, b"raw").unwrap();
        }
        std::fs::write(short_path(&orf), fresh(&full(), None)).unwrap();
        assert_eq!(paths_of(&orf), [short_path(&orf)]);
        assert!(paths_of(&ori).is_empty());
        assert_eq!(beside(&ori).own, None);
        std::fs::write(long_path(&ori), fresh(&Meta::default(), None)).unwrap();
        assert_eq!(paths_of(&ori), [long_path(&ori)]);
        // The ORF gone: the short name is nobody's.
        std::fs::remove_file(&orf).unwrap();
        assert!(paths_of(&orf).is_empty());
        assert_eq!(paths_of(&ori), [long_path(&ori)]);
        // An ORI alone makes only its long name, and reads no culling
        // tool's short one.
        let lone = dir.join("P2.ORI");
        std::fs::write(&lone, b"raw").unwrap();
        assert_eq!(write_path(&lone, true), Some(long_path(&lone)));
        let culled = Meta {
            rating: 4,
            ..Meta::default()
        };
        std::fs::write(short_path(&lone), fresh(&culled, None)).unwrap();
        let found = beside(&lone);
        assert!(found.own.is_none() && found.shared.is_none());
        // A DNG beside an ORI and no ORF owns the stem's, as on master.
        let (dng, its_ori) = (dir.join("P3.DNG"), dir.join("P3.ORI"));
        for f in [&dng, &its_ori] {
            std::fs::write(f, b"raw").unwrap();
        }
        std::fs::write(short_path(&dng), fresh(&culled, None)).unwrap();
        assert_eq!(paths_of(&dng), [short_path(&dng)]);
        assert!(paths_of(&its_ori).is_empty());
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// [`beside`] over every raw of a folder of 2,500 CR3s, each with
    /// its short XMP, timed: one listing a raw, as an index pass reads
    /// them. Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "a measurement, not a test"]
    fn beside_over_a_folder_of_short_xmps_timed() {
        let dir = tempdir("timed");
        let raws: Vec<PathBuf> = (0..2_500)
            .map(|i| {
                let raw = dir.join(format!("IMG_{i:05}.CR3"));
                std::fs::write(&raw, b"raw").unwrap();
                std::fs::write(short_path(&raw), b"<x/>").unwrap();
                raw
            })
            .collect();
        let started = std::time::Instant::now();
        let owned = raws.iter().filter(|r| beside(r).own.is_some()).count();
        println!(
            "{} raws: {:.2} s",
            raws.len(),
            started.elapsed().as_secs_f64()
        );
        assert_eq!(owned, raws.len());
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// The ORI rated 5 in its own XMP, the ORF's `P.xmp` rated 1 with
    /// a keyword; the ORF deleted outside greycard. The ORI's next
    /// adoption takes nothing from `P.xmp`, and its writes still go to
    /// `P.ORI.xmp`, `P.xmp` untouched.
    #[test]
    fn an_ori_whose_orf_is_gone_takes_nothing_of_the_stems_xmp() {
        let dir = tempdir("ori-gone");
        let (orf, ori) = (dir.join("P.ORF"), dir.join("P.ORI"));
        for f in [&orf, &ori] {
            std::fs::write(f, b"raw").unwrap();
        }
        let five = Meta {
            rating: 5,
            ..Meta::default()
        };
        save(&ori, &five, None).unwrap();
        assert!(long_path(&ori).exists());
        let mut theirs = Meta {
            rating: 1,
            ..Meta::default()
        };
        theirs.set_keywords(vec!["harbor".into()]);
        save(&orf, &theirs, None).unwrap();
        assert_eq!(path_of(&orf), Some(short_path(&orf)));
        let stem_xmp = std::fs::read(short_path(&orf)).unwrap();

        std::fs::remove_file(&orf).unwrap();
        let mut sidecar = greycard_edit::Sidecar {
            meta: five.clone(),
            ..Default::default()
        };
        adopt(&ori, &mut sidecar, || None);
        assert_eq!(sidecar.meta.rating, 5);
        assert!(sidecar.meta.keywords.is_empty());
        assert_eq!(write_path(&ori, true), Some(long_path(&ori)));
        save(&ori, &sidecar.meta, None).unwrap();
        assert_eq!(std::fs::read(short_path(&orf)).unwrap(), stem_xmp);
        greycard_core::testing::remove_dir_retry(&dir);
    }

    #[test]
    fn the_long_name_is_the_only_one_a_paired_frame_owns() {
        let dir = tempdir("names");
        let frame = dir.join("IMG_0001.CR3");
        std::fs::write(&frame, b"raw").unwrap();
        assert!(short_path(&frame).ends_with("IMG_0001.xmp"));
        assert!(long_path(&frame).ends_with("IMG_0001.CR3.xmp"));
        assert_eq!(path_of(&frame), None);

        // Nothing to say, nothing made.
        save(&frame, &Meta::default(), None).unwrap();
        assert_eq!(path_of(&frame), None);

        // The short name, Lightroom's, when the folder is bare.
        let meta = full();
        save(&frame, &meta, None).unwrap();
        assert_eq!(path_of(&frame), Some(short_path(&frame)));
        assert_eq!(
            meta_of(&std::fs::read_to_string(short_path(&frame)).unwrap()),
            meta
        );

        // darktable's name, when darktable got there first.
        let other = dir.join("IMG_0002.CR3");
        std::fs::write(&other, b"raw").unwrap();
        std::fs::write(long_path(&other), fresh(&Meta::default(), None)).unwrap();
        assert_eq!(path_of(&other), Some(long_path(&other)));
        save(&other, &meta, None).unwrap();
        assert!(!short_path(&other).exists());
        assert_eq!(
            meta_of(&std::fs::read_to_string(long_path(&other)).unwrap()),
            meta
        );

        // A raw and a JPEG of one shot: IMG_0003.xmp is neither
        // frame's, for reading or for writing, whoever wrote it.
        let raw = dir.join("IMG_0003.CR3");
        std::fs::write(&raw, b"raw").unwrap();
        std::fs::write(dir.join("IMG_0003.JPG"), b"jpeg").unwrap();
        std::fs::write(short_path(&raw), fresh(&meta, None)).unwrap();
        assert_eq!(path_of(&raw), None, "the short name is not ours");
        save(&raw, &meta, None).unwrap();
        assert!(long_path(&raw).exists());
        assert_eq!(
            std::fs::read_to_string(short_path(&raw)).unwrap(),
            fresh(&meta, None),
            "and was not written over"
        );

        // Both there and ours: the newer is the one to read and the
        // one to write, which are the same file.
        std::fs::write(long_path(&frame), fresh(&Meta::default(), None)).unwrap();
        touch(&short_path(&frame), 1_000_000_000);
        touch(&long_path(&frame), 2_000_000_000);
        assert_eq!(path_of(&frame), Some(long_path(&frame)));
        assert_eq!(write_path(&frame, true), Some(long_path(&frame)));
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// macOS's `._` files beside a raw are not its XMP, and do not
    /// make it one of a pair that loses the short name.
    #[test]
    fn a_resource_fork_is_not_a_frames_xmp() {
        let dir = tempdir("fork");
        let frame = dir.join("IMG.CR3");
        std::fs::write(&frame, b"raw").unwrap();
        for name in ["._IMG.CR3", "._IMG.xmp", "._IMG.CR3.xmp", ".DS_Store"] {
            std::fs::write(dir.join(name), b"mac").unwrap();
        }
        assert_eq!(paths_of(&frame), Vec::<PathBuf>::new());
        assert_eq!(path_of(&frame), None);
        assert_eq!(write_path(&frame, true), Some(short_path(&frame)));
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// Another program's sidecar of a raw, by the short name: a rating,
    /// a keyword, and a develop of its own.
    const THEIRS: &str = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    xmp:Rating="5"
    crs:Exposure2012="+0.50">
   <dc:subject><rdf:Bag><rdf:li>harbor</rdf:li></rdf:Bag></dc:subject>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;

    /// A raw and `others` beside it in a fresh folder, with [`THEIRS`]
    /// by the short name.
    fn raw_beside(name: &str, others: &[&str]) -> (PathBuf, PathBuf) {
        let dir = tempdir(name);
        let raw = dir.join("IMG_0001.CR3");
        std::fs::write(&raw, b"raw").unwrap();
        for other in others {
            std::fs::write(dir.join(other), b"theirs").unwrap();
        }
        std::fs::write(short_path(&raw), THEIRS).unwrap();
        (dir, raw)
    }

    /// Issue 229: another program's sidecar, a note, or a file with no
    /// extension, of the frame's stem in any case, is no picture: the
    /// short XMP stays the frame's to read and to write, and no long
    /// one is made beside it.
    #[test]
    fn a_file_of_the_stem_that_is_no_picture_leaves_the_short_xmp_the_frames() {
        let others = [
            "IMG_0001.on1",
            "img_0001.PP3",
            "Img_0001.Dop",
            "IMG_0001.TXT",
            "img_0001",
        ];
        for (i, other) in others.into_iter().enumerate() {
            let (dir, raw) = raw_beside(&format!("no-picture-{i}"), &[other]);
            assert_eq!(path_of(&raw), Some(short_path(&raw)), "{other}");
            assert_eq!(paths_of(&raw), [short_path(&raw)], "{other}");
            let mut sidecar = greycard_edit::Sidecar::default();
            assert!(adopt(&raw, &mut sidecar, || None).meta, "{other}");
            assert_eq!(sidecar.meta.rating, 5, "{other}");
            assert_eq!(sidecar.meta.keywords, ["harbor"], "{other}");
            // A rating given here goes into it, and no long name is made.
            sidecar.meta.rating = 2;
            save(&raw, &sidecar.meta, None).unwrap();
            let now = std::fs::read_to_string(short_path(&raw)).unwrap();
            assert_eq!(meta_of(&now).rating, 2, "{other}");
            assert!(now.contains(r#"crs:Exposure2012="+0.50""#), "{other}");
            assert!(!long_path(&raw).exists(), "{other}");
            // A frame with no XMP yet makes the short one.
            std::fs::remove_file(short_path(&raw)).unwrap();
            assert_eq!(write_path(&raw, true), Some(short_path(&raw)), "{other}");
            greycard_core::testing::remove_dir_retry(&dir);
        }
    }

    /// A picture of the stem shares the short XMP whether greycard opens
    /// its kind or not: a raw the decoder does not take, a layered edit,
    /// newer still formats, and clips, as well as the frames it lists.
    #[test]
    fn a_picture_of_the_stem_shares_the_short_xmp_whether_greycard_opens_it_or_not() {
        let others = [
            "IMG_0001.3FR",
            "img_0001.psd",
            "IMG_0001.Heic",
            "IMG_0001.MPO",
            "IMG_0001.MOV",
            "img_0001.mpg",
            "IMG_0001.MKV",
            "IMG_0001.3gp",
            "IMG_0001.insv",
            "IMG_0001.jpg",
            "IMG_0001.TIF",
        ];
        for (i, other) in others.into_iter().enumerate() {
            let (dir, raw) = raw_beside(&format!("picture-{i}"), &[other]);
            assert_eq!(path_of(&raw), None, "{other}");
            assert_eq!(write_path(&raw, true), Some(long_path(&raw)), "{other}");
            let mut sidecar = greycard_edit::Sidecar::default();
            assert!(!adopt(&raw, &mut sidecar, || None).moved(), "{other}");
            save(&raw, &full(), None).unwrap();
            assert_eq!(std::fs::read_to_string(short_path(&raw)).unwrap(), THEIRS);
            greycard_core::testing::remove_dir_retry(&dir);
        }
    }

    /// A kind in both lists, a frame's and [`OTHER_PICTURES`] (as `3fr`
    /// will be once the decoder takes it), is answered as either list
    /// alone answers it: every raw kind but the `.ORI` (which never owns
    /// the short names) and every picture kind beside a CR3 leaves the
    /// short XMP the CR3's no more than an other picture does.
    #[test]
    fn a_kind_in_both_lists_is_answered_as_one() {
        let frames = greycard_core::decode::RAW_EXTENSIONS
            .into_iter()
            .chain(greycard_core::picture::EXTENSIONS)
            .filter(|x| *x != "ori" && *x != "cr3");
        for (i, kind) in frames.chain(OTHER_PICTURES.iter().copied()).enumerate() {
            let other = format!("IMG_0001.{kind}");
            assert!(shares_short_xmp(Path::new(&other)), "{kind}");
            let (dir, raw) = raw_beside(&format!("both-lists-{i}"), &[&other]);
            assert_eq!(path_of(&raw), None, "{kind}");
            assert_eq!(write_path(&raw, true), Some(long_path(&raw)), "{kind}");
            greycard_core::testing::remove_dir_retry(&dir);
        }
    }

    /// The reporter's first case, Write XMP sidecars off: `IMG.xmp`
    /// beside `IMG.on1`, never read by 0.13.0, and a `.gcd` with a rating
    /// given there and no mark. The XMP has never been taken, so its
    /// fields are laid over the `.gcd`'s, as any XMP first met is: its
    /// rating replaces the one given in 0.13.0, and its keyword arrives.
    #[test]
    fn a_short_xmp_0_13_0_skipped_is_laid_over_a_rating_given_there() {
        let (dir, raw) = raw_beside("skipped-off", &["IMG_0001.on1"]);
        let mut sidecar = greycard_edit::Sidecar {
            meta: Meta {
                rating: 2,
                ..Meta::default()
            },
            ..Default::default()
        };
        assert!(adopt(&raw, &mut sidecar, || None).meta);
        assert_eq!(sidecar.meta.rating, 5);
        assert_eq!(sidecar.meta.keywords, ["harbor"]);
        assert_eq!(
            sidecar.xmp.as_ref().map(|m| m.file.as_str()),
            Some("IMG_0001.xmp")
        );
        // Rated again here, it stays: the XMP is marked now.
        sidecar.meta.rating = 2;
        assert!(!adopt(&raw, &mut sidecar, || None).moved());
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// The reporter's second case, Write XMP sidecars on: 0.13.0 wrote a
    /// marked `IMG.CR3.xmp` and left `IMG.xmp` stale. Both are now the
    /// frame's (what moves, deletes, and archive copies take), and the
    /// newer is the one read and the one written: the long one, so the
    /// short one never gets a rating given here, and its keyword is
    /// never read. Rated in the other program since, the short one is the
    /// newer, is taken, and is written from then on.
    #[test]
    fn a_long_xmp_0_13_0_wrote_beside_the_stale_short_one_is_the_newer_and_alone_read() {
        let (dir, raw) = raw_beside("both-on", &["IMG_0001.on1"]);
        let (short, long) = (short_path(&raw), long_path(&raw));
        touch(&short, 1_000_000_000);
        let three = Meta {
            rating: 3,
            ..Meta::default()
        };
        std::fs::write(&long, fresh(&three, None)).unwrap();
        touch(&long, 1_500_000_000);
        let mut sidecar = greycard_edit::Sidecar {
            meta: three.clone(),
            xmp: Some(Adopted::of(&long, fresh(&three, None).as_bytes())),
            ..Default::default()
        };
        assert_eq!(paths_of(&raw), [long.clone(), short.clone()]);
        assert_eq!(path_of(&raw), Some(long.clone()));
        assert!(!adopt(&raw, &mut sidecar, || None).moved());
        assert!(
            sidecar.meta.keywords.is_empty(),
            "the short one is not read"
        );
        sidecar.meta.rating = 4;
        sidecar.xmp = save(&raw, &sidecar.meta, None).unwrap();
        assert_eq!(meta_of(&std::fs::read_to_string(&long).unwrap()).rating, 4);
        assert_eq!(
            std::fs::read_to_string(&short).unwrap(),
            THEIRS,
            "never written"
        );
        // Rated 1 in the other program: the short one is the newer.
        std::fs::write(
            &short,
            THEIRS.replace(r#"xmp:Rating="5""#, r#"xmp:Rating="1""#),
        )
        .unwrap();
        touch(&short, 3_000_000_000);
        assert!(adopt(&raw, &mut sidecar, || None).meta);
        assert_eq!(sidecar.meta.rating, 1);
        assert_eq!(sidecar.meta.keywords, ["harbor"]);
        assert_eq!(write_path(&raw, true), Some(short.clone()));
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// The second case brought together by hand: the long `IMG.CR3.xmp`
    /// removed. The short one is then the frame's only XMP, and unmarked
    /// (the mark names the long one), so the next read lays it over:
    /// its stale rating replaces the one given here, its keyword
    /// arrives, and from the next save on it is the one written, keeping
    /// the other program's develop. Nothing makes the long one again.
    #[test]
    fn removing_the_long_xmp_by_hand_hands_the_frame_to_the_short_one() {
        let (dir, raw) = raw_beside("long-removed", &["IMG_0001.on1"]);
        let (short, long) = (short_path(&raw), long_path(&raw));
        touch(&short, 1_000_000_000);
        let three = Meta {
            rating: 3,
            ..Meta::default()
        };
        std::fs::write(&long, fresh(&three, None)).unwrap();
        let mut sidecar = greycard_edit::Sidecar {
            meta: three.clone(),
            xmp: Some(Adopted::of(&long, fresh(&three, None).as_bytes())),
            ..Default::default()
        };
        std::fs::remove_file(&long).unwrap();
        assert!(adopt(&raw, &mut sidecar, || None).meta);
        assert_eq!(sidecar.meta.rating, 5, "the stale rating, laid over");
        assert_eq!(sidecar.meta.keywords, ["harbor"]);
        sidecar.meta.rating = 3;
        sidecar.xmp = save(&raw, &sidecar.meta, None).unwrap();
        let now = std::fs::read_to_string(&short).unwrap();
        assert_eq!(meta_of(&now).rating, 3);
        assert!(now.contains("crs:Exposure2012"));
        assert!(!long.exists());
        assert!(!adopt(&raw, &mut sidecar, || None).moved());
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// A culling tool's packet: a rating, a label, and its bookkeeping.
    fn culled(extra: &str) -> String {
        format!(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="a culling tool">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmlns:photomechanic="http://ns.camerabits.com/photomechanic/1.0/"
    xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:tiff="http://ns.adobe.com/tiff/1.0/"
    xmp:Rating="4"
    xmp:MetadataDate="2026-11-07T10:00:00"
    xmpMM:InstanceID="xmp.iid:0001"
    photomechanic:ColorClass="2"{extra}>
   <xmp:Label>Red</xmp:Label>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#
        )
    }

    /// A raw and its camera's JPEG, and a culling tool's `IMG.xmp`.
    fn culled_pair(name: &str, extra: &str) -> (PathBuf, PathBuf, PathBuf) {
        let dir = tempdir(name);
        let raw = dir.join("IMG_0001.CR3");
        std::fs::write(&raw, b"raw").unwrap();
        std::fs::write(dir.join("IMG_0001.jpg"), b"jpeg").unwrap();
        let bare = short_path(&raw);
        std::fs::write(&bare, culled(extra)).unwrap();
        (dir, raw, bare)
    }

    fn shared_of(frame: &Path) -> Option<PathBuf> {
        beside(frame).shared.map(|s| s.path)
    }

    /// The shared `IMG.xmp`'s rating and label are read as the raw's;
    /// nothing here writes into it, and it stays the pair's on a move.
    #[test]
    fn a_culling_tools_xmp_beside_a_raw_and_its_jpeg_is_the_raws_to_read() {
        let (dir, raw, bare) = culled_pair("culled", "");
        let jpeg = dir.join("IMG_0001.jpg");
        assert_eq!(shared_of(&raw), Some(bare.clone()));
        assert_eq!(path_of(&raw), None, "read, not owned");
        assert_eq!(paths_of(&raw), Vec::<PathBuf>::new());
        assert_eq!(shared_of(&jpeg), None, "the raw's, not the JPEG's");
        assert_eq!(path_of(&jpeg), None);

        let mut sidecar = greycard_edit::Sidecar::default();
        assert!(adopt(&raw, &mut sidecar, || None).meta);
        assert_eq!((sidecar.meta.rating, sidecar.meta.label), (4, Label::Red));
        assert!(!adopt(&raw, &mut sidecar, || None).moved(), "taken once");

        // A save goes to the long name and leaves the shared one be.
        assert_eq!(write_path(&raw, true), Some(long_path(&raw)));
        sidecar.meta.rating = 2;
        sidecar.xmp = save(&raw, &sidecar.meta, None).unwrap();
        assert_eq!(std::fs::read_to_string(&bare).unwrap(), culled(""));
        assert_eq!(
            meta_of(&std::fs::read_to_string(long_path(&raw)).unwrap()).rating,
            2
        );
        assert!(!adopt(&raw, &mut sidecar, || None).moved());

        // Rated again in the culling tool: taken.
        std::fs::write(&bare, culled("").replace(r#"Rating="4""#, r#"Rating="5""#)).unwrap();
        assert!(adopt(&raw, &mut sidecar, || None).meta);
        assert_eq!(sidecar.meta.rating, 5);
        // Rejected there: -1 is a reject here too.
        std::fs::write(&bare, culled("").replace(r#"Rating="4""#, r#"Rating="-1""#)).unwrap();
        adopt(&raw, &mut sidecar, || None);
        assert_eq!(sidecar.meta.flag, Flag::Reject);
        // And taken back there: the reject goes with it.
        std::fs::write(&bare, culled("").replace(r#"Rating="4""#, r#"Rating="3""#)).unwrap();
        adopt(&raw, &mut sidecar, || None);
        assert_eq!((sidecar.meta.rating, sidecar.meta.flag), (3, Flag::None));
        // A field the tool drops is cleared here: the label, then the
        // rating.
        std::fs::write(
            &bare,
            culled("")
                .replace(r#"Rating="4""#, r#"Rating="3""#)
                .replace("<xmp:Label>Red</xmp:Label>", ""),
        )
        .unwrap();
        assert!(adopt(&raw, &mut sidecar, || None).meta);
        assert_eq!((sidecar.meta.rating, sidecar.meta.label), (3, Label::None));
        std::fs::write(&bare, culled("").replace(r#"xmp:Rating="4""#, "")).unwrap();
        assert!(adopt(&raw, &mut sidecar, || None).meta);
        assert_eq!((sidecar.meta.rating, sidecar.meta.label), (0, Label::Red));

        // The tool's marker for the raw is a culling tool's; one for
        // the JPEG is not the raw's.
        std::fs::write(&bare, culled(r#" photoshop:SidecarForExtension="cr3""#)).unwrap();
        assert_eq!(shared_of(&raw), Some(bare.clone()));
        std::fs::write(&bare, culled(r#" photoshop:SidecarForExtension="JPG""#)).unwrap();
        assert_eq!(shared_of(&raw), None);
        // A JPEG of the stem in another case is the pair's all the same.
        std::fs::write(&bare, culled("")).unwrap();
        std::fs::rename(&jpeg, dir.join("img_0001.JPG")).unwrap();
        assert_eq!(shared_of(&raw), Some(bare.clone()));
        assert_eq!(write_path(&raw, true), Some(long_path(&raw)));
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// The shared file's clock is never weighed against ours: a tie, a
    /// copy that resets times, or a file newer for a field of the
    /// tool's own, and a rating given here stands.
    #[test]
    fn a_rating_given_here_stands_until_the_culling_tool_changes_its_own() {
        let (dir, raw, bare) = culled_pair("stands", "");
        let mut sidecar = greycard_edit::Sidecar::default();
        adopt(&raw, &mut sidecar, || None);
        sidecar.meta.rating = 1;
        sidecar.xmp = save(&raw, &sidecar.meta, None).unwrap();

        // Both files to the same second, and the shared one newer.
        touch(&bare, 1_000_000_000);
        touch(&long_path(&raw), 1_000_000_000);
        assert_eq!(path_of(&raw), Some(long_path(&raw)));
        assert!(!adopt(&raw, &mut sidecar, || None).moved());
        touch(&bare, 2_000_000_000);
        assert!(!adopt(&raw, &mut sidecar, || None).moved());
        assert_eq!(sidecar.meta.rating, 1);

        // Rewritten for Photo Mechanic's tag alone: the rating stands.
        std::fs::write(&bare, culled(r#" photomechanic:Tagged="True""#)).unwrap();
        assert!(!adopt(&raw, &mut sidecar, || None).moved());
        assert_eq!(sidecar.meta.rating, 1);
        // Rewritten for the label alone: the label is taken, the
        // rating stands.
        sidecar.meta.label = Label::None;
        std::fs::write(
            &bare,
            culled("").replace("<xmp:Label>Red</xmp:Label>", "<xmp:Label>Green</xmp:Label>"),
        )
        .unwrap();
        assert!(adopt(&raw, &mut sidecar, || None).meta);
        assert_eq!((sidecar.meta.rating, sidecar.meta.label), (1, Label::Green));

        // The mark rides in the `.gcd` and back.
        sidecar.save(&raw).unwrap();
        let mut back = greycard_edit::Sidecar::load_as_file(&raw)
            .unwrap()
            .expect("a sidecar");
        assert_eq!(back.xmp_shared, sidecar.xmp_shared);
        assert!(!adopt(&raw, &mut back, || None).moved());
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// A frame meeting the shared file with no mark (a `.gcd` from
    /// before it, or one an older build wrote over) keeps a rating
    /// given here and takes only what it has not got; so does a frame
    /// with our own XMP and no `.gcd`, on every read.
    #[test]
    fn a_shared_xmp_met_first_fills_only_what_the_frame_has_not_got() {
        let (dir, raw, _bare) = culled_pair("first", "");
        let mut sidecar = greycard_edit::Sidecar::default();
        sidecar.meta.rating = 2;
        assert!(adopt(&raw, &mut sidecar, || None).meta);
        assert_eq!((sidecar.meta.rating, sidecar.meta.label), (2, Label::Red));
        assert!(sidecar.xmp_shared.is_some(), "marked, every field");
        assert!(!adopt(&raw, &mut sidecar, || None).moved());
        // A reject here is a rating given here.
        let mut rejected = greycard_edit::Sidecar::default();
        rejected.meta.flag = Flag::Reject;
        adopt(&raw, &mut rejected, || None);
        assert_eq!(
            (rejected.meta.rating, rejected.meta.flag),
            (0, Flag::Reject)
        );

        // Our own XMP and no `.gcd`: read afresh each time, and the
        // shared file never goes over it.
        let two = Meta {
            rating: 2,
            ..Meta::default()
        };
        save(&raw, &two, None).unwrap();
        for _ in 0..2 {
            let mut fresh = greycard_edit::Sidecar::default();
            adopt(&raw, &mut fresh, || None);
            assert_eq!((fresh.meta.rating, fresh.meta.label), (2, Label::Red));
        }
        greycard_core::testing::remove_dir_retry(&dir);
    }

    /// Anything past a rating and a label keeps the older rule: a
    /// shared `IMG.xmp` is nobody's to read or to write.
    #[test]
    fn a_shared_xmp_that_says_more_than_a_rating_is_nobodys() {
        let (dir, raw, bare) = culled_pair("shared", "");
        // What a culling tool may carry besides, and still be one.
        for extra in [
            r#" tiff:Orientation="6""#,
            r#" dc:format="image/x-canon-cr3""#,
            r#" xmp:CreateDate="2026-11-07T10:00:00""#,
        ] {
            std::fs::write(&bare, culled(extra)).unwrap();
            assert_eq!(shared_of(&raw), Some(bare.clone()), "{extra}");
        }
        for extra in [
            // A develop: Lightroom's, which its own take reads, or a
            // JPEG's from Camera Raw.
            r#" crs:Exposure2012="+0.50""#,
            // The JPEG's, said outright.
            r#" dc:format="image/jpeg""#,
            r#" dc:creator="someone""#,
            r#" photoshop:DateCreated="2026-11-07""#,
            r#" xmpMM:History="saved""#,
            r#" photomechanic:Something="new""#,
            r#" greycard:Flag="pick" xmlns:greycard="https://greycard.org/ns/1.0/""#,
        ] {
            let packet = culled(extra);
            std::fs::write(&bare, &packet).unwrap();
            assert_eq!(shared_of(&raw), None, "{extra}");
            let mut sidecar = greycard_edit::Sidecar::default();
            assert!(!adopt(&raw, &mut sidecar, || None).moved(), "{extra}");
            assert_eq!(write_path(&raw, true), Some(long_path(&raw)), "{extra}");
            save(&raw, &full(), None).unwrap();
            assert_eq!(std::fs::read_to_string(&bare).unwrap(), packet, "{extra}");
            std::fs::remove_file(long_path(&raw)).unwrap();
        }
        // Nothing to say but bookkeeping is not a culling.
        std::fs::write(
            &bare,
            culled("")
                .replace(r#"xmp:Rating="4""#, "")
                .replace("<xmp:Label>Red</xmp:Label>", ""),
        )
        .unwrap();
        assert_eq!(shared_of(&raw), None);
        // A packet that will not parse.
        std::fs::write(&bare, "<x:xmpmeta><half of a").unwrap();
        assert_eq!(shared_of(&raw), None);
        // Two raws of the stem: either could be the one rated.
        std::fs::write(&bare, culled("")).unwrap();
        std::fs::write(dir.join("IMG_0001.DNG"), b"raw").unwrap();
        assert_eq!(shared_of(&raw), None);
        // Nor any other picture of the stem; a file that is no picture
        // (a camera's `.THM`) is not one of the pair.
        std::fs::remove_file(dir.join("IMG_0001.DNG")).unwrap();
        std::fs::write(dir.join("IMG_0001.THM"), b"thumb").unwrap();
        assert_eq!(shared_of(&raw), Some(bare.clone()));
        std::fs::write(dir.join("IMG_0001.TIF"), b"tiff").unwrap();
        assert_eq!(shared_of(&raw), None);
        greycard_core::testing::remove_dir_retry(&dir);
    }

    #[test]
    fn an_xmp_is_taken_once_and_not_again_until_it_changes() {
        let dir = tempdir("mark");
        let frame = dir.join("IMG_0100.CR3");
        std::fs::write(&frame, b"raw").unwrap();
        let three = Meta {
            rating: 3,
            ..Meta::default()
        };
        std::fs::write(short_path(&frame), fresh(&three, None)).unwrap();

        // First look: the XMP is all there is, so it is taken.
        let mut sidecar = greycard_edit::Sidecar::default();
        assert!(adopt(&frame, &mut sidecar, || None).moved());
        assert_eq!(sidecar.meta, three);
        assert!(sidecar.xmp.is_some());
        // Looked at again, it has nothing new to say.
        assert!(!adopt(&frame, &mut sidecar, || None).moved());

        // The rating cleared here, and saved. The XMP is untouched
        // and still says three, but it is the same XMP that was
        // taken, so the three do not come back.
        sidecar.meta.set_rating(0);
        sidecar.save(&frame).unwrap();
        let mut reopened = greycard_edit::Sidecar::load_as_file(&frame)
            .unwrap()
            .unwrap();
        assert_eq!(reopened.meta.rating, 0);
        assert!(!adopt(&frame, &mut reopened, || None).moved());
        assert_eq!(reopened.meta.rating, 0, "the mark held");

        // Lightroom writes again: a different file, so it is taken.
        let five = Meta {
            rating: 5,
            ..Meta::default()
        };
        std::fs::write(short_path(&frame), fresh(&five, None)).unwrap();
        // Older than the `.gcd`, which is now beside the point.
        touch(&short_path(&frame), 1_000_000_000);
        touch(&greycard_edit::Sidecar::path_for(&frame), 2_000_000_000);
        assert!(adopt(&frame, &mut reopened, || None).moved());
        assert_eq!(reopened.meta.rating, 5);

        // The XMP taken away leaves the meta and clears the mark.
        std::fs::remove_file(short_path(&frame)).unwrap();
        assert!(!adopt(&frame, &mut reopened, || None).moved());
        assert_eq!(reopened.meta.rating, 5);
        assert!(reopened.xmp.is_none());
        greycard_core::testing::remove_dir_retry(&dir);
    }

    #[test]
    fn a_malformed_xmp_costs_the_xmp_and_never_the_sidecar() {
        let dir = tempdir("malformed");
        let frame = dir.join("IMG_0200.CR3");
        std::fs::write(&frame, b"raw").unwrap();
        std::fs::write(short_path(&frame), "<x:xmpmeta><half of a").unwrap();
        let mut sidecar = greycard_edit::Sidecar::default();
        sidecar.meta.set_rating(4);
        // Nothing is taken, and nothing is marked, so the complaint
        // comes back next time.
        assert!(!adopt(&frame, &mut sidecar, || None).moved());
        assert_eq!(sidecar.meta.rating, 4);
        assert!(sidecar.xmp.is_none());
        // And the save refuses rather than writing over what it
        // could not read.
        assert!(save(&frame, &sidecar.meta, None).is_err());
        assert_eq!(
            std::fs::read_to_string(short_path(&frame)).unwrap(),
            "<x:xmpmeta><half of a"
        );
        greycard_core::testing::remove_dir_retry(&dir);
    }

    #[test]
    fn a_save_that_would_change_nothing_does_not_touch_the_file() {
        let dir = tempdir("idle");
        let frame = dir.join("IMG_0300.CR3");
        std::fs::write(&frame, b"raw").unwrap();
        let meta = full();
        let first = save(&frame, &meta, None).unwrap().unwrap();
        let path = path_of(&frame).unwrap();
        touch(&path, 1_000_000_000);
        // The same meta again: the bytes would be the same, so the
        // file is left alone, mark and all.
        let again = save(&frame, &meta, None).unwrap().unwrap();
        assert_eq!(again, first);
        assert_eq!(modified(&path), Some(stamp(1_000_000_000)));
        // A real change does write.
        let mut moved = meta.clone();
        moved.set_rating(1);
        assert_ne!(save(&frame, &moved, None).unwrap().unwrap(), first);
        assert_ne!(modified(&path), Some(stamp(1_000_000_000)));
        greycard_core::testing::remove_dir_retry(&dir);
    }

    fn tempdir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("greycard-xmp-{name}-{}", std::process::id()));
        greycard_core::testing::remove_dir_retry(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn stamp(secs: u64) -> std::time::SystemTime {
        std::time::UNIX_EPOCH + std::time::Duration::from_secs(secs)
    }

    /// A file's modification time, set, so a test does not have to
    /// sleep through a filesystem's resolution.
    fn touch(path: &Path, secs: u64) {
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(stamp(secs))
            .unwrap();
    }

    /// A Nikon's packet as the Z 6II writes it in the JPEG, the star
    /// set on the body: one star read; at zero, zero; a JPEG with no
    /// packet and a file that is not one, none.
    #[test]
    fn a_cameras_rating_is_read_from_the_jpeg_itself() {
        let dir = std::env::temp_dir().join(format!("greycard-xmp-camera-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let nikon = |stars: u8| {
            format!(
                "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\
                <x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF \
                xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
                <rdf:Description rdf:about=\"\" xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\">\
                <xmp:CreatorTool>NIKON Z 6_2 Ver.01.70   </xmp:CreatorTool>\
                <xmp:CreateDate>2026-12-05T19:36:35.45</xmp:CreateDate>\
                <xmp:Rating>{stars}</xmp:Rating> </rdf:Description></rdf:RDF></x:xmpmeta>\
                <?xpacket end=\"w\"?>"
            )
        };
        // A JPEG's head and an empty scan: the reader goes no further.
        let jpeg = [
            &[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10][..],
            b"JFIF\0\x01\x02\0\0\x01\0\x01\0\0",
            &[0xFF, 0xDA, 0x00, 0x02, 0xFF, 0xD9],
        ]
        .concat();
        let at = |name: &str, bytes: Vec<u8>| {
            let path = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let one = at(
            "one.jpg",
            greycard_core::exif::with_packet(jpeg.clone(), |_| nikon(1)),
        );
        let none = at(
            "zero.jpg",
            greycard_core::exif::with_packet(jpeg.clone(), |_| nikon(0)),
        );
        assert_eq!(embedded_rating(&one), Some(1));
        assert_eq!(embedded_rating(&none), Some(0));
        assert_eq!(embedded_rating(&at("plain.jpg", jpeg)), None);
        assert_eq!(embedded_rating(&at("note.jpg", b"no".to_vec())), None);
        greycard_core::testing::remove_dir_retry(&dir);
    }
}
