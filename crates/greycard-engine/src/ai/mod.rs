//! The learned masks, on the worker: the models, the preview they see,
//! and the rasters they made. A mask is made once for a shape and kept
//! until the shape or the base it was made from changes, or another
//! file is opened. Made rasters are also kept on disk, keyed by the
//! base's print (`mask_base`: the file, what made the base, the turn,
//! and the size), the model, and the shape, so opening a file again or
//! exporting it does not run the model again, and the viewport and an
//! export read one raster; so are made fills, beside them.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use greycard_ai::fill::Window;
use greycard_ai::landscape::{self, Offer, Scene};
use greycard_ai::sam::Embedding;
use greycard_ai::sam3::{self, Choice, Encodings, Picture, Presets, Sam3};
use greycard_ai::sky;
#[cfg(any(test, feature = "testing"))]
use greycard_ai::sky::Prior;
use greycard_ai::{
    Denoiser, Fill, Model, Prompt, Provider, REMOVE, REMOVE_FAST, Remove, Rgb8, Rgbf, SAM, SAM3,
    SKY, Sam, Sky, Store, Subject, refine,
};
use greycard_core::develop::noise;
use greycard_core::develop::retouch::Region;
use greycard_core::image::WorkingImage;
use greycard_edit::Edit;
use greycard_edit::retouch::FillChoice;
// The learned rasters' stages, by version, in the disk cache's keys
// below: the develop key takes the same in for an edit with such a
// mask, so the pictures kept of it are made again too.
use greycard_edit::brush::{RASTER_WIDTH, Raster, WIDE_RASTER_WIDTH, raster_height, raster_width};
use greycard_edit::key::{LANDSCAPE_PIPELINE, PART_PIPELINE, PERSON_EDGE, SKY_PIPELINE};
use greycard_edit::mask::Shape;
use greycard_edit::retouch::{Patch, Retouch};

mod card;
mod fill;
mod fill_disk;
mod mattes;
mod memory;
mod models;
mod parts;
mod rasters;
#[cfg(test)]
mod test_support;

pub use card::*;
pub use fill::*;
pub use fill_disk::*;
pub use mattes::*;
pub use memory::*;
pub use models::*;
pub use parts::*;
pub use rasters::*;

pub use crate::mask_base::{Base, Print};

/// A learned component: its adjustment's id and its index in the mask.
pub type Key = (u64, usize);

pub use crate::stages::prompted;

/// The long side of the preview the models see.
const PREVIEW: u32 = 2048;

pub struct Ai {
    store: Option<Store>,
    /// The open file, for the disk cache's key.
    file: Option<PathBuf>,
    providers: Vec<Provider>,
    subject: Option<Subject>,
    export_subject: Option<(Arc<ExportSubject>, Print)>,
    sam: Option<Sam>,
    sky: Option<Sky>,
    /// The sky's prior and the landscape's groups of base develop
    /// `stamp`, from one model run and one labeling, kept like the
    /// embedding: a pick on a Sky shape decodes again without running
    /// it, and the Landscape button, a Sky and every Landscape shape on
    /// the picture share it.
    scene: Option<(u64, Scene, Provider)>,
    /// The found sky Foliage is cut by, of base develop `stamp` at a
    /// raster size, or none where the sky's gate finds no sky.
    sky_cut: Option<SkyCut>,
    /// What the last Sky raster took, stage by stage.
    pub last_sky: Option<SkyReport>,
    fill: Option<Fill>,
    /// The generative remove, loaded at the first Fill patch it makes.
    remove: Option<Remove>,
    /// More fills of the open picture are queued behind the next one:
    /// the remove keeps its UNet open across them ([`Ai::fills_queued`]).
    fills_queued: bool,
    /// The learned denoiser loaded, by its model's id: one at a time,
    /// since each holds the GPU's memory.
    denoiser: Option<(&'static str, Denoiser)>,
    /// The tier of that denoiser when it was loaded without its fp16
    /// file for Core ML, which the store may yet fetch: loaded again
    /// once the file is here ([`Ai::denoiser`]).
    awaiting_fp16: Option<&'static str>,
    /// Fills made, by patch id and seed, with the patch, the window,
    /// the picture's print, and the engine each was made for: a seed's
    /// fill is kept when "Another" moves the patch on to the next, so
    /// undo is free. Each
    /// is kept on disk too (`fill_path`), so opening the file again
    /// does not run the model again; a failure is kept here alone.
    fills: HashMap<(u64, u32), FillMade>,
    /// Fills whose model ran and failed or was refused, by patch id and
    /// seed, with the patch, the window and why: not run again for the
    /// open file, where each develop would wait on it again, until the
    /// patch or its seed changes.
    failed: HashMap<(u64, u32), FillFailed>,
    /// Each Fill patch's window and depth ([`window_for`]), by patch
    /// id, with the patch and the picture's size they were found for:
    /// finding them reads the whole region, which a stroke across the
    /// frame makes about the frame.
    windows: HashMap<u64, (Patch, (usize, usize), Window, f32)>,
    /// What the crop shows of the open file's picture where it may
    /// reach a Fill's window, as the last walk's retouch had it
    /// ([`Ai::set_shown`]).
    shown: Option<crate::shown::Shown>,
    /// Each fill refused for the card's memory, by patch id, with the
    /// patch, its window, the card's free memory then, and why: neither
    /// counted ahead nor asked of the card again by a develop
    /// ([`Ai::still_refused`]) until something changes, so a fill the
    /// card stays short of does not bring a fill round, and a
    /// give-back, on every develop.
    refused: HashMap<u64, (Patch, Window, u64, u64, String)>,
    /// Removals of a window run at 1024 refused at 1024, by patch id,
    /// with the patch and its window, before the card was given back
    /// across the worker's models ([`Ai::card_given_back`]).
    short_at_1024: HashMap<u64, (Patch, Window)>,
    /// Those refused at 1024 with the card given back across the
    /// worker's models since: the full way at 1024 gone, each is asked
    /// again and runs at 512 where 1024 is still short
    /// ([`Ai::room_for_remove`]).
    due_at_512: HashMap<u64, (Patch, Window)>,
    /// Whether a removal at 1024 short of the card runs at 512 at once
    /// ([`Ai::set_fill_fallback`]).
    fill_fallback: bool,
    /// The preview of base develop `stamp`, and its luma.
    preview: Option<(u64, Rgb8, Vec<f32>)>,
    /// The picture the preview was made of, on the export finish's
    /// device at its full size from the preview's upload, and where its
    /// samples were: the frame's finish draws from it where its picture
    /// is that one ([`Ai::take_export_resident`]).
    export_resident: Option<(usize, greycard_viewport::export::Resident)>,
    embedding: Option<(u64, Embedding)>,
    /// The People model and its phrase table, loaded on the first part.
    sam3: Option<Sam3>,
    presets: Option<Presets>,
    /// The People model's encodings of base develop `stamp`: the
    /// preview's and its crops', dropped with the preview.
    encodings: Encodings,
    /// The people on the preview of base develop `stamp`, found once
    /// for every part and pick made on it.
    people: Option<(u64, Vec<sam3::Person>)>,
    /// What the People model sees of base develop `stamp` made at
    /// `turn`: the picture under no edit at all and turned back to the
    /// camera's own orientation, and its luma. Look-neutral and
    /// unturned, so a person's signature does not move with the
    /// exposure, the look or a turn (`PartsView`).
    parts_view: Option<PartsView>,
    /// The open file's content hash (greycard-library's), the name a
    /// Part's person records the picture they were picked on by.
    picture: Option<(PathBuf, Option<String>)>,
    /// What has been made, by component and the base's turn, with the
    /// shape it was made for and the print of the base it was made
    /// from ([`crate::mask_base::print`]).
    cache: HashMap<(Key, u8), (Shape, Print, Arc<Raster>)>,
    /// The print of the base the raster being made or read is of, set
    /// by each way in with its base: its size names the disk slot, and
    /// its hash the raster in it.
    print: Print,
    /// What has been made again on the retouched picture, by component
    /// and the base's turn, with the shape and the print of the patches
    /// it was made under ([`Retouched::print_over`]), and the base's
    /// print.
    retouched: HashMap<(Key, u8), Remade>,
    /// What the open frame's panel was last given for each component:
    /// the shape, the model asked with, and the print of the Fill
    /// patches over it, none when none is, and the print of the base it
    /// was made from. A develop whose retouch or base changes either
    /// print asks for it again ([`Ai::to_ask_again`]).
    given: HashMap<Key, Given>,
    /// The components whose second run on the retouched picture failed
    /// and were given the base's raster: tried again when a model
    /// arrives ([`Ai::retry_fallbacks`]), since the failure may be one.
    fell_back: std::collections::HashSet<Key>,
    /// The print a raster is being made again under: hashed into its
    /// disk slot, so it is kept apart from the base's.
    salt: Option<u64>,
    /// The retouched picture's kept work while the base's is in the
    /// fields, and the other way round while a shape is made again.
    other_side: Side,
    /// Whether made rasters and fills are kept on disk (`cached_path`,
    /// `fill_path`); never for a test that runs the models.
    disk: bool,
    /// Whether a denoiser tier's file for Core ML is fetched in the
    /// background when the store lacks it ([`fetch_core_ml_quietly`]);
    /// never in a test build.
    quiet_fetch: bool,
    /// The Subject matte at the raster's size, of base develop
    /// `stamp`, and the provider that made it: run once and read by a
    /// Background sharing it, so a mask with both costs the model one
    /// call, not two, whichever shape asks for it first. The provider
    /// is carried along so a hit here still says where its run
    /// happened and still turns Show mask on, as an actual run does.
    subject_matte: Option<(u64, Vec<u8>, Provider)>,
    /// A Whole person keeps SAM's edge whatever the store has: for a
    /// test to set the two edges side by side.
    #[cfg(any(test, feature = "testing"))]
    pub sams_edge_only: bool,
    /// How many times the sky model has run for a scene: for a test
    /// that the Landscape button, a Sky and the Landscape shapes share
    /// one run.
    #[cfg(any(test, feature = "testing"))]
    pub scene_runs: usize,
    /// A Fill made with no model, every value this one, by LaMa's
    /// name: for a test of when the fills are made. Below nothing, each
    /// fails as a model that will not load fails, not remembered.
    #[cfg(any(test, feature = "testing"))]
    pub fill_by_test: Option<f32>,
    /// The card's free memory as a test has it, in bytes, in place of
    /// the backend's answer; `None` leaves it not known.
    #[cfg(any(test, feature = "testing"))]
    pub free_memory_by_test: Option<u64>,
    /// What the card gets back when a test's sessions are dropped, as
    /// the test has it; counted as sessions held until then.
    #[cfg(any(test, feature = "testing"))]
    pub freed_by_test: u64,
    /// Whether the remove's UNet is held open, as a test has it.
    #[cfg(any(test, feature = "testing"))]
    pub unet_held_by_test: Option<bool>,
    /// The card's whole memory, as a test has it ([`Ai::card_whole`]).
    #[cfg(any(test, feature = "testing"))]
    pub card_by_test: Option<Option<u64>>,
    /// The card's budget each read of a test's free figure reads, kept
    /// at its most as the backend's is ([`Ai::card_offer`]).
    #[cfg(any(test, feature = "testing"))]
    pub offer_by_test: Option<u64>,
    /// The most of [`Ai::offer_by_test`] read so far, 0 for none.
    #[cfg(any(test, feature = "testing"))]
    offer_read_by_test: std::sync::atomic::AtomicU64,
    /// Each fill begun, by name, and the side it ran at
    /// ([`Ai::room_for_remove`]), a test's fill being made with no model.
    #[cfg(any(test, feature = "testing"))]
    pub(crate) ran_at_by_test: Vec<(String, usize)>,
    /// A UNet held open for a queue, as a test has it: the side it runs
    /// at and the bytes it holds of the card, given back when it is let
    /// go ([`Ai::let_go_unet_by_test`]).
    #[cfg(any(test, feature = "testing"))]
    pub unet_by_test: Option<(usize, u64)>,
    /// The last run refused for the card's memory since it was taken
    /// ([`Ai::take_short`]): an export asks again on it, and fails its
    /// item when it stays short.
    short: Option<String>,
    /// The need and the free figure, bytes, of the last removal refused
    /// for the card's memory, taken with the refusal: what the window
    /// says of it ([`Ai::take_short_figures`]).
    short_figures: Option<(u64, u64)>,
    /// A fill's model ran since the card was last given back
    /// ([`give_back_card`]).
    fills_ran: bool,
    /// A fill was refused for the card's memory since the shorts were
    /// cleared ([`Ai::take_fill_short`]).
    fill_short: bool,
    /// A learned mask was, likewise ([`Ai::take_mask_short`]), and ran
    /// on the CPU for it.
    mask_short: bool,
    /// What the worker lets go of the card when a learned mask or a
    /// removal is short of it ([`Ai::set_card_release`]).
    card_release: Option<CardRelease>,
    /// Told before a learned mask's run on the CPU for the card's
    /// memory ([`Ai::set_on_cpu`]).
    on_cpu: Option<OnCpu>,
    /// This job's learned masks run on the CPU: the card was short of
    /// them after it was given back and the engine let go of what it
    /// could ([`Ai::mask_room`]). Cleared with the shorts.
    mask_cpu: bool,
    /// Which of the learned masks' sessions were loaded on the CPU for
    /// the card's memory: dropped when the card has the room again, so
    /// the next load is the card's. Set at each load, cleared where the
    /// sessions go, and carried with a lent one.
    cpu_chosen: CpuChosen,
    /// A learned mask short of the card may run on the CPU rather than
    /// be refused ([`Ai::set_cpu_fallback`]).
    cpu_fallback: bool,
    /// How an export or a merge waits on a card that is short; none
    /// for the window's jobs ([`Ai::set_patience`]).
    patience: Option<Patience>,
    /// A patient walk met a short it gave up on: the rest of it does
    /// not wait again.
    hit_short: bool,
    /// A patient walk was refused a run for the card's memory, no
    /// fallback taking it ([`Ai::short_failed`]).
    short_failed: bool,
    /// The tiling the learned denoiser last loaded ran at, by tier
    /// ([`Ai::denoiser_tiling`]).
    denoiser_tiling: Option<(&'static str, greycard_ai::denoise::Tiling)>,
}

/// A raster made again on the retouched picture: the shape, the print
/// of the Fill patches it was made under, the base's print, and the
/// raster.
type Remade = (Shape, u64, Print, Arc<Raster>);

/// What the panel was given of a component: the shape, the model asked
/// with, the print of the Fill patches over it, and the base's print.
type Given = (Shape, Option<&'static Model>, Option<u64>, Print);

/// What the models keep of one picture, by its stamp: the preview, the
/// Object model's embedding, the sky's scene and cut, the Subject
/// matte, and the people. The base's and the retouched picture's are
/// kept apart, so a shape asked on one does not throw the other's away.
#[derive(Default)]
struct Side {
    preview: Option<(u64, Rgb8, Vec<f32>)>,
    embedding: Option<(u64, Embedding)>,
    scene: Option<(u64, Scene, Provider)>,
    sky_cut: Option<SkyCut>,
    subject_matte: Option<(u64, Vec<u8>, Provider)>,
    people: Option<(u64, Vec<sam3::Person>)>,
    parts_view: Option<PartsView>,
}

/// A raster made, and how.
pub struct Made {
    pub raster: Arc<Raster>,
    /// None when it came from the cache.
    pub provider: Option<Provider>,
    pub seconds: f64,
    /// What the status line says in place of the usual: a Sky shape
    /// on a frame with no sky, whose raster is empty; a Part whose
    /// person is not settled.
    pub note: Option<String>,
    /// A Part made empty because its person is not settled on this
    /// picture: asked about, or not on it.
    pub part: Option<Unresolved>,
}

impl Ai {
    // Not `Default`: it reads the model store, which a default should
    // not go to disk for.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            store: Store::user().ok(),
            file: None,
            providers: Vec::new(),
            subject: None,
            export_subject: None,
            sam: None,
            sky: None,
            scene: None,
            sky_cut: None,
            last_sky: None,
            fill: None,
            remove: None,
            fills_queued: false,
            denoiser: None,
            fills: HashMap::new(),
            failed: HashMap::new(),
            windows: HashMap::new(),
            shown: None,
            refused: HashMap::new(),
            short_at_1024: HashMap::new(),
            due_at_512: HashMap::new(),
            fill_fallback: false,
            preview: None,
            export_resident: None,
            embedding: None,
            sam3: None,
            presets: None,
            encodings: Encodings::new(PART_CROPS),
            people: None,
            parts_view: None,
            picture: None,
            cache: HashMap::new(),
            print: Print::EMPTY,
            retouched: HashMap::new(),
            given: HashMap::new(),
            fell_back: std::collections::HashSet::new(),
            salt: None,
            other_side: Side::default(),
            awaiting_fp16: None,
            disk: true,
            // Never in a test build, whichever constructor it uses.
            quiet_fetch: !cfg!(any(test, feature = "testing")),
            subject_matte: None,
            #[cfg(any(test, feature = "testing"))]
            sams_edge_only: false,
            #[cfg(any(test, feature = "testing"))]
            scene_runs: 0,
            #[cfg(any(test, feature = "testing"))]
            fill_by_test: None,
            #[cfg(any(test, feature = "testing"))]
            free_memory_by_test: None,
            #[cfg(any(test, feature = "testing"))]
            freed_by_test: 0,
            #[cfg(any(test, feature = "testing"))]
            unet_held_by_test: None,
            #[cfg(any(test, feature = "testing"))]
            card_by_test: None,
            #[cfg(any(test, feature = "testing"))]
            offer_by_test: None,
            #[cfg(any(test, feature = "testing"))]
            offer_read_by_test: std::sync::atomic::AtomicU64::new(0),
            #[cfg(any(test, feature = "testing"))]
            ran_at_by_test: Vec::new(),
            #[cfg(any(test, feature = "testing"))]
            unet_by_test: None,
            short: None,
            fills_ran: false,
            fill_short: false,
            mask_short: false,
            card_release: None,
            on_cpu: None,
            mask_cpu: false,
            cpu_chosen: CpuChosen::default(),
            cpu_fallback: false,
            patience: None,
            hit_short: false,
            short_failed: false,
            short_figures: None,
            denoiser_tiling: None,
        }
    }

    /// The sky prior of the last develop a Sky raster was made on.
    #[cfg(any(test, feature = "testing"))]
    pub fn sky_prior(&self) -> Option<&Prior> {
        self.scene.as_ref().map(|s| &s.1.prior)
    }

    /// Models from `store` on `providers` alone, and no file, so no
    /// disk cache: for a test that runs the models.
    #[cfg(any(test, feature = "testing"))]
    pub fn for_test(store: Store, providers: Vec<Provider>) -> Self {
        Self {
            store: Some(store),
            providers,
            disk: false,
            quiet_fetch: false,
            ..Self::new()
        }
    }

    /// The print of the open file's base under `edit` at `turn`, made
    /// at `size` ([`crate::mask_base::print`]).
    pub fn base_print(&self, edit: &Edit, turn: u8, size: crate::mask_base::Size) -> Print {
        if size == crate::mask_base::Size::Full
            && let Some((_, print)) = &self.export_subject
        {
            return *print;
        }
        crate::mask_base::print(self.file.as_deref(), edit, turn, size)
    }

    /// Another file: nothing made so far applies.
    pub fn forget(&mut self, file: Option<PathBuf>) {
        self.file = file;
        self.cache.clear();
        self.retouched.clear();
        self.given.clear();
        self.fell_back.clear();
        self.other_side = Side::default();
        self.fills.clear();
        self.failed.clear();
        self.windows.clear();
        self.shown = None;
        self.refused.clear();
        self.short_at_1024.clear();
        self.due_at_512.clear();
        self.preview = None;
        self.embedding = None;
        self.scene = None;
        self.sky_cut = None;
        self.subject_matte = None;
        self.encodings.clear();
        self.people = None;
        self.parts_view = None;
        // Its hash read again too: a file written again under its name
        // (a merge made again) is another picture.
        self.picture = None;
    }

    /// The base's kept work for the retouched picture's, or back: the
    /// People model's encodings are not kept for both, at about 2 GB,
    /// and go at each change of side.
    fn swap_side(&mut self) {
        let o = &mut self.other_side;
        std::mem::swap(&mut self.preview, &mut o.preview);
        std::mem::swap(&mut self.embedding, &mut o.embedding);
        std::mem::swap(&mut self.scene, &mut o.scene);
        std::mem::swap(&mut self.sky_cut, &mut o.sky_cut);
        std::mem::swap(&mut self.subject_matte, &mut o.subject_matte);
        std::mem::swap(&mut self.people, &mut o.people);
        std::mem::swap(&mut self.parts_view, &mut o.parts_view);
        self.encodings.clear();
    }

    /// The providers offered, as a test has them.
    #[cfg(any(test, feature = "testing"))]
    pub fn set_providers_by_test(&mut self, providers: Vec<Provider>) {
        self.providers = providers;
    }

    /// Models from `store`, with the disk cache of the rasters beside
    /// it: for a test of the reduced develop's masks.
    #[cfg(any(test, feature = "testing"))]
    pub fn for_test_on_disk(store: Store) -> Self {
        Self {
            store: Some(store),
            quiet_fetch: false,
            ..Self::new()
        }
    }
}
