//! Save panel changes to the selection as edit states. Only the open
//! frame goes through the panel's develop and redraw path.

use std::collections::HashSet;

use greycard_edit::camera::ProfileChoice;
use greycard_edit::{Edit, Order, WhiteBalance};
use serde_json::Value;

use crate::versions::Key;
use crate::{App, State};

pub(crate) struct Selection {
    source: Key,
    targets: HashSet<Key>,
}

impl Selection {
    pub(crate) fn has_targets(&self) -> bool {
        !self.targets.is_empty()
    }
}

pub(crate) fn remember(st: &mut State, app: &App) {
    if st.develop.batch_edit.is_some()
        || st.culling.cull.is_some()
        || app.get_grid_open()
        || crate::panel::queue_view::frozen(st)
    {
        return;
    }
    let Some((current, source)) = st.current.and_then(|c| Some((c, st.key_of(c)?))) else {
        return;
    };
    if !crate::rows::panel_is_frames(st, current) {
        return;
    }
    let targets = crate::panel::browser::chosen_frames(st)
        .into_iter()
        .filter(|&c| c != current)
        .filter_map(|c| st.key_of(c))
        .collect();
    st.develop.batch_edit = Some(Selection { source, targets });
}

/// Commit the current value before a different selection, a preset, or
/// the export snapshots the edits. A timer later sees the same edit.
pub(crate) fn flush(st: &mut State, app: &App) {
    let Some(selection) = &st.develop.batch_edit else {
        return;
    };
    st.develop.save_timer.stop();
    if st.current.and_then(|c| st.key_of(c)).as_ref() != Some(&selection.source) {
        st.develop.batch_edit = None;
        return;
    }
    let edit = super::edit::read_edit(app, &st.develop.edit, st.develop.target);
    super::edit::save_edit(st, edit);
}

pub(crate) fn apply(
    st: &mut State,
    c: usize,
    selection: Selection,
    before: &Edit,
    after: &Edit,
    order: Order,
) {
    if selection.targets.is_empty() || st.key_of(c).as_ref() != Some(&selection.source) {
        return;
    }
    let Some(app) = st.window.app.upgrade() else {
        return;
    };
    let exposure = (before.light.exposure != after.light.exposure).then_some(after.light.exposure);
    let white = before.white_balance != after.white_balance;
    // Avoid serializing the full edit for every frame in the common
    // case of an exposure or white-balance adjustment alone.
    let mut controls = before.clone();
    controls.light.exposure = after.light.exposure;
    controls.white_balance = after.white_balance.clone();
    let other = (controls != *after).then(|| (other_values(&controls), other_values(after)));
    let profile = match &after.camera.profile {
        ProfileChoice::Named(name) if before.camera.profile != after.camera.profile => {
            greycard_edit_io::profiles::list()
                .into_iter()
                .find(|entry| &entry.name == name && entry.unique_camera_model.is_some())
        }
        _ => None,
    };
    let targets: Vec<_> = (0..st.cells.len())
        .filter(|&i| {
            st.key_of(i)
                .is_some_and(|key| selection.targets.contains(&key))
        })
        .collect();
    let targets = crate::rows::load_frames(st, &app, &targets);
    let mut changed = Vec::new();
    let label = greycard_edit::history::sync_label(&crate::panel::browser::file_name(
        &selection.source.path,
    ));
    for target in targets {
        let Some(mut edited) = st.line(target).and_then(|line| line.ready().cloned()) else {
            continue;
        };
        if let Some((Some(old), Some(new))) = &other {
            let camera = edited.camera.clone();
            let demosaic = edited.demosaic;
            let Ok(mut value) = serde_json::to_value(&edited) else {
                continue;
            };
            copy_changes(old, new, &mut value);
            let Ok(updated) = serde_json::from_value::<Edit>(value) else {
                continue;
            };
            edited = updated;
            if let Some(path) = st.path_at(target) {
                if let Some(profile) = &profile {
                    let body = greycard_core::decode::probe_path(path).ok();
                    if !greycard_engine::preset_fit::profile_fits(
                        Some(profile),
                        body.as_ref().map(greycard_engine::preset_fit::probed_body),
                    ) {
                        edited.camera = camera;
                    }
                }
                if edited.demosaic != demosaic
                    && let Ok(Some(mosaic)) = greycard_core::decode::mosaic_path(path)
                    && !edited.demosaic.method().takes_kind(mosaic)
                {
                    edited.demosaic = demosaic;
                }
            }
        }
        if let Some(exposure) = exposure {
            edited.light.exposure = exposure;
        }
        if white && let Some(path) = st.path_at(target) {
            let value = copy_white(
                &before.white_balance,
                &after.white_balance,
                &edited.white_balance,
            );
            let picture = greycard_core::picture::is_picture_path(path);
            edited.white_balance = greycard_edit::white::landing(&value, picture, || {
                greycard_engine::preset_fit::as_shot_at(path, &edited.camera)
            })
            .unwrap_or(edited.white_balance);
        }
        if edited.adjustments.len() > greycard_edit::MAX_MASKS {
            continue;
        }
        if st.sidecar_at(target).is_some_and(|s| !s.read_only())
            && let Some(mut line) = st.line_mut(target)
            && greycard_edit::Order::during(order, || line.record_as(edited, Some(label.clone())))
        {
            changed.push(target);
        }
    }
    let files = st.files_of(&changed);
    crate::sidecars::write_files(st, &files);
    for target in changed {
        super::browser::show_badges(st, &app, target);
    }
}

fn other_values(edit: &Edit) -> Option<Value> {
    let mut value = serde_json::to_value(edit).ok()?;
    let object = value.as_object_mut()?;
    for field in [
        "version",
        "process",
        "frame_pending",
        "placed_under",
        "white_balance",
    ] {
        object.remove(field);
    }
    object.get_mut("light")?.as_object_mut()?.remove("exposure");
    Some(value)
}

fn copy_white(before: &WhiteBalance, after: &WhiteBalance, target: &WhiteBalance) -> WhiteBalance {
    use WhiteBalance::{AsShot, Custom, Offset};
    let changed =
        |before: &f64, after: &f64, target: &f64| if before == after { *target } else { *after };
    match (before, after, target) {
        (
            Custom {
                temperature: a,
                tint: x,
            },
            Custom {
                temperature: b,
                tint: y,
            },
            Custom { temperature, tint },
        ) => Custom {
            temperature: changed(a, b, temperature),
            tint: changed(x, y, tint),
        },
        (Offset { mired: a, tint: x }, Offset { mired: b, tint: y }, Offset { mired, tint }) => {
            WhiteBalance::offset_of(changed(a, b, mired), changed(x, y, tint))
        }
        (AsShot, Offset { mired: b, tint: y }, Offset { mired, tint }) => {
            WhiteBalance::offset_of(changed(&0.0, b, mired), changed(&0.0, y, tint))
        }
        _ => after.clone(),
    }
}

/// Copy changed fields, retaining independent settings in the target.
fn copy_changes(before: &Value, after: &Value, target: &mut Value) {
    if before == after {
        return;
    }
    match (before, after, target) {
        (Value::Object(a), Value::Object(b), Value::Object(target)) => {
            for key in a.keys().filter(|key| !b.contains_key(*key)) {
                target.remove(key);
            }
            for (key, value) in b {
                if a.get(key) == Some(value) {
                    continue;
                }
                match (a.get(key), target.get_mut(key)) {
                    (Some(old), Some(existing)) => copy_changes(old, value, existing),
                    _ => {
                        target.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        (Value::Array(a), Value::Array(b), Value::Array(target))
            if a.iter().chain(b).all(|v| v.get("id").is_some()) =>
        {
            copy_records(a, b, target);
        }
        (Value::Array(a), Value::Array(b), Value::Array(target))
            if a.len() == b.len() && b.len() == target.len() =>
        {
            for ((old, new), existing) in a.iter().zip(b).zip(target) {
                copy_changes(old, new, existing);
            }
        }
        (_, after, target) => *target = after.clone(),
    }
}

fn same_record(a: &Value, b: &Value) -> bool {
    if a.get("name").is_some() {
        a.get("name") == b.get("name")
    } else {
        a.get("name") == b.get("name")
            && a.get("method") == b.get("method")
            && a.get("points") == b.get("points")
            && a.get("strokes") == b.get("strokes")
    }
}

fn record_index(values: &[Value], previous: &Value) -> Option<usize> {
    if let Some(index) = values
        .iter()
        .position(|value| value.get("id") == previous.get("id") && same_record(value, previous))
    {
        return Some(index);
    }
    let mut matches = values
        .iter()
        .enumerate()
        .filter(|(_, v)| same_record(v, previous));
    let (first, _) = matches.next()?;
    matches.next().is_none().then_some(first)
}

fn copy_records(before: &[Value], after: &[Value], target: &mut Vec<Value>) {
    for old in before {
        if !after.iter().any(|v| v.get("id") == old.get("id"))
            && let Some(index) = record_index(target, old)
        {
            target.remove(index);
        }
    }
    for new in after {
        let previous = before.iter().find(|v| v.get("id") == new.get("id"));
        if previous == Some(new) {
            continue;
        }
        if let Some(old) = previous
            && let Some(index) = record_index(target, old)
        {
            copy_changes(old, new, &mut target[index]);
            continue;
        }
        let mut added = new.clone();
        if target.iter().any(|v| v.get("id") == new.get("id")) {
            let next = target
                .iter()
                .chain(after)
                .filter_map(|v| v["id"].as_u64())
                .max()
                .unwrap_or_default()
                + 1;
            added["id"] = next.into();
        }
        target.push(added);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{folder, state_for, window};

    #[test]
    fn exposure_is_committed_to_the_selection_at_the_time_of_the_change() {
        let app = window(3);
        let (state, _) = state_for(&app, folder(3));
        let mut other = Edit::default();
        other.light.tone.contrast = 0.45;
        state.borrow_mut().sidecars[1].record(other);
        app.invoke_select(0);
        state.borrow_mut().views.picked = vec![0, 1];
        app.set_exposure(0.7);
        app.invoke_view_changed();
        {
            let mut st = state.borrow_mut();
            st.views.picked = vec![0, 2];
            super::super::browser::show_set(&mut st, &app);
            assert_eq!(st.sidecars[0].current().light.exposure, 0.7);
            assert_eq!(st.sidecars[1].current().light.exposure, 0.7);
            assert_eq!(st.sidecars[1].current().light.tone.contrast, 0.45);
            assert_eq!(st.sidecars[2].current().light.exposure, 0.0);
        }
    }

    #[test]
    fn a_changed_mask_keeps_other_masks_and_their_settings() {
        use serde_json::json;
        let before = json!([{"id": 1, "name": "Subject", "opacity": 1.0, "enabled": true}]);
        let after = json!([{"id": 1, "name": "Subject", "opacity": 0.5, "enabled": true}]);
        let mut target = json!([
            {"id": 1, "name": "Sky", "opacity": 1.0, "enabled": true},
            {"id": 2, "name": "Subject", "opacity": 1.0, "enabled": false},
        ]);
        copy_changes(&before, &after, &mut target);
        assert_eq!(target[0]["opacity"], 1.0);
        assert_eq!(target[1]["opacity"], 0.5);
        assert_eq!(target[1]["enabled"], false);
    }
}
