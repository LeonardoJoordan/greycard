//! A single editable job, stored independently of its source media.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

static DIRECTORY: RwLock<Option<PathBuf>> = RwLock::new(None);

pub fn root() -> Option<PathBuf> {
    dirs::picture_dir().map(|pictures| pictures.join(".greycard").join("work"))
}

pub fn activate(directory: Option<PathBuf>) {
    *DIRECTORY.write().expect("workspace directory") = directory;
}

pub fn directory() -> Option<PathBuf> {
    DIRECTORY.read().expect("workspace directory").clone()
}

pub fn enabled() -> bool {
    DIRECTORY.read().expect("workspace directory").is_some()
}

pub(crate) fn sidecar_path(source: &Path) -> io::Result<PathBuf> {
    let directory = directory().ok_or_else(|| io::Error::other("no active photo work"))?;
    Ok(directory.join(format!("{}.gcd", identity(source)?)))
}

fn identity(source: &Path) -> io::Result<String> {
    let source = source.canonicalize()?;
    let metadata = fs::metadata(&source)?;
    let date = metadata.modified()?;
    let mut key = blake3::Hasher::new();
    key.update(source.as_os_str().as_encoded_bytes());
    key.update(&metadata.len().to_le_bytes());
    key.update(format!("{date:?}").as_bytes());
    Ok(key.finalize().to_hex().to_string())
}

#[derive(Deserialize, Serialize)]
pub struct Work {
    id: String,
    files: BTreeSet<String>,
}

impl Work {
    pub fn files(paths: &[PathBuf]) -> io::Result<BTreeSet<String>> {
        paths.iter().map(|path| identity(path)).collect()
    }

    pub fn load(root: &Path) -> io::Result<Option<Self>> {
        match fs::File::open(root.join("current.json")) {
            Ok(file) => {
                let work: Self = serde_json::from_reader(io::BufReader::new(file))?;
                if !valid_id(&work.id)
                    || !root
                        .join(&work.id)
                        .symlink_metadata()
                        .is_ok_and(|m| m.is_dir())
                {
                    return Err(io::Error::other("invalid photo work directory"));
                }
                Ok(Some(work))
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }

    pub fn path(&self, root: &Path) -> PathBuf {
        root.join(&self.id)
    }

    pub fn overlaps(&self, files: &BTreeSet<String>) -> bool {
        !self.files.is_disjoint(files)
    }

    pub fn resume(&mut self, root: &Path, files: BTreeSet<String>) -> io::Result<()> {
        let _lock = lock(root, Some(self))?;
        if !files.is_subset(&self.files) {
            self.files.extend(files);
            self.save(root)?;
        }
        Ok(())
    }

    pub fn start(
        root: &Path,
        files: BTreeSet<String>,
        previous: Option<Self>,
        restore: &[PathBuf],
    ) -> io::Result<Self> {
        fs::create_dir_all(root)?;
        let _lock = lock(root, previous.as_ref())?;
        let work = Self {
            id: crate::sync::new_install_id(),
            files,
        };
        let directory = work.path(root);
        fs::create_dir(&directory)?;
        for source in restore {
            if let Some(old) = crate::Sidecar::find_beside(source) {
                let key = identity(source)?;
                if work.files.contains(&key) {
                    let bytes = fs::read(old)?;
                    crate::sidecar::replace_synced(&directory.join(format!("{key}.gcd")), &bytes)?;
                }
            }
        }
        #[cfg(unix)]
        fs::File::open(&directory)?.sync_all()?;
        #[cfg(unix)]
        fs::File::open(root)?.sync_all()?;
        work.save(root)?;
        if let Some(previous) = previous {
            previous.clear(root);
        }
        Ok(work)
    }

    fn save(&self, root: &Path) -> io::Result<()> {
        crate::sidecar::replace_synced(&root.join("current.json"), &serde_json::to_vec(self)?)?;
        #[cfg(unix)]
        fs::File::open(root)?.sync_all()?;
        Ok(())
    }

    fn clear(self, root: &Path) {
        let dir = self.path(root);
        // This directory was created just for a work. Leave any files
        // a person has put here, and never follow a replacement symlink.
        let result = (|| -> io::Result<()> {
            if !fs::symlink_metadata(&dir)?.is_dir() {
                return Ok(());
            }
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let name = entry.file_name();
                if entry.file_type()?.is_file()
                    && name.to_str().is_some_and(|name| {
                        let stem = name.split('.').next().unwrap_or_default();
                        stem.len() == 64
                            && stem.bytes().all(|b| b.is_ascii_hexdigit())
                            && name.strip_prefix(stem).is_some_and(|suffix| {
                                suffix == ".gcd" || suffix.starts_with(".gcd.")
                            })
                    })
                {
                    fs::remove_file(entry.path())?;
                }
            }
            match fs::remove_dir(dir) {
                Err(err) if err.kind() == io::ErrorKind::DirectoryNotEmpty => Ok(()),
                result => result,
            }
        })();
        if let Err(err) = result {
            log::warn!("could not clear old Greycard work: {err}");
        }
    }
}

fn valid_id(id: &str) -> bool {
    id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Pin the active store while an export is using its files. A second
/// editor can open the job, but cannot replace it during the export.
pub fn hold_for_export(dir: &Path) -> io::Result<fs::File> {
    let root = root().ok_or_else(|| io::Error::other("Pictures folder unavailable"))?;
    let file = lock_file(&root)?;
    file.try_lock_shared().map_err(io::Error::from)?;
    if Work::load(&root)?.is_none_or(|work| work.path(&root) != dir) {
        return Err(io::Error::other("the photo work changed before export"));
    }
    Ok(file)
}

fn lock_file(root: &Path) -> io::Result<fs::File> {
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join(".lock"))
}

fn lock(root: &Path, previous: Option<&Work>) -> io::Result<fs::File> {
    let file = lock_file(root)?;
    file.try_lock().map_err(io::Error::from)?;
    if Work::load(root)?.as_ref().map(|w| &w.id) != previous.map(|w| &w.id) {
        return Err(io::Error::other(
            "the current work changed in another window",
        ));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_work_clears_only_managed_edits_and_never_changes_the_sources() {
        let scratch = crate::testing::scratch("workspace");
        let source = scratch.join("source");
        fs::create_dir(&source).unwrap();
        let first = source.join("A01_0001.JPG");
        fs::write(&first, b"first photo").unwrap();
        let portable = crate::Sidecar::path_for(&first);
        fs::write(&portable, b"portable edit").unwrap();
        let root = scratch.join("work");
        let files = Work::files(std::slice::from_ref(&first)).unwrap();
        let key = files.first().unwrap();
        let first_work =
            Work::start(&root, files.clone(), None, std::slice::from_ref(&first)).unwrap();
        let old = first_work.path(&root);
        assert_eq!(
            fs::read(old.join(format!("{key}.gcd"))).unwrap(),
            b"portable edit"
        );
        fs::write(old.join("notes.txt"), "keep me").unwrap();
        let mut reopened = Work::load(&root).unwrap().unwrap();
        assert!(reopened.overlaps(&files));
        reopened.resume(&root, files.clone()).unwrap();
        // A different photo with the same name receives another identity.
        let other = scratch.join("A01_0001.JPG");
        fs::copy(&first, &other).unwrap();
        let other_files = Work::files(&[other]).unwrap();
        assert!(!reopened.overlaps(&other_files));
        let fresh = Work::start(&root, other_files, Some(reopened), &[]).unwrap();
        assert!(fs::read_dir(fresh.path(&root)).unwrap().next().is_none());
        assert!(!old.join(format!("{key}.gcd")).exists());
        assert_eq!(fs::read(old.join("notes.txt")).unwrap(), b"keep me");
        assert_eq!(fs::read(&first).unwrap(), b"first photo");
        assert_eq!(fs::read(portable).unwrap(), b"portable edit");
    }

    #[test]
    fn a_stale_confirmation_cannot_clear_a_different_work() {
        let root = crate::testing::scratch("workspace-stale");
        let current = Work::start(&root, BTreeSet::new(), None, &[]).unwrap();
        assert!(Work::start(&root, BTreeSet::new(), None, &[]).is_err());
        assert_eq!(Work::load(&root).unwrap().unwrap().id, current.id);
    }
}
