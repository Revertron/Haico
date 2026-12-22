//! What the model has read of each project file in one chat, so it can't replace a file it has
//! not seen, or has seen only in an older version.
//!
//! Only replacing is checked, and `replace_all`: an ordinary edit names the exact text it
//! changes, which has to be in the file once, so it can't lose what the model doesn't know of.

use crate::files::Written;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// One chat's reads. Shared by the controller, which forgets them when the history they are in
/// is cut or summarized, and the chat's running turn. Lives as long as the app.
pub type SharedSeen = Arc<Mutex<Seen>>;

#[derive(Default)]
pub struct Seen {
    files: HashMap<PathBuf, Read>,
    /// What append_to_file has added, by file and the text's hash.
    added: HashSet<(PathBuf, u64)>,
    /// What the last call wrote, for the chat to record; taken as soon as the call is done.
    pub written: Option<Written>,
}

struct Read {
    /// Of the file's bytes, not its time: on Windows a stat taken right after a write can give
    /// the older time, and in haico the tool's own write then looked like somebody else's.
    hash: u64,
    /// The lines read so far, from 1, both ends included.
    ranges: Vec<(usize, usize)>,
    /// Every line has been read, or the model wrote the file itself.
    whole: bool,
}

/// The lines one read_file call showed.
pub struct Shown {
    pub from: usize,
    pub to: usize,
    pub total: usize,
    /// A line was too long to show in full, so the model doesn't know all of these.
    pub cut: bool,
}

/// A file's contents as a number (FNV-1a). Written out here because `changes.rs` keeps it in
/// the chat file, and the standard library's hasher may change from one Rust to the next.
pub fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
}

impl Seen {
    pub fn read(&mut self, file: &Path, bytes: &[u8], shown: Shown) {
        let hash = hash(bytes);
        let entry = self.files.entry(file.to_path_buf()).or_insert(Read { hash, ranges: Vec::new(), whole: false });
        if entry.hash != hash {
            // The lines read before were another version's.
            *entry = Read { hash, ranges: Vec::new(), whole: false };
        }
        if shown.cut {
            return;
        }
        entry.ranges.push((shown.from, shown.to));
        entry.ranges.sort_unstable();
        let mut next = 1;
        for &(from, to) in &entry.ranges {
            if from > next {
                break;
            }
            next = next.max(to + 1);
        }
        entry.whole |= next > shown.total;
    }

    /// The model replaced the file's contents, so it knows all of it.
    pub fn wrote(&mut self, file: &Path, bytes: &[u8]) {
        self.files.insert(file.to_path_buf(), Read { hash: hash(bytes), ranges: Vec::new(), whole: true });
    }

    /// The model changed part of the file: what it knew of it, it still knows.
    pub fn edited(&mut self, file: &Path, before: &[u8], after: &[u8]) {
        if let Some(entry) = self.files.get_mut(file) {
            entry.whole &= entry.hash == hash(before);
            entry.hash = hash(after);
            // Line numbers have moved.
            entry.ranges.clear();
        }
    }

    /// Whether a file with these contents may be replaced; Err says what to do first.
    pub fn may_replace(&self, file: &Path, shown: &str, bytes: &[u8]) -> Result<(), String> {
        let Some(entry) = self.files.get(file) else {
            return Err(format!("{shown} exists and you have not read it in this conversation. Read it first."));
        };
        if entry.hash != hash(bytes) {
            return Err(format!(
                "{shown} has changed since you last read it (the user or a command changed it). Read it again first."
            ));
        }
        if !entry.whole {
            return Err(format!(
                "You have read only part of {shown}, and the rest would be lost. Read all of it first, or change just \
                 the part you mean with edit_file."
            ));
        }
        Ok(())
    }

    pub fn added(&mut self, file: &Path, text: &str) {
        self.added.insert((file.to_path_buf(), hash(text.trim().as_bytes())));
    }

    /// Whether the model has added this text to the file before and it is still there. Models
    /// make a round's writes a second time; a write_file does no harm then, but a sub-agent on
    /// Qwen left its line in a shared file twice, where it could not take it out again.
    pub fn has_added(&self, file: &Path, text: &str, on_disk: &str) -> bool {
        self.added.contains(&(file.to_path_buf(), hash(text.trim().as_bytes()))) && on_disk.contains(text.trim())
    }

    pub fn forget(&mut self) {
        self.files.clear();
        self.added.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(from: usize, to: usize, total: usize) -> Shown {
        Shown { from, to, total, cut: false }
    }

    #[test]
    fn a_file_is_replaced_only_once_all_of_its_current_version_was_read() {
        let (mut seen, file) = (Seen::default(), Path::new("a.txt"));
        let check = |seen: &Seen, bytes: &[u8]| seen.may_replace(file, "a.txt", bytes);
        assert!(check(&seen, b"v1").unwrap_err().contains("have not read it"));
        // In parts, in any order.
        seen.read(file, b"v1", lines(6, 10, 10));
        assert!(check(&seen, b"v1").unwrap_err().contains("only part"));
        seen.read(file, b"v1", lines(1, 5, 10));
        assert!(check(&seen, b"v1").is_ok());
        assert!(check(&seen, b"v2").unwrap_err().contains("has changed"));
        // Part of a new version doesn't count with the rest of the old one.
        seen.read(file, b"v2", lines(1, 5, 10));
        assert!(check(&seen, b"v2").unwrap_err().contains("only part"));
        // A line that was cut short was not read.
        seen.read(file, b"v2", Shown { from: 1, to: 10, total: 10, cut: true });
        assert!(check(&seen, b"v2").is_err());
    }

    #[test]
    fn the_models_own_changes_keep_what_it_knows() {
        let (mut seen, file) = (Seen::default(), Path::new("a.txt"));
        seen.wrote(file, b"v1");
        seen.edited(file, b"v1", b"v2");
        assert!(seen.may_replace(file, "a.txt", b"v2").is_ok());
        // An edit on top of somebody else's change: the model has not seen that one.
        seen.edited(file, b"v3", b"v4");
        assert!(seen.may_replace(file, "a.txt", b"v4").is_err());
        seen.forget();
        assert!(seen.may_replace(file, "a.txt", b"v4").unwrap_err().contains("have not read it"));
    }
}
