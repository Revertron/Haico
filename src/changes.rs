//! What the model's file tools changed in a project, and taking it back.
//!
//! Every write keeps what the file held before it (`Store::save_checkpoint`), so the files can
//! be put back to how they were before any message of the chat. Changes made by commands are
//! not known here.

use crate::files::Written;
use crate::seen::hash;
use crate::store::{Change, Chat, Store, same_path, spelled};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// One changed file of a chat: what is on disk against what was there before the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileChange {
    pub path: String,
    pub created: bool,
    pub added: usize,
    pub removed: usize,
    pub diff: String,
}

/// What undoing would do to one file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Undo {
    pub path: String,
    /// The model created it, so it goes.
    pub delete: bool,
    /// It has been changed since by the user or a command, which undoing would lose too.
    pub changed_since: bool,
    checkpoint: Option<String>,
}

/// A write as the chat keeps it, its old contents saved.
pub fn record(store: &Store, chat_id: &str, written: Written) -> anyhow::Result<Change> {
    let before = written.before.as_deref().map(|bytes| store.save_checkpoint(chat_id, bytes)).transpose()?;
    let (diff, added, removed) = diff(&written.path, written.before.as_deref(), Some(&written.after));
    let (path, after, at) = (written.path, hash(&written.after), written.at);
    Ok(Change { path, before, after, at, diff, added, removed, undone: false, kept: false })
}

/// The unified diff between two versions of a file, and its added and removed lines; None is
/// a file that isn't there.
fn diff(path: &str, before: Option<&[u8]>, after: Option<&[u8]>) -> (String, usize, usize) {
    // In LF, or a change of line endings alone would show as every line changed.
    let text = |bytes: Option<&[u8]>| String::from_utf8_lossy(bytes.unwrap_or_default()).replace("\r\n", "\n");
    let (old, new) = (text(before), text(after));
    let diff = similar::TextDiff::from_lines(old.as_str(), new.as_str());
    let count = |tag| diff.iter_all_changes().filter(|c| c.tag() == tag).count();
    let (added, removed) = (count(similar::ChangeTag::Insert), count(similar::ChangeTag::Delete));
    let name = |side: &str, there: bool| if there { format!("{side}/{path}") } else { "/dev/null".to_string() };
    let (from, to) = (name("a", before.is_some()), name("b", after.is_some()));
    (diff.unified_diff().context_radius(3).header(&from, &to).to_string(), added, removed)
}

/// The changes from message `from` on that are still in place, oldest first: by when they were
/// made, since sub-agents side by side can have added to one file in any order.
fn standing(chat: &Chat, from: usize) -> impl Iterator<Item = &Change> {
    let calls = chat.messages.iter().skip(from).flat_map(|m| &m.tool_calls);
    let mut changes: Vec<&Change> = calls.flat_map(|c| &c.changes).filter(|c| !c.undone).collect();
    // Those saved before they were numbered have 0, and stay first in the order they are in.
    changes.sort_by_key(|c| c.at);
    changes.into_iter()
}

pub fn any_standing(chat: &Chat, from: usize) -> bool {
    standing(chat, from).next().is_some()
}

/// Where a change's file is; None for a path that leads out of the project, which a chat file
/// edited by hand could hold.
fn on_disk(root: &Path, path: &str) -> Option<PathBuf> {
    let root = root.canonicalize().ok()?;
    crate::files::resolve(&root, path).ok().map(|(file, _)| file)
}

/// Every file of the chat that still differs from what it was before the model changed it,
/// leaving out the changes the user has marked as reviewed. Reads the files, so it blocks.
pub fn of_chat(chat: &Chat, store: &Store) -> Vec<FileChange> {
    let Some(root) = &chat.project else { return Vec::new() };
    let mut done = HashSet::new();
    let mut list = Vec::new();
    for change in standing(chat, 0).filter(|c| !c.kept) {
        // The first change of a file knows what it was before all of them.
        if !done.insert(spelled(Path::new(&change.path))) {
            continue;
        }
        let before = change.before.as_ref().and_then(|name| store.checkpoint(&chat.id, name).ok());
        let after = on_disk(root, &change.path).and_then(|file| std::fs::read(file).ok());
        if before == after {
            continue;
        }
        let (diff, added, removed) = diff(&change.path, before.as_deref(), after.as_deref());
        list.push(FileChange { path: change.path.clone(), created: change.before.is_none(), added, removed, diff });
    }
    list
}

/// What it takes to put the files back to how they were before message `from`.
pub fn plan(chat: &Chat, from: usize) -> Vec<Undo> {
    let Some(root) = &chat.project else { return Vec::new() };
    let mut list: Vec<(Undo, u64)> = Vec::new();
    for change in standing(chat, from) {
        match list.iter_mut().find(|(u, _)| same_path(Path::new(&u.path), Path::new(&change.path))) {
            Some((_, after)) => *after = change.after,
            None => {
                let checkpoint = change.before.clone();
                let undo = Undo { path: change.path.clone(), delete: checkpoint.is_none(), changed_since: false, checkpoint };
                list.push((undo, change.after));
            }
        }
    }
    list.into_iter()
        .map(|(mut undo, after)| {
            let now = on_disk(root, &undo.path).and_then(|file| std::fs::read(file).ok());
            undo.changed_since = match now {
                Some(bytes) => hash(&bytes) != after,
                // Gone already: nothing is lost by deleting it, but bringing it back is news.
                None => !undo.delete,
            };
            undo
        })
        .collect()
}

/// Carries out a plan and marks the changes it took back. Gives the files put back, and what
/// went wrong with the others, whose changes still stand.
pub fn undo(chat: &mut Chat, from: usize, plan: &[Undo], store: &Store) -> (Vec<String>, Vec<String>) {
    let (mut undone, mut failed) = (Vec::new(), Vec::new());
    let Some(root) = chat.project.clone() else { return (undone, failed) };
    for item in plan {
        match put_back(&root, &chat.id, item, store) {
            Ok(()) => undone.push(item.path.clone()),
            Err(e) => failed.push(format!("{}: {e:#}", item.path)),
        }
    }
    for change in chat.messages.iter_mut().skip(from).flat_map(|m| &mut m.tool_calls).flat_map(|c| &mut c.changes) {
        if undone.iter().any(|p| same_path(Path::new(p), Path::new(&change.path))) {
            change.undone = true;
        }
    }
    (undone, failed)
}

fn put_back(root: &Path, chat_id: &str, item: &Undo, store: &Store) -> anyhow::Result<()> {
    let file = on_disk(root, &item.path).ok_or_else(|| anyhow::anyhow!("it is not in the project folder"))?;
    let Some(name) = &item.checkpoint else {
        return match std::fs::remove_file(&file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        };
    };
    let bytes = store.checkpoint(chat_id, name)?;
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    Ok(std::fs::write(&file, bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{Message, ToolCall};

    struct Fixture {
        store: Store,
        chat: Chat,
        root: PathBuf,
    }

    impl Fixture {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("haico-changes-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let root = dir.join("project");
            std::fs::create_dir_all(&root).unwrap();
            let chat = Chat { id: "c1".into(), project: Some(root.clone()), ..Default::default() };
            Fixture { store: Store::at(dir), chat, root }
        }

        /// A message whose call writes `after` into a file.
        fn write(&mut self, path: &str, after: &str) {
            let file = self.root.join(path);
            let before = std::fs::read(&file).ok();
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(&file, after).unwrap();
            let written = Written { path: path.into(), before, after: after.into(), at: 0 };
            let change = record(&self.store, &self.chat.id, written).unwrap();
            let call = ToolCall { changes: vec![change], ..Default::default() };
            self.chat.messages.push(Message { tool_calls: vec![call], ..Message::assistant() });
        }

        fn read(&self, path: &str) -> Option<String> {
            std::fs::read_to_string(self.root.join(path)).ok()
        }

        fn undo(&mut self, from: usize) -> Vec<String> {
            let plan = plan(&self.chat, from);
            undo(&mut self.chat, from, &plan, &self.store).0
        }
    }

    #[test]
    fn files_go_back_to_before_a_message_and_the_rest_stands() {
        let mut f = Fixture::new("undo");
        std::fs::write(f.root.join("a.txt"), "one\r\n").unwrap();
        f.write("a.txt", "two\r\n");
        f.write("a.txt", "three\r\n");
        f.write("sub/new.txt", "hi\n");
        // Several changes of a file show as one, against what it was before all of them.
        let all = of_chat(&f.chat, &f.store);
        assert_eq!(all.iter().map(|c| (c.path.as_str(), c.created, c.added, c.removed)).collect::<Vec<_>>(), [
            ("a.txt", false, 1, 1),
            ("sub/new.txt", true, 1, 0)
        ]);
        assert!(all[0].diff.contains("-one\n+three"), "{}", all[0].diff);

        assert_eq!(f.undo(1), ["a.txt", "sub/new.txt"]);
        assert_eq!(f.read("a.txt").unwrap(), "two\r\n");
        assert!(f.read("sub/new.txt").is_none());
        assert_eq!(of_chat(&f.chat, &f.store).len(), 1);
        assert_eq!(f.undo(0), ["a.txt"]);
        assert_eq!(f.read("a.txt").unwrap(), "one\r\n");
        assert!(!any_standing(&f.chat, 0) && of_chat(&f.chat, &f.store).is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn files_whose_names_differ_in_case_are_undone_each_by_itself() {
        let mut f = Fixture::new("case");
        f.write("Makefile", "a\n");
        f.write("makefile", "b\n");
        assert_eq!(of_chat(&f.chat, &f.store).len(), 2);
        assert_eq!(f.undo(0), ["Makefile", "makefile"]);
        assert!(f.read("Makefile").is_none() && f.read("makefile").is_none());
    }

    #[test]
    fn changes_are_undone_by_when_they_were_made_not_by_whose_they_are() {
        let mut f = Fixture::new("order");
        f.write("shared.md", "second\n");
        f.write("shared.md", "second\nfirst\n");
        // The later call's sub-agent was the first to write.
        for (message, at) in f.chat.messages.iter_mut().zip([1, 2]) {
            message.tool_calls[0].changes[0].at = at;
        }
        f.chat.messages.reverse();
        assert!(!plan(&f.chat, 0)[0].changed_since);
        assert_eq!(f.undo(0), ["shared.md"]);
        assert!(f.read("shared.md").is_none(), "it was not there before either of them");
    }

    #[test]
    fn a_plan_says_what_somebody_else_changed_since() {
        let mut f = Fixture::new("since");
        f.write("mine.txt", "a\n");
        f.write("yours.txt", "a\n");
        std::fs::write(f.root.join("yours.txt"), "edited by hand\n").unwrap();
        let since: Vec<bool> = plan(&f.chat, 0).iter().map(|u| u.changed_since).collect();
        assert_eq!(since, [false, true]);
    }

    #[test]
    fn reviewed_changes_leave_the_list_but_can_still_be_undone() {
        let mut f = Fixture::new("kept");
        f.write("a.txt", "a\n");
        for call in f.chat.messages.iter_mut().flat_map(|m| &mut m.tool_calls) {
            call.changes[0].kept = true;
        }
        f.write("a.txt", "a\nb\n");
        // Only what came after the review, against what was reviewed.
        let left = of_chat(&f.chat, &f.store);
        assert_eq!((left[0].added, left[0].removed), (1, 0));
        assert_eq!(f.undo(0), ["a.txt"]);
        assert!(f.read("a.txt").is_none());
    }

    #[test]
    fn a_path_out_of_the_project_is_not_touched() {
        let mut f = Fixture::new("escape");
        f.write("a.txt", "a\n");
        let outside = f.root.parent().unwrap().join("outside.txt");
        std::fs::write(&outside, "safe").unwrap();
        f.chat.messages[0].tool_calls[0].changes[0].path = "../outside.txt".into();
        let plan = plan(&f.chat, 0);
        let (undone, failed) = undo(&mut f.chat, 0, &plan, &f.store);
        assert!(undone.is_empty() && failed.len() == 1, "{failed:?}");
        assert!(outside.exists());
    }
}
