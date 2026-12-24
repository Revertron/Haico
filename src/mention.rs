//! Files and folders of the project named in a message with an @: finding the names in the
//! text, reading what they name for the model, and what the composer's list offers.

use crate::files::{self, Picture};
use crate::seen::Seen;
use crate::store::Mention;
use std::ops::Range;
use std::path::Path;

/// Where a mention may start: at the start of a word, so an email address holds none.
fn starts_word(before: &str) -> bool {
    before.chars().next_back().is_none_or(|c| c.is_whitespace() || "([{\"'`".contains(c))
}

/// The mention starting at the @ at `at`: the name, and where it ends. A name with spaces is in
/// quotes; one whose closing quote is still to come runs to the end of its line.
fn name_at(text: &str, at: usize) -> (&str, usize) {
    let rest = &text[at + 1..];
    if let Some(quoted) = rest.strip_prefix('"') {
        let end = quoted.find(['"', '\n']).unwrap_or(quoted.len());
        let closed = usize::from(quoted[end..].starts_with('"'));
        return (&quoted[..end], at + 2 + end + closed);
    }
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    (&rest[..end], at + 1 + end)
}

fn mentions(text: &str) -> impl Iterator<Item = (Range<usize>, &str)> {
    let mut from = 0;
    std::iter::from_fn(move || {
        loop {
            let at = from + text[from..].find('@')?;
            if starts_word(&text[..at]) {
                let (name, end) = name_at(text, at);
                from = end;
                return Some((at..end, name));
            }
            from = at + 1;
        }
    })
}

/// The mention the cursor is in: its whole range, and its name up to the cursor.
pub fn typed(text: &str, cursor: usize) -> Option<(Range<usize>, String)> {
    let (range, _) = mentions(text).find(|(r, _)| r.start < cursor && cursor <= r.end)?;
    let name = text[range.start + 1..cursor].trim_start_matches('"');
    // Past a closing quote the name is done.
    (!name.ends_with('"')).then(|| (range, name.to_string()))
}

/// A name as it is written into the text.
pub fn written(path: &str) -> String {
    if path.contains(char::is_whitespace) { format!("@\"{path}\"") } else { format!("@{path}") }
}

/// Reads what a message names, once each. What names nothing in the project is left alone: an @
/// has other uses. `keep` puts an image with the chat's, and gives the name it got.
pub fn read(
    root: &Path,
    text: &str,
    seen: &mut Seen,
    max_image_mb: u64,
    keep: impl Fn(&Picture) -> anyhow::Result<String>,
) -> Vec<Mention> {
    let mut found: Vec<Mention> = Vec::new();
    for (_, name) in mentions(text) {
        // As typed by hand: "see @src/main.rs:12, please".
        let bare = name.trim_end_matches([',', '.', ';', ':', '!', '?', ')', ']', '}', '"', '\'', '`']);
        let file = bare.split_once(':').map_or(bare, |(file, _)| file);
        // Dots alone would name the project itself.
        let tries = [name, bare, file].into_iter().filter(|n| n.contains(char::is_alphanumeric));
        let mention = tries.into_iter().find_map(|n| files::mentioned(root, n, seen, max_image_mb));
        let Some((mut mention, picture)) = mention.filter(|(m, _)| !found.iter().any(|f| f.path == m.path)) else { continue };
        match picture.as_ref().map(&keep) {
            Some(Ok(name)) => mention.image = Some(name),
            Some(Err(e)) => mention = Mention::not_sent(mention.path, format!("{e:#}")),
            None => {}
        }
        found.push(mention);
    }
    found
}

/// The mentions as the model gets them, with the message.
pub fn for_model(mentions: &[Mention]) -> Option<String> {
    let part = |skills: bool, what: &str| {
        let texts: Vec<&str> = mentions.iter().filter(|m| m.is_skill() == skills).map(|m| m.text.trim_end()).collect();
        (!texts.is_empty()).then(|| format!("[haico] {what}\n\n{}", texts.join("\n\n")))
    };
    let parts = [
        part(false, "What the message names with an @, read from the project as it was sent:"),
        part(true, "The message starts a skill with its /name. Follow its instructions:"),
    ];
    let parts: Vec<String> = parts.into_iter().flatten().collect();
    (!parts.is_empty()).then(|| parts.join("\n\n"))
}

/// The entries of `files` that match what was typed, best first: a name that starts with it,
/// one that contains it, a path that contains it, then one with its letters in that order.
pub fn matching(files: &[String], typed: &str) -> Vec<usize> {
    let typed = typed.replace('\\', "/").to_lowercase();
    if typed.is_empty() {
        return (0..files.len()).collect();
    }
    let mut found: Vec<(u8, usize, usize)> = Vec::new();
    for (i, path) in files.iter().enumerate() {
        let path = path.to_lowercase();
        let name = path.trim_end_matches('/').rsplit('/').next().unwrap_or_default();
        let rank = if name.starts_with(&typed) || path.starts_with(&typed) {
            0
        } else if name.contains(&typed) {
            1
        } else if path.contains(&typed) {
            2
        } else if in_order(&path, &typed) {
            3
        } else {
            continue;
        };
        found.push((rank, path.len(), i));
    }
    found.sort_unstable();
    found.into_iter().map(|(_, _, i)| i).collect()
}

fn in_order(path: &str, typed: &str) -> bool {
    let mut path = path.chars();
    typed.chars().all(|c| path.any(|p| p == c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mention_under_the_cursor_is_found() {
        let at = |text: &str| {
            let cursor = text.find('|').unwrap();
            typed(&text.replace('|', ""), cursor)
        };
        assert_eq!(at("@|"), Some((0..1, "".into())));
        assert_eq!(at("fix @src/ma| now"), Some((4..11, "src/ma".into())));
        // All of it goes when it is replaced, not only what is before the cursor.
        assert_eq!(at("fix @src/|main.rs"), Some((4..16, "src/".into())));
        assert_eq!(at("(@a|)"), Some((1..4, "a".into())));
        assert_eq!(at("see @\"my fi|"), Some((4..11, "my fi".into())));
        for none in ["me@home|", "@a |", "|@a", "no", "@\"my file\"|"].map(|t| t.replace("no", "no|")) {
            assert_eq!(at(&none), None, "{none}");
        }
    }

    #[test]
    fn names_are_matched_best_first() {
        let files: Vec<String> =
            ["src/", "main.rs", "src/view/mod.rs", "src/model.rs", "docs/old-models.md", "mo/x.txt"].map(String::from).into();
        let names = |typed: &str| matching(&files, typed).into_iter().map(|i| files[i].as_str()).collect::<Vec<_>>();
        assert_eq!(names("mo"), ["mo/x.txt", "src/model.rs", "src/view/mod.rs", "docs/old-models.md"]);
        assert_eq!(names("src\\v"), ["src/view/mod.rs"]);
        assert_eq!(names("svm"), ["src/view/mod.rs"]);
        assert_eq!(names("").len(), files.len());
        assert!(names("zzz").is_empty());
    }

    #[test]
    fn what_a_message_names_is_read_and_the_rest_left_alone() {
        let dir = std::env::temp_dir().join(format!("haico-mention-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(dir.join("my notes.txt"), "one\ntwo\n").unwrap();
        std::fs::write(dir.join("logo.png"), [0x89, 0xff, 0x00]).unwrap();
        std::fs::write(dir.join("long.txt"), "x\n".repeat(2500)).unwrap();
        let mut seen = Seen::default();
        let text = "In @src/main.rs:1, and @src/main.rs, like @\"my notes.txt\" in @src (not @nobody, a@src, or \
                    @../secret, or @...), @logo.png @long.txt.";
        let found = read(&dir, text, &mut seen, 20, |_| unreachable!("none is an image"));
        let names: Vec<_> = found.iter().map(|m| (m.path.as_str(), m.about.as_str())).collect();
        assert_eq!(names[..3], [("src/main.rs", "1 line"), ("my notes.txt", "2 lines"), ("src", "folder")]);
        assert!(names[3].0 == "logo.png" && names[3].1.contains("not a text file"), "{names:?}");
        assert_eq!(names[4..], [("long.txt", "first 2000 of 2500 lines")]);
        let sent = for_model(&found).unwrap();
        assert!(sent.contains("fn main() {}") && sent.contains("main.rs  (13 B)"), "{sent}");
        // Read is read: the model may replace a file it was given whole, and no other.
        let (main, long) = (dir.join("src/main.rs").canonicalize().unwrap(), dir.join("long.txt").canonicalize().unwrap());
        assert!(seen.may_replace(&main, "main.rs", b"fn main() {}\n").is_ok());
        assert!(seen.may_replace(&long, "long.txt", "x\n".repeat(2500).as_bytes()).is_err());

        assert_eq!(files::index(&dir), ["src/", "logo.png", "long.txt", "my notes.txt", "src/main.rs"]);
    }
}
