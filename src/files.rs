//! The file tools a project offers: `list_dir`, `glob`, `grep`, `read_file`, `write_file`,
//! `edit_file` and `append_to_file`, confined to the project's folder. Adapted from haico's
//! `tools/files.rs`; which files the model has read decides which it may replace (`seen.rs`).

use crate::seen::{Seen, SharedSeen, Shown};
use crate::store::{Mention, now_ms};
use crate::tools::Output;
use crate::video;
use serde_json::{Value, json};
use std::borrow::Cow;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// An image to show the model, in a format servers take.
pub struct Picture {
    pub ext: &'static str,
    pub bytes: Vec<u8>,
    /// Its time in the video it is a frame of, in milliseconds; of a whole video, its length.
    pub at: Option<u64>,
}

/// How much the user lets the model be shown.
#[derive(Clone, Copy)]
pub struct Sight {
    /// The largest image (`Config::max_image_mb`).
    pub max_image_mb: u64,
    /// The most screenshots of one `view_page` (`Config::page_shots`).
    pub page_shots: usize,
    pub video: video::Sampling,
}

/// Every file tool, in the order they are offered.
pub const ALL: [&str; 7] = ["list_dir", "glob", "grep", "read_file", "write_file", "edit_file", APPEND];
/// The ones that change files.
pub const WRITES: [&str; 3] = ["write_file", "edit_file", APPEND];
pub const APPEND: &str = "append_to_file";

/// Held through every write, with the number of the last one. A write reads the file, works out
/// the new contents and saves them: two sub-agents adding to one file at the same moment would
/// each keep what was there before both, and an undo would bring back the wrong one.
static WRITING: Mutex<u64> = Mutex::new(0);

/// Lines read_file returns when the model does not ask for a number.
const DEFAULT_LINES: usize = 2000;
/// Longer lines are cut: one line of a minified bundle would otherwise fill the context.
const MAX_LINE_CHARS: usize = 2000;
/// Larger files are refused by read_file and edit_file.
const MAX_FILE_BYTES: u64 = 10 * 1024 * 1024;
/// Entries list_dir shows of one folder.
const MAX_ENTRIES: usize = 1000;
/// Results glob and grep return when the model sets no head_limit: a broad pattern in a big
/// tree matches thousands, which costs more context than the answer is worth.
const MAX_RESULTS: usize = 500;

pub fn is_file_tool(name: &str) -> bool {
    ALL.contains(&name)
}

/// The definition of one file tool, in the OpenAI `tools` format.
pub fn definition(name: &str) -> Option<Value> {
    let (description, properties, required) = match name {
        "list_dir" => (
            "List a folder of the project: its subfolders (ending in /) and its files with their sizes.",
            json!({ "path": { "type": "string", "description": "The folder, relative to the project folder; leave it out for the project folder itself" } }),
            json!([]),
        ),
        "glob" => (
            "Find files by name pattern, such as \"*.rs\", \"src/**/*.ts\" or \"**/*.{json,toml}\". A pattern without a / matches file names in every folder. Files ignored by .gitignore (build output, node_modules) are skipped. Returns paths, most recently modified first.",
            json!({
                "pattern": { "type": "string", "description": "The glob pattern" },
                "path": { "type": "string", "description": "The folder to search in, relative to the project folder (default: the whole project)" }
            }),
            json!(["pattern"]),
        ),
        "grep" => (
            "Search file contents with a regular expression, to find where something is defined or used. Files ignored by .gitignore are skipped. Output modes: files_with_matches (paths, the default), content (matching lines as path:line:text) or count (matches per file).",
            json!({
                "pattern": { "type": "string", "description": "The regular expression (Rust syntax: escape literal braces and parentheses)" },
                "path": { "type": "string", "description": "A file or folder to search, relative to the project folder (default: the whole project)" },
                "glob": { "type": "string", "description": "Only search files matching this glob, such as \"*.rs\"" },
                "output_mode": { "type": "string", "enum": ["files_with_matches", "content", "count"], "description": "What to return (default files_with_matches)" },
                "case_insensitive": { "type": "boolean", "description": "Ignore case (default false)" },
                "head_limit": { "type": "integer", "description": "Return at most this many results (default 500)" }
            }),
            json!(["pattern"]),
        ),
        "read_file" => (
            "Read a text file of the project. Each line comes with its number, a tab, then the line's text. Returns up to 2000 lines; use offset and limit for more. Read a file before you change it. A PNG, JPEG, GIF or WebP comes back as an image, so this is also how to look at a screenshot or a mockup. A video (MP4, MOV, WebM, MKV, AVI, WMV) comes back as frames with their times, without its sound.",
            json!({
                "path": { "type": "string", "description": "The file, relative to the project folder" },
                "offset": { "type": "integer", "description": "The first line to read, counted from 1 (default 1)" },
                "limit": { "type": "integer", "description": "How many lines to read (default 2000)" },
                "start": { "type": "number", "description": "Of a video, the second to start at (default 0)" },
                "end": { "type": "number", "description": "Of a video, the second to stop at (default: its end)" }
            }),
            json!(["path"]),
        ),
        "write_file" => (
            "Create a file in the project, or replace a whole file's contents. Missing folders are created. An existing file has to be read first, all of it. To change part of an existing file, use edit_file instead.",
            json!({
                "path": { "type": "string", "description": "The file, relative to the project folder" },
                "content": { "type": "string", "description": "The file's complete new contents" }
            }),
            json!(["path", "content"]),
        ),
        "edit_file" => (
            "Change part of a file: old_string is replaced with new_string. old_string must match the file's text exactly, indentation included, and occur only once; set replace_all to change every occurrence. Read the file first and copy old_string from what read_file showed, without the line numbers.",
            json!({
                "path": { "type": "string", "description": "The file, relative to the project folder" },
                "old_string": { "type": "string", "description": "The exact text to replace" },
                "new_string": { "type": "string", "description": "The text to put in its place" },
                "replace_all": { "type": "boolean", "description": "Replace every occurrence of old_string (default false)" }
            }),
            json!(["path", "old_string", "new_string"]),
        ),
        APPEND => (
            "Add text to the end of a file, starting on a new line. The file is created if it isn't there, and need not be read first. Nothing already in it changes, so this is the way to note findings as you go, and to add to a file that others add to as well.",
            json!({
                "path": { "type": "string", "description": "The file, relative to the project folder" },
                "content": { "type": "string", "description": "The text to add" }
            }),
            json!(["path", "content"]),
        ),
        _ => return None,
    };
    Some(json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": { "type": "object", "properties": properties, "required": required }
        }
    }))
}

/// A file a call has just written: its path in the project, and its contents before (None when
/// there was no file) and after.
pub struct Written {
    pub path: String,
    pub before: Option<Vec<u8>>,
    pub after: Vec<u8>,
    /// Higher than that of every write before it.
    pub at: u64,
}

/// Where a write is reported. Called on the thread that wrote: Stop drops the call's future,
/// and a write that had already landed would otherwise be one nobody can undo.
pub type Record = Arc<dyn Fn(Written) + Send + Sync>;

/// Runs a file tool in `root`. The work is blocking file I/O, so it goes to the blocking pool
/// rather than stall the controller's two runtime threads.
pub async fn call(
    root: &Path,
    name: &str,
    args: &Value,
    seen: &SharedSeen,
    sight: Sight,
    record: Option<Record>,
) -> Output {
    // Stop aborts the turn, which drops this future, but a thread on the blocking pool can't be
    // aborted: without the flag a grep over a big tree would read on with nobody to answer.
    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = CancelOnDrop(cancel.clone());
    let (root, owned, args, seen) = (root.to_path_buf(), name.to_string(), args.clone(), seen.clone());
    tokio::task::spawn_blocking(move || {
        let output = call_blocking(&root, &owned, &args, &seen, sight, &cancel);
        let written = seen.lock().unwrap().written.take();
        if let (Some(record), Some(written)) = (record, written) {
            record(written);
        }
        output
    })
    .await
    .unwrap_or_else(|e| Output::err(format!("{name} failed: {e}")))
}

/// Sets a search's cancel flag when the future holding it goes away.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn call_blocking(root: &Path, name: &str, args: &Value, seen: &SharedSeen, sight: Sight, cancel: &AtomicBool) -> Output {
    let real_root = match root.canonicalize() {
        Ok(r) => r,
        Err(e) => return Output::err(format!("The project folder {} can't be opened: {e}", root.display())),
    };
    let path = args["path"].as_str().map(str::trim).unwrap_or("");
    if name == "read_file"
        && let Some(read) = picture(&real_root, path, sight.max_image_mb)
    {
        return match read {
            Ok((shown, about, picture)) => Output { images: vec![picture], ..Output::ok(format!("{shown} is a {about}.")) },
            Err(why) => Output::err(why),
        };
    }
    if name == "read_file"
        && let Some((file, shown)) = moving(&real_root, path)
    {
        return watch(&file, &shown, args, sight.video, cancel);
    }
    let mut writing = WRITES.contains(&name).then(|| WRITING.lock().unwrap_or_else(|e| e.into_inner()));
    let result = match name {
        "list_dir" => list_dir(&real_root, if path.is_empty() { "." } else { path }),
        "glob" => glob(&real_root, if path.is_empty() { "." } else { path }, args, cancel),
        "grep" => grep(&real_root, if path.is_empty() { "." } else { path }, args, cancel),
        "read_file" => read_file(&real_root, path, args, &mut seen.lock().unwrap()),
        "write_file" => write_file(&real_root, path, args, &mut seen.lock().unwrap()),
        "edit_file" => edit_file(&real_root, path, args, &mut seen.lock().unwrap()),
        APPEND => append_to_file(&real_root, path, args, &mut seen.lock().unwrap()),
        other => Err(format!("There is no tool named `{other}`.")),
    };
    if let (Some(last), Some(written)) = (&mut writing, &mut seen.lock().unwrap().written) {
        // From the clock, so the numbers go on rising after the app is started again.
        **last = (**last + 1).max(now_ms() * 1000);
        written.at = **last;
    }
    result.map(Output::ok).unwrap_or_else(Output::err)
}

/// Where `path` (relative to the project, or absolute) leads, with links resolved, and the
/// name to give it in answers; refused when that is outside the project.
pub fn resolve(root: &Path, path: &str) -> Result<(PathBuf, String), String> {
    if path.is_empty() {
        return Err("A `path` is needed.".into());
    }
    let given = Path::new(path);
    let joined = if given.is_absolute() { given.to_path_buf() } else { root.join(given) };
    let mut normal = PathBuf::new();
    for part in joined.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                normal.pop();
            }
            other => normal.push(other),
        }
    }
    // The part that exists is canonicalized, so a link inside the project can't lead out of
    // it; what doesn't exist yet (a file about to be written) follows as written.
    let mut existing = normal.as_path();
    let mut missing = Vec::new();
    let real = loop {
        match existing.canonicalize() {
            Ok(real) => break real,
            Err(_) => {
                let (Some(name), Some(parent)) = (existing.file_name(), existing.parent()) else {
                    return Err(format!("{path} is not a usable path."));
                };
                missing.push(name);
                existing = parent;
            }
        }
    };
    let full = missing.iter().rev().fold(real, |p, name| p.join(name));
    let Ok(inside) = full.strip_prefix(root) else {
        return Err(format!("{path} is outside the project folder; only files inside it can be used."));
    };
    let shown = shown_path(inside);
    Ok((full, shown))
}

/// A path inside the project as answers name it: relative, with forward slashes.
fn shown_path(inside: &Path) -> String {
    let parts: Vec<String> = inside.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    if parts.is_empty() { ".".to_string() } else { parts.join("/") }
}

/// A glob where `*` stops at a /, as in a shell; `walk` also tries the bare file name, so
/// "*.rs" still finds every Rust file.
fn glob_matcher(pattern: &str) -> Result<globset::GlobMatcher, String> {
    globset::GlobBuilder::new(pattern)
        .literal_separator(true)
        .build()
        .map(|g| g.compile_matcher())
        .map_err(|e| format!("{pattern} is not a valid glob pattern: {e}"))
}

/// The files under `base` a search looks at, with the names answers give them. It honors
/// .gitignore (in a git repository or not) and skips .git, or every search in a Rust or Node
/// project wades through target/ or node_modules/ and buries the real matches. Links are not
/// followed, so one can't lead the search out of the project. `filter` is tried on the path
/// from `base`, the path from the project, and the bare file name.
fn walk(root: &Path, base: &Path, filter: Option<&globset::GlobMatcher>, cancel: &AtomicBool) -> Vec<(PathBuf, String)> {
    let walker = ignore::WalkBuilder::new(base)
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .parents(true)
        .follow_links(false)
        .filter_entry(|e| e.file_name() != ".git")
        .build();
    let mut files = Vec::new();
    for entry in walker {
        // Checked per entry: on a big tree without a .gitignore the walk alone takes long.
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        // An unreadable folder doesn't end the search.
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let path = entry.path();
        let in_project = path.strip_prefix(root).unwrap_or(path);
        if let Some(m) = filter {
            let in_base = path.strip_prefix(base).unwrap_or(path);
            let name = path.file_name().map(Path::new);
            if !(m.is_match(in_base) || m.is_match(in_project) || name.is_some_and(|n| m.is_match(n))) {
                continue;
            }
        }
        files.push((path.to_path_buf(), shown_path(in_project)));
    }
    files
}

fn glob(root: &Path, path: &str, args: &Value, cancel: &AtomicBool) -> Result<String, String> {
    let Some(pattern) = args["pattern"].as_str().map(str::trim).filter(|p| !p.is_empty()) else {
        return Err("glob needs a `pattern`.".into());
    };
    let matcher = glob_matcher(pattern)?;
    let (base, shown) = resolve(root, path)?;
    if !base.is_dir() {
        return Err(format!("There is no folder {shown}."));
    }
    let mut files = walk(root, &base, Some(&matcher), cancel);
    if files.is_empty() {
        return Ok(format!("No files match {pattern} in {shown}."));
    }
    files.sort_by_cached_key(|(p, _)| std::cmp::Reverse(std::fs::metadata(p).and_then(|m| m.modified()).ok()));
    let total = files.len();
    let mut out = format!("{total} file{} match {pattern}:\n\n", if total == 1 { "" } else { "s" });
    for (_, name) in files.iter().take(MAX_RESULTS) {
        out.push_str(name);
        out.push('\n');
    }
    if total > MAX_RESULTS {
        out.push_str(&format!("\n[Showing the {MAX_RESULTS} most recently modified; narrow the pattern to see others.]"));
    }
    Ok(out)
}

fn grep(root: &Path, path: &str, args: &Value, cancel: &AtomicBool) -> Result<String, String> {
    let Some(pattern) = args["pattern"].as_str().filter(|p| !p.is_empty()) else {
        return Err("grep needs a `pattern`.".into());
    };
    let regex = regex::RegexBuilder::new(pattern)
        .case_insensitive(args["case_insensitive"].as_bool().unwrap_or(false))
        .build()
        .map_err(|e| format!("The pattern is not a valid regular expression: {e}"))?;
    let filter = match args["glob"].as_str().map(str::trim).filter(|g| !g.is_empty()) {
        Some(g) => Some(glob_matcher(g)?),
        None => None,
    };
    let mode = args["output_mode"].as_str().unwrap_or("files_with_matches");
    if !["files_with_matches", "content", "count"].contains(&mode) {
        return Err(format!("Unknown output_mode {mode}: use files_with_matches, content or count."));
    }
    let limit = args["head_limit"].as_u64().map(|n| n.max(1) as usize).unwrap_or(MAX_RESULTS);
    let (base, shown) = resolve(root, path)?;
    if !base.exists() {
        return Err(format!("There is no file or folder {shown}."));
    }
    let mut results = Vec::new();
    let mut stopped = false;
    'files: for (file, name) in walk(root, &base, filter.as_ref(), cancel) {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        if std::fs::metadata(&file).is_ok_and(|m| m.len() > MAX_FILE_BYTES) {
            continue;
        }
        // Failing on invalid UTF-8 is what skips binary files.
        let Ok(text) = std::fs::read_to_string(&file) else { continue };
        let mut matching = text.lines().enumerate().filter(|(_, line)| regex.is_match(line)).peekable();
        if matching.peek().is_none() {
            continue;
        }
        if mode == "content" {
            for (i, line) in matching {
                if results.len() >= limit {
                    stopped = true;
                    break 'files;
                }
                results.push(format!("{name}:{}:{}", i + 1, cut_line(line)));
            }
            continue;
        }
        if results.len() >= limit {
            stopped = true;
            break;
        }
        results.push(if mode == "count" { format!("{name}:{}", matching.count()) } else { name });
    }
    if results.is_empty() {
        return Ok(format!("No matches for {pattern} in {shown}."));
    }
    let mut out = results.join("\n");
    if stopped {
        out.push_str(&format!("\n\n[Stopped at {limit} results; narrow the search, or set head_limit to see more.]"));
    }
    Ok(out)
}

fn list_dir(root: &Path, path: &str) -> Result<String, String> {
    let (dir, shown) = resolve(root, path)?;
    if dir.is_file() {
        return Err(format!("{shown} is a file; use read_file to read it."));
    }
    let entries = std::fs::read_dir(&dir).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => format!("There is no folder {shown}."),
        _ => format!("Can't list {shown}: {e}"),
    })?;
    let mut items: Vec<(bool, String, u64)> = entries
        .flatten()
        .map(|e| {
            let path = e.path();
            let size = if path.is_dir() { 0 } else { e.metadata().map(|m| m.len()).unwrap_or(0) };
            (path.is_dir(), e.file_name().to_string_lossy().into_owned(), size)
        })
        .collect();
    if items.is_empty() {
        return Ok(format!("{shown} is empty."));
    }
    // Folders first, then files, each by name.
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.to_lowercase().cmp(&b.1.to_lowercase())));
    let total = items.len();
    let mut out = format!("Contents of {shown}:\n\n");
    for (is_dir, name, size) in items.iter().take(MAX_ENTRIES) {
        if *is_dir {
            out.push_str(&format!("{name}/\n"));
        } else {
            out.push_str(&format!("{name}  ({})\n", file_size(*size)));
        }
    }
    if total > MAX_ENTRIES {
        out.push_str(&format!("\n[Showing {MAX_ENTRIES} of {total} entries.]"));
    }
    Ok(out)
}

/// A file's text, or why it has none: missing, a folder, too big, or not text.
fn text_of(file: &Path, shown: &str) -> Result<String, String> {
    let meta = std::fs::metadata(file).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => format!("There is no file {shown}."),
        _ => format!("Can't open {shown}: {e}"),
    })?;
    if meta.is_dir() {
        return Err(format!("{shown} is a folder; use list_dir to see what is in it."));
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!("{shown} is {}, too big to read here (the limit is {}).", file_size(meta.len()), file_size(MAX_FILE_BYTES)));
    }
    let bytes = std::fs::read(file).map_err(|e| format!("Can't read {shown}: {e}"))?;
    // Said plainly, so the model stops rather than retries the same read.
    let not_text = || format!("{shown} is not a text file; these tools only handle text.");
    let text = String::from_utf8(bytes).map_err(|_| not_text())?;
    if text.contains('\0') {
        return Err(not_text());
    }
    Ok(text)
}

/// What kind of image a file is, and the extension it is kept under. By its first bytes: a JPEG
/// named .png is common, and a server that is told the wrong type fails to decode it.
fn image_kind(head: &[u8]) -> Option<(&'static str, &'static str)> {
    if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(("PNG", "png"))
    } else if head.starts_with(&[0xff, 0xd8, 0xff]) {
        Some(("JPEG", "jpg"))
    } else if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        Some(("GIF", "gif"))
    } else if head.len() >= 12 && head.starts_with(b"RIFF") && head[8..12] == *b"WEBP" {
        Some(("WebP", "webp"))
    } else {
        None
    }
}

/// A file that is an image: its name in answers, what it is, and the image as it is sent. None for
/// any other file, one that isn't there included.
fn picture(root: &Path, path: &str, max_mb: u64) -> Option<Result<(String, String, Picture), String>> {
    use std::io::Read;
    let (file, shown) = resolve(root, path).ok()?;
    let mut head = Vec::new();
    std::fs::File::open(&file).ok()?.take(12).read_to_end(&mut head).ok()?;
    let (kind, _) = image_kind(&head)?;
    let load = || {
        let failed = |e: std::io::Error| format!("{shown} is a {kind} image that can't be read: {e}");
        // Before all of it is read.
        fits(&shown, kind, std::fs::metadata(&file).map_err(failed)?.len(), max_mb)?;
        std::fs::read(&file).map_err(failed)
    };
    let shown_image = match load() {
        Ok(bytes) => to_show(&shown, bytes, max_mb)?,
        Err(why) => Err(why),
    };
    Some(shown_image.map(|(about, picture)| (shown, about, picture)))
}

/// A file that is a video, and its name in answers.
fn moving(root: &Path, path: &str) -> Option<(PathBuf, String)> {
    use std::io::Read;
    let (file, shown) = resolve(root, path).ok()?;
    let mut head = Vec::new();
    std::fs::File::open(&file).ok()?.take(12).read_to_end(&mut head).ok()?;
    video::is_video(&head).then_some((file, shown))
}

/// Shows the model a video, or the part of it that the call asks for.
fn watch(file: &Path, shown: &str, args: &Value, sampling: video::Sampling, cancel: &AtomicBool) -> Output {
    // Models write numbers as text now and then.
    let second = |key: &str| args[key].as_f64().or_else(|| args[key].as_str()?.trim().parse().ok());
    match video::read(file, second("start"), second("end"), sampling, cancel) {
        Ok(clip) => {
            let mut text = format!("{shown} is a {}.", clip.about());
            if clip.sparse && clip.whole.is_none() {
                text.push_str(&format!(
                    " The user's settings allow {} frames at a time, so these are further apart than the usual {} a second. To \
                     see a part more closely, read it with `start` and `end`.",
                    sampling.frames, sampling.fps
                ));
            }
            Output { images: clip.whole.into_iter().chain(clip.frames).collect(), ..Output::ok(text) }
        }
        Err(why) => Output::err(format!("{shown} is a video that can't be shown: {why}.")),
    }
}

fn fits(shown: &str, kind: &str, size: u64, max_mb: u64) -> Result<(), String> {
    if size <= max_mb.saturating_mul(1024 * 1024) {
        return Ok(());
    }
    Err(format!(
        "{shown} is a {kind} image of {}, too big to show: the limit in Haico's settings is {max_mb} MB.",
        file_size(size)
    ))
}

/// An image as it is sent, after what it is; `shown` names it where it can't be. None when the
/// bytes are no image of a kind servers take.
pub fn to_show(shown: &str, bytes: Vec<u8>, max_mb: u64) -> Option<Result<(String, Picture), String>> {
    let (kind, ext) = image_kind(&bytes)?;
    let size = bytes.len() as u64;
    let convert = || {
        fits(shown, kind, size, max_mb)?;
        if ext != "webp" {
            return Ok(Picture { ext, bytes, at: None });
        }
        // From haico: LM Studio refuses `image/webp`, and llama.cpp can't decode it whatever it is called.
        let failed = |e: image::ImageError| format!("{shown} is a {kind} image that can't be read: {e}");
        let decoded = image::load_from_memory_with_format(&bytes, image::ImageFormat::WebP).map_err(failed)?;
        let mut png = Vec::new();
        decoded.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).map_err(failed)?;
        fits(shown, kind, png.len() as u64, max_mb)?;
        Ok(Picture { ext: "png", bytes: png, at: None })
    };
    Some(convert().map(|picture| (format!("{kind} image, {}", file_size(size)), picture)))
}

fn read_file(root: &Path, path: &str, args: &Value, seen: &mut Seen) -> Result<String, String> {
    let (file, shown) = resolve(root, path)?;
    let on_disk = text_of(&file, &shown)?;
    let text = on_disk.strip_prefix(BOM).unwrap_or(&on_disk);
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    if total == 0 {
        seen.read(&file, on_disk.as_bytes(), Shown { from: 1, to: 0, total, cut: false });
        return Ok(format!("{shown} is empty."));
    }
    let offset = args["offset"].as_u64().unwrap_or(1).max(1) as usize;
    let limit = args["limit"].as_u64().map(|n| n.max(1) as usize).unwrap_or(DEFAULT_LINES);
    if offset > total {
        return Err(format!("{shown} has only {total} lines."));
    }
    let end = offset.saturating_add(limit - 1).min(total);
    let mut out = format!("{shown} ({total} lines):\n\n");
    let mut cut = false;
    for (i, line) in lines[offset - 1..end].iter().enumerate() {
        let line = cut_line(line);
        cut |= matches!(line, Cow::Owned(_));
        out.push_str(&format!("{:>6}\t{line}\n", offset + i));
    }
    seen.read(&file, on_disk.as_bytes(), Shown { from: offset, to: end, total, cut });
    if offset > 1 || end < total {
        out.push_str(&format!("\n[Lines {offset}–{end} of {total}."));
        if end < total {
            out.push_str(&format!(" Read on with offset={}.", end + 1));
        }
        out.push(']');
    }
    Ok(out)
}

/// Everything a message can name with an @: the project's folders (ending in /) and files, as
/// the searches see them, the ones nearest its top first.
pub fn index(root: &Path) -> Vec<String> {
    let Ok(root) = root.canonicalize() else { return Vec::new() };
    let files = walk(&root, &root, None, &AtomicBool::new(false));
    let mut names = std::collections::HashSet::new();
    for (_, name) in files {
        for (end, _) in name.match_indices('/') {
            names.insert(name[..=end].to_string());
        }
        names.insert(name);
    }
    let mut names: Vec<String> = names.into_iter().collect();
    names.sort_by_cached_key(|n| (n.trim_end_matches('/').matches('/').count(), !n.ends_with('/'), n.to_lowercase()));
    names
}

/// A file or folder of the project the user named, read for the model as read_file or list_dir
/// would, with the image if it is one; None when there is nothing by that name.
pub fn mentioned(root: &Path, path: &str, seen: &mut Seen, max_image_mb: u64) -> Option<(Mention, Option<Picture>)> {
    let root = root.canonicalize().ok()?;
    let (full, shown) = resolve(&root, path).ok().filter(|(full, _)| full.exists())?;
    if let Some(read) = picture(&root, path, max_image_mb) {
        return Some(match read {
            Ok((shown, about, picture)) => {
                (Mention { text: format!("{shown} is a {about}."), path: shown, about, image: None }, Some(picture))
            }
            Err(why) => (Mention::not_sent(shown, why), None),
        });
    }
    if moving(&root, path).is_some() {
        // Left to the model: a long one takes a while to decode, and every chat would wait for it.
        let about = format!("video, {}", file_size(full.metadata().map_or(0, |m| m.len())));
        let text = format!("{shown} is a {about}. Look at it with read_file.");
        return Some((Mention { path: shown, about, text, image: None }, None));
    }
    let (read, about) = if full.is_dir() {
        (list_dir(&root, path), "folder".to_string())
    } else {
        let read = read_file(&root, path, &json!({}), seen);
        let lines = text_of(&full, &shown).map_or(0, |t| t.lines().count());
        let about = match lines {
            1 => "1 line".to_string(),
            n if n > DEFAULT_LINES => format!("first {DEFAULT_LINES} of {n} lines"),
            n => format!("{n} lines"),
        };
        (read, about)
    };
    let mention = match read {
        Ok(text) => Mention { path: shown, about, text, image: None },
        Err(why) => Mention::not_sent(shown, why),
    };
    Some((mention, None))
}

/// What a write or an edit would change, as a unified diff: what the user approves and the
/// reviewer judges. Worked out by the same code the tool runs, so it is exactly what would
/// land. Err when the call would fail anyway (a path outside the project, an old_string not
/// in the file, a file the model has not read); the tool then says why itself, and there is
/// nothing to ask about.
pub fn preview(root: &Path, name: &str, args: &Value, seen: &SharedSeen) -> Result<String, String> {
    let root = root.canonicalize().map_err(|e| format!("The project folder {} can't be opened: {e}", root.display()))?;
    let path = args["path"].as_str().map(str::trim).unwrap_or("");
    let (shown, before, after, new) = match name {
        "write_file" => {
            let (_, shown, existing, content) = plan_write(&root, path, args, &seen.lock().unwrap())?;
            let before = existing.as_deref().map(String::from_utf8_lossy).unwrap_or_default().into_owned();
            (shown, before, content, existing.is_none())
        }
        "edit_file" => {
            let (_, shown, on_disk, edited, _) = plan_edit(&root, path, args, &seen.lock().unwrap())?;
            (shown, on_disk, edited, false)
        }
        APPEND => {
            let (file, shown, existing, added) = plan_append(&root, path, args)?;
            let new = existing.is_none();
            let before = existing.unwrap_or_default();
            if seen.lock().unwrap().has_added(&file, &added, &before) {
                return Err("It has been added already.".into());
            }
            let after = format!("{before}{added}");
            (shown, before, after, new)
        }
        other => return Err(format!("{other} changes no file.")),
    };
    // Both sides in LF: a CRLF file would otherwise show every line's ending as changed.
    let (before, after) = (with_line_endings(&before, LineEnding::Lf), with_line_endings(&after, LineEnding::Lf));
    let diff = similar::TextDiff::from_lines(before.as_ref(), after.as_ref());
    let old = if new { "/dev/null".to_string() } else { format!("a/{shown}") };
    Ok(diff.unified_diff().context_radius(3).header(&old, &format!("b/{shown}")).to_string())
}

/// Where write_file would write, its name in answers, what is there now, and the content as it
/// would be written.
fn plan_write(root: &Path, path: &str, args: &Value, seen: &Seen) -> Result<(PathBuf, String, Option<Vec<u8>>, String), String> {
    let (file, shown) = resolve(root, path)?;
    let Some(content) = args["content"].as_str() else {
        return Err("write_file needs the file's `content`.".into());
    };
    if file.is_dir() {
        return Err(format!("{shown} is a folder."));
    }
    let existing = std::fs::read(&file).ok();
    // An empty file has nothing to lose.
    if let Some(bytes) = existing.as_deref().filter(|b| !b.is_empty()) {
        seen.may_replace(&file, &shown, bytes).map_err(|why| format!("ERROR: the file was NOT written; {why}"))?;
    }
    // The model writes LF, because that is all read_file shows it; a CRLF file replaced with
    // that would come out of git as every line changed. The file keeps the endings it had.
    let content = match existing.as_deref().and_then(|b| std::str::from_utf8(b).ok()) {
        Some(text) => with_line_endings(content, dominant_line_ending(text)).into_owned(),
        None => content.to_string(),
    };
    Ok((file, shown, existing, content))
}

fn write_file(root: &Path, path: &str, args: &Value, seen: &mut Seen) -> Result<String, String> {
    let (file, shown, existing, content) = plan_write(root, path, args, seen)?;
    if existing.as_deref() == Some(content.as_bytes()) {
        seen.wrote(&file, content.as_bytes());
        return Ok(format!("No changes made: {shown} already has exactly this content."));
    }
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Can't create the folder for {shown}: {e}"))?;
    }
    std::fs::write(&file, content.as_bytes()).map_err(|e| format!("Can't write {shown}: {e}"))?;
    seen.wrote(&file, content.as_bytes());
    let verb = if existing.is_some() { "Replaced" } else { "Created" };
    let done = format!("{verb} {shown} ({} lines).", content.lines().count());
    seen.written = Some(Written { path: shown, before: existing, after: content.into_bytes(), at: 0 });
    Ok(done)
}

/// Where append_to_file would write, its name in answers, the file's text now, and what would be
/// added to it.
fn plan_append(root: &Path, path: &str, args: &Value) -> Result<(PathBuf, String, Option<String>, String), String> {
    let (file, shown) = resolve(root, path)?;
    let Some(content) = args["content"].as_str().filter(|c| !c.is_empty()) else {
        return Err("append_to_file needs the `content` to add.".into());
    };
    let existing = match file.exists() {
        true => Some(text_of(&file, &shown).map_err(|e| format!("ERROR: nothing was added. {e}"))?),
        false => None,
    };
    let before = existing.as_deref().unwrap_or_default();
    // Whole lines, or the next one to add to the file would go on in the middle of the last.
    let start = if before.is_empty() || before.ends_with('\n') { "" } else { "\n" };
    let end = if content.ends_with('\n') { "" } else { "\n" };
    let added = format!("{start}{content}{end}");
    let added = with_line_endings(&added, dominant_line_ending(before)).into_owned();
    Ok((file, shown, existing, added))
}

fn append_to_file(root: &Path, path: &str, args: &Value, seen: &mut Seen) -> Result<String, String> {
    use std::io::Write;
    let (file, shown, existing, added) = plan_append(root, path, args)?;
    if seen.has_added(&file, &added, existing.as_deref().unwrap_or_default()) {
        return Ok(format!("Nothing added: you have already added exactly this text to {shown}, and it is there."));
    }
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Can't create the folder for {shown}: {e}"))?;
    }
    // Added to rather than written anew, so it can't undo what a command wrote in the meantime.
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&file)
        .and_then(|mut f| f.write_all(added.as_bytes()))
        .map_err(|e| format!("Can't write {shown}: {e}"))?;
    seen.added(&file, &added);
    let after = format!("{}{added}", existing.as_deref().unwrap_or_default());
    let lines = added.trim_start_matches(['\r', '\n']).lines().count();
    let done = match &existing {
        Some(before) => {
            seen.edited(&file, before.as_bytes(), after.as_bytes());
            format!("Added {lines} line{} to {shown}, which now has {}.", if lines == 1 { "" } else { "s" }, after.lines().count())
        }
        None => {
            seen.wrote(&file, after.as_bytes());
            format!("Created {shown} ({lines} lines).")
        }
    };
    seen.written = Some(Written { path: shown, before: existing.map(String::into_bytes), after: after.into_bytes(), at: 0 });
    Ok(done)
}

fn edit_file(root: &Path, path: &str, args: &Value, seen: &mut Seen) -> Result<String, String> {
    let (file, shown, before, edited, count) = plan_edit(root, path, args, seen)?;
    let failed = format!("ERROR: the edit was NOT applied; {shown} is unchanged.");
    std::fs::write(&file, &edited).map_err(|e| format!("{failed} Can't write it: {e}"))?;
    seen.edited(&file, before.as_bytes(), edited.as_bytes());
    let done = format!("Edited {shown}: {count} replacement{}.", if count == 1 { "" } else { "s" });
    seen.written = Some(Written { path: shown, before: Some(before.into_bytes()), after: edited.into_bytes(), at: 0 });
    Ok(done)
}

/// Where edit_file would write, its name in answers, the file's text now and after the edit,
/// and how many replacements that is.
fn plan_edit(root: &Path, path: &str, args: &Value, seen: &Seen) -> Result<(PathBuf, String, String, String, usize), String> {
    let (file, shown) = resolve(root, path)?;
    let (Some(old), Some(new)) = (args["old_string"].as_str(), args["new_string"].as_str()) else {
        return Err("edit_file needs `old_string` and `new_string`.".into());
    };
    let replace_all = args["replace_all"].as_bool().unwrap_or(false);
    // Leads with the outcome in capitals: an OpenAI-style tool message has no error flag, and
    // small models in haico read a quiet failure as their edit having landed.
    let failed = format!("ERROR: the edit was NOT applied; {shown} is unchanged.");
    if old.is_empty() {
        return Err(format!("{failed} old_string is empty; use write_file to create a file."));
    }
    if old == new {
        return Err(format!("{failed} old_string and new_string are identical, so there is nothing to change."));
    }
    let on_disk = text_of(&file, &shown).map_err(|e| format!("{failed} {e}"))?;
    // It changes places the model may not know of, so it needs the whole file read, as a write.
    if replace_all {
        seen.may_replace(&file, &shown, on_disk.as_bytes()).map_err(|why| format!("{failed} {why}"))?;
    }
    let (bom, body) = match on_disk.strip_prefix(BOM) {
        Some(rest) => (BOM, rest),
        None => ("", on_disk.as_str()),
    };
    // The model's strings are LF (see write_file); they are matched and spliced in the file's
    // own endings, so a multi-line old_string still matches a CRLF file.
    let ending = dominant_line_ending(body);
    let content = with_line_endings(body, ending);
    let (old, new) = (with_line_endings(old, ending), with_line_endings(new, ending));
    let (edited, count) = match content.matches(old.as_ref()).count() {
        0 => {
            return Err(format!(
                "{failed} old_string does not match the file's current text. Do not retry from memory: read {shown} again, then copy old_string from it exactly, with its indentation."
            ));
        }
        n if n > 1 && !replace_all => {
            return Err(format!(
                "{failed} old_string occurs {n} times in it. Include enough surrounding lines to pick out the one you mean, or set replace_all to change all {n}."
            ));
        }
        n if replace_all => (content.replace(old.as_ref(), &new), n),
        n => (content.replacen(old.as_ref(), &new, 1), n),
    };
    let edited = format!("{bom}{edited}");
    Ok((file, shown, on_disk, edited, count))
}

const BOM: &str = "\u{feff}";

/// A line cut to `MAX_LINE_CHARS`.
fn cut_line(line: &str) -> Cow<'_, str> {
    match line.char_indices().nth(MAX_LINE_CHARS) {
        Some((cut, _)) => Cow::Owned(format!("{}… [line cut]", &line[..cut])),
        None => Cow::Borrowed(line),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LineEnding {
    Lf,
    Crlf,
}

/// What a text uses, by majority, so a CRLF file with a few stray LFs is still a CRLF file.
fn dominant_line_ending(text: &str) -> LineEnding {
    let crlf = text.matches("\r\n").count();
    let lone_lf = text.matches('\n').count() - crlf;
    if crlf > lone_lf { LineEnding::Crlf } else { LineEnding::Lf }
}

/// Every line break of `text` as `ending`; borrowed when it already is.
fn with_line_endings(text: &str, ending: LineEnding) -> Cow<'_, str> {
    let already = match ending {
        LineEnding::Lf => !text.contains("\r\n"),
        LineEnding::Crlf => text.matches('\n').count() == text.matches("\r\n").count(),
    };
    if already {
        return Cow::Borrowed(text);
    }
    let lf = text.replace("\r\n", "\n");
    Cow::Owned(match ending {
        LineEnding::Lf => lf,
        LineEnding::Crlf => lf.replace('\n', "\r\n"),
    })
}

/// 900 → "900 B", 1536 → "1.5 KB".
fn file_size(n: u64) -> String {
    match n {
        n if n < 1024 => format!("{n} B"),
        n if n < 1024 * 1024 => format!("{:.1} KB", n as f64 / 1024.0),
        n => format!("{:.1} MB", n as f64 / (1024.0 * 1024.0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh folder under the system temp dir, canonicalized as `call_blocking` does.
    fn project(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("haico-files-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.canonicalize().unwrap()
    }

    #[test]
    fn paths_stay_inside_the_project() {
        let root = project("resolve");
        std::fs::create_dir_all(root.join("src")).unwrap();
        assert_eq!(resolve(&root, "src/main.rs").unwrap().1, "src/main.rs");
        assert_eq!(resolve(&root, "./src/../src/new/deep.rs").unwrap().1, "src/new/deep.rs");
        assert_eq!(resolve(&root, ".").unwrap().1, ".");
        assert_eq!(resolve(&root, &root.join("src").display().to_string()).unwrap().1, "src");
        assert!(resolve(&root, "../outside.txt").unwrap_err().contains("outside"));
        assert!(resolve(&root, "src/../../outside.txt").unwrap_err().contains("outside"));
        assert!(resolve(&root, &std::env::temp_dir().display().to_string()).is_err());
        assert!(resolve(&root, "").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn appending_adds_whole_lines_and_changes_nothing_else() {
        let root = project("append");
        let mut seen = Seen::default();
        let mut add = |path: &str, text: &str| append_to_file(&root, path, &json!({ "content": text }), &mut seen);
        assert!(add("out/notes.md", "one").unwrap().starts_with("Created out/notes.md"));
        add("out/notes.md", "two\nthree\n").unwrap();
        assert_eq!(std::fs::read_to_string(root.join("out/notes.md")).unwrap(), "one\ntwo\nthree\n");
        // A file it has not read, in its own line endings, whose last line was left open.
        std::fs::write(root.join("a.txt"), "x\r\ny").unwrap();
        assert_eq!(add("a.txt", "z").unwrap(), "Added 1 line to a.txt, which now has 3.");
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "x\r\ny\r\nz\r\n");
        std::fs::write(root.join("blob.bin"), [0u8, 0xff, 0x80]).unwrap();
        assert!(add("blob.bin", "z").is_err() && add("a.txt", "").is_err() && add("out", "z").is_err());
        assert!(add("../outside.txt", "z").unwrap_err().contains("outside"));
        // The same again, as models do: it is there once, until somebody takes it out.
        assert!(add("a.txt", "z\n").unwrap().starts_with("Nothing added"));
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "x\r\ny\r\nz\r\n");
        std::fs::write(root.join("a.txt"), "x\r\n").unwrap();
        assert!(add("a.txt", "z\n").unwrap().starts_with("Added 1 line"));
        // It knows the file it made whole, and still nothing of the one it only added to.
        let write = json!({ "content": "new\n" });
        assert!(write_file(&root, "out/notes.md", &write, &mut seen).is_ok());
        assert!(write_file(&root, "a.txt", &write, &mut seen).unwrap_err().contains("have not read it"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn reads_with_line_numbers_and_says_where_to_go_on() {
        let root = project("read");
        std::fs::write(root.join("a.txt"), "\u{feff}one\r\ntwo\r\nthree\r\n").unwrap();
        let all = read_file(&root, "a.txt", &json!({}), &mut Seen::default()).unwrap();
        assert!(all.contains("     1\tone\n     2\ttwo\n     3\tthree\n"), "{all}");
        assert!(!all.contains('\r') && !all.contains(BOM));
        let part = read_file(&root, "a.txt", &json!({ "offset": 2, "limit": 1 }), &mut Seen::default()).unwrap();
        assert!(part.contains("     2\ttwo\n") && !part.contains("three"), "{part}");
        assert!(part.contains("Read on with offset=3"), "{part}");
        assert!(read_file(&root, "a.txt", &json!({ "offset": 9 }), &mut Seen::default()).is_err());
        std::fs::write(root.join("blob.bin"), [0u8, 0xff, 0x80]).unwrap();
        assert!(read_file(&root, "blob.bin", &json!({}), &mut Seen::default()).unwrap_err().contains("not a text file"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn edits_keep_crlf_and_refuse_ambiguity() {
        let root = project("edit");
        let file = root.join("x.rs");
        std::fs::write(&file, "\u{feff}fn a() {\r\n    let x = 1;\r\n}\r\nlet y = 1;\r\n").unwrap();
        let mut seen = Seen::default();
        let mut edit = |old: &str, new: &str, all: bool| {
            if all {
                read_file(&root, "x.rs", &json!({}), &mut seen).unwrap();
            }
            edit_file(&root, "x.rs", &json!({ "old_string": old, "new_string": new, "replace_all": all }), &mut seen)
        };
        // Written the way read_file showed it: LF.
        edit("fn a() {\n    let x = 1;", "fn a() {\n    let x = 2;", false).unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "\u{feff}fn a() {\r\n    let x = 2;\r\n}\r\nlet y = 1;\r\n");
        assert!(edit("missing", "x", false).unwrap_err().contains("NOT applied"));
        std::fs::write(&file, "a = 1;\nb = 1;\n").unwrap();
        assert!(edit("= 1;", "= 9;", false).unwrap_err().contains("occurs 2 times"));
        assert_eq!(edit("= 1;", "= 9;", true).unwrap(), "Edited x.rs: 2 replacements.");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "a = 9;\nb = 9;\n");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn images_are_told_by_their_bytes_and_sent_in_a_format_servers_take() {
        let root = project("images");
        let read = |path: &str, max_mb: u64| {
            let sight = Sight { max_image_mb: max_mb, ..crate::store::Config::default().sight(false) };
            call_blocking(&root, "read_file", &json!({ "path": path }), &SharedSeen::default(), sight, &AtomicBool::new(false))
        };
        let encoded = |format| {
            let mut bytes = std::io::Cursor::new(Vec::new());
            image::DynamicImage::new_rgba8(2, 2).write_to(&mut bytes, format).unwrap();
            bytes.into_inner()
        };
        let png = encoded(image::ImageFormat::Png);
        // The name says nothing: this one is a PNG.
        std::fs::write(root.join("a.jpg"), &png).unwrap();
        let out = read("a.jpg", 1);
        assert!(!out.error && out.text.starts_with("a.jpg is a PNG image, "), "{}", out.text);
        assert!(out.images.len() == 1 && out.images[0].ext == "png" && out.images[0].bytes == png);
        std::fs::write(root.join("b.webp"), encoded(image::ImageFormat::WebP)).unwrap();
        let out = read("b.webp", 1);
        assert!(out.text.contains("a WebP image") && out.images[0].ext == "png", "{}", out.text);
        assert!(out.images[0].bytes.starts_with(b"\x89PNG"));
        // One that is broken or too big is said to be, and the limit with it.
        std::fs::write(root.join("c.webp"), b"RIFF\0\0\0\0WEBPjunk").unwrap();
        let out = read("c.webp", 1);
        assert!(out.error && out.images.is_empty() && out.text.contains("can't be read"), "{}", out.text);
        let out = read("a.jpg", 0);
        assert!(out.error && out.images.is_empty() && out.text.contains("limit in Haico's settings is 0 MB"), "{}", out.text);
        assert!(read("../a.jpg", 1).text.contains("outside"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A project with source, build output its .gitignore names, and a .git folder.
    fn tree(name: &str) -> PathBuf {
        let root = project(name);
        for (file, text) in [
            (".gitignore", "target/\n"),
            (".git/config", "fn hidden() {}\n"),
            ("src/main.rs", "fn main() {\n    helper();\n}\n"),
            ("src/sub/helper.rs", "pub fn helper() {}\nfn Helper() {}\n"),
            ("target/debug/gen.rs", "fn helper() {}\n"),
            ("notes.txt", "helper notes\n"),
        ] {
            let path = root.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        root
    }

    #[test]
    fn glob_skips_ignored_files_and_honors_folders_in_patterns() {
        let root = tree("glob");
        let never = AtomicBool::new(false);
        let found = |pattern: &str, path: &str| glob(&root, path, &json!({ "pattern": pattern }), &never).unwrap();
        let rust = found("*.rs", ".");
        assert!(rust.starts_with("2 files match") && rust.contains("src/main.rs") && rust.contains("src/sub/helper.rs"), "{rust}");
        assert!(!rust.contains("target") && !rust.contains(".git"), "{rust}");
        // `*` stops at a /, so a folder in the pattern means that folder only.
        let top = found("src/*.rs", ".");
        assert!(top.contains("src/main.rs") && !top.contains("helper.rs"), "{top}");
        assert!(found("**/*.rs", ".").contains("src/sub/helper.rs"));
        // Within a folder, names stay relative to the project.
        assert!(found("*.rs", "src/sub").contains("src/sub/helper.rs"));
        assert!(found("*.md", ".").starts_with("No files match"));
        assert!(glob(&root, "..", &json!({ "pattern": "*" }), &never).is_err());
        assert!(glob(&root, ".", &json!({ "pattern": "[" }), &never).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn grep_answers_in_each_mode() {
        let root = tree("grep");
        let never = AtomicBool::new(false);
        let search = |args: Value| grep(&root, args["path"].as_str().unwrap_or("."), &args, &never);
        let files = search(json!({ "pattern": "fn helper" })).unwrap();
        assert_eq!(files, "src/sub/helper.rs");
        let lines = search(json!({ "pattern": "helper", "output_mode": "content", "glob": "*.rs" })).unwrap();
        assert!(lines.contains("src/main.rs:2:    helper();") && lines.contains("src/sub/helper.rs:1:pub fn helper() {}"), "{lines}");
        assert!(!lines.contains("notes.txt") && !lines.contains("target"), "{lines}");
        let counts = search(json!({ "pattern": "fn helper", "output_mode": "count", "case_insensitive": true })).unwrap();
        assert_eq!(counts, "src/sub/helper.rs:2");
        let one = search(json!({ "pattern": "helper", "output_mode": "content", "head_limit": 1 })).unwrap();
        assert!(one.lines().count() > 1 && one.contains("[Stopped at 1 results"), "{one}");
        assert_eq!(search(json!({ "pattern": "main", "path": "src/main.rs" })).unwrap(), "src/main.rs");
        assert!(search(json!({ "pattern": "nothing-like-this" })).unwrap().starts_with("No matches"));
        assert!(search(json!({ "pattern": "(" })).unwrap_err().contains("not a valid regular expression"));
        assert!(search(json!({ "pattern": "x", "output_mode": "lines" })).is_err());
        // A search Stop has cancelled stops where it is.
        let stopped = grep(&root, ".", &json!({ "pattern": "helper" }), &AtomicBool::new(true)).unwrap();
        assert!(stopped.starts_with("No matches"), "{stopped}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_preview_is_the_change_the_tool_would_make() {
        let root = project("preview");
        std::fs::write(root.join("a.rs"), "fn a() {}\r\nfn b() {}\r\n").unwrap();
        // A CRLF file edited with LF strings: one line changes, not every line's ending.
        let edit = json!({ "path": "a.rs", "old_string": "fn b() {}", "new_string": "fn c() {}" });
        let diff = preview(&root, "edit_file", &edit, &SharedSeen::default()).unwrap();
        assert!(diff.contains("-fn b() {}\n+fn c() {}"), "{diff}");
        assert!(!diff.contains("-fn a() {}"), "{diff}");
        // A new file is all additions.
        let diff = preview(&root, "write_file", &json!({ "path": "new/b.rs", "content": "x\n" }), &SharedSeen::default()).unwrap();
        assert!(diff.contains("--- /dev/null") && diff.contains("+x"), "{diff}");
        // What the tool would refuse, the preview refuses, and nothing was written.
        assert!(preview(&root, "edit_file", &json!({ "path": "a.rs", "old_string": "zzz", "new_string": "y" }), &SharedSeen::default()).is_err());
        assert!(preview(&root, "write_file", &json!({ "path": "../out.rs", "content": "x" }), &SharedSeen::default()).is_err());
        assert!(!root.join("new").exists());
    }

    #[test]
    fn writes_create_folders_and_keep_endings() {
        let root = project("write");
        let mut seen = Seen::default();
        let made = write_file(&root, "new/dir/f.txt", &json!({ "content": "a\nb\n" }), &mut seen).unwrap();
        assert!(made.starts_with("Created new/dir/f.txt"), "{made}");
        std::fs::write(root.join("crlf.txt"), "old\r\n").unwrap();
        // Not read yet: refused, by the preview too, so nobody is asked about it.
        let unread = json!({ "path": "crlf.txt", "content": "new\nlines\n" });
        assert!(write_file(&root, "crlf.txt", &unread, &mut seen).unwrap_err().contains("NOT written"));
        assert!(preview(&root, "write_file", &unread, &SharedSeen::default()).is_err());
        read_file(&root, "crlf.txt", &json!({}), &mut seen).unwrap();
        write_file(&root, "crlf.txt", &json!({ "content": "new\nlines\n" }), &mut seen).unwrap();
        assert_eq!(std::fs::read_to_string(root.join("crlf.txt")).unwrap(), "new\r\nlines\r\n");
        let same = write_file(&root, "crlf.txt", &json!({ "content": "new\nlines\n" }), &mut seen).unwrap();
        assert!(same.starts_with("No changes made"), "{same}");
        assert!(write_file(&root, "../escape.txt", &json!({ "content": "x" }), &mut seen).is_err());
        let listed = list_dir(&root, ".").unwrap();
        assert!(listed.contains("new/\n") && listed.contains("crlf.txt  ("), "{listed}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
