//! Skills: instructions for one kind of task, taken in only when the task comes up. The format is
//! the one other agents use, a folder with a `SKILL.md` and whatever files it points at, so what
//! was written for them works here. Adapted from haico's `skills.rs`.
//!
//! The system prompt has a line on each; the model takes in the rest with the `skill` tool, or the
//! user names one with a / at the start of a message, and its instructions go with that message
//! (`Message::mentions`). A skill's other files are read with the same tool: the file tools stop at
//! the project's folder, and a plain chat has none.

use crate::files;
use crate::store::{Mention, Policies, Policy};
use crate::tools::Output;
use serde_json::{Value, json};
use std::ops::Range;
use std::path::{Path, PathBuf};

pub const NAME: &str = "skill";
const FILE: &str = "SKILL.md";
/// Whose `skills` folders are looked in, in a project and in the user's home folder, the first to have a name
/// winning. Other agents' places are read too: a skill made for one needn't be copied.
const PLACES: [&str; 3] = [".haico", ".agents", ".claude"];
/// The files beside the instructions that the model is told of; it can list a folder for more.
const LISTED: usize = 50;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skill {
    /// Its folder's name: what `SKILL.md` calls it can be another, that nothing is found by.
    pub name: String,
    /// What it is for and when, all of it: cut short it loses the "when", which comes last.
    pub about: String,
    pub dir: PathBuf,
    /// The model is told of it. Its author can leave starting it to the user, as for a deploy.
    pub for_model: bool,
    /// The user is offered it. Its author can keep it to the model, as for background knowledge.
    pub for_user: bool,
}

/// The folders to look in, the ones that go first first: a project's own skills know it better.
pub fn places(project: Option<&Path>, own: &Path, home: Option<&Path>) -> Vec<PathBuf> {
    let of = |root: &Path| PLACES.map(|p| root.join(p).join("skills"));
    let mut places: Vec<PathBuf> = project.into_iter().flat_map(of).collect();
    places.push(own.to_path_buf());
    places.extend(home.into_iter().flat_map(of));
    places
}

/// The skills in these folders, one of each name, by name.
pub fn find(places: &[PathBuf]) -> Vec<Skill> {
    let mut found: Vec<Skill> = Vec::new();
    for place in places {
        for entry in std::fs::read_dir(place).into_iter().flatten().flatten() {
            let (dir, name) = (entry.path(), entry.file_name().to_string_lossy().into_owned());
            if found.iter().any(|s| s.name.eq_ignore_ascii_case(&name)) {
                continue;
            }
            let Ok(bytes) = std::fs::read(dir.join(FILE)) else { continue };
            let text = String::from_utf8_lossy(&bytes);
            let (head, body) = split(&text);
            let first = || body.lines().map(|l| l.trim_start_matches('#').trim()).find(|l| !l.is_empty()).unwrap_or_default();
            let about = value(head, "description").filter(|d| !d.is_empty()).unwrap_or_else(|| first().to_string());
            found.push(Skill {
                name,
                about: about.split_whitespace().collect::<Vec<_>>().join(" "),
                dir,
                for_model: value(head, "disable-model-invocation").as_deref() != Some("true"),
                for_user: value(head, "user-invocable").as_deref() != Some("false"),
            });
        }
    }
    // In one order always, or the server would read the conversation again for a changed prompt.
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

/// The head of a `SKILL.md`, between its lines of dashes, and the instructions under it.
fn split(text: &str) -> (&str, &str) {
    let text = text.trim_start_matches('\u{feff}');
    let Some(rest) = text.strip_prefix("---") else { return ("", text) };
    let Some(end) = rest.find("\n---") else { return ("", text) };
    (&rest[..end], rest[end + 4..].split_once('\n').map_or("", |(_, body)| body))
}

/// A value of the head. Not all of YAML, but what these files have: a value on the line, quoted or
/// not, or on the indented lines under it.
fn value(head: &str, key: &str) -> Option<String> {
    let mut lines = head.lines();
    let first = lines.by_ref().find_map(|l| l.strip_prefix(key)?.trim_start().strip_prefix(':'))?.trim();
    let under = lines.take_while(|l| l.trim().is_empty() || l.starts_with(char::is_whitespace)).map(str::trim);
    let first = if first.starts_with(['>', '|']) { "" } else { first };
    let all = [first].into_iter().chain(under).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" ");
    let unquoted = ['"', '\''].iter().find_map(|q| all.strip_prefix(*q)?.strip_suffix(*q));
    Some(unquoted.map_or(all.clone(), |v| v.replace("\\\"", "\"")))
}

/// Whether the model is told of the skills. In a project unless switched off; in a plain chat only
/// once switched on, since a chat with no tools works with models that take none.
pub fn on(policies: &Policies, project: bool) -> bool {
    policies.get(NAME).map_or(project, |p| *p != Policy::Deny)
}

/// Whether a message names a skill, whose files the model may then need the tool for.
pub fn named(mentions: &[Mention]) -> bool {
    mentions.iter().any(Mention::is_skill)
}

/// The skills as the system prompt has them; None when there are none for the model.
pub fn index(skills: &[Skill]) -> Option<String> {
    let lines: Vec<String> = skills.iter().filter(|s| s.for_model).map(line).collect();
    (!lines.is_empty()).then(|| {
        format!(
            "# Skills\nInstructions for particular kinds of task, one line each saying when they apply. When the user's \
             request is one of these, call `skill` with the name before you start, and follow what it returns.\n\n{}",
            lines.join("\n")
        )
    })
}

pub fn line(skill: &Skill) -> String {
    format!("- {}: {}", skill.name, skill.about)
}

pub fn definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": NAME,
            "description": "Load a skill: instructions somebody wrote for doing one kind of task well. The system prompt lists them by name. When the request matches one, load it before you start the work rather than guess at what it says. With `file` it returns one of the skill's own files instead, which its instructions point at.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "The skill's name, as listed" },
                    "file": { "type": "string", "description": "A file or folder of the skill, relative to its folder. Leave it out for the instructions." },
                    "offset": { "type": "integer", "description": "The first line of the file to read, counted from 1 (default 1)" },
                    "limit": { "type": "integer", "description": "How many lines of the file to read (default 2000)" }
                },
                "required": ["name"]
            }
        }
    })
}

/// Answers a call; `runs` says whether the model can run commands.
pub async fn call(skills: &[Skill], args: &Value, runs: bool, sight: files::Sight) -> Output {
    let wanted = args["name"].as_str().unwrap_or_default().trim().trim_start_matches('/');
    let Some(skill) = skills.iter().find(|s| s.name.eq_ignore_ascii_case(wanted)) else {
        let names: Vec<&str> = skills.iter().filter(|s| s.for_model).map(|s| s.name.as_str()).collect();
        return Output::err(format!("There is no skill named `{wanted}`. There are: {}.", names.join(", ")));
    };
    let file = args["file"].as_str().map(str::trim).filter(|f| !f.is_empty() && *f != FILE);
    let Some(file) = file else {
        return instructions(skill, None, runs).map_or_else(Output::err, Output::ok);
    };
    let tool = if skill.dir.join(file).is_dir() { "list_dir" } else { "read_file" };
    let mut args = args.clone();
    args["path"] = json!(file);
    // Kept apart from what was read of the project, whose files are the only ones it can write.
    let mut out = files::call(&skill.dir, tool, &args, &Default::default(), sight, None).await;
    if out.error {
        out.text = out.text.replace("project folder", "skill's folder");
    }
    out
}

/// A skill as the model gets it. `given` is what the user wrote after its name.
fn instructions(skill: &Skill, given: Option<&str>, runs: bool) -> Result<String, String> {
    let file = skill.dir.join(FILE);
    let bytes = std::fs::read(&file).map_err(|e| format!("The skill's {} can't be read: {e}", file.display()))?;
    let text = String::from_utf8_lossy(&bytes);
    // With slashes that every shell takes.
    let dir = skill.dir.display().to_string().replace('\\', "/");
    let body = split(&text).1.trim().replace("${CLAUDE_SKILL_DIR}", &dir);
    let body = body.replace("$ARGUMENTS", given.unwrap_or_default());

    let mut out = format!("# Skill: {}\n", skill.name);
    let files = beside(&skill.dir);
    if !files.is_empty() {
        let more = files.len().saturating_sub(LISTED);
        let more = if more > 0 { format!(" and {more} more") } else { String::new() };
        out.push_str(&format!(
            "Its folder is {dir}, and paths in the instructions are relative to it. It has {}{more}: read them with the \
             `skill` tool's `file`.",
            files[..files.len().min(LISTED)].join(", ")
        ));
        if runs {
            out.push_str(" Run its scripts with run_command, by their whole path.");
        }
        out.push('\n');
    }
    if let Some(given) = given.filter(|g| !g.is_empty()) {
        out.push_str(&format!("The user started it with: {given}\n"));
        // Not filled in: a script in the instructions has a $1 of its own.
        if body.contains("$0") || body.contains("$1") {
            out.push_str("Where the instructions say $0, $1 and so on, they mean the words of that, counted from 0.\n");
        }
    }
    out.push_str(&format!("\n{body}"));
    Ok(out)
}

/// What is in a skill's folder beside its instructions; folders end in a slash.
fn beside(dir: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let mut names: Vec<String> = entries
        .map(|e| format!("{}{}", e.file_name().to_string_lossy(), if e.path().is_dir() { "/" } else { "" }))
        .filter(|n| n != FILE && !n.starts_with('.'))
        .collect();
    names.sort();
    names
}

/// The names a text has where a skill can be: after a / that begins it or a paragraph of it.
/// Messages that waited are joined as paragraphs, so each can start one.
fn names(text: &str) -> impl Iterator<Item = Range<usize>> {
    let starts = std::iter::once(0).chain(text.match_indices("\n\n").map(|(i, _)| i + 2));
    starts.filter(|&at| text[at..].starts_with('/')).map(|at| {
        let rest = &text[at..];
        at..at + rest.find(char::is_whitespace).unwrap_or(rest.len())
    })
}

/// The skill being named where the cursor is: its whole range, and the name up to the cursor.
pub fn typed(text: &str, cursor: usize) -> Option<(Range<usize>, String)> {
    let range = names(text).find(|r| r.start < cursor && cursor <= r.end)?;
    Some((range.clone(), text[range.start + 1..cursor].to_string()))
}

/// The skills a message starts, with their instructions. Only names that are a skill's exactly:
/// a path begins with a / as well.
pub fn started(skills: &[Skill], text: &str, runs: bool) -> Vec<Mention> {
    let found: Vec<(Range<usize>, &Skill)> = names(text)
        .filter_map(|r| Some((r.clone(), skills.iter().find(|s| s.for_user && s.name == text[r.start + 1..r.end])?)))
        .collect();
    let mut started: Vec<Mention> = Vec::new();
    for (i, (range, skill)) in found.iter().enumerate() {
        let end = found.get(i + 1).map_or(text.len(), |(next, _)| next.start);
        let path = format!("/{}", skill.name);
        if started.iter().any(|m| m.path == path) {
            continue;
        }
        started.push(match instructions(skill, Some(text[range.end..end].trim()), runs) {
            Ok(text) => Mention { path, about: "skill".into(), text, image: None },
            Err(why) => Mention::not_sent(path, why),
        });
    }
    started
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("haico-skills-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn skill(place: &Path, name: &str, text: &str) {
        std::fs::create_dir_all(place.join(name)).unwrap();
        std::fs::write(place.join(name).join(FILE), text).unwrap();
    }

    #[test]
    fn skills_are_found_by_folder_and_a_projects_own_come_first() {
        let base = folder("find");
        let (project, own, home) = (base.join("project"), base.join("own"), base.join("home"));
        skill(&project.join(".claude/skills"), "deploy", "---\nname: other\ndescription: \"Say \\\"go\\\".\"\n---\nP");
        skill(&own, "Deploy", "---\ndescription: mine\n---\nU");
        skill(&home.join(".agents/skills"), "pdf", "\u{feff}---\r\ndescription: >\r\n  Work with PDFs.\r\n\r\n  Use when one: comes up.\r\nlicense: MIT\r\n---\r\nbody\r\n");
        skill(&home.join(".claude/skills"), "bare", "\n# Format the changelog\n\nMore.");
        skill(&own, "quiet", "---\ndescription: d\ndisable-model-invocation: true\n---\n");
        skill(&own, "inner", "---\ndescription: d\nuser-invocable: false\n---\n");
        std::fs::create_dir_all(own.join("no-skill")).unwrap();

        let found = find(&places(Some(&project), &own, Some(&home)));
        let shown: Vec<_> = found.iter().map(|s| (s.name.as_str(), s.about.as_str(), s.for_model, s.for_user)).collect();
        assert_eq!(
            shown,
            [
                ("bare", "Format the changelog", true, true),
                ("deploy", "Say \"go\".", true, true),
                ("inner", "d", true, false),
                ("pdf", "Work with PDFs. Use when one: comes up.", true, true),
                ("quiet", "d", false, true),
            ]
        );
        let index = index(&found).unwrap();
        assert!(index.contains("- pdf: Work") && index.contains("inner") && !index.contains("quiet"), "{index}");
        assert!(super::index(&found[4..]).is_none());
        assert_eq!(find(&places(None, &own, None)).len(), 3);
    }

    #[test]
    fn a_message_starts_the_skills_it_begins_with() {
        let own = folder("start");
        skill(&own, "review", "---\ndescription: d\n---\nCheck $ARGUMENTS in ${CLAUDE_SKILL_DIR}/x.");
        skill(&own, "ship", "---\ndescription: d\n---\nShip $0.");
        let skills = find(std::slice::from_ref(&own));
        let paths = |text: &str| started(&skills, text, true).into_iter().map(|m| m.path).collect::<Vec<_>>();
        assert_eq!(paths("/review a.rs"), ["/review"]);
        assert_eq!(paths("/review a.rs\n\n/ship 1.2\n\n/ship 1.3"), ["/review", "/ship"]);
        for none in ["see /review", "/reviews", "/tmp/review", "/Review", "a\n/review", "/"] {
            assert!(paths(none).is_empty(), "{none}");
        }
        let both = started(&skills, "/review a.rs b\n\n/ship 1.2", true);
        assert!(both[0].text.contains("Check a.rs b in ") && !both[0].text.contains("${") && !both[0].text.contains("folder"));
        assert!(both[1].text.contains("started it with: 1.2") && both[1].text.contains("counted from 0"), "{}", both[1].text);

        assert_eq!(typed("/rev", 4), Some((0..4, "rev".into())));
        assert_eq!(typed("a\n\n/review x", 6), Some((3..10, "re".into())));
        assert!(typed("/review x", 9).is_none() && typed("a /rev", 6).is_none() && typed("/rev", 0).is_none());
    }

    #[tokio::test]
    async fn the_model_reads_a_skill_and_its_files_and_nothing_around_it() {
        let own = folder("call");
        skill(&own, "site", "---\ndescription: d\n---\nSee designs/a.md.");
        std::fs::create_dir_all(own.join("site/designs")).unwrap();
        std::fs::write(own.join("site/designs/a.md"), "round corners\n").unwrap();
        std::fs::write(own.join("secret.txt"), "x").unwrap();
        let skills = find(std::slice::from_ref(&own));
        let ask = async |args: Value| call(&skills, &args, false, crate::store::Config::default().sight(false)).await;

        let whole = ask(json!({ "name": "/Site" })).await;
        assert!(whole.text.ends_with("See designs/a.md.") && whole.text.contains("It has designs/:"), "{}", whole.text);
        assert!(!whole.text.contains("run_command"));
        assert!(ask(json!({ "name": "site", "file": "designs/a.md" })).await.text.contains("round corners"));
        assert!(ask(json!({ "name": "site", "file": "designs" })).await.text.contains("a.md"));
        let out = ask(json!({ "name": "site", "file": "../secret.txt" })).await;
        assert!(out.error && out.text.contains("outside the skill's folder"), "{}", out.text);
        assert!(ask(json!({ "name": "nope" })).await.text.contains("There are: site"));
    }
}
