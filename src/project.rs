//! The system prompt: the expert's own, what the chat's tools are for, and in a project how to
//! work on code, where the model is, and the project's own instructions.

use crate::command;
use crate::page;
use crate::shell::Shell;
use crate::skills::{self, Skill};
use crate::store::{Chat, Expert, Policy, local_offset_ms, now_ms, policy};
use crate::tasks;
use std::path::Path;

/// The files a project keeps its instructions for coding agents in. The first one it has is
/// read; projects with several usually have them say the same.
const INSTRUCTION_FILES: [&str; 3] = ["HAICO.md", "AGENTS.md", "CLAUDE.md"];

/// How to work, for models that were not trained as coding agents: each line is there because
/// small models do the opposite when left alone.
const WORKING: &str = "\
# How to work
- Look at the code before you change it or answer about it: find the place with grep or glob, then read it. Do not \
guess what a file contains.
- Follow the project's own conventions: its style, its helpers and the libraries it already uses. Check that a \
library is there before you use it.
- Do what was asked, all of it, and nothing beyond it. If you notice something else worth doing, mention it at the end.
- Keep going until the task is done. Do not stop to announce what you will do next: do it.
- Check your work: after changing code, build it or run its tests with the project's own commands, and fix what you \
broke. If something can't be checked, say so. Never say that something works when you have not seen it work.
- When something fails, read the error and find its cause before trying again. Do not repeat a call that has just \
failed without changing anything.
- Several calls that don't depend on each other can be made in one reply.
- Do not commit, push or publish unless you are asked to.
- When you are done, say briefly what you changed and how you checked it. Name code as path:line.";

/// The project's instruction file, with its contents. Read every turn, so an edit to it takes
/// effect in a running chat.
pub fn instructions(root: &Path) -> Option<(&'static str, String)> {
    INSTRUCTION_FILES.iter().find_map(|name| {
        let bytes = std::fs::read(root.join(name)).ok()?;
        let text = String::from_utf8_lossy(&bytes).trim_start_matches('\u{feff}').trim().to_string();
        (!text.is_empty()).then_some((*name, text))
    })
}

/// The project's branch, last commits and whether it has uncommitted changes, or that it is no
/// git repository. Blocking: git can take seconds in a big tree.
pub fn git_state(root: &Path) -> String {
    let Some(branch) = git(root, &["rev-parse", "--abbrev-ref", "HEAD"]).or_else(|| git(root, &["branch", "--show-current"]))
    else {
        return "It is not a git repository.".into();
    };
    let changed = git(root, &["status", "--short"]).unwrap_or_default().lines().count();
    let mut state = format!("It is a git repository, on branch {branch}, with ");
    state.push_str(&match changed {
        0 => "no uncommitted changes".to_string(),
        1 => "1 uncommitted change".to_string(),
        n => format!("{n} uncommitted changes"),
    });
    state.push_str(" when this conversation began.");
    if let Some(log) = git(root, &["log", "--oneline", "-5"]).filter(|l| !l.is_empty()) {
        state.push_str(&format!(" Its last commits then:\n{log}"));
    }
    state
}

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let mut command = std::process::Command::new("git");
    command.arg("-C").arg(root).args(args).stdin(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(crate::shell::CREATE_NO_WINDOW);
    }
    let output = command.output().ok().filter(|o| o.status.success())?;
    Some(String::from_utf8_lossy(&output.stdout).trim_end().to_string())
}

/// Everything the model is told before the conversation: in a plain chat with no tools, the date.
pub fn system_prompt(chat: &Chat, expert: Option<&Expert>, shell: &Result<Shell, String>, skills: &[Skill]) -> String {
    let skills = skills::index(skills).filter(|_| skills::on(&chat.policies, chat.project.is_some()));
    let mut parts: Vec<String> = Vec::new();
    let on = |name: &str| policy(&chat.policies, name) != Policy::Deny && (name != page::NAME || page::available());
    let named = |list: &[(&str, &str)]| -> Vec<String> {
        list.iter().filter(|(tool, _)| on(tool)).map(|(_, text)| text.to_string()).collect()
    };
    if let Some(prompt) = expert.map(|e| e.system_prompt.trim()).filter(|p| !p.is_empty()) {
        parts.push(prompt.to_string());
    }
    let web = named(&[
        ("web_search", "search the web with web_search"),
        ("web_get", "read a page with web_get"),
        ("web_fetch", "have web_fetch extract a specific fact from a page"),
    ]);
    // In every chat: a plain one was told nothing, and the model took the year its training ended for this one.
    let mut date = format!("Today is {}.", today());
    if !web.is_empty() {
        date.push_str(&format!(
            " You can {}; use them for anything recent or that you are unsure of, and cite the URLs you used.",
            join(&web)
        ));
    }
    parts.push(date);
    let Some(dir) = &chat.project else {
        parts.extend(skills);
        parts.extend(chat.hook_context.clone());
        return parts.join("\n\n");
    };

    let abilities = named(&[
        ("list_dir", "see what is in a folder with list_dir"),
        ("glob", "find files by name with glob"),
        ("grep", "search their contents with grep"),
        ("read_file", "read a file with read_file"),
        ("edit_file", "change part of a file with edit_file"),
        ("write_file", "create or replace a file with write_file"),
        (crate::files::APPEND, "add to the end of a file with append_to_file"),
        (command::NAME, "run shell commands in it with run_command"),
        (command::BACKGROUND, "keep a dev server or watcher running with run_background"),
        (page::NAME, "see a web page as a browser shows it with view_page"),
    ]);
    let mut note = format!("You are a coding agent working in the project folder {}.", dir.display());
    if !abilities.is_empty() {
        note.push_str(&format!(
            " You can {}; paths are relative to the project folder, and nothing outside it can be reached.",
            join(&abilities)
        ));
    }
    // Told up front, or the model learns of a prompt only from a refusal it then argues with.
    let asks: Vec<String> = crate::files::WRITES
        .into_iter()
        .chain([command::NAME, command::BACKGROUND])
        .filter(|n| policy(&chat.policies, n) == Policy::Ask)
        .map(str::to_string)
        .collect();
    if !asks.is_empty() {
        note.push_str(&format!(
            " Calls to {} have to be approved before they run; one that is refused comes back saying why, and is not to \
             be retried as is.",
            join(&asks)
        ));
    }
    parts.push(note);
    let mut working = WORKING.to_string();
    if on(tasks::TODO) {
        working.push_str("\n- For work of more than a few steps, keep a task list with todo_write and update it as you go.");
    }
    if on(tasks::ASK) {
        working.push_str(
            "\n- When a decision is the user's to make and neither the request nor the code settles it, ask with ask_user \
             before you build on a guess. Do not ask what you can find out.",
        );
    }
    if on(page::NAME) {
        working.push_str("\n- After you have made or changed a web page, look at it with view_page, at 1280 and at 390 wide, and try its menus and forms with steps. Fix what is wrong.");
    }
    if on(crate::agent::NAME) {
        working.push_str(
            "\n- Hand work that means reading a lot to keep a little to sub_agent, and give each part of a broad task that \
             stands on its own to a sub-agent of its own, all in one reply. Do small things yourself.",
        );
    }
    parts.push(working);

    let mut place = format!("# Environment\nPlatform: {}.", std::env::consts::OS);
    if let (Ok(shell), true) = (shell, on(command::NAME)) {
        place.push_str(&format!(" {}", shell.syntax_note()));
    }
    if let Some(git) = &chat.git {
        place.push_str(&format!("\n{git}"));
    }
    parts.push(place);

    if let Some((name, text)) = instructions(dir) {
        parts.push(format!(
            "# Project instructions ({name})\nThey come from this project and take precedence over the general guidance \
             above wherever the two disagree.\n\n{text}"
        ));
    }
    // After them, and with no word on which goes first: a skill is a way to do one kind of task.
    parts.extend(skills);
    parts.extend(chat.hook_context.clone());
    parts.join("\n\n")
}

/// "a", "a and b", "a, b and c".
pub fn join(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// Today's date where the user is, as "Monday, 2026-12-28 (UTC+3)": without it a model searching
/// for "latest" has no idea what now is.
pub fn today() -> String {
    date(now_ms() as i64, local_offset_ms() / 60_000)
}

/// The day it is at `ms` since the epoch, `offset` minutes from UTC. In UTC the date was
/// yesterday's for the first hours of the day east of it.
fn date(ms: i64, offset: i64) -> String {
    let days = (ms + offset * 60_000).div_euclid(86_400_000);
    // The epoch was a Thursday.
    let weekday = ["Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday"][days.rem_euclid(7) as usize];
    let mut zone = "UTC".to_string();
    if offset != 0 {
        zone.push_str(&format!("{}{}", if offset < 0 { '-' } else { '+' }, offset.abs() / 60));
        if offset % 60 != 0 {
            zone.push_str(&format!(":{:02}", offset.abs() % 60));
        }
    }
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{weekday}, {year:04}-{month:02}-{day:02} ({zone})")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("haico-project-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_projects_instructions_come_last_and_the_first_file_wins() {
        let dir = folder("instructions");
        assert!(instructions(&dir).is_none());
        std::fs::write(dir.join("CLAUDE.md"), "\u{feff}use tabs\n").unwrap();
        assert_eq!(instructions(&dir), Some(("CLAUDE.md", "use tabs".into())));
        // An empty file says nothing, so it doesn't stand in the way of the next one.
        std::fs::write(dir.join("HAICO.md"), " \n").unwrap();
        std::fs::write(dir.join("AGENTS.md"), "use spaces").unwrap();
        assert_eq!(instructions(&dir).unwrap().0, "AGENTS.md");

        let chat = Chat { project: Some(dir), git: Some("on branch x".into()), ..Chat::default() };
        let prompt = system_prompt(&chat, None, &Err("none".into()), &[]);
        assert!(prompt.contains("on branch x") && prompt.contains("# How to work"), "{prompt}");
        assert!(prompt.ends_with("use spaces"), "{prompt}");
    }

    #[test]
    fn a_plain_chat_is_told_only_what_applies_to_it() {
        let prompt = system_prompt(&Chat::default(), None, &Err("none".into()), &[]);
        assert!(prompt.starts_with("Today is ") && prompt.ends_with(")."), "{prompt}");
        let policies = [("web_search".to_string(), Policy::Allow)].into_iter().collect();
        let prompt = system_prompt(&Chat { policies, ..Chat::default() }, None, &Err("none".into()), &[]);
        assert!(prompt.contains("web_search") && !prompt.contains("web_get") && !prompt.contains("project"), "{prompt}");
    }

    #[test]
    fn the_date_is_the_users_and_not_utcs() {
        // 2026-12-27 22:30 UTC, a Sunday.
        let ms = 1_798_410_600_000;
        assert_eq!(date(ms, 0), "Sunday, 2026-12-27 (UTC)");
        assert_eq!(date(ms, 180), "Monday, 2026-12-28 (UTC+3)");
        assert_eq!(date(ms, 330), "Monday, 2026-12-28 (UTC+5:30)");
        assert_eq!(date(ms, -210), "Sunday, 2026-12-27 (UTC-3:30)");
        assert_eq!(date(0, -60), "Wednesday, 1969-12-31 (UTC-1)");
    }

    #[test]
    fn a_folder_without_git_says_so() {
        // Under the temp folder, which no repository contains.
        assert_eq!(git_state(&folder("nogit")), "It is not a git repository.");
    }
}
