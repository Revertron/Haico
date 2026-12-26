//! What "Allow all" covers for a call that asks, and the commands refused whatever anyone
//! says. Adapted from haico's `permissions.rs`; its workspace boundary is the project folder
//! here, which the file tools and run_command's cwd already keep to.

use serde_json::Value;
use std::collections::HashSet;

/// Programs where the bare name says almost nothing about what is about to happen, so the
/// subcommand belongs in the permission key: approving "cargo build" must not also approve
/// "cargo publish".
const SUBCOMMAND_PROGRAMS: &[&str] = &[
    "git", "cargo", "npm", "npx", "pnpm", "yarn", "gh", "docker", "kubectl", "make", "go", "pip", "pip3", "python",
    "python3", "dotnet", "systemctl", "brew", "apt", "winget",
];

/// What "Allow all" remembers for one call: every key must be approved before a later call
/// runs unasked, and the label says what the user would be approving.
pub struct Scope {
    pub keys: Vec<String>,
    pub label: String,
}

/// The "Allow all" answers given in one chat this session. Never saved: consent the user did
/// not give this session should not be waiting for them at the next start.
#[derive(Default)]
pub struct Grants {
    allowed: HashSet<String>,
}

impl Grants {
    /// An empty key list is never allowed: that would turn a malformed call into a silently
    /// permitted one.
    pub fn covers(&self, keys: &[String]) -> bool {
        !keys.is_empty() && keys.iter().all(|key| self.allowed.contains(key))
    }

    pub fn allow(&mut self, keys: &[String]) {
        self.allowed.extend(keys.iter().cloned());
    }
}

/// The scope of "Allow all" for a call that asks.
pub fn scope(tool: &str, args: &Value) -> Scope {
    match tool {
        // One scope for both: approving `npm run dev` approves it in the foreground or not.
        "run_command" | "run_background" => command_scope(args["command"].as_str().unwrap_or_default()),
        // A chat is one project, so a write approved anywhere in it is approved in all of it.
        "write_file" => Scope { keys: vec!["write_file".into()], label: "Allow all file writes in this project".into() },
        "edit_file" => Scope { keys: vec!["edit_file".into()], label: "Allow all file edits in this project".into() },
        // Asked only for the files it may write, so what is allowed is writing them.
        crate::agent::NAME => Scope {
            keys: crate::files::WRITES.map(String::from).to_vec(),
            label: "Allow all file writes and edits in this project".into(),
        },
        crate::files::APPEND => {
            Scope { keys: vec![tool.into()], label: "Allow adding to any file in this project".into() }
        }
        "web_search" => Scope { keys: vec![tool.into()], label: "Allow all web searches".into() },
        "web_get" => Scope { keys: vec![tool.into()], label: "Allow all page reads".into() },
        "web_fetch" => Scope { keys: vec![tool.into()], label: "Allow all page extractions".into() },
        crate::page::NAME => {
            let hosts = crate::page::hosts(args).unwrap_or_default();
            // Without their names, which are in what is asked: a label that long pushed the field for
            // rejecting the call out of the panel.
            let label = match hosts.len() {
                0 => "Allow looking at all pages".to_string(),
                1 => "Allow all pages to load from this host".to_string(),
                n => format!("Allow all pages to load from these {n} hosts"),
            };
            Scope {
                keys: std::iter::once(tool.to_string()).chain(hosts.iter().map(|h| format!("{tool}:{h}"))).collect(),
                label,
            }
        }
        _ => Scope { keys: vec![tool.into()], label: format!("Allow all '{}' calls", crate::mcp::shown(tool).as_deref().unwrap_or(tool)) },
    }
}

fn command_scope(command: &str) -> Scope {
    let segments = command_segments(command);
    // An interpreter cannot be approved by program name: "powershell" says nothing about what
    // it will be handed, and the model writes those scripts itself.
    if segments.iter().any(|segment| runs_arbitrary_code(segment)) {
        return Scope {
            keys: vec![format!("run_command:exact:{}", command.trim())],
            label: "Allow this exact command again".into(),
        };
    }
    let mut prefixes: Vec<String> =
        segments.iter().map(|segment| command_prefix(segment)).filter(|prefix| !prefix.is_empty()).collect();
    prefixes.sort();
    prefixes.dedup();
    // A long chain would otherwise produce a label nobody reads, which is how a broad grant
    // slips past unnoticed.
    const MAX_SHOWN: usize = 4;
    let shown = prefixes.iter().take(MAX_SHOWN).map(|p| format!("'{p}'")).collect::<Vec<_>>().join(", ");
    let label = if prefixes.len() > MAX_SHOWN {
        format!("Allow all {shown} and {} more commands", prefixes.len() - MAX_SHOWN)
    } else {
        format!("Allow all {shown} commands")
    };
    Scope { keys: prefixes.iter().map(|prefix| format!("run_command:{prefix}")).collect(), label }
}

/// Why a command line is refused before anyone is asked, if it is.
pub fn refusal(command: &str) -> Option<String> {
    let segments = command_segments(command);
    if segments.is_empty() {
        return Some("Refusing to run an empty command.".into());
    }
    for segment in &segments {
        if let Some(reason) = destructive_command(segment) {
            let shown: String = segment.chars().take(200).collect();
            return Some(format!(
                "Refusing to run '{shown}': {reason}. If this really is what is wanted, the user has to run it \
                 themselves."
            ));
        }
    }
    if segments.iter().all(|segment| command_prefix(segment).is_empty()) {
        return Some("Refusing to run an unrecognizable command.".into());
    }
    None
}

// Split a shell command into the pieces that will actually run.
//
// Without this a chain rides in on one approved prefix: having allowed "git status", the model
// could run "git status && rm -rf build" with no further prompt. A separator inside a quoted
// string that is not one only ever adds a segment to approve, never hides one.
//
// Escapes are what the shells disagree on: `echo \" && rm -rf x` is two commands to bash but
// one quoted string to a reader that ignores `\`. The escape is `\` in bash and sh, `` ` `` in
// PowerShell, `^` in cmd and nothing inside cmd's quotes, and run_command can be any of them,
// so the line is split once per reading and every segment any reading finds must pass.
pub fn command_segments(command: &str) -> Vec<String> {
    let mut segments: Vec<String> = Vec::new();
    for escape in [None, Some('\\'), Some('`'), Some('^')] {
        for segment in segments_reading(command, escape) {
            if !segments.contains(&segment) {
                segments.push(segment);
            }
        }
    }
    segments
}

fn segments_reading(command: &str, escape: Option<char>) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut chars = command.chars().peekable();
    // Quoting is tracked, or a separator inside a quoted argument splits the command into
    // nonsense: a PowerShell one-liner full of ';' in its -Command string produced a dozen
    // fake "commands" in haico's approval prompt, one of which was the interpreter itself.
    let mut in_single = false;
    let mut in_double = false;
    while let Some(c) = chars.next() {
        match c {
            c if Some(c) == escape && !in_single => {
                current.push(c);
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            }
            '\'' if !in_double => {
                in_single = !in_single;
                current.push(c);
            }
            '"' if !in_single => {
                in_double = !in_double;
                current.push(c);
            }
            '&' | '|' if !in_single && !in_double && chars.peek() == Some(&c) => {
                chars.next();
                segments.push(std::mem::take(&mut current));
            }
            // A lone `&` chains in cmd and backgrounds in sh, and either way what follows runs:
            // haico's reading left it out, so `git status & rm -rf x` was keyed as `git status`
            // alone. Not in a redirection (`2>&1`, `&>`), where it joins rather than splits.
            '&' if !in_single && !in_double && !current.ends_with(['>', '<']) && chars.peek() != Some(&'>') => {
                segments.push(std::mem::take(&mut current))
            }
            ';' | '\n' | '|' if !in_single && !in_double => segments.push(std::mem::take(&mut current)),
            _ => current.push(c),
        }
    }
    segments.push(current);
    segments.into_iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
}

/// Interpreters: `powershell -Command "..."` or `sh -c "..."` can do anything at all, so the
/// program name says nothing about what will happen.
const INTERPRETERS: &[&str] = &[
    "sh", "bash", "zsh", "dash", "ksh", "fish", "powershell", "powershell.exe", "pwsh", "pwsh.exe", "cmd", "cmd.exe",
    "python", "python3", "node", "perl", "ruby", "deno", "php",
];

/// Whether this segment hands work to an interpreter, inline or as a script file: haico once
/// offered "allow all 'powershell'" for `powershell -File .\test3.ps1`, and since the model
/// writes the .ps1 itself, that approves anything it later chooses to write.
pub fn runs_arbitrary_code(segment: &str) -> bool {
    let Some(program) = segment.split_whitespace().next().map(|p| p.trim_matches(['"', '\''].as_slice())) else {
        return false;
    };
    if is_script_file_name(program) {
        return true;
    }
    let program = program.rsplit(['/', '\\']).next().unwrap_or(program).to_lowercase();
    INTERPRETERS.contains(&program.as_str())
}

/// Extensions the shell hands to an interpreter when the file itself is the program: haico
/// gave `G:\Temp\test.bat` "allow all 'test.bat'", which approved every later rewrite of it.
const SCRIPT_EXTENSIONS: &[&str] =
    &["bat", "cmd", "ps1", "psm1", "vbs", "js", "mjs", "cjs", "ts", "sh", "bash", "zsh", "py", "pyw", "pl", "rb", "php"];

/// Whether a program token is a script file run directly, by its extension alone: the gate
/// decides before the file exists, and a script yet to be written is no safer.
pub fn is_script_file_name(program: &str) -> bool {
    let name = program.rsplit(['/', '\\']).next().unwrap_or(program);
    name.rsplit_once('.')
        .is_some_and(|(stem, ext)| !stem.is_empty() && SCRIPT_EXTENSIONS.contains(&ext.to_lowercase().as_str()))
}

/// The identifying prefix of one command: the program, plus its subcommand where the program
/// alone is just a multiplexer.
pub fn command_prefix(segment: &str) -> String {
    let mut parts = segment.split_whitespace().map(|p| p.trim_matches(['"', '\''].as_slice())).filter(|p| !p.is_empty());
    let Some(program) = parts.next() else {
        return String::new();
    };
    // "/usr/bin/git" and "git" share one key.
    let program = program.rsplit(['/', '\\']).next().unwrap_or(program).to_lowercase();
    if SUBCOMMAND_PROGRAMS.contains(&program.as_str())
        && let Some(subcommand) = parts.next().filter(|s| !s.starts_with('-'))
    {
        return format!("{program} {subcommand}");
    }
    program
}

// Commands that are catastrophic and essentially never what was meant. A guard against a
// model's accident, not a security boundary: anything determined can express the same effect
// in a form this does not recognize. Deliberately narrow, so it does not train the user to
// ignore it.
fn destructive_command(segment: &str) -> Option<&'static str> {
    let lowered = segment.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    for prefix in ["rm -rf", "rm -fr", "rm -r -f", "rm -f -r", "rm --recursive --force"] {
        if let Some(rest) = lowered.strip_prefix(prefix) {
            let target = rest.trim();
            if matches!(target, "/" | "/*" | "~" | "~/" | "~/*" | "$home" | "$home/*") || target.starts_with("/ ") {
                return Some("recursive delete of the filesystem root or home directory");
            }
        }
    }
    if lowered.starts_with("mkfs") || lowered.contains(" mkfs.") {
        return Some("filesystem format");
    }
    if lowered.contains("dd ") && lowered.contains("of=/dev/") {
        return Some("raw write to a block device");
    }
    if lowered.replace(' ', "").contains(":(){:|:&};:") {
        return Some("fork bomb");
    }
    if lowered.starts_with("format c:") || lowered.starts_with("format /") {
        return Some("drive format");
    }
    if lowered.starts_with("del /f /s /q c:\\") || lowered.starts_with("rd /s /q c:\\") {
        return Some("recursive delete of the system drive");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn keys(command: &str) -> Vec<String> {
        scope("run_command", &json!({ "command": command })).keys
    }

    #[test]
    fn splits_chained_shell_commands() {
        assert_eq!(command_segments("cargo build"), vec!["cargo build"]);
        // The whole point: a chain must not be treated as one approved command.
        assert_eq!(command_segments("git status && rm -rf build"), vec!["git status", "rm -rf build"]);
        assert_eq!(command_segments("a ; b || c | d"), vec!["a", "b", "c", "d"]);
        assert_eq!(command_segments("a & b"), vec!["a", "b"]);
        assert!(command_segments("git status & rm -rf x").iter().any(|s| s == "rm -rf x"));
        // A redirection is not a chain.
        assert_eq!(command_segments("cargo build 2>&1"), vec!["cargo build 2>&1"]);
        assert_eq!(command_segments("cargo build &> log.txt"), vec!["cargo build &> log.txt"]);
        assert_eq!(command_segments("   "), Vec::<String>::new());
    }

    #[test]
    fn separators_inside_quotes_do_not_split_a_command() {
        let command = "powershell -Command \"$s = New-Object System.Net.Sockets.TcpClient; \
                       $writer.WriteLine('GET / HTTP/1.1'); $writer.Flush(); $s.Close()\"";
        assert_eq!(command_segments(command).len(), 1);
        assert_eq!(command_segments("sh -c 'a; b | c'").len(), 1);
        assert_eq!(command_segments("echo \"it's fine; really\"").len(), 1);
        assert_eq!(command_segments("echo \"a; b\" && rm -rf /tmp/x"), vec!["echo \"a; b\"", "rm -rf /tmp/x"]);
    }

    #[test]
    fn an_escaped_quote_cannot_hide_a_chain_from_any_shell() {
        for line in ["echo \\\" && rm -rf x", "echo `\" && rm -rf x", "echo ^\" && rm -rf x"] {
            let segments = command_segments(line);
            assert!(segments.iter().any(|s| s == "rm -rf x"), "{line}: {segments:?}");
        }
        // In cmd a backslash escapes nothing, so `"C:\dir\"` is a finished string.
        let segments = command_segments(r#"dir "C:\dir\" && rm -rf x"#);
        assert!(segments.iter().any(|s| s == "rm -rf x"), "{segments:?}");
        assert_eq!(command_segments("git status && cargo test"), vec!["git status", "cargo test"]);
    }

    #[test]
    fn an_inline_script_is_approved_only_as_itself() {
        assert!(runs_arbitrary_code("powershell -Command \"$x = 1\""));
        assert!(runs_arbitrary_code("sh -c 'rm -rf build'"));
        assert!(runs_arbitrary_code("C:\\Windows\\System32\\cmd.exe /c dir"));
        assert!(runs_arbitrary_code("powershell -ExecutionPolicy Bypass -File .\\test3.ps1"));
        assert!(runs_arbitrary_code("python script.py"));
        assert!(runs_arbitrary_code("G:\\Temp\\test.bat"));
        assert!(runs_arbitrary_code("./run.sh"));
        assert!(!runs_arbitrary_code("cargo build"));
        assert!(!runs_arbitrary_code("cargo.exe build"));
        assert!(!runs_arbitrary_code(".bashrc"));

        let script = keys("powershell -Command \"$x = 1; $x\"");
        assert_eq!(script, vec!["run_command:exact:powershell -Command \"$x = 1; $x\"".to_string()]);
        let mut grants = Grants::default();
        grants.allow(&script);
        assert!(grants.covers(&keys("powershell -Command \"$x = 1; $x\"")));
        assert!(!grants.covers(&keys("powershell -Command \"rm -rf C:\\\"")));
        assert!(!grants.covers(&keys("powershell Get-Process")));
    }

    #[test]
    fn allow_all_does_not_leak_across_commands() {
        let mut grants = Grants::default();
        grants.allow(&keys("git status"));
        assert!(grants.covers(&keys("git status --short")));
        assert!(!grants.covers(&keys("git push")));
        assert!(!grants.covers(&keys("cargo build")));
        assert!(!grants.covers(&keys("git status && rm -rf build")));
        grants.allow(&keys("git status && cargo build"));
        assert!(grants.covers(&keys("cargo build --release")));
        assert!(!grants.covers(&keys("cargo publish")));
        assert!(!Grants::default().covers(&[]));
    }

    #[test]
    fn a_long_chain_does_not_produce_an_unreadable_label() {
        let scope = scope("run_command", &json!({ "command": "a && b && c && d && e && f && g" }));
        assert_eq!(scope.keys.len(), 7);
        assert!(scope.label.contains("3 more"), "{}", scope.label);
    }

    #[test]
    fn derives_permission_prefixes() {
        assert_eq!(command_prefix("git status --short"), "git status");
        assert_ne!(command_prefix("cargo publish"), command_prefix("cargo build"));
        assert_eq!(command_prefix("git --version"), "git");
        assert_eq!(command_prefix("/usr/bin/ls -la"), "ls");
        assert_eq!(command_prefix("C:\\Windows\\System32\\WHERE.exe rustc"), "where.exe");
        assert_eq!(command_prefix(""), "");
    }

    #[test]
    fn refuses_catastrophic_commands() {
        let refused = |command: &str| refusal(command).is_some();
        assert!(refused("rm -rf /"));
        assert!(refused("rm -fr /*"));
        assert!(refused("rm -rf ~"));
        assert!(refused("mkfs.ext4 /dev/sda1"));
        assert!(refused("dd if=/dev/zero of=/dev/sda"));
        assert!(refused("cargo build && rm -rf /"));
        assert!(refused("   "));
        // A deny-list that fires on real commands just trains the user to ignore it.
        assert!(!refused("rm -rf build"));
        assert!(!refused("rm -rf ./target/debug"));
        assert!(!refused("cargo build --release"));
        assert!(!refused("git clean -fdx"));
    }
}
