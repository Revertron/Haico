//! Which shell a project's `run_command` hands a command line to, and what the model is told
//! about that shell's syntax. Adapted from haico's `tools/shells.rs`.
//!
//! One shell per app, chosen by `shell` in the config. haico turned down a tool per shell: a
//! small model given cmd, bash and PowerShell at once picks among them call by call and
//! writes one's syntax into another.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Keeps a console program from opening a console window of its own: the release build is a
/// GUI-subsystem exe with no console for a child to share, so every cmd or bash it started
/// would flash a black window up for as long as the command ran.
#[cfg(windows)]
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Puts a started command into the app's job object, which Windows closes when the app exits
/// however it exits (closed, crashed, ended from Task Manager), killing everything in it. A
/// background dev server would otherwise outlive the app holding its port, with nothing left
/// that knows its pid; children a command starts join the job with it.
///
/// What the command starts in the moment before it is assigned is not in the job; a process
/// can't be started inside one without suspending it, and that moment is a few microseconds.
#[cfg(windows)]
pub fn contain(child: &tokio::process::Child) {
    use std::sync::OnceLock;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectExtendedLimitInformation, SetInformationJobObject,
    };
    // The handle is kept open for the app's whole life on purpose: closing it is what kills.
    static JOB: OnceLock<usize> = OnceLock::new();
    let job = *JOB.get_or_init(|| unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return 0;
        }
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &limits as *const _ as *const core::ffi::c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        job as usize
    });
    if let (true, Some(process)) = (job != 0, child.raw_handle()) {
        unsafe { AssignProcessToJobObject(job as _, process as _) };
    }
}

/// A process group the app has started, by its leader's pid, and when the leader started.
#[cfg(unix)]
type Group = (u32, Option<u64>);

#[cfg(unix)]
static GROUPS: std::sync::Mutex<Vec<Group>> = std::sync::Mutex::new(Vec::new());

/// There is no job object here: a started command, which leads a process group, is remembered, and
/// `end_all` kills it with all it has started when the app exits. That isn't reached when the app
/// crashes or is killed with SIGKILL, and a process that makes a session of its own gets away.
#[cfg(unix)]
pub fn contain(child: &tokio::process::Child) {
    if let Some(pid) = child.id() {
        contain_group(pid);
    }
}

#[cfg(unix)]
pub fn contain_group(leader: u32) {
    let mut groups = GROUPS.lock().unwrap();
    groups.retain(is_running);
    groups.push((leader, started(leader)));
}

/// Kills everything the app has started and that still runs, for when it exits.
#[cfg(unix)]
pub fn end_all() {
    end(std::mem::take(&mut *GROUPS.lock().unwrap()));
}

#[cfg(unix)]
fn end(groups: Vec<Group>) {
    for (leader, _) in groups.into_iter().filter(is_running) {
        unsafe { libc::kill(-(leader as i32), libc::SIGKILL) };
    }
}

/// Whether anything of a group is left, and the group is still the one that was started. A pid isn't
/// given out again while a group has it, so when there is no such process the group is ours; when
/// there is one, it has to be the same.
#[cfg(unix)]
fn is_running(&(leader, since): &Group) -> bool {
    let now = started(leader);
    (now.is_none() || now == since) && unsafe { libc::kill(-(leader as i32), 0) == 0 }
}

/// When a process started, in ticks since the system did: the 22nd field of its `stat`, counted from
/// after the name, which can have spaces and brackets in it.
#[cfg(unix)]
fn started(pid: u32) -> Option<u64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    stat.rsplit_once(") ")?.1.split(' ').nth(19)?.parse().ok()
}

/// What the config asks for. `Auto` is resolved against the machine by `Shell::resolve`.
#[derive(Serialize, Deserialize, Default, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ShellChoice {
    #[default]
    Auto,
    Cmd,
    Powershell,
    Bash,
    Sh,
}

/// The shell in use, as found on this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shell {
    Cmd,
    /// `core` is PowerShell 7 (`pwsh`). Windows PowerShell 5.1 has no `&&` or `||`, which is
    /// the first thing a model writes, so the two are told apart in everything it reads.
    Powershell { program: PathBuf, core: bool },
    Bash { program: PathBuf },
    Sh,
}

impl Shell {
    /// cmd.exe on Windows, sh elsewhere: every machine has it.
    pub fn platform_default() -> Self {
        if cfg!(windows) { Shell::Cmd } else { Shell::Sh }
    }

    /// The shell a choice names, or why this machine cannot give it.
    ///
    /// `Auto` prefers bash wherever there is one, Windows included: models write POSIX shell
    /// whatever they are told, and bash runs what they write.
    pub fn resolve(choice: ShellChoice) -> Result<Self, String> {
        match choice {
            ShellChoice::Auto => Ok(find_bash().map(|program| Shell::Bash { program }).unwrap_or_else(Shell::platform_default)),
            ShellChoice::Cmd if cfg!(windows) => Ok(Shell::Cmd),
            ShellChoice::Cmd => Err("The shell setting is cmd, which exists only on Windows.".into()),
            ShellChoice::Sh if cfg!(windows) => {
                Err("The shell setting is sh, which is not available on Windows; use bash (Git Bash).".into())
            }
            ShellChoice::Sh => Ok(Shell::Sh),
            ShellChoice::Bash => find_bash().map(|program| Shell::Bash { program }).ok_or_else(|| {
                if cfg!(windows) {
                    "The shell setting is bash, but no Git Bash was found (looked beside git.exe on PATH, in the usual \
                     Git for Windows folders, and for bash.exe on PATH other than WSL's)."
                        .to_string()
                } else {
                    "The shell setting is bash, but there is no bash on PATH.".to_string()
                }
            }),
            ShellChoice::Powershell => find_powershell().ok_or_else(|| {
                if cfg!(windows) {
                    "The shell setting is PowerShell, but neither pwsh.exe nor powershell.exe was found.".to_string()
                } else {
                    "The shell setting is PowerShell, but there is no pwsh on PATH.".to_string()
                }
            }),
        }
    }

    /// The process that runs one command line.
    pub fn command(&self, line: &str) -> tokio::process::Command {
        let c = match self {
            Shell::Cmd => cmd_command(line),
            // `arg` is right here, unlike for cmd: pwsh and powershell.exe split their command
            // line by the same MSVC rules `arg` quotes by, so quotes in the line arrive intact.
            // No profile, since one can print, prompt or take seconds; non-interactive, so a
            // command that would prompt fails at once instead of waiting on a stdin it has not got.
            Shell::Powershell { program, .. } => {
                let mut c = tokio::process::Command::new(program);
                c.args(["-NoProfile", "-NonInteractive", "-Command"]).arg(line);
                c
            }
            // MSYS splits its command line by the MSVC rules too, so `arg` round-trips here as well.
            Shell::Bash { program } => {
                let mut c = tokio::process::Command::new(program);
                c.arg("-c").arg(line);
                c
            }
            Shell::Sh => {
                let mut c = tokio::process::Command::new("sh");
                c.arg("-c").arg(line);
                c
            }
        };
        #[cfg(windows)]
        let c = {
            let mut c = c;
            c.creation_flags(CREATE_NO_WINDOW);
            c
        };
        c
    }

    /// The sentence about syntax in `run_command`'s description.
    pub fn syntax_note(&self) -> &'static str {
        match self {
            Shell::Cmd => {
                "The shell is cmd: chain with && (or & to go on after a failure), never ;, which does not chain in \
                 cmd; no newlines; NUL instead of /dev/null; heredocs do not work."
            }
            Shell::Powershell { core: true, .. } => {
                "The shell is PowerShell 7: chain with ; (or && to stop at a failure); $null instead of /dev/null; \
                 no heredocs, use a here-string (@'...'@); there is no grep, sed or head."
            }
            Shell::Powershell { core: false, .. } => {
                "The shell is Windows PowerShell 5.1: chain with ; and, since it has no && or ||, write \
                 `a; if ($?) { b }` to stop at a failure; $null instead of /dev/null; no heredocs, use a here-string \
                 (@'...'@); there is no grep, sed or head."
            }
            Shell::Bash { .. } if cfg!(windows) => {
                "The shell is bash (Git Bash on Windows): chain with &&; /dev/null and heredocs work. Write Windows \
                 paths with forward slashes (C:/src/app) or quote them, since a backslash is an escape character."
            }
            Shell::Bash { .. } => "The shell is bash: chain with &&; /dev/null and heredocs work.",
            Shell::Sh => "The shell is POSIX sh: chain with &&; no bash-only syntax such as [[ ]] or arrays.",
        }
    }

    /// The character that makes the next one literal outside quotes.
    pub fn escape_char(&self) -> char {
        match self {
            Shell::Cmd => '^',
            Shell::Powershell { .. } => '`',
            Shell::Bash { .. } | Shell::Sh => '\\',
        }
    }

    /// `'` quotes everywhere but cmd, where it is an ordinary character.
    pub fn single_quotes_quote(&self) -> bool {
        !matches!(self, Shell::Cmd)
    }
}

// Deliberately not the obvious `Command::new("cmd").arg("/C").arg(command)`. A Windows process
// is handed one flat command line, so `arg` serializes by the MSVC C runtime's rules: an
// argument with spaces is wrapped in quotes and every quote inside it escaped as `\"`. cmd.exe
// has no escape character, so the backslashes arrive literally and every quote in the command
// is destroyed: in haico `curl -H "Host: example.com" URL` reached curl as `-H`, `"Host:` and
// a stray `example.com"`. `raw_arg` appends the text untouched.
//
// The wrapping quotes and `/S` go together: plain `/C` strips the first and *last* quote of
// the line under conditions that cut apart a command whose program path is itself quoted, and
// `/S` makes the strip unconditional, so it removes exactly the pair added here.
#[cfg(windows)]
fn cmd_command(line: &str) -> tokio::process::Command {
    let mut c = tokio::process::Command::new("cmd");
    c.arg("/S").arg("/C").raw_arg(format!("\"{line}\""));
    c
}

// `resolve` never gives cmd outside Windows; this only keeps the match whole.
#[cfg(not(windows))]
fn cmd_command(line: &str) -> tokio::process::Command {
    let mut c = tokio::process::Command::new("cmd");
    c.arg("/C").arg(line);
    c
}

fn find_bash() -> Option<PathBuf> {
    if cfg!(windows) { find_git_bash() } else { find_on_path("bash") }
}

// Git for Windows' `bin\bash.exe`, which is a launcher: it puts Git's `usr\bin` (ls, grep, sed)
// and `mingw64\bin` on PATH before starting the real bash, and `usr\bin\bash.exe` started
// directly does not. Found beside git.exe on PATH, then in the usual install folders, then as
// any bash.exe on PATH.
//
// Never `System32\bash.exe` or the one in `WindowsApps`: both start WSL, a Linux machine with
// a filesystem of its own, where the project's paths and every Windows tool are wrong.
fn find_git_bash() -> Option<PathBuf> {
    let beside_git: Vec<PathBuf> = find_on_path("git")
        .map(|git| git.ancestors().skip(1).take(3).map(|dir| dir.join("bin").join("bash.exe")).collect())
        .unwrap_or_default();
    let installs = ["ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"]
        .into_iter()
        .filter_map(std::env::var_os)
        .map(|dir| PathBuf::from(dir).join("Git").join("bin").join("bash.exe"))
        .chain(std::env::var_os("LOCALAPPDATA").map(|dir| PathBuf::from(dir).join("Programs/Git/bin/bash.exe")));
    let on_path = path_dirs().map(|dir| dir.join("bash.exe")).filter(|path| !starts_wsl(path));
    beside_git.into_iter().chain(installs).chain(on_path).find(|path| path.is_file())
}

fn starts_wsl(path: &Path) -> bool {
    let folder = path.parent().and_then(Path::file_name).map(|name| name.to_string_lossy().to_lowercase());
    matches!(folder.as_deref(), Some("system32" | "sysnative" | "syswow64" | "windowsapps"))
}

// pwsh first: 7 is the one with `&&`.
fn find_powershell() -> Option<Shell> {
    if let Some(program) = find_on_path("pwsh") {
        return Some(Shell::Powershell { program, core: true });
    }
    if !cfg!(windows) {
        return None;
    }
    let program = find_on_path("powershell").or_else(|| {
        std::env::var_os("SystemRoot")
            .map(|root| PathBuf::from(root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
            .filter(|path| path.is_file())
    })?;
    Some(Shell::Powershell { program, core: false })
}

fn path_dirs() -> impl Iterator<Item = PathBuf> {
    std::env::var_os("PATH").map(|path| std::env::split_paths(&path).collect::<Vec<_>>()).unwrap_or_default().into_iter()
}

// `symlink_metadata`, not `is_file`: pwsh installed from the Store is an app execution alias
// in WindowsApps, a reparse point that `is_file` cannot follow and CreateProcess runs fine.
pub fn find_on_path(name: &str) -> Option<PathBuf> {
    let file = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
    path_dirs().map(|dir| dir.join(&file)).find(|path| std::fs::symlink_metadata(path).is_ok_and(|meta| !meta.is_dir()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Not with `end_all`, which would end what the other tests have running.
    #[cfg(unix)]
    #[tokio::test]
    async fn what_was_started_ends_with_the_app_but_not_a_stranger_with_its_pid() {
        let start = || {
            let mut command = Shell::Sh.command("sleep 60 & wait");
            command.process_group(0).spawn().unwrap()
        };
        let (mut ours, mut stranger) = (start(), start());
        let pid = stranger.id().unwrap();
        end(vec![(ours.id().unwrap(), started(ours.id().unwrap())), (pid, started(pid).map(|t| t - 1))]);
        let ended = tokio::time::timeout(std::time::Duration::from_secs(10), ours.wait()).await;
        assert!(!ended.expect("it still runs").unwrap().success());
        assert!(stranger.try_wait().unwrap().is_none());

        // The leader has exited, and what it left behind still ends.
        let mut leader = Shell::Sh.command("sleep 60 & exit").process_group(0).spawn().unwrap();
        let group = (leader.id().unwrap(), started(leader.id().unwrap()));
        leader.wait().await.unwrap();
        assert!(is_running(&group));
        end(vec![group, (pid, started(pid))]);
        stranger.wait().await.unwrap();
        for _ in 0..500 {
            if !is_running(&group) {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        panic!("it still runs");
    }

    #[cfg(windows)]
    #[test]
    fn wsl_launchers_are_never_taken_for_bash() {
        assert!(starts_wsl(Path::new(r"C:\Windows\System32\bash.exe")));
        assert!(starts_wsl(Path::new(r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\bash.exe")));
        assert!(!starts_wsl(Path::new(r"C:\Program Files\Git\usr\bin\bash.exe")));
    }

    #[test]
    fn auto_always_finds_something() {
        let shell = Shell::resolve(ShellChoice::Auto).unwrap();
        assert!(matches!(shell, Shell::Bash { .. }) || shell == Shell::platform_default(), "got: {shell:?}");
    }
}
