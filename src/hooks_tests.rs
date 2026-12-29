//! What a hooks file says, what hooks answer, and running them. Whole turns with hooks are in
//! `controller_tests.rs`.

use super::*;
use crate::testserver::{hook_script, serve_http};

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("haico-hooks-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn handler(command: &str) -> Handler {
    Handler { action: Action::Command { command: command.to_string(), args: None }, timeout: None }
}

fn output(code: i32, stdout: &str, stderr: &str) -> (Handler, Result<Output, String>) {
    (handler("x"), Ok(Output { code: Some(code), stdout: stdout.into(), stderr: stderr.into() }))
}

fn said(event: Event, json: Value) -> Outcome {
    interpret(event, vec![output(0, &json.to_string(), "")])
}

/// The hooks of a file with this in it, run in `dir`.
fn hooks(dir: &Path, file: Value) -> Hooks {
    let parsed = parse(&json!({ "hooks": file }).to_string()).unwrap();
    assert!(parsed.problems.is_empty(), "{:?}", parsed.problems);
    Hooks { rules: parsed.rules, dir: dir.into(), chat: json!({ "session_id": "c1" }), ..Default::default() }
}

#[test]
fn a_file_in_claude_codes_layout_is_read_and_its_bad_pieces_are_named() {
    let file = json!({ "hooks": {
        "PreToolUse": [
            { "matcher": "run_command", "hooks": [
                { "type": "command", "command": "check.sh", "timeout": 30 },
                { "type": "command", "command": "node", "args": ["a.js", "--fix"] },
                { "type": "http", "url": "http://localhost:1/pre", "headers": { "Authorization": "Bearer $TOKEN" }, "allowedEnvVars": ["TOKEN"] }
            ] },
            { "matcher": "x", "hooks": [{ "type": "http", "url": "http://x", "command": "c" }] },
            { "matcher": "x", "hooks": [{ "type": "command", "command": "c", "async": true }] },
            { "matcher": "(", "hooks": [{ "type": "command", "command": "c" }] }
        ],
        "SubagentStop": [{ "hooks": [{ "type": "command", "command": "c" }] }],
        "Stop": [{ "matcher": "x", "hooks": [{ "type": "command", "command": "tests.sh" }] }]
    } });
    let parsed = parse(&file.to_string()).unwrap();
    let shown: Vec<String> = parsed.rules.iter().map(|r| r.handler.describe()).collect();
    // A token's name is shown, never its value.
    assert_eq!(shown, ["check.sh", "node a.js --fix", "POST http://localhost:1/pre (headers: Authorization)", "tests.sh"]);
    assert_eq!(parsed.rules[0].handler.timeout, Some(Duration::from_secs(30)));
    let problems = parsed.problems.join("\n");
    assert_eq!(parsed.problems.len(), 5, "{problems}");
    for named in ["does not belong", "async", "not a valid regex", "SubagentStop", "takes no matcher"] {
        assert!(problems.contains(named), "{named}: {problems}");
    }
    assert!(parse("{not json").is_err() && parse(r#"{"hook": {}}"#).is_err());
}

#[test]
fn matchers_are_whole_names_or_regexes() {
    let picks = |matcher: &str, subject: &str| Matcher::parse(matcher).unwrap().matches(subject);
    assert!(picks("*", "anything") && picks("", "anything"));
    assert!(picks("edit_file|write_file", "write_file") && picks("edit_file, write_file", "edit_file"));
    assert!(!picks("file", "edit_file"));
    assert!(picks("mcp__db__.*", "mcp__db__query") && picks("file$", "edit_file"));
}

#[test]
fn only_allowed_variables_reach_a_header() {
    let env = |name: &str| matches!(name, "TOKEN" | "HOME").then(|| "secret".to_string());
    let filled = |text: &str| interpolate(text, &["TOKEN".into(), "UNSET".into()], &env);
    assert_eq!(filled("Bearer $TOKEN, ${TOKEN}x"), "Bearer secret, secretx");
    assert_eq!(filled("[$HOME][${UNSET}]"), "[][]");
    assert_eq!(filled("$5 and $ and ${open"), "$5 and $ and ${open");
}

#[test]
fn exit_codes_mean_what_the_event_makes_of_them() {
    let ran = |event, code| interpret(event, vec![output(code, "chatter", "why\n")]);
    assert_eq!(ran(Event::PreToolUse, 2).decision, Some(Decision::Deny("why".into())));
    assert_eq!(ran(Event::Stop, 2).block.as_deref(), Some("why"));
    // A verdict on a request is the JSON's to give.
    let request = ran(Event::PermissionRequest, 2);
    assert!(request.decision.is_none() && request.block.is_none() && request.failures.is_empty());
    let failed = ran(Event::PreToolUse, 1);
    assert!(failed.decision.is_none() && failed.failures[0].contains("exit code 1: why"), "{failed:?}");
    // Plain text is context where Claude Code makes it that.
    assert_eq!(ran(Event::UserPromptSubmit, 0).context, ["chatter"]);
    assert!(ran(Event::PreToolUse, 0).context.is_empty());
}

#[test]
fn json_answers_are_read_and_the_strictest_verdict_counts() {
    let verdict = |what: &str| {
        json!({ "systemMessage": "careful", "hookSpecificOutput": { "permissionDecision": what, "permissionDecisionReason": what,
                "updatedInput": { "command": what }, "additionalContext": "slow here" } })
    };
    let ran = ["allow", "deny", "ask"].map(|v| output(0, &verdict(v).to_string(), ""));
    let pre = interpret(Event::PreToolUse, ran.into());
    assert_eq!(pre.decision, Some(Decision::Deny("deny".into())));
    assert_eq!((pre.updated_input.unwrap()["command"].as_str(), pre.context.len(), pre.messages.len()), (Some("ask"), 3, 3));

    let request = json!({ "hookSpecificOutput": { "decision": { "behavior": "deny", "message": "not on Fridays" } } });
    assert_eq!(said(Event::PermissionRequest, request).decision, Some(Decision::Deny("not on Fridays".into())));
    let post = json!({ "decision": "block", "reason": "lint", "hookSpecificOutput": { "updatedToolOutput": "redacted" } });
    let post = said(Event::PostToolUse, post);
    assert_eq!((post.block.as_deref(), post.updated_output.as_deref()), (Some("lint"), Some("redacted")));
    let stop = said(Event::Stop, json!({ "continue": false, "stopReason": "budget spent" }));
    assert_eq!(stop.stop.as_deref(), Some("budget spent"));
}

#[tokio::test]
async fn a_hook_gets_the_event_on_stdin_and_runs_once() {
    let dir = folder("run");
    let keep = if cfg!(windows) { "findstr \"^\" > \"${HAICO_PROJECT_DIR}\\input.json\"" } else { "cat > \"$HAICO_PROJECT_DIR/input.json\"" };
    let say = hook_script(&dir, "say", r#"{"systemMessage":"hi"}"#, "", 0);
    let run = |command: &str| json!({ "type": "command", "command": command });
    let hooks = hooks(&dir, json!({ "PreToolUse": [{ "matcher": "grep", "hooks": [run(keep), run(&say)] }, { "hooks": [run(&say)] }] }));
    assert!(hooks.has(Event::PreToolUse) && !hooks.has(Event::Stop));
    let outcome = hooks.run(Event::PreToolUse, Some("grep"), Mode::Auto, json!({ "tool_name": "grep" })).await.unwrap();
    assert!(outcome.failures.is_empty(), "{:?}", outcome.failures);
    assert_eq!(outcome.messages, ["hi"], "written twice, run once");
    let input: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("input.json")).unwrap()).unwrap();
    let expected = json!({ "session_id": "c1", "hook_event_name": "PreToolUse", "permission_mode": "auto", "tool_name": "grep" });
    assert_eq!(input, expected);
}

#[tokio::test]
async fn a_hook_over_its_timeout_is_ended_and_one_that_cannot_start_says_so() {
    let dir = folder("timeout");
    let slow = if cfg!(windows) { "ping -n 30 127.0.0.1 >nul" } else { "sleep 30" };
    let hooks = hooks(&dir, json!({ "Stop": [{ "hooks": [
        { "type": "command", "command": slow, "timeout": 1 },
        { "type": "command", "command": "no-such-program-here", "args": [] }
    ] }] }));
    let started = std::time::Instant::now();
    let outcome = hooks.run(Event::Stop, None, Mode::Manual, json!({})).await.unwrap();
    assert!(started.elapsed() < Duration::from_secs(15));
    assert!(outcome.failures[0].contains("within 1 s") && outcome.failures[1].contains("could not start"), "{:?}", outcome.failures);
}

#[tokio::test]
async fn an_http_hook_is_the_same_conversation_over_a_post() {
    let ask = |url: &str| {
        let hook = json!({ "type": "http", "url": url, "headers": { "X-Not-Listed": "v=$PATH" } });
        hooks(&std::env::temp_dir(), json!({ "UserPromptSubmit": [{ "hooks": [hook] }] }))
    };
    let run = async |url: &str| ask(url).run(Event::UserPromptSubmit, None, Mode::Manual, json!({ "prompt": "hello" })).await.unwrap();
    let (url, request) = serve_http("200 OK", r#"{"decision":"block","reason":"no"}"#);
    assert_eq!(run(&url).await.block.as_deref(), Some("no"));
    let request = request.lock().unwrap().to_lowercase();
    assert!(request.contains("x-not-listed: v=\r\n") && request.contains(r#""prompt":"hello""#), "{request}");

    assert!(run(&serve_http("204 No Content", "").0).await.failures.is_empty());
    // Neither text, which a command's could be, nor an error blocks anything.
    for (status, body, says) in [("200 OK", "on main", "not a JSON object"), ("500 Internal Server Error", "down", "500")] {
        let outcome = run(&serve_http(status, body).0).await;
        assert!(outcome.context.is_empty() && outcome.block.is_none());
        assert!(outcome.failures[0].contains(says), "{:?}", outcome.failures);
    }
}

#[test]
fn a_projects_hooks_wait_for_the_users_word_and_again_once_they_change() {
    let dir = folder("word");
    let project = dir.join("Project");
    std::fs::create_dir_all(project.join(".haico")).unwrap();
    std::fs::create_dir_all(dir.join("data")).unwrap();
    let store = Store::at(dir.join("data"));
    let write = |command: &str, space: &str| {
        let text = format!(r#"{{"hooks":{space}{{"Stop":[{{"hooks":[{{"type":"command","command":"{command}"}}]}}]}}}}"#);
        std::fs::write(project_path(&project), text).unwrap();
    };
    let look = |at: &Path| {
        let (hooks, listed) = load(&store, Some(at), Ok(Shell::platform_default()), json!({}));
        (hooks.has(Event::Stop), listed.allowed, listed.fingerprint)
    };
    write("a", "");
    let (runs, word, fingerprint) = look(&project);
    assert_eq!((runs, word), (false, None));
    set_word(&store, &project, fingerprint.clone(), true).unwrap();
    // Laid out anew it is the same file, however the folder is spelled.
    write("a", " \n ");
    let spelled = if cfg!(windows) { PathBuf::from(project.display().to_string().to_lowercase()) } else { project.join("") };
    assert_eq!(look(&spelled), (true, Some(true), fingerprint.clone()));
    write("b", "");
    assert_eq!((look(&project).0, look(&project).1), (false, None));
    write("a", "");
    set_word(&store, &project, fingerprint, false).unwrap();
    assert_eq!((look(&project).0, look(&project).1), (false, Some(false)));
}

#[tokio::test]
async fn a_hook_that_leaves_something_running_does_not_hold_up_the_turn() {
    let dir = folder("left");
    let line = if cfg!(windows) { "echo on main& start /b ping -n 7 127.0.0.1" } else { "echo on main; sleep 6 &" };
    let hooks = hooks(&dir, json!({ "UserPromptSubmit": [{ "hooks": [{ "type": "command", "command": line }] }] }));
    let started = std::time::Instant::now();
    let outcome = hooks.run(Event::UserPromptSubmit, None, Mode::Manual, json!({})).await.unwrap();
    assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
    assert!(outcome.context[0].starts_with("on main"), "{outcome:?}");
}
