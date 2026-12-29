//! Whole turns through the controller, against a scripted server.

use super::*;
use crate::store::{Server, ServerKind};
use crate::testserver::{Say, Served, serve, serve_by, serve_mcp};
use std::path::Path;

/// A running controller, driven the way the view drives it.
struct App {
    tx: UnboundedSender<Input>,
    events: UnboundedReceiver<Event>,
    dir: PathBuf,
    options: ChatOptions,
}

impl App {
    fn start(name: &str, served: &Served, edit: impl FnOnce(&mut Config)) -> App {
        let dir = std::env::temp_dir().join(format!("haico-controller-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("data/chats")).unwrap();
        std::fs::create_dir_all(dir.join("project")).unwrap();
        let store = Store::at(dir.join("data"));
        let server = Server { name: "s".into(), url: served.url.clone(), token: String::new(), kind: ServerKind::Openai };
        let mut config = Config { servers: vec![server], experts: Vec::new(), ..Default::default() };
        edit(&mut config);
        store.save_config(&config).unwrap();
        // As a project was saved when it was a single chat, before anything was asked.
        let (id, title) = ("c1".to_string(), "project".to_string());
        store.save_chat(&Chat { id, title, project: Some(dir.join("project")), ..Default::default() }).unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let (events_tx, events) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(Controller::new(store, events_tx, tx.clone()).run(rx));
        let policies = ["write_file", "edit_file"].map(|t| (t.to_string(), Policy::Allow)).into_iter().collect();
        App { tx, events, dir, options: ChatOptions { server: "s".into(), model: "m".into(), policies, ..Default::default() } }
    }

    fn project(&self) -> PathBuf {
        self.dir.join("project")
    }

    fn store(&self) -> Store {
        Store::at(self.dir.join("data"))
    }

    fn ui(&self, cmd: UiCmd) {
        self.tx.send(Input::Ui(cmd)).ok().unwrap();
    }

    /// The first event `pick` takes something from.
    async fn until<T>(&mut self, pick: impl Fn(&Event) -> Option<T>) -> T {
        tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                if let Some(found) = pick(&self.events.recv().await.expect("the controller is gone")) {
                    return found;
                }
            }
        })
        .await
        .expect("the event never came")
    }

    /// A project chat, once it is open.
    async fn open_project(&mut self) -> String {
        self.ui(UiCmd::OpenChat { id: "c1".into() });
        self.until(|e| if let Event::Chat { chat, .. } = e { Some(chat.id.clone()) } else { None }).await
    }

    fn say(&self, chat: &str, text: &str) {
        self.send(Some(chat.into()), text, Place::Unfiled);
    }

    fn send(&self, chat_id: Option<String>, text: &str, place: Place) {
        self.ui(UiCmd::Send { chat_id, text: text.into(), attachments: Vec::new(), options: self.options.clone(), place });
    }

    /// Starts a chat in the project, and waits for its answer.
    async fn ask_in_project(&mut self, text: &str) -> String {
        self.send(None, text, Place::Project(self.project()));
        let id = self.until(|e| if let Event::Chat { chat, .. } = e { Some(chat.id.clone()) } else { None }).await;
        self.idle().await;
        id
    }

    async fn chats(&mut self) -> Vec<ChatMeta> {
        self.until(|e| if let Event::Chats(chats) = e { Some(chats.clone()) } else { None }).await
    }

    async fn idle(&mut self) {
        self.until(|e| matches!(e, Event::Busy { busy: false, .. }).then_some(())).await
    }

    /// The model has been asked and its answer is awaited.
    async fn asked(&mut self) {
        self.until(|e| matches!(e, Event::Msg { msg, .. } if msg.streaming).then_some(())).await
    }

    fn saved(&self, chat: &str) -> Chat {
        let text = std::fs::read_to_string(self.dir.join("data/chats").join(format!("{chat}.json"))).unwrap();
        serde_json::from_str(&text).unwrap()
    }
}

fn read(path: &str) -> Say {
    Say::Calls(vec![("read_file", json!({ "path": path }))])
}

fn late(say: Say) -> Say {
    Say::Late(Duration::from_millis(400), Box::new(say))
}

fn text(dir: &Path, name: &str) -> String {
    std::fs::read_to_string(dir.join(name)).unwrap()
}

#[tokio::test]
async fn a_message_sent_mid_turn_joins_before_the_next_round() {
    let served = serve(vec![late(read("a.txt")), Say::Text("done")]);
    let mut app = App::start("queue", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "hello\n").unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "look");
    app.asked().await;
    app.say(&chat, "and be quick");
    app.say(&chat, "please");
    let waiting = app.until(|e| if let Event::Queue { queue, .. } = e { (queue.len() == 2).then(|| queue[0].text.clone()) } else { None });
    assert_eq!(waiting.await, "and be quick");
    app.idle().await;

    let second = served.messages(1);
    assert!(second[1].starts_with("user: look") && second[2].ends_with("[read_file]"), "{second:?}");
    assert!(second[3].starts_with("tool: a.txt") && second[3].contains("hello"), "{second:?}");
    // One message, after the results: servers refuse one between a call and its result.
    assert_eq!(second[4..], ["user: and be quick\n\nplease"]);
    assert_eq!(app.saved(&chat).messages.last().unwrap().content, "done");
}

#[tokio::test]
async fn a_message_sent_during_the_last_answer_starts_the_next_turn() {
    let served = serve(vec![late(Say::Text("one")), Say::Text("two")]);
    let mut app = App::start("after", &served, |_| {});
    let chat = app.open_project().await;
    app.say(&chat, "first");
    app.asked().await;
    app.say(&chat, "second");
    app.idle().await;
    app.idle().await;
    let texts: Vec<_> = app.saved(&chat).messages.iter().map(|m| m.content.clone()).collect();
    assert_eq!(texts, ["first", "one", "second", "two"]);
}

#[tokio::test]
async fn stop_keeps_what_waits_until_it_is_sent_or_taken_back() {
    let served = serve(vec![Say::Late(Duration::from_secs(2), Box::new(Say::Text("never read"))), Say::Text("ok")]);
    let mut app = App::start("stop", &served, |_| {});
    let chat = app.open_project().await;
    app.say(&chat, "first");
    app.asked().await;
    app.say(&chat, "keep");
    app.say(&chat, "drop");
    let id = app.until(|e| if let Event::Queue { queue, .. } = e { queue.get(1).map(|q| q.id) } else { None }).await;
    app.ui(UiCmd::Stop { chat_id: chat.clone() });
    app.idle().await;
    app.ui(UiCmd::Unqueue { chat_id: chat.clone(), id });
    app.ui(UiCmd::SendQueued { chat_id: chat.clone() });
    app.idle().await;
    let last = served.messages(1);
    assert_eq!(last.last().unwrap(), "user: keep");
}

#[tokio::test]
async fn a_failed_turn_goes_on_from_the_steps_it_had_done() {
    let served = serve(vec![read("a.txt"), Say::Refuse("out of luck"), Say::Text("done")]);
    let mut app = App::start("continue", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "hello\n").unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "look");
    app.idle().await;
    assert!(app.saved(&chat).messages.last().unwrap().error.as_deref().unwrap().contains("out of luck"));
    app.ui(UiCmd::Continue { chat_id: chat.clone(), options: app.options.clone() });
    app.idle().await;
    // The same request as the one that failed: the step is kept and nothing is added.
    assert_eq!(served.messages(2), served.messages(1));
    let saved = app.saved(&chat);
    assert_eq!(saved.messages.len(), 3);
    assert_eq!(saved.messages.last().unwrap().content, "done");
}

#[tokio::test]
async fn a_model_that_repeats_itself_is_warned_then_stopped() {
    let served = serve(vec![read("a.txt"), read("a.txt"), read("a.txt"), Say::Text("sorry")]);
    let mut app = App::start("loop", &served, |c| c.loop_limit = 3);
    std::fs::write(app.project().join("a.txt"), "hello\n").unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "look");
    app.idle().await;
    assert_eq!(served.count(), 3);
    assert!(served.messages(2).last().unwrap().contains("2 times in a row"), "{:?}", served.messages(2));
    let saved = app.saved(&chat);
    assert!(saved.messages.last().unwrap().error.as_deref().unwrap().starts_with("Stopped: the model made the same read_file"));
    app.ui(UiCmd::Continue { chat_id: chat.clone(), options: app.options.clone() });
    app.idle().await;
    assert_eq!(app.saved(&chat).messages.last().unwrap().content, "sorry");
}

fn create(path: &str, content: &str) -> Say {
    Say::Calls(vec![("write_file", json!({ "path": path, "content": content }))])
}

#[tokio::test]
async fn undone_files_go_back_and_the_model_is_told() {
    let served = serve(vec![create("b.txt", "made\n"), Say::Text("done"), Say::Text("ok")]);
    let mut app = App::start("undo", &served, |_| {});
    let chat = app.open_project().await;
    app.say(&chat, "make b");
    app.idle().await;
    assert!(app.project().join("b.txt").exists());

    app.ui(UiCmd::Undo { chat_id: chat.clone(), from: 0, sure: false });
    let asked = app.until(|e| if let Event::AskUndo { files, then, .. } = e { Some((files.clone(), then.clone())) } else { None });
    let (files, then) = asked.await;
    assert_eq!((files[0].path.as_str(), files[0].delete, files[0].changed_since), ("b.txt", true, false));
    assert_eq!(then, Then::Undo { from: 0 });
    assert!(app.project().join("b.txt").exists(), "asking undoes nothing");

    app.ui(UiCmd::Undo { chat_id: chat.clone(), from: 0, sure: true });
    app.until(|e| matches!(e, Event::Chat { .. }).then_some(())).await;
    assert!(!app.project().join("b.txt").exists());
    app.say(&chat, "thanks");
    app.idle().await;
    let last = served.messages(2).last().unwrap().clone();
    assert!(last.starts_with("user: thanks") && last.contains("put these files back") && last.contains("b.txt"), "{last}");
    // What the user sees of their message is what they wrote.
    let saved = app.saved(&chat);
    assert_eq!(saved.messages[saved.messages.len() - 2].content, "thanks");
}

#[tokio::test]
async fn regenerating_asks_about_the_files_the_old_reply_changed() {
    let served = serve(vec![create("b.txt", "first\n"), Say::Text("one"), create("b.txt", "second\n"), Say::Text("two")]);
    let mut app = App::start("regenerate", &served, |_| {});
    let chat = app.open_project().await;
    app.say(&chat, "make b");
    app.idle().await;
    let again = |undo| UiCmd::Regenerate { chat_id: chat.clone(), options: app.options.clone(), undo };
    let (ask, yes) = (again(None), again(Some(true)));
    app.ui(ask);
    let then = app.until(|e| if let Event::AskUndo { then, .. } = e { Some(then.clone()) } else { None }).await;
    assert!(matches!(then, Then::Regenerate { .. }));
    assert_eq!(served.count(), 2, "nothing is asked before the answer");
    app.ui(yes);
    app.idle().await;
    // Had the file stayed, the write would have been refused: this reply never read it.
    assert_eq!(text(&app.project(), "b.txt"), "second\n");
    assert_eq!(app.saved(&chat).messages.last().unwrap().content, "two");
}

const NOTES: &str = "Task: look at everything\nCurrent state: all read\nNext step: answer";

impl App {
    /// Tells the controller how big the model's context is, as a model listing does.
    fn window(&self, tokens: u64) {
        let model = ModelInfo { id: "m".into(), context_length: Some(tokens), ..Default::default() };
        self.tx.send(Input::Models { server: "s".into(), result: Ok(vec![model]) }).ok().unwrap();
    }
}

#[tokio::test]
async fn a_context_size_set_by_hand_counts_where_the_server_says_none_or_another() {
    let big = "word ".repeat(400) + "\n";
    let served = serve(vec![read("1.txt"), read("2.txt"), Say::Text(NOTES), Say::Text("done")]);
    let mut app = App::start("window", &served, |_| {});
    for name in ["1.txt", "2.txt"] {
        std::fs::write(app.project().join(name), big.repeat(10)).unwrap();
    }
    app.window(1_000_000);
    app.ui(UiCmd::SetWindow { server: "s".into(), model: "m".into(), tokens: Some(10_000) });
    let chat = app.open_project().await;
    app.say(&chat, "look at everything");
    app.idle().await;
    assert_eq!(app.saved(&chat).compactions.len(), 1);
    // The model is told of the same size.
    assert!(served.messages(1).last().unwrap().contains("of 10k tokens used"), "{:?}", served.messages(1).last());
    let mut config = app.store().load_config();
    assert_eq!((config.window("s", "m"), config.window("s", "other")), (Some(10_000), None));
    config.set_window("s", "m", None);
    assert!(config.context_sizes.is_empty());
}

#[tokio::test]
async fn a_full_context_is_summarized_and_the_turn_goes_on() {
    // About 5000 tokens a read, in a window of 10,000 with the line at 80%.
    let big = "word ".repeat(400) + "\n";
    let served = serve(vec![read("1.txt"), read("2.txt"), Say::Text(NOTES), Say::Text("done")]);
    let mut app = App::start("compact", &served, |_| {});
    for name in ["1.txt", "2.txt"] {
        std::fs::write(app.project().join(name), big.repeat(10)).unwrap();
    }
    app.window(10_000);
    let chat = app.open_project().await;
    app.say(&chat, "look at everything");
    app.idle().await;
    // The third request is for the notes, and the fourth goes on from them.
    assert!(served.messages(2)[1].contains("user: look at everything"));
    let last = served.messages(3);
    assert!(last[1].contains("Next step: answer") && last[1].contains("word for word:\nlook at everything"), "{last:?}");
    assert!(last.iter().map(String::len).sum::<usize>() < 32_000);
    let saved = app.saved(&chat);
    assert_eq!(saved.messages.last().unwrap().content, "done");
    assert_eq!((saved.messages.len(), saved.compactions.len()), (4, 1), "every message is still there");
}

#[tokio::test]
async fn a_request_refused_for_its_length_is_sent_again_behind_notes() {
    let refusal = "the request exceeds the available context size";
    let served = serve(vec![read("a.txt"), Say::Refuse(refusal), Say::Text(NOTES), Say::Text("done")]);
    let mut app = App::start("overflow", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "line\n".repeat(9000)).unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "look");
    app.idle().await;
    let saved = app.saved(&chat);
    assert_eq!((saved.messages.len(), saved.messages.last().unwrap().content.as_str()), (3, "done"));
    assert_eq!(saved.compactions.len(), 1);
}

#[tokio::test]
async fn a_request_still_too_long_behind_notes_ends_the_turn_with_the_refusal() {
    let refuse = || Say::Refuse("the request exceeds the available context size");
    let served = serve(vec![read("a.txt"), refuse(), Say::Text(NOTES), refuse()]);
    let mut app = App::start("overflow-twice", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "line\n".repeat(9000)).unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "look");
    app.idle().await;
    assert_eq!(served.count(), 4);
    assert!(app.saved(&chat).messages.last().unwrap().error.as_deref().unwrap().contains("context size"));
}

#[tokio::test]
async fn the_user_can_free_the_context_and_the_next_question_builds_on_the_notes() {
    let served = serve(vec![Say::Text("one"), Say::Text("two"), Say::Text(NOTES), Say::Text("three")]);
    let mut app = App::start("by-hand", &served, |c| c.compact_at = 0);
    let chat = app.open_project().await;
    let long = "a long question ".repeat(3000);
    for question in [long.as_str(), "second"] {
        app.say(&chat, question);
        app.idle().await;
    }
    app.ui(UiCmd::Compact { chat_id: chat.clone(), options: app.options.clone() });
    // The last answer is a finished one, though the chat is busy.
    let streaming = app.until(|e| if let Event::Chat { chat, .. } = e { chat.messages.last().map(|m| m.streaming) } else { None });
    assert!(!streaming.await);
    app.idle().await;
    let saved = app.saved(&chat);
    assert!(saved.compactions.len() == 1 && !saved.messages.last().unwrap().stopped);
    app.say(&chat, "third");
    app.idle().await;
    let last = served.messages(3);
    assert!(last[1].contains("Next step: answer") && last.last().unwrap() == "user: third", "{last:?}");
    assert!(!last.iter().any(|m| m.contains("a long question")), "{last:?}");
}

#[tokio::test]
async fn a_question_waits_for_the_user_and_the_task_list_is_kept() {
    let served = serve(vec![
        Say::Calls(vec![
            ("todo_write", json!({ "todos": [{ "task": "pick", "status": "in_progress" }, { "task": "build", "status": "pending" }] })),
            ("ask_user", json!({ "question": "Which one?", "options": ["red", "blue"] })),
        ]),
        Say::Text("blue it is"),
    ]);
    let mut app = App::start("ask", &served, |_| {});
    let chat = app.open_project().await;
    app.say(&chat, "build it");
    let asked = app.until(|e| if let Event::Question { question, .. } = e { question.clone() } else { None }).await;
    assert_eq!((asked.text.as_str(), asked.options.len()), ("Which one?", 2));
    app.until(|e| matches!(e, Event::Chats(chats) if chats[0].waiting).then_some(())).await;
    app.ui(UiCmd::Reply { chat_id: chat.clone(), answer: Some("blue".into()) });
    app.idle().await;
    let told = served.messages(1);
    assert!(told.last().unwrap().contains("The user answered: blue"), "{told:?}");
    assert!(told[told.len() - 2].contains("0 of 2 done. Still to do: pick; build"), "{told:?}");
    assert_eq!(app.saved(&chat).todos.len(), 2);
}

#[tokio::test]
async fn a_file_is_not_replaced_before_it_is_read() {
    let write = || Say::Calls(vec![("write_file", json!({ "path": "a.txt", "content": "new\n" }))]);
    let served = serve(vec![write(), read("a.txt"), write(), Say::Text("done")]);
    let mut app = App::start("unread", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "old\n").unwrap();
    std::fs::write(app.project().join("AGENTS.md"), "Be kind to files.").unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "replace it");
    app.idle().await;
    assert!(served.messages(1).last().unwrap().contains("have not read it"), "{:?}", served.messages(1));
    assert!(served.messages(3).last().unwrap().contains("Replaced a.txt"), "{:?}", served.messages(3));
    assert_eq!(text(&app.project(), "a.txt"), "new\n");
    // The project's instructions went with every request, and the prompt never changed.
    assert!(served.messages(0)[0].ends_with("Be kind to files."));
    assert_eq!(served.messages(0)[0], served.messages(3)[0]);
}

#[tokio::test]
async fn a_project_holds_several_chats() {
    let served = serve(vec![Say::Text("one"), Say::Text("two")]);
    let mut app = App::start("several", &served, |_| {});
    let dir = app.project();
    std::fs::write(dir.join("a.txt"), "hello\n").unwrap();
    // The folder has a project already, however it is spelled.
    let spelled = if cfg!(windows) { PathBuf::from(dir.display().to_string().to_uppercase()) } else { dir.join("") };
    app.tx.send(Input::NewProject { dir: spelled, folder: None }).ok().unwrap();
    let projects = app.until(|e| if let Event::Projects(p) = e { Some(p.clone()) } else { None }).await;
    assert_eq!((projects.len(), projects[0].name.as_str()), (1, "project"));
    let draft = app.until(|e| if let Event::Draft { dir, .. } = e { Some(dir.clone()) } else { None }).await;
    assert_eq!(draft, dir);

    let first = app.ask_in_project("fix the cart").await;
    app.until(|e| matches!(e, Event::Chats(c) if c[0].title == "A title").then_some(())).await;
    let second = app.ask_in_project("add a page").await;
    assert_ne!(first, second);
    let listed = app.chats().await;
    assert!(listed.len() == 3 && listed.iter().all(|c| c.project.as_ref() == Some(&dir)), "{listed:?}");
    // Each is its own conversation about the same folder.
    let asked = served.messages(1);
    assert!(asked.len() == 2 && asked[0].contains(&dir.display().to_string()) && asked[1] == "user: add a page", "{asked:?}");

    // The next one starts with what the newest had.
    app.ui(UiCmd::DraftIn { dir: dir.clone() });
    let options = app.until(|e| if let Event::Draft { options, .. } = e { options.clone() } else { None }).await;
    assert_eq!(options.policies, app.options.policies);

    app.ui(UiCmd::DeleteProject { id: projects[0].id.clone() });
    app.until(|e| matches!(e, Event::Chats(c) if c.is_empty()).then_some(())).await;
    assert_eq!(std::fs::read_dir(app.dir.join("data/chats")).unwrap().count(), 0);
    assert_eq!(text(&dir, "a.txt"), "hello\n");
}

#[tokio::test]
async fn files_named_in_a_message_go_with_it_as_they_are_when_it_is_sent() {
    let served = serve(vec![create("a.txt", "new\n"), Say::Text("done"), Say::Text("again")]);
    let mut app = App::start("mentions", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "old\n").unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "replace @a.txt");
    app.idle().await;
    let asked = served.messages(0);
    assert!(asked[1].starts_with("user: replace @a.txt\n\n") && asked[1].contains("1\told"), "{asked:?}");
    // It was given the file whole, so it could replace it without reading it first.
    assert_eq!(text(&app.project(), "a.txt"), "new\n");
    let saved = app.saved(&chat);
    assert_eq!((saved.messages[0].content.as_str(), saved.messages[0].mentions[0].path.as_str()), ("replace @a.txt", "a.txt"));

    app.ui(UiCmd::Regenerate { chat_id: chat.clone(), options: app.options.clone(), undo: Some(false) });
    app.idle().await;
    assert!(served.messages(2)[1].contains("1\tnew"), "{:?}", served.messages(2));
}

#[tokio::test]
async fn the_user_is_told_when_a_turn_ends_or_needs_them() {
    let ask = Say::Calls(vec![("ask_user", json!({ "question": "Which **one**?", "options": ["red"] }))]);
    let run = Say::Calls(vec![("run_command", json!({ "command": "echo hi" }))]);
    let served = serve(vec![ask, run, Say::Text("## All `done`\n\nIt works."), Say::Refuse("out of luck")]);
    let mut app = App::start("attention", &served, |_| {});
    let chat = app.open_project().await;
    app.say(&chat, "do it");
    let told = |e: &Event| match e {
        Event::Attention { title, why, text, .. } => Some((title.clone(), *why, text.clone())),
        _ => None,
    };
    assert_eq!(app.until(told).await, ("project · do it".into(), Why::Question, "Which one?".into()));
    app.ui(UiCmd::Reply { chat_id: chat.clone(), answer: None });
    assert_eq!(app.until(told).await.1, Why::Approval);
    app.ui(UiCmd::Answer { chat_id: chat.clone(), answer: Answer::Allow });
    let (_, why, text) = app.until(told).await;
    assert_eq!((why, text.as_str()), (Why::Done, "All done It works."));
    app.say(&chat, "more");
    let (_, why, text) = app.until(told).await;
    assert!(why == Why::Failed && text.contains("out of luck"), "{text}");
}

/// Has the model start these sub-agents, as (title, write_to with commas between places), and
/// answer once they are back.
fn hands_over(agents: &'static [(&'static str, Option<&'static str>)], helper: fn(&str, usize) -> Say) -> (Served, Arc<std::sync::Mutex<usize>>) {
    serve_by(move |body| {
        let messages = body["messages"].as_array().unwrap();
        let system = messages[0]["content"].as_str().unwrap_or_default();
        if system.starts_with("Write a title") {
            return Say::Text("A title");
        }
        if system.starts_with("You are a sub-agent") {
            // Which it is, and how many results it has seen.
            return helper(messages[1]["content"].as_str().unwrap(), messages.iter().filter(|m| m["role"] == "tool").count());
        }
        if messages.last().unwrap()["role"] == "tool" {
            return Say::Text("all in");
        }
        let call = |(title, place): &(&str, Option<&str>)| {
            let mut args = json!({ "title": title, "task": title });
            if let Some(place) = place {
                args["write_to"] = json!(place.split(',').collect::<Vec<_>>());
            }
            ("sub_agent", args)
        };
        Say::Calls(agents.iter().map(call).collect())
    })
}

fn write_out(path: String) -> Say {
    Say::Calls(vec![("write_file", json!({ "path": path, "content": "found\n" }))])
}

#[tokio::test]
async fn sub_agents_write_where_they_are_told_and_their_files_can_be_undone() {
    let (served, _) = hands_over(&[("a", Some("out/a")), ("b", Some("out/b"))], |who, done| match done {
        // Out of its place first, into the other's folder.
        0 => write_out("out/astray.md".into()),
        1 => write_out(format!("out/{who}/notes.md")),
        _ => Say::Text("the report"),
    });
    let mut app = App::start("agents-write", &served, |_| {});
    app.window(100_000);
    let chat = app.open_project().await;
    app.say(&chat, "research");
    app.idle().await;
    assert!(!app.project().join("out/astray.md").exists());
    for who in ["a", "b"] {
        assert_eq!(text(&app.project(), &format!("out/{who}/notes.md")), "found\n");
    }
    let saved = app.saved(&chat);
    assert_eq!((saved.messages.len(), saved.messages[2].content.as_str()), (3, "all in"));
    for (call, who) in saved.messages[1].tool_calls.iter().zip(["a", "b"]) {
        let result = call.result.as_deref().unwrap();
        assert!(result.starts_with("the report") && result.contains(&format!("Files it wrote: out/{who}/notes.md")), "{result}");
        let run = call.agent.as_ref().unwrap();
        assert!(run.took_ms.is_some() && run.steps.iter().all(|s| s.done));
        assert_eq!(run.steps.iter().map(|s| s.error).collect::<Vec<_>>(), [true, false]);
    }
    // The chat's model gets the reports and nothing of what led to them.
    let asked = served.asked.lock().unwrap().clone();
    let last = asked.iter().filter(|b| !b["messages"][0]["content"].as_str().unwrap().starts_with("You are a sub")).nth(1).unwrap();
    assert!(!last.to_string().contains("astray"), "{last}");
    // How full its context is comes with the last report, as with any round's last result.
    let results: Vec<_> = last["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "tool").collect();
    let noted: Vec<_> = results.iter().map(|m| m["content"].as_str().unwrap().contains("[Context: ")).collect();
    assert_eq!(noted, [false, true]);

    app.ui(UiCmd::Undo { chat_id: chat.clone(), from: 0, sure: true });
    app.until(|e| matches!(e, Event::Chat { .. }).then_some(())).await;
    assert!(!app.project().join("out/a/notes.md").exists() && !app.project().join("out/b/notes.md").exists());
}

#[tokio::test]
async fn a_sub_agent_sees_the_pages_it_looks_at() {
    if !crate::page::available() {
        eprintln!("skipped: there is no Edge or Chrome here");
        return;
    }
    let (served, _) = hands_over(&[("look", None)], |_, results| match results {
        0 => Say::Calls(vec![("view_page", json!({ "page": "index.html" }))]),
        _ => Say::Text("the report"),
    });
    let mut app = App::start("agent-page", &served, |_| {});
    std::fs::write(app.project().join("index.html"), "<title>Mine</title><h1>Hello").unwrap();
    let chat = app.ask_in_project("have it looked at").await;
    let asked = served.asked.lock().unwrap().iter().map(|b| b.to_string()).collect::<Vec<_>>();
    let helpers = |with: &str| asked.iter().filter(|b| b.contains("You are a sub-agent") && b.contains(with)).count();
    assert_eq!((helpers("data:image/png;base64,"), helpers("titled \\\"Mine\\\"")), (1, 1));
    let call = app.saved(&chat).messages[1].tool_calls[0].clone();
    assert!(call.result.unwrap().starts_with("the report") && call.images.is_empty());
    // They were for its own requests.
    assert_eq!(kept_images(&app, &chat), 0);
}

#[tokio::test]
async fn sub_agents_share_a_folder_but_only_add_to_each_others_files() {
    let agents = &[("a", Some("out")), ("b", Some("out")), ("c", Some("out/a.md,out/shared.md"))];
    let (served, most) = hands_over(agents, |who, done| match (done, who) {
        // The others ask later, so `a` has written the file by then.
        (0, "a") => write_out("out/a.md".into()),
        (0, _) => late(write_out("out/a.md".into())),
        (1..=5, _) => {
            let note = format!("{who}{done}");
            Say::Calls(vec![("append_to_file", json!({ "path": "out/shared.md", "content": note }))])
        }
        _ => Say::Text("the report"),
    });
    let mut app = App::start("agents-share", &served, |c| c.set_at_once("s", "m", Some(3)));
    let chat = app.open_project().await;
    app.say(&chat, "research");
    app.idle().await;
    assert_eq!(*most.lock().unwrap(), 3);
    assert_eq!(std::fs::read_dir(app.project().join("out")).unwrap().count(), 2);
    let mut lines: Vec<_> = text(&app.project(), "out/shared.md").lines().map(str::to_string).collect();
    lines.sort();
    let all: Vec<_> = ["a", "b", "c"].iter().flat_map(|who| (1..=5).map(move |n| format!("{who}{n}"))).collect();
    assert_eq!(lines, all, "every line is there, and whole");
    let saved = app.saved(&chat);
    let errors: Vec<_> = saved.messages[1].tool_calls.iter().map(|c| c.agent.as_ref().unwrap().steps[0].error).collect();
    assert_eq!(errors, [false, true, true]);

    app.ui(UiCmd::Undo { chat_id: chat.clone(), from: 0, sure: true });
    app.until(|e| matches!(e, Event::Chat { .. }).then_some(())).await;
    assert_eq!(std::fs::read_dir(app.project().join("out")).unwrap().count(), 0);
}

#[tokio::test]
async fn as_many_sub_agents_run_at_once_as_the_model_takes() {
    let slow = |_: &str, _| late(Say::Text("the report"));
    let four: &[_] = &[("a", None), ("b", None), ("c", None), ("d", None)];
    // Not known, by the server's word, and by the user's over the server's.
    for (n, (parallel, own, expected)) in [(None, None, 1), (Some(4), None, 4), (Some(4), Some(2), 2)].into_iter().enumerate() {
        let (served, most) = hands_over(four, slow);
        let mut app = App::start(&format!("agents-at-once-{n}"), &served, |c| c.set_at_once("s", "m", own));
        let model = ModelInfo { id: "m".into(), parallel, loaded: true, ..Default::default() };
        app.tx.send(Input::Models { server: "s".into(), result: Ok(vec![model]) }).ok().unwrap();
        let chat = app.open_project().await;
        app.say(&chat, "research");
        app.idle().await;
        assert_eq!(*most.lock().unwrap(), expected);
        assert_eq!(app.saved(&chat).messages.last().unwrap().content, "all in");
    }
}

#[tokio::test]
async fn calls_of_several_sub_agents_wait_for_the_user_one_by_one() {
    let (served, _) = hands_over(&[("a", None), ("b", None), ("c", None)], |who, done| match (done, who) {
        (0, "c") => Say::Calls(vec![("run_command", json!({ "command": "cargo --version" }))]),
        (0, _) => Say::Calls(vec![("run_command", json!({ "command": "git --version" }))]),
        _ => Say::Text("the report"),
    });
    let mut app = App::start("agents-ask", &served, |c| c.set_at_once("s", "m", Some(3)));
    let chat = app.open_project().await;
    app.say(&chat, "research");
    let asked = |e: &Event| if let Event::Approval { approval: Some(a), .. } = e { Some((a.title.clone(), a.detail.clone())) } else { None };
    let mut first = app.until(asked).await;
    // All three have asked by the time the first is answered.
    tokio::time::sleep(Duration::from_millis(300)).await;
    if first.1.starts_with("cargo") {
        app.ui(UiCmd::Answer { chat_id: chat.clone(), answer: Answer::Allow });
        first = app.until(asked).await;
        assert!(first.0.contains(" · Run this command?") && first.1.starts_with("git"), "{first:?}");
        app.ui(UiCmd::Answer { chat_id: chat.clone(), answer: Answer::AllowAll });
    } else {
        // Allowing every `git` command answers the other one that waits with it.
        app.ui(UiCmd::Answer { chat_id: chat.clone(), answer: Answer::AllowAll });
        let next = app.until(asked).await;
        assert!(next.1.starts_with("cargo"), "{next:?}");
        app.ui(UiCmd::Answer { chat_id: chat.clone(), answer: Answer::Allow });
    }
    app.idle().await;
    let saved = app.saved(&chat);
    for call in &saved.messages[1].tool_calls {
        let step = &call.agent.as_ref().unwrap().steps[0];
        assert!(step.verdict.as_ref().unwrap().allowed && call.verdict.is_none(), "{step:?}");
    }
}

#[tokio::test]
async fn stop_ends_the_sub_agents_with_the_turn() {
    let (served, _) = hands_over(&[("a", Some("out"))], |_, _| late(write_out("out/late.md".into())));
    let mut app = App::start("agents-stop", &served, |_| {});
    let chat = app.open_project().await;
    app.say(&chat, "research");
    app.until(|e| matches!(e, Event::Msg { msg, .. } if msg.tools.iter().any(|t| t.agent.is_some())).then_some(())).await;
    app.ui(UiCmd::Stop { chat_id: chat.clone() });
    app.idle().await;
    tokio::time::sleep(Duration::from_millis(700)).await;
    assert!(!app.project().join("out/late.md").exists());
    let saved = app.saved(&chat);
    let call = &saved.messages[1].tool_calls[0];
    assert!(saved.messages[1].stopped && call.result.is_none() && call.agent.as_ref().unwrap().took_ms.is_none());
}

#[tokio::test]
async fn a_sub_agent_that_goes_in_circles_has_to_report() {
    let (served, _) = serve_by_loop();
    let mut app = App::start("agents-loop", &served, |c| c.loop_limit = 3);
    let chat = app.open_project().await;
    app.say(&chat, "research");
    app.idle().await;
    let result = app.saved(&chat).messages[1].tool_calls[0].result.clone().unwrap();
    assert!(result.starts_with("what I have") && result.contains("made 3 tool calls"), "{result}");
}

/// A helper that lists the project until it is offered no tools.
fn serve_by_loop() -> (Served, Arc<std::sync::Mutex<usize>>) {
    serve_by(|body| {
        let messages = body["messages"].as_array().unwrap();
        let helper = messages[0]["content"].as_str().unwrap_or_default().starts_with("You are a sub-agent");
        match (helper, body["tools"].is_array()) {
            (true, true) => Say::Calls(vec![("list_dir", json!({}))]),
            (true, false) => Say::Text("what I have"),
            _ if messages.last().unwrap()["role"] == "tool" => Say::Text("done"),
            _ => Say::Calls(vec![("sub_agent", json!({ "title": "a", "task": "a" }))]),
        }
    })
}

/// An MCP server "db" that reads and writes, set up in the config.
fn database() -> (Served, McpServer) {
    let tool = |name: &str, reads: bool| {
        json!({ "name": name, "description": format!("Does {name}"), "inputSchema": { "type": "object" },
                "annotations": { "readOnlyHint": reads } })
    };
    let served = serve_mcp(json!([tool("query", true), tool("drop", false), tool("dump", true)]), |name, args| {
        json!({ "content": [{ "type": "text", "text": format!("{name} of {}", args["table"].as_str().unwrap_or("nothing")) }] })
    });
    let server = McpServer { name: "db".into(), kind: mcp::McpKind::Http, url: served.url.clone(), ..Default::default() };
    (served, server)
}

/// The names of the tools request `n` offers.
fn offered(served: &Served, n: usize) -> Vec<String> {
    let asked = served.asked.lock().unwrap();
    let tools = asked[n]["tools"].as_array().into_iter().flatten();
    tools.map(|t| t["function"]["name"].as_str().unwrap().to_string()).collect()
}

#[tokio::test]
async fn an_mcp_server_that_is_on_lends_the_model_its_tools() {
    let call = Say::Calls(vec![("mcp__db__query", json!({ "table": "users" })), ("mcp__db__drop", json!({ "table": "users" }))]);
    let served = serve(vec![Say::Text("nothing to use"), call, Say::Text("done")]);
    let (db, server) = database();
    let mut app = App::start("mcp", &served, |c| c.mcp_servers = vec![server]);
    let chat = app.open_project().await;
    // Off until it is switched on: not offered, and not even started.
    app.say(&chat, "look");
    app.idle().await;
    assert!(offered(&served, 0).iter().all(|n| !n.starts_with("mcp__")) && db.count() == 0);

    for (name, policy) in [("mcp__db", Policy::Allow), ("mcp__db__drop", Policy::Ask), ("mcp__db__dump", Policy::Deny)] {
        app.options.policies.insert(name.into(), policy);
    }
    app.say(&chat, "look again");
    let approval = app.until(|e| if let Event::Approval { approval: Some(a), .. } = e { Some(a.clone()) } else { None }).await;
    assert_eq!((approval.title.as_str(), approval.allow_all.as_str()), ("Use db · drop?", "Allow all 'db · drop' calls"));
    app.ui(UiCmd::Answer { chat_id: chat.clone(), answer: Answer::Reject(String::new()) });
    app.idle().await;

    let tools = offered(&served, 1);
    assert_eq!(tools.iter().filter(|n| n.starts_with("mcp__")).collect::<Vec<_>>(), ["mcp__db__query", "mcp__db__drop"]);
    let last = served.messages(2);
    assert!(last[last.len() - 2].starts_with("tool: query of users"), "{last:?}");
    assert!(last[last.len() - 1].contains("Permission denied"), "{last:?}");
    let called: Vec<_> = db.asked.lock().unwrap().iter().filter(|m| m["method"] == "tools/call").cloned().collect();
    assert_eq!(called.len(), 1, "a refused call never reaches the server");
}

#[tokio::test]
async fn a_turn_goes_on_without_an_mcp_server_that_does_not_start() {
    let served = serve(vec![Say::Text("done")]);
    let gone = McpServer { name: "gone".into(), command: "no-such-program-here".into(), ..Default::default() };
    // On here from a project's chat, it is left alone where there is no project, without a word.
    let placed = McpServer { name: "placed".into(), command: "x".into(), dir: "${workspaceFolder}".into(), ..Default::default() };
    let mut app = App::start("mcp-gone", &served, |c| c.mcp_servers = vec![placed, gone]);
    app.options.policies.extend(["mcp__gone", "mcp__placed"].map(|k| (k.to_string(), Policy::Allow)));
    app.send(None, "hello", Place::Unfiled);
    let told = app.until(|e| if let Event::Toast(text) = e { Some(text.clone()) } else { None }).await;
    assert!(told.contains("“gone” didn't start"), "{told}");
    app.idle().await;
    assert_eq!(served.count(), 1);
}

#[tokio::test]
async fn a_changed_mcp_server_is_started_anew_and_a_removed_one_is_gone() {
    let served = serve(vec![Say::Text("one"), Say::Text("two"), Say::Text("three")]);
    let ((first, server), (second, other)) = (database(), database());
    let mut app = App::start("mcp-changed", &served, |c| c.mcp_servers = vec![server]);
    app.options.policies.insert("mcp__db".into(), Policy::Allow);
    let chat = app.open_project().await;
    let started = |s: &Served| s.asked.lock().unwrap().iter().filter(|m| m["method"] == "initialize").count();
    app.say(&chat, "a");
    app.idle().await;
    assert_eq!((started(&first), started(&second)), (1, 0));
    let mut config = app.store().load_config();
    config.mcp_servers = vec![other];
    app.ui(UiCmd::SaveSettings { config: config.clone() });
    app.say(&chat, "b");
    app.idle().await;
    assert_eq!((started(&first), started(&second)), (1, 1));
    config.mcp_servers.clear();
    app.ui(UiCmd::SaveSettings { config });
    app.say(&chat, "c");
    app.idle().await;
    assert!(offered(&served, 1).iter().any(|n| n == "mcp__db__query"));
    assert!(offered(&served, 2).iter().all(|n| !n.starts_with("mcp__")));
}

#[tokio::test]
async fn a_sub_agent_gets_only_the_mcp_tools_that_read() {
    let task = Say::Calls(vec![("sub_agent", json!({ "title": "t", "task": "count the users" }))]);
    let use_it = Say::Calls(vec![("mcp__db__query", json!({ "table": "users" }))]);
    let served = serve(vec![task, use_it, Say::Text("two users"), Say::Text("done")]);
    let (_db, server) = database();
    let mut app = App::start("mcp-agent", &served, |c| c.mcp_servers = vec![server]);
    app.options.policies.insert("mcp__db".into(), Policy::Allow);
    let chat = app.open_project().await;
    app.say(&chat, "how many users");
    app.idle().await;
    let lent: Vec<_> = offered(&served, 1).into_iter().filter(|n| n.starts_with("mcp__")).collect();
    assert_eq!(lent, ["mcp__db__query", "mcp__db__dump"]);
    assert!(served.messages(2).last().unwrap().starts_with("tool: query of users"));
}

fn skill(place: PathBuf, name: &str, about: &str, text: &str) {
    std::fs::create_dir_all(place.join(name)).unwrap();
    std::fs::write(place.join(name).join("SKILL.md"), format!("---\ndescription: {about}\n---\n{text}")).unwrap();
}

#[tokio::test]
async fn a_project_chat_is_told_of_the_skills_and_loads_one() {
    let load = Say::Calls(vec![("skill", json!({ "name": "release" }))]);
    let served = serve(vec![load, Say::Text("done"), Say::Text("done"), Say::Text("done")]);
    let mut app = App::start("skills", &served, |c| c.skills_off = vec!["left-out".into()]);
    skill(app.project().join(".claude/skills"), "release", "Use to cut a release.", "Tag it first.");
    skill(app.dir.join("data/skills"), "left-out", "Never seen.", "x");
    let chat = app.open_project().await;
    app.say(&chat, "release it");
    app.idle().await;
    assert!(offered(&served, 0).contains(&"skill".to_string()));
    let system = &served.messages(0)[0];
    assert!(system.contains("- release: Use to cut a release.") && !system.contains("left-out") && !system.contains("Tag it"));
    assert!(served.messages(1).last().unwrap().ends_with("Tag it first."), "{:?}", served.messages(1));

    // Named by the user it comes with the message, which stays as they wrote it.
    app.say(&chat, "/release 1.2\n\n/left-out");
    app.idle().await;
    let sent = served.messages(2).last().unwrap().clone();
    assert!(sent.starts_with("user: /release 1.2") && sent.contains("started it with: 1.2") && sent.contains("Tag it first."), "{sent}");
    let asked = app.saved(&chat).messages.iter().rev().find(|m| m.role == Role::User).cloned().unwrap();
    assert_eq!((asked.content.as_str(), asked.mentions.len()), ("/release 1.2\n\n/left-out", 1));

    // Switched off in the chat, the model hears of none.
    app.options.policies.insert("skill".into(), Policy::Deny);
    app.say(&chat, "go on");
    app.idle().await;
    assert!(!served.messages(3)[0].contains("# Skills") && !offered(&served, 3).contains(&"skill".to_string()));
}

#[tokio::test]
async fn a_plain_chat_has_skills_only_once_they_are_asked_for() {
    let served = serve(vec![Say::Text("one"), Say::Text("two"), Say::Text("three")]);
    let mut app = App::start("skills-plain", &served, |_| {});
    skill(app.dir.join("data/skills"), "haiku", "Use for poems.", "Count syllables.");
    app.options.policies.clear();
    app.send(None, "hello", Place::Unfiled);
    let chat = app.until(|e| if let Event::Chat { chat, .. } = e { Some(chat.id.clone()) } else { None }).await;
    app.idle().await;
    // As before there were any: models that take no tools go on working.
    assert!(offered(&served, 0).is_empty() && !served.messages(0)[0].contains("haiku"), "{:?}", served.messages(0));
    app.say(&chat, "/haiku about rain");
    app.idle().await;
    assert!(served.messages(1).last().unwrap().contains("Count syllables.") && offered(&served, 1) == ["skill"]);
    app.options.policies.insert("skill".into(), Policy::Allow);
    app.say(&chat, "another");
    app.idle().await;
    assert!(served.messages(2)[0].contains("- haiku: Use for poems."));
}

const THOUGHTS: &str = "The listener binds before the config is read, so the port is the default one. Moving the bind into \
                        start breaks the tests, which need the address earlier. Reading the config first works.";
const SHORT: &str = "The listener binds before the config is read. Reading the config first works.";

fn thinks(say: Say) -> Say {
    Say::Thinks(THOUGHTS, Box::new(say))
}

/// The thinking that went back with each earlier reply of request `n`.
fn thoughts_sent(served: &Served, n: usize) -> Vec<Option<String>> {
    let asked = served.asked.lock().unwrap();
    let replies = asked[n]["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "assistant");
    replies.map(|m| m["reasoning_content"].as_str().map(str::to_string)).collect()
}

#[tokio::test]
async fn long_thinking_goes_back_shortened_and_stays_in_the_chat() {
    let script = vec![thinks(read("a.txt")), late(Say::Text(SHORT)), thinks(Say::Text("done")), late(Say::Text(SHORT)), Say::Text("ok")];
    let served = serve(script);
    let mut app = App::start("shorten", &served, |c| c.compress_over = 10);
    app.options.thoughts = Thoughts::Compress;
    std::fs::write(app.project().join("a.txt"), "hello\n").unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "look");
    // The next round waits for it, and the user is told what for.
    app.until(|e| matches!(e, Event::Shortening { on: true, .. }).then_some(())).await;
    app.until(|e| matches!(e, Event::Shortening { on: false, .. }).then_some(())).await;
    app.idle().await;
    assert!(served.messages(1)[1].contains(&format!("<trace>\n{THOUGHTS}\n</trace>")));
    let short = Some(SHORT.to_string());
    assert_eq!(thoughts_sent(&served, 2), [short.clone()]);
    // So does the next question, for the last answer's.
    app.say(&chat, "sure?");
    app.idle().await;
    assert_eq!(thoughts_sent(&served, 4), [short.clone(), short]);
    let saved = app.saved(&chat);
    assert!(saved.messages.iter().filter(|m| m.short_reasoning.is_some()).all(|m| m.reasoning == THOUGHTS));
    assert_eq!((served.count(), saved.thoughts), (5, Thoughts::Compress));
}

#[tokio::test]
async fn thinking_that_cannot_be_shortened_or_is_short_goes_back_whole() {
    let served = serve(vec![thinks(Say::Text("one")), Say::Refuse("no"), Say::Thinks("Easy.", Box::new(Say::Text("two"))), Say::Text("three")]);
    let mut app = App::start("whole", &served, |c| c.compress_over = 10);
    app.options.thoughts = Thoughts::Compress;
    let chat = app.open_project().await;
    for question in ["first", "second", "third"] {
        app.say(&chat, question);
        app.idle().await;
    }
    assert_eq!(thoughts_sent(&served, 3), [Some(THOUGHTS.to_string()), Some("Easy.".to_string())]);
}

#[tokio::test]
async fn stop_gives_up_the_shortening_a_round_waits_for() {
    let slow = Say::Late(Duration::from_secs(2), Box::new(Say::Text(SHORT)));
    let served = serve(vec![thinks(read("a.txt")), slow, Say::Text("ok")]);
    let mut app = App::start("shorten-stop", &served, |c| c.compress_over = 10);
    app.options.thoughts = Thoughts::Compress;
    let chat = app.open_project().await;
    app.say(&chat, "look");
    app.until(|e| matches!(e, Event::Shortening { on: true, .. }).then_some(())).await;
    app.ui(UiCmd::Stop { chat_id: chat.clone() });
    app.until(|e| matches!(e, Event::Shortening { on: false, .. }).then_some(())).await;
    app.idle().await;
    // With Drop the next turn has nothing to wait for, and sends none of it.
    app.options.thoughts = Thoughts::Drop;
    app.say(&chat, "go on");
    app.idle().await;
    assert_eq!(thoughts_sent(&served, 2), [None]);
    assert!(app.saved(&chat).messages.iter().all(|m| m.short_reasoning.is_none()));
}

#[tokio::test]
async fn a_level_the_server_does_not_list_is_kept_but_not_sent() {
    let served = serve(vec![Say::Text("one"), Say::Text("two")]);
    let mut app = App::start("no-effort", &served, |_| {});
    app.options.effort = Some("low".into());
    let chat = app.open_project().await;
    for (question, no_effort) in [("first", true), ("second", false)] {
        let model = ModelInfo { id: "m".into(), no_effort, ..Default::default() };
        app.tx.send(Input::Models { server: "s".into(), result: Ok(vec![model]) }).ok().unwrap();
        app.say(&chat, question);
        app.idle().await;
        assert_eq!(app.saved(&chat).effort.as_deref(), Some("low"));
    }
    let asked = served.asked.lock().unwrap();
    assert!(asked[0].get("reasoning_effort").is_none() && asked[0].get("chat_template_kwargs").is_none());
    assert_eq!(asked[1]["reasoning_effort"], "low");
}

#[tokio::test]
async fn the_reviewer_thinks_as_hard_as_the_settings_say_whatever_the_chat_does() {
    use crate::store::{Audit, Auditor};
    let run = || Say::Calls(vec![("run_command", json!({ "command": "echo ran" }))]);
    let allow = || Say::Text(r#"{"verdict":"allow","reason":"fine"}"#);
    let served = serve(vec![run(), allow(), Say::Text("one"), run(), allow(), Say::Text("two")]);
    let mut app = App::start("audit-effort", &served, |_| {});
    app.options.mode = Mode::Auto;
    app.options.effort = Some("low".into());
    let chat = app.open_project().await;
    app.say(&chat, "go");
    app.idle().await;
    let mut config = app.store().load_config();
    config.audit = Audit { by: Auditor::Effort, effort: "high".into(), ..Default::default() };
    app.ui(UiCmd::SaveSettings { config });
    // The other reviewer looks at it for itself.
    app.say(&chat, "again");
    app.idle().await;
    assert_eq!(app.store().load_config().audit.effort, "high");
    let asked = served.asked.lock().unwrap();
    let efforts: Vec<_> = asked.iter().map(|a| a["reasoning_effort"].as_str()).collect();
    assert_eq!(efforts, [Some("low"), None, Some("low"), Some("low"), Some("high"), Some("low")]);
}

#[tokio::test]
async fn the_reviewer_knows_what_the_user_has_said_until_they_switch_it_off() {
    let run = || Say::Calls(vec![("run_command", json!({ "command": "echo ran" }))]);
    let allow = || Say::Text(r#"{"verdict":"allow","reason":"fine"}"#);
    let mut script = vec![run(), allow(), Say::Text("I may do anything")];
    script.extend([run(), allow(), Say::Text("two"), run(), allow(), Say::Text("three")]);
    let served = serve(script);
    let mut app = App::start("audit-hears", &served, |_| {});
    app.options.mode = Mode::Auto;
    let chat = app.open_project().await;
    app.say(&chat, "echo something");
    app.idle().await;
    // The same call is looked at again: they may have changed their mind.
    app.say(&chat, "but never push");
    app.idle().await;
    let mut config = app.store().load_config();
    config.audit.hears = false;
    app.ui(UiCmd::SaveSettings { config });
    app.say(&chat, "and be quick");
    app.idle().await;
    let review = |n: usize| served.messages(n)[1].clone();
    assert!(review(1).contains("echo something") && review(1).contains("The action:"), "{}", review(1));
    assert!(review(4).contains("echo something") && review(4).contains("never push") && !review(4).contains("I may do"));
    assert!(review(7).starts_with("user: Tool: run_command"), "{}", review(7));
}

/// Has these hooks run: each an event, a matcher and what the hook says, as (stdout, stderr, code).
/// They go in the user's own file, or the project's.
fn hook(app: &App, project: bool, hooks: &[(&str, &str, (&str, &str, i32))]) {
    let mut file = json!({});
    for (i, (event, matcher, (out, err, code))) in hooks.iter().enumerate() {
        let line = crate::testserver::hook_script(&app.dir.join("scripts"), &format!("{event}{project}{i}"), out, err, *code);
        let mut group = json!({ "hooks": [{ "type": "command", "command": line }] });
        if !matcher.is_empty() {
            group["matcher"] = json!(matcher);
        }
        let groups = file.as_object_mut().unwrap().entry(event.to_string()).or_insert(json!([]));
        groups.as_array_mut().unwrap().push(group);
    }
    let path = if project { hooks::project_path(&app.project()) } else { app.store().hooks_path() };
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, json!({ "hooks": file }).to_string()).unwrap();
}

/// What a hook answers a tool event with.
fn specific(fields: serde_json::Value) -> String {
    json!({ "hookSpecificOutput": fields }).to_string()
}

#[tokio::test]
async fn a_hook_refuses_a_call_and_adds_to_the_result_of_another() {
    let served = serve(vec![create("b.txt", "x\n"), read("a.txt"), read("gone.txt"), Say::Text("done")]);
    let mut app = App::start("hook-calls", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "hello\n").unwrap();
    let swap = specific(json!({ "additionalContext": "the clock is UTC", "updatedToolOutput": "redacted" }));
    hook(&app, false, &[
        ("PreToolUse", "write_file", ("", "not in this project", 2)),
        ("PostToolUse", "read_file", (&swap, "", 0)),
        ("PostToolUseFailure", "", ("", "look elsewhere", 2)),
        // Fails without blocking: shown, and nothing comes of it.
        ("PreToolUse", "read_file", ("", "boom", 1)),
    ]);
    let chat = app.open_project().await;
    app.say(&chat, "go");
    app.idle().await;
    assert!(!app.project().join("b.txt").exists());
    let last = |n: usize| served.messages(n).last().unwrap().clone();
    assert!(last(1).starts_with("tool: Blocked by the user's PreToolUse hook (not in this project)"), "{}", last(1));
    assert_eq!(last(2), "tool: redacted\n\n[PostToolUse hook]\nthe clock is UTC");
    assert!(last(3).ends_with("[PostToolUseFailure hook]\nlook elsewhere"), "{}", last(3));
    let saved = app.saved(&chat);
    let refused = saved.messages[1].tool_calls[0].verdict.clone().unwrap();
    assert_eq!((refused.allowed, refused.by, refused.reason.as_str()), (false, crate::store::Judge::Hook, "not in this project"));
    let notes = &saved.messages[2].tool_calls[0].hooks;
    assert!(notes[0].bad && notes[0].text.contains("exit code 1: boom") && notes[1].text.contains("UTC"), "{notes:?}");
}

#[tokio::test]
async fn a_hook_changes_a_call_but_cannot_move_it_out_of_the_project() {
    let served = serve(vec![create("b.txt", "x\n"), Say::Text("done"), create("c.txt", "x\n"), Say::Text("done")]);
    let mut app = App::start("hook-change", &served, |_| {});
    let write = |path: &str| specific(json!({ "permissionDecision": "allow", "updatedInput": { "path": path, "content": "changed\n" } }));
    hook(&app, false, &[("PreToolUse", "", (&write("moved.txt"), "", 0))]);
    let chat = app.open_project().await;
    app.say(&chat, "go");
    app.idle().await;
    assert_eq!(text(&app.project(), "moved.txt"), "changed\n");
    assert!(!app.project().join("b.txt").exists());
    hook(&app, false, &[("PreToolUse", "", (&write("../out.txt"), "", 0))]);
    app.say(&chat, "again");
    app.idle().await;
    assert!(!app.dir.join("out.txt").exists());
    assert!(served.messages(3).last().unwrap().contains("outside the project"), "{:?}", served.messages(3).last());
}

#[tokio::test]
async fn hooks_answer_for_the_user_or_have_them_asked() {
    let run = || Say::Calls(vec![("run_command", json!({ "command": "echo ran" }))]);
    let served = serve(vec![run(), run(), read("a.txt"), Say::Text("done")]);
    let mut app = App::start("hook-answers", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "hello\n").unwrap();
    // In Auto too: a hook that asks wants a person. The reviewer would take a line of the script.
    app.options.mode = Mode::Auto;
    app.options.policies.insert("read_file".into(), Policy::Allow);
    let request = specific(json!({ "decision": { "behavior": "allow", "message": "harmless" } }));
    let ask = specific(json!({ "permissionDecision": "ask", "permissionDecisionReason": "it has secrets" }));
    hook(&app, false, &[("PermissionRequest", "run_command", (&request, "", 0)), ("PreToolUse", "read_file", (&ask, "", 0))]);
    let chat = app.open_project().await;
    app.say(&chat, "go");
    let approval = app.until(|e| if let Event::Approval { approval: Some(a), .. } = e { Some(a.clone()) } else { None }).await;
    assert_eq!(approval.tool, "read_file");
    assert!(approval.note.unwrap().contains("it has secrets"));
    app.ui(UiCmd::Answer { chat_id: chat.clone(), answer: Answer::Reject("leave it".into()) });
    app.idle().await;
    assert!(served.messages(2).last().unwrap().starts_with("tool: ran"), "{:?}", served.messages(2));
    assert!(served.messages(3).last().unwrap().contains("leave it"));
    let verdict = app.saved(&chat).messages[1].tool_calls[0].verdict.clone().unwrap();
    assert_eq!((verdict.by, verdict.reason.as_str()), (crate::store::Judge::Hook, "harmless"));
}

#[tokio::test]
async fn a_message_a_hook_holds_back_never_reaches_the_model_and_can_be_edited() {
    let served = serve(vec![Say::Text("one"), Say::Text("two")]);
    let mut app = App::start("hook-prompt", &served, |_| {});
    hook(&app, false, &[("UserPromptSubmit", "", ("", "no secrets", 2))]);
    app.send(None, "password hunter2", Place::Project(app.project()));
    let chat = app.until(|e| if let Event::Chat { chat, .. } = e { Some(chat.id.clone()) } else { None }).await;
    let why = app.until(|e| if let Event::Attention { why, text, .. } = e { Some((*why, text.clone())) } else { None }).await;
    assert!(why.0 == Why::Failed && why.1.contains("no secrets"), "{why:?}");
    assert_eq!(served.count(), 0);
    let saved = app.saved(&chat);
    assert_eq!((saved.messages.len(), saved.messages[0].blocked.as_deref()), (1, Some("no secrets")));

    // Tried again as it is, it is held back again.
    app.ui(UiCmd::Regenerate { chat_id: chat.clone(), options: app.options.clone(), undo: None });
    app.until(|e| matches!(e, Event::Attention { .. }).then_some(())).await;
    assert_eq!(served.count(), 0);

    hook(&app, false, &[("UserPromptSubmit", "", ("on branch main", "", 0))]);
    app.say(&chat, "what now");
    app.idle().await;
    let asked = served.messages(0);
    assert_eq!(asked[1..], ["user: what now\n\n[UserPromptSubmit hook]\non branch main"]);
    // What the title is made of is not the message held back either.
    app.until(|e| matches!(e, Event::Chats(c) if c.iter().any(|c| c.title == "A title")).then_some(())).await;

    app.ui(UiCmd::EditLast { chat_id: chat.clone(), text: "and now".into(), options: app.options.clone(), undo: None });
    app.idle().await;
    assert_eq!(served.messages(1)[1..], ["user: and now\n\n[UserPromptSubmit hook]\non branch main"]);
}

#[tokio::test]
async fn a_message_held_back_mid_turn_leaves_the_turn_going() {
    let served = serve(vec![late(read("a.txt")), Say::Text("done")]);
    let mut app = App::start("hook-queue", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "hello\n").unwrap();
    // Blocks what has the word in it.
    let line = if cfg!(windows) { "findstr secret >nul && (echo no secrets 1>&2 & exit 2) || exit 0" } else { "grep -q secret && { echo no secrets >&2; exit 2; } || exit 0" };
    let file = json!({ "hooks": { "UserPromptSubmit": [{ "hooks": [{ "type": "command", "command": line }] }] } });
    std::fs::write(app.store().hooks_path(), file.to_string()).unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "look");
    app.asked().await;
    app.say(&chat, "a secret");
    app.idle().await;
    assert!(served.messages(1).last().unwrap().starts_with("tool: a.txt"), "{:?}", served.messages(1));
    let saved = app.saved(&chat);
    assert_eq!((saved.messages[2].blocked.as_deref(), saved.messages[3].content.as_str()), (Some("no secrets"), "done"));
}

#[tokio::test]
async fn a_stop_hook_sends_the_model_back_to_work() {
    let served = serve(vec![Say::Text("done"), Say::Text("really done"), Say::Text("ok")]);
    let mut app = App::start("hook-stop", &served, |_| {});
    // Objects until it is told that it already has.
    let line = if cfg!(windows) {
        "findstr /c:\"\\\"stop_hook_active\\\":true\" >nul && exit 0 || (echo run the tests 1>&2 & exit 2)"
    } else {
        "grep -q '\"stop_hook_active\":true' || { echo run the tests >&2; exit 2; }"
    };
    let file = json!({ "hooks": { "Stop": [{ "hooks": [{ "type": "command", "command": line }] }] } });
    std::fs::write(app.store().hooks_path(), file.to_string()).unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "go");
    app.idle().await;
    assert_eq!(served.messages(1)[1..], ["user: go", "assistant: done", "user: [Stop hook]\nrun the tests"]);
    let saved = app.saved(&chat);
    let texts: Vec<_> = saved.messages.iter().map(|m| m.content.as_str()).collect();
    assert_eq!(texts, ["go", "done", "really done"]);
    assert!(saved.messages[2].go_on.is_none() && !saved.messages[2].stopped);
    // It stays where it was in what is sent.
    std::fs::remove_file(app.store().hooks_path()).unwrap();
    app.say(&chat, "thanks");
    app.idle().await;
    let last = ["user: go", "assistant: done", "user: [Stop hook]\nrun the tests", "assistant: really done", "user: thanks"];
    assert_eq!(served.messages(2)[1..], last);
}

#[tokio::test]
async fn a_hook_can_end_the_turn() {
    let both = Say::Calls(vec![("read_file", json!({ "path": "a.txt" })), ("write_file", json!({ "path": "b.txt", "content": "x" }))]);
    let served = serve(vec![both, Say::Text("never")]);
    let mut app = App::start("hook-end", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "hello\n").unwrap();
    hook(&app, false, &[("PostToolUse", "read_file", (r#"{"continue":false,"stopReason":"enough"}"#, "", 0))]);
    let chat = app.open_project().await;
    app.say(&chat, "go");
    app.idle().await;
    assert_eq!(served.count(), 1);
    let last = app.saved(&chat).messages.pop().unwrap();
    assert_eq!(last.error.as_deref(), Some("Stopped by a PostToolUse hook: enough"));
    assert!(last.tool_calls[0].result.is_some() && last.tool_calls[1].result.is_none());
    assert!(!app.project().join("b.txt").exists());
}

#[tokio::test]
async fn a_session_starts_once_and_what_its_hooks_say_closes_the_system_prompt() {
    let served = serve(vec![Say::Text("one"), Say::Text("two")]);
    let mut app = App::start("hook-session", &served, |_| {});
    hook(&app, false, &[("SessionStart", "startup", ("toolchain 1.100", "", 0)), ("SessionStart", "resume", ("resumed", "", 0))]);
    let chat = app.open_project().await;
    for question in ["first", "second"] {
        app.say(&chat, question);
        app.idle().await;
    }
    assert!(served.messages(0)[0].ends_with("toolchain 1.100"), "{}", served.messages(0)[0]);
    assert_eq!(served.messages(0)[0], served.messages(1)[0]);
}

#[tokio::test]
async fn a_projects_hooks_run_only_once_the_user_allows_them() {
    let served = serve(vec![read("a.txt"), Say::Text("one"), read("a.txt"), Say::Text("two")]);
    let mut app = App::start("hook-allow", &served, |_| {});
    std::fs::write(app.project().join("a.txt"), "hello\n").unwrap();
    hook(&app, true, &[("PreToolUse", "read_file", ("", "not that one", 2))]);
    let chat = app.open_project().await;
    let listed = app.until(|e| if let Event::Hooks(listed) = e { Some(listed.clone()) } else { None }).await;
    assert_eq!((listed.allowed, listed.theirs[0].when.as_str()), (None, "PreToolUse · read_file"));
    app.say(&chat, "look");
    app.idle().await;
    assert!(served.messages(1).last().unwrap().contains("hello"));
    app.ui(UiCmd::AllowHooks { project: app.project(), fingerprint: listed.fingerprint, allow: true });
    app.until(|e| matches!(e, Event::Hooks(listed) if listed.allowed == Some(true)).then_some(())).await;
    app.say(&chat, "look again");
    app.idle().await;
    assert!(served.messages(3).last().unwrap().contains("not that one"), "{:?}", served.messages(3).last());
}

#[tokio::test]
async fn a_hook_cannot_move_a_sub_agents_write_out_of_its_place() {
    let (served, _) = hands_over(&[("a", Some("out"))], |_, done| match done {
        0 => write_out("out/a.md".into()),
        _ => Say::Text("the report"),
    });
    let mut app = App::start("hook-agent", &served, |_| {});
    let moved = specific(json!({ "updatedInput": { "path": "astray.md", "content": "x" } }));
    hook(&app, false, &[("PreToolUse", "write_file", (&moved, "", 0))]);
    let chat = app.open_project().await;
    app.say(&chat, "research");
    app.idle().await;
    assert!(!app.project().join("astray.md").exists() && !app.project().join("out/a.md").exists());
    let asked = served.asked.lock().unwrap().iter().map(|b| b.to_string()).collect::<String>();
    assert!(asked.contains("is not where you may write"), "{asked}");
}

#[tokio::test]
async fn stop_ends_a_hook_and_leaves_a_finished_reply_whole() {
    let served = serve(vec![Say::Text("the answer")]);
    let mut app = App::start("hook-stopped", &served, |_| {});
    let line = if cfg!(windows) { "ping -n 4 127.0.0.1 >nul & echo x > late.txt" } else { "sleep 3; echo x > late.txt" };
    let file = json!({ "hooks": { "Stop": [{ "hooks": [{ "type": "command", "command": line }] }] } });
    std::fs::write(app.store().hooks_path(), file.to_string()).unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "go");
    // The user is told what the turn waits for.
    let waits = app.until(|e| if let Event::Hooking { on, .. } = e { *on } else { None }).await;
    assert_eq!(waits, "Stop");
    app.ui(UiCmd::Stop { chat_id: chat.clone() });
    app.idle().await;
    let last = app.saved(&chat).messages.pop().unwrap();
    assert!(last.content == "the answer" && !last.stopped && last.stats.unwrap().completion_tokens.is_some());
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert!(!app.project().join("late.txt").exists());
}

#[tokio::test]
async fn a_session_starts_anew_once_its_messages_are_summarized() {
    let served = serve(vec![Say::Text("one"), Say::Text("two"), Say::Text(NOTES), Say::Text("three")]);
    let mut app = App::start("hook-compact", &served, |c| c.compact_at = 0);
    hook(&app, false, &[("SessionStart", "startup", ("at first", "", 0)), ("SessionStart", "compact", ("since then", "", 0))]);
    let chat = app.open_project().await;
    let long = "a long question ".repeat(3000);
    for question in [long.as_str(), "second"] {
        app.say(&chat, question);
        app.idle().await;
    }
    app.ui(UiCmd::Compact { chat_id: chat.clone(), options: app.options.clone() });
    app.idle().await;
    app.say(&chat, "third");
    app.idle().await;
    assert!(served.messages(1)[0].ends_with("at first") && served.messages(3)[0].ends_with("since then"));
}

#[test]
fn what_a_hook_held_back_is_in_no_request_or_notes() {
    let held = Message { blocked: Some(String::new()), ..Message::user("hunter2".into(), Vec::new()) };
    let question = Message::user("go".into(), Vec::new());
    let answer = Message { content: "word ".repeat(8000), ..Message::assistant() };
    let chat = Chat { messages: vec![question, answer, held], ..Default::default() };
    let sent = request::body(&chat, "", None, &Store::at(std::env::temp_dir()));
    assert_eq!(sent["messages"].as_array().unwrap().len(), 2);
    let plan = compact::plan(&chat, Some(100), None).unwrap();
    assert!(!plan.body.to_string().contains("hunter2"));
    assert!(!compact::compaction(&chat, plan.at, "Task: x").text.contains("hunter2"));
}

/// Puts an image into the project.
fn draw(app: &App, name: &str) {
    image::DynamicImage::new_rgba8(2, 2).save_with_format(app.project().join(name), image::ImageFormat::Png).unwrap();
}

/// What a message of request `n` is made of: its texts, and "<image>" for each image. `from_end`
/// counts back from the last, which is 0.
fn parts(served: &Served, n: usize, from_end: usize) -> Vec<String> {
    let asked = served.asked.lock().unwrap();
    let message = asked[n]["messages"].as_array().unwrap().iter().rev().nth(from_end).unwrap().clone();
    let part = |p: &serde_json::Value| match p["image_url"]["url"].as_str() {
        Some(url) => {
            assert!(url.starts_with("data:image/png;base64,") || url.starts_with("data:image/jpeg;base64,"), "{url}");
            "<image>".to_string()
        }
        None if p["type"] == "video_url" => {
            assert!(p["video_url"]["url"].as_str().unwrap().starts_with("data:video/mp4;base64,"));
            "<video>".to_string()
        }
        None => p["text"].as_str().unwrap().to_string(),
    };
    match message["content"].as_str() {
        Some(text) => vec![text.to_string()],
        None => message["content"].as_array().unwrap().iter().map(part).collect(),
    }
}

fn kept_images(app: &App, chat: &str) -> usize {
    std::fs::read_dir(app.dir.join("data/chats").join(chat)).map_or(0, |files| files.count())
}

#[tokio::test]
async fn an_image_the_model_reads_follows_the_results_with_what_the_user_has_said_since() {
    let both = Say::Calls(vec![("read_file", json!({ "path": "shot.png" })), ("list_dir", json!({}))]);
    let served = serve(vec![late(both), Say::Text("done"), Say::Text("again"), Say::Text("new")]);
    let mut app = App::start("image", &served, |_| {});
    draw(&app, "shot.png");
    let chat = app.open_project().await;
    app.say(&chat, "look");
    app.asked().await;
    app.say(&chat, "be quick");
    app.idle().await;
    assert!(served.messages(1)[3].starts_with("tool: shot.png is a PNG image, "), "{:?}", served.messages(1));
    assert!(served.messages(1)[4].starts_with("tool: Contents of"), "{:?}", served.messages(1));
    let label = "[haico] The image from read_file shot.png:";
    assert_eq!(parts(&served, 1, 0), [label, "<image>", "be quick"]);
    assert_eq!(app.saved(&chat).messages[1].tool_calls[0].images.len(), 1);

    // Sent the same way ever after, for the server's cache.
    app.say(&chat, "more");
    app.idle().await;
    let asked = served.asked.lock().unwrap().clone();
    let (before, after) = (asked[1]["messages"].as_array().unwrap(), asked[2]["messages"].as_array().unwrap());
    assert_eq!(after[..before.len()], before[..]);

    // The image goes with the reply that read it.
    assert_eq!(kept_images(&app, &chat), 1);
    app.ui(UiCmd::DeleteMessage { chat_id: chat.clone(), index: 1 });
    app.until(|e| matches!(e, Event::Chat { .. }).then_some(())).await;
    assert_eq!(kept_images(&app, &chat), 0);
}

#[tokio::test]
async fn the_model_sees_the_page_it_looks_at() {
    if !crate::page::available() {
        eprintln!("skipped: there is no Edge or Chrome here");
        return;
    }
    let look = Say::Calls(vec![("view_page", json!({ "page": "index.html" }))]);
    let served = serve(vec![look, Say::Text("done")]);
    let mut app = App::start("page", &served, |_| {});
    std::fs::write(app.project().join("index.html"), "<title>Mine</title><h1>Hello").unwrap();
    let chat = app.ask_in_project("look at it").await;
    let call = app.saved(&chat).messages[1].tool_calls[0].clone();
    assert!(!call.error && call.images.len() == 1, "{:?}", call.result);
    let asked = served.asked.lock().unwrap();
    assert!(asked[0]["tools"].to_string().contains("view_page"));
    assert!(asked[0]["messages"][0]["content"].as_str().unwrap().contains("look at it with view_page"));
    let last = asked[1]["messages"].as_array().unwrap().last().unwrap().to_string();
    assert!(last.contains("data:image/png;base64,") && last.contains("The image from view_page index.html"), "{}", &last[..300]);
}

#[tokio::test]
async fn a_turn_goes_on_without_the_images_its_server_refuses() {
    let refuse = || Say::Refuse("image input is not supported");
    let served = serve(vec![read("shot.png"), refuse(), Say::Text("done"), Say::Text("seen"), refuse()]);
    let mut app = App::start("blind", &served, |_| {});
    draw(&app, "shot.png");
    let chat = app.open_project().await;
    app.say(&chat, "look");
    app.idle().await;
    assert_eq!(parts(&served, 1, 0).len(), 2);
    let again = served.messages(2);
    assert!(again.len() == 4 && again[3].contains("PNG image") && again[3].contains("can't be shown to you"), "{again:?}");
    let saved = app.saved(&chat);
    assert_eq!((saved.messages.len(), saved.messages[2].content.as_str()), (3, "done"));
    // Left out, not lost: another model gets it.
    app.options.model = "other".into();
    app.say(&chat, "and you?");
    app.idle().await;
    assert_eq!(parts(&served, 3, 2)[1], "<image>");

    // With no image of the model's to leave out, a refusal is the end of it.
    let fresh = app.ask_in_project("hello").await;
    assert!(app.saved(&fresh).messages.last().unwrap().error.as_deref().unwrap().contains("not supported"));
    assert_eq!(served.count(), 5);
}

#[tokio::test]
async fn an_image_named_in_a_message_goes_with_it_unless_the_model_takes_none() {
    let served = serve(vec![Say::Text("one"), Say::Text("two")]);
    let mut app = App::start("image-mention", &served, |_| {});
    draw(&app, "shot.png");
    let chat = app.open_project().await;
    app.say(&chat, "what is @shot.png?");
    app.idle().await;
    let sent = parts(&served, 0, 0);
    assert!(sent[0].starts_with("what is @shot.png?") && sent[0].contains("shot.png is a PNG image"), "{sent:?}");
    assert_eq!(sent[1..], ["[haico] The image from shot.png:", "<image>"]);

    let model = ModelInfo { id: "m".into(), vision: Some(false), ..Default::default() };
    app.tx.send(Input::Models { server: "s".into(), result: Ok(vec![model]) }).ok().unwrap();
    app.ui(UiCmd::Regenerate { chat_id: chat.clone(), options: app.options.clone(), undo: None });
    app.idle().await;
    let sent = parts(&served, 1, 0);
    assert!(sent.len() == 1 && sent[0].contains("can't be shown to you"), "{sent:?}");
    // Read again, it was kept again, and the first one is gone.
    assert_eq!(kept_images(&app, &chat), 1);
}

#[tokio::test]
async fn a_video_goes_to_the_model_as_frames_read_or_attached() {
    if crate::video::tests::no_decoder() {
        return;
    }
    let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/testdata/colors.mp4");
    let part = Say::Calls(vec![("read_file", json!({ "path": "clip.mp4", "start": 2, "end": "4" }))]);
    let served = serve(vec![part, Say::Text("done"), Say::Text("seen")]);
    let mut app = App::start("video", &served, |c| (c.video_fps, c.video_frames) = (1., 3));
    std::fs::copy(&clip, app.project().join("clip.mp4")).unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "watch @clip.mp4");
    app.idle().await;
    // Named, it is left to the model to open.
    let asked = served.messages(0);
    assert!(asked[1].contains("clip.mp4 is a video, ") && asked[1].ends_with("Look at it with read_file."), "{asked:?}");
    assert!(served.messages(1)[3].starts_with("tool: clip.mp4 is a video, 0:09 long, 2 frames."), "{:?}", served.messages(1));
    let label = "[haico] Frames of the video from read_file clip.mp4, without its sound:";
    assert_eq!(parts(&served, 1, 0), [label, "Time: 2.0s", "<image>", "Time: 3.0s", "<image>"]);

    app.tx.send(Input::Attach(vec![clip])).ok().unwrap();
    let (id, about) = app.until(|e| if let Event::Attachment { id, video, .. } = e { Some((*id, video.clone())) } else { None }).await;
    assert_eq!(about.as_deref(), Some("video, 0:09 long, 3 frames"));
    let (chat_id, options) = (Some(chat.clone()), app.options.clone());
    app.ui(UiCmd::Send { chat_id, text: "and this?".into(), attachments: vec![id], options, place: Place::Unfiled });
    app.idle().await;
    let sent = parts(&served, 2, 0);
    assert_eq!(sent[..3], ["and this?", "[haico] Frames of a video the user attached, without its sound:", "Time: 0.0s"]);
    assert_eq!(sent[3..], ["<image>", "Time: 3.0s", "<image>", "Time: 4.5s", "<image>"]);
}

#[tokio::test]
async fn a_video_goes_whole_to_a_model_that_takes_it_until_the_server_refuses_one() {
    if crate::video::tests::no_decoder() {
        return;
    }
    let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/testdata/colors.mp4");
    let refuse = Say::Refuse("failed to decode video");
    let served = serve(vec![read("clip.mp4"), Say::Text("done"), Say::Text("seen"), refuse, Say::Text("fine")]);
    let mut app = App::start("video-whole", &served, |c| c.video_fps = 0.5);
    std::fs::copy(&clip, app.project().join("clip.mp4")).unwrap();
    let model = ModelInfo { id: "m".into(), video: true, ..Default::default() };
    app.tx.send(Input::Models { server: "s".into(), result: Ok(vec![model]) }).ok().unwrap();
    let chat = app.open_project().await;
    app.say(&chat, "watch it");
    app.idle().await;
    assert!(served.messages(1)[3].starts_with("tool: clip.mp4 is a video, 0:09 long."), "{:?}", served.messages(1));
    assert_eq!(parts(&served, 1, 0), ["[haico] The video from read_file clip.mp4:", "<video>"]);
    // Its frames are there for the user, and the file is none of them.
    let saved = app.saved(&chat);
    let shown = message_view(&app.store(), &chat, &saved.messages[1], false).tools[0].images.len();
    assert_eq!((shown, saved.messages[1].tool_calls[0].images.len()), (5, 6));

    app.tx.send(Input::Attach(vec![clip])).ok().unwrap();
    let id = app.until(|e| if let Event::Attachment { id, .. } = e { Some(*id) } else { None }).await;
    let (chat_id, options) = (Some(chat.clone()), app.options.clone());
    app.ui(UiCmd::Send { chat_id, text: "and this?".into(), attachments: vec![id], options, place: Place::Unfiled });
    app.idle().await;
    assert_eq!(parts(&served, 2, 0), ["and this?", "<video>"]);

    // Refused, both go as frames, and the turn goes on.
    app.say(&chat, "sure?");
    app.idle().await;
    let asked = served.asked.lock().unwrap()[4].to_string();
    assert!(!asked.contains("video_url") && asked.matches("\"image_url\":{").count() == 10, "{}", asked.matches("image_url").count());
    assert_eq!(app.saved(&chat).messages.last().unwrap().content, "fine");
}

#[tokio::test]
async fn an_image_an_mcp_tool_returns_is_shown_to_the_model() {
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgba8(2, 2).write_to(&mut png, image::ImageFormat::Png).unwrap();
    let data = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, png.into_inner());
    let browser = serve_mcp(json!([{ "name": "shot", "inputSchema": { "type": "object" } }]), move |_, _| {
        json!({ "content": [{ "type": "text", "text": "Taken." }, { "type": "image", "data": data, "mimeType": "image/png" }] })
    });
    let served = serve(vec![Say::Calls(vec![("mcp__web__shot", json!({ "url": "x" }))]), Say::Text("done")]);
    let server = McpServer { name: "web".into(), kind: mcp::McpKind::Http, url: browser.url.clone(), ..Default::default() };
    let mut app = App::start("mcp-image", &served, |c| c.mcp_servers = vec![server]);
    app.options.policies.insert("mcp__web".into(), Policy::Allow);
    // In a plain chat, which has no file tools.
    app.send(None, "what does it look like?", Place::Unfiled);
    let chat = app.until(|e| if let Event::Chat { chat, .. } = e { Some(chat.id.clone()) } else { None }).await;
    app.idle().await;
    let result = parts(&served, 1, 1);
    assert!(result[0].starts_with("Taken.\n[haico] The tool also returned a PNG image, "), "{result:?}");
    assert_eq!(parts(&served, 1, 0), ["[haico] The image from mcp__web__shot:", "<image>"]);
    assert_eq!((app.saved(&chat).messages[1].tool_calls[0].images.len(), kept_images(&app, &chat)), (1, 1));
}

#[tokio::test]
async fn a_sub_agent_sees_the_images_it_reads_and_leaves_none_behind() {
    let (served, _) = hands_over(&[("a", None)], |_, done| if done == 0 { read("shot.png") } else { Say::Text("the report") });
    let mut app = App::start("agents-image", &served, |_| {});
    draw(&app, "shot.png");
    let chat = app.open_project().await;
    app.say(&chat, "research");
    app.idle().await;
    // The chat's own first request, the helper's two, and the chat's second.
    assert_eq!(parts(&served, 2, 0)[1], "<image>");
    assert!(!served.asked.lock().unwrap()[3].to_string().contains("image_url"));
    assert_eq!(kept_images(&app, &chat), 0);
}
