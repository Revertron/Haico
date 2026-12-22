//! Whole turns through the controller, against a scripted server.

use super::*;
use crate::store::{Server, ServerKind};
use crate::testserver::{Say, Served, serve};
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
    let spelled = PathBuf::from(dir.display().to_string().to_uppercase());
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
