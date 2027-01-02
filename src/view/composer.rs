//! The composer under the transcript, with its option chips, and the status bar under it.

use super::{HaicoView, Mdi, OpenChat, Palette, format_tokens, icon, icon_btn, mentions, settings, transcript::{COLUMN, SIDE, one_line}};
use crate::agent;
use crate::controller::UiCmd;
use crate::gate::{Answer, Approval};
use crate::mcp;
use crate::page;
use crate::skills;
use crate::store::{Auditor, Mode, Policy, Role, Status, Thoughts, policy};
use crate::tasks::{self, Question};
use gpui_kit::base::SelectableText;
use gpui_kit::component::{
    Icon, IconName, Sizable as _,
    button::{Button, ButtonVariants as _},
    input::{Input, Textarea},
    menu::{DropdownMenu as _, PopupMenuItem},
    popover::Popover,
};
use gpui_kit::{prelude::FluentBuilder as _, *};

/// The reasoning efforts a reply can ask for, as `reasoning_effort` levels.
pub(super) const EFFORTS: [(&str, &str, &str); 5] = [
    ("none", "None", "No thinking"),
    ("low", "Low", ""),
    ("medium", "Medium", ""),
    ("high", "High", ""),
    ("xhigh", "Extra high", ""),
];

/// The web tools the menu sets policies for, in the order the controller offers them.
const WEB_TOOLS: [(&str, &str, &str, Mdi); 3] = [
    ("web_search", "Search", "Find pages by keywords", Mdi::Magnify),
    ("web_get", "Read page", "Get a page's whole text", Mdi::FileDocument),
    ("web_fetch", "Extract from page", "The model pulls out just what it asked for", Mdi::TextBoxSearch),
];

/// A project's tools, listed only in a project.
const PROJECT_TOOLS: [(&str, &str, &str, Mdi); 10] = [
    ("list_dir", "List folders", "See what is in a folder", Mdi::Folder),
    ("glob", "Find files", "By name pattern", Mdi::FolderSearch),
    ("grep", "Search contents", "Regular expressions across files", Mdi::FileSearch),
    ("read_file", "Read files", "", Mdi::FileDocument),
    (page::NAME, "Look at pages", "Going online always asks", Mdi::Eye),
    ("edit_file", "Edit files", "Replace part of a file", Mdi::Pencil),
    ("write_file", "Write files", "Create or replace whole files", Mdi::FilePlus),
    ("append_to_file", "Add to files", "At the end only; nothing is lost", Mdi::TextBoxPlus),
    ("run_command", "Run commands", "In the shell set in Settings", Mdi::Console),
    ("run_background", "Background jobs", "Dev servers, watchers; reading and stopping them never asks", Mdi::Console),
];

const POLICIES: [(Policy, &str); 3] = [(Policy::Allow, "Allow"), (Policy::Ask, "Ask"), (Policy::Deny, "Deny")];
/// The same for MCP servers and their tools, which are not there at all until switched on.
const MCP_POLICIES: [(Policy, &str); 3] = [(Policy::Allow, "Allow"), (Policy::Ask, "Ask"), (Policy::Deny, "Off")];

/// Diff lines the approval panel colors; the rest of a longer one is only counted, since every
/// line is its own element and a whole new file would be thousands of them each frame.
const DIFF_LINES_SHOWN: usize = 1500;

/// How far the composer reaches past the messages' column on each side.
const OVERHANG: f32 = 4.;

/// A model list longer than this gets a search field.
const MODEL_SEARCH_FROM: usize = 8;

pub fn render(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    div().w_full().flex().justify_center().px(px(SIDE - OVERHANG)).pb(px(6.)).flex_none().child(
        div()
            .w_full()
            .max_w(px(COLUMN + 2. * OVERHANG))
            .flex()
            .flex_col()
            .when(view.chat.as_ref().is_some_and(|c| c.compacting), |d| d.child(compacting_strip(&p)))
            .when(view.chat.as_ref().is_some_and(|c| c.shortening), |d| {
                d.child(busy_strip("shortening", Mdi::Lightbulb, "Shortening the model's last thinking…".into(), &p))
            })
            .children(mcp_strip(view, &p))
            .when_some(view.chat.as_ref().and_then(|c| c.hooking), |d, event| {
                d.child(busy_strip("hooking", Mdi::Hook, format!("Waiting for a {event} hook…"), &p))
            })
            .children(hooks_panel(view, &p, cx))
            .when_some(view.chat.as_ref().filter(|c| shows_todos(c)), |d, chat| {
                d.child(todo_panel(chat, view.todos_open, &p, cx))
            })
            .when_some(view.chat.as_ref().filter(|c| !c.queue.is_empty()), |d, chat| d.child(queue_panel(chat, &p, cx)))
            .when_some(view.chat.as_ref().and_then(|c| c.question.clone()), |d, question| {
                d.child(question_panel(view, question, &p, cx))
            })
            .when_some(view.approval().cloned(), |d, approval| d.child(approval_panel(view, approval, &p, cx)))
            .child(
                div()
                    .relative()
                    .children(mentions::list(view, &p, cx))
                    .border_1()
                    .border_color(if view.composer_focused { p.border_focus } else { p.border_strong })
                    .rounded(px(9.))
                    .bg(p.panel)
                    .shadow(vec![BoxShadow {
                        color: p.shadow,
                        offset: point(px(0.), px(4.)),
                        blur_radius: px(16.),
                        spread_radius: px(0.),
                        inset: false,
                    }])
                    .when(!view.attachments.is_empty(), |d| d.child(attachments(view, &p, cx)))
                    .child(
                        mentions::with_keys(div(), cx)
                            // Only a little: the textarea brings its own padding (10 by 8).
                            .px(px(2.))
                            .pt(px(2.))
                            // Captured before the textarea's own paste, which only inserts text.
                            .capture_action(cx.listener(|this, _: &gpui_kit::base::input::Paste, _, cx| {
                                if this.paste(cx) {
                                    cx.stop_propagation();
                                }
                            }))
                            .child(Textarea::new(&view.composer).appearance(false).text_base()),
                    )
                    .child(bar(view, &p, cx)),
            )
            .child(status_bar(view, &p, cx)),
    )
}

/// What tells a video from an image, in the corner of its first frame.
pub fn film_badge(text: Option<String>) -> impl IntoElement {
    div()
        .absolute()
        .bottom(px(4.))
        .left(px(4.))
        .flex()
        .items_center()
        .gap(px(4.))
        .px(px(4.))
        .py(px(2.))
        .rounded(px(4.))
        .bg(rgba(0x00000099))
        .text_color(rgb(0xffffff))
        .text_size(px(12.))
        .child(icon(Mdi::Movie, 14.))
        .children(text)
}

fn attachments(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    div().flex().flex_wrap().gap(px(8.)).pt(px(10.)).px(px(12.)).children(view.attachments.iter().map(|a| {
        let id = a.id;
        let name = a.video.as_ref().map_or(a.name.clone(), |about| format!("{} ({about})", a.name));
        div()
            .id(SharedString::from(format!("thumb-{id}")))
            .tooltip(move |window, cx| gpui_kit::component::tooltip::Tooltip::new(name.clone()).build(window, cx))
            .relative()
            .size(px(64.))
            .rounded(px(5.))
            .overflow_hidden()
            .border_1()
            .border_color(p.border)
            .child(img(a.image.clone()).size(px(64.)).object_fit(ObjectFit::Cover))
            .when(a.video.is_some(), |d| d.child(film_badge(None)))
            .child(
                div()
                    .id(SharedString::from(format!("unattach-{id}")))
                    .absolute()
                    .top(px(3.))
                    .right(px(3.))
                    .size(px(20.))
                    .rounded_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .bg(rgba(0x00000099))
                    .text_color(rgb(0xffffff))
                    .cursor_pointer()
                    .child(icon(Mdi::Close, 13.))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.attachments.retain(|a| a.id != id);
                        this.send(UiCmd::RemoveAttachment { id });
                        cx.notify();
                    })),
            )
    }))
}

fn bar(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    let busy = view.busy();
    let empty = view.composer.read(cx).value().trim().is_empty() && view.attachments.is_empty();
    let round = |id: &'static str, tip: &'static str| {
        div().id(id).size(px(30.)).ml(px(4.)).rounded(px(5.5)).flex().flex_none().items_center().justify_center().tooltip(
            move |window, cx| gpui_kit::component::tooltip::Tooltip::new(tip).build(window, cx),
        )
    };
    let stop = round("stop", "Stop (Esc)")
        .bg(p.text)
        .text_color(p.bg)
        .cursor_pointer()
        .child(icon(Mdi::Stop, 15.))
        .on_click(cx.listener(|this, _, _, _| this.stop()));
    let send = round("send", if busy { "Send to the running turn (Enter)" } else { "Send (Enter)" })
        .map(|d| {
            if empty {
                d.bg(p.hover).text_color(p.faint)
            } else {
                let hover = p.accent_hover;
                d.bg(p.accent).text_color(rgb(0xffffff)).cursor_pointer().hover(move |s| s.bg(hover))
            }
        })
        .child(icon(Mdi::ArrowUp, 19.))
        .on_click(cx.listener(|this, _, window, cx| this.submit(window, cx)));

    // What doesn't fit goes on a second line: in a thin window the model's chip was squeezed away to
    // nothing, and then Send was pushed out of the composer.
    let options = div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(px(4.))
        .child(
            div()
                .max_w_full()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(4.))
                .child(
                    icon_btn("attach", Mdi::Paperclip, 19., "Attach images or videos", &p)
                        .on_click(cx.listener(|this, _, _, _| this.send(UiCmd::PickImages))),
                )
                .child(div().max_w_full().overflow_hidden().child(expert_menu(view, cx)))
                .child(access_menu(view, &p, cx))
                .child(mcp_menu(view, &p, cx)),
        )
        .child(
            div()
                .max_w_full()
                .ml_auto()
                .flex()
                .items_center()
                .gap(px(4.))
                .child(div().flex_none().child(thinking_menu(view, &p, cx)))
                // The one that gives way where a line of its own is still too short.
                .child(div().min_w_0().overflow_hidden().child(model_menu(view, cx))),
        );

    div()
        .flex()
        .items_end()
        .gap(px(4.))
        .pb(px(6.))
        .px(px(6.))
        .child(options)
        .when(busy, |d| d.child(stop))
        // Nothing to send while a turn runs: Stop alone, where it has always been.
        .when(!busy || !empty, |d| d.child(send))
}

/// A panel above the composer.
fn strip(p: &Palette) -> Div {
    div().mb(px(8.)).border_1().border_color(p.border).rounded(px(9.)).bg(p.soft).px(px(12.)).py(px(8.)).flex().flex_col()
}

fn compacting_strip(p: &Palette) -> impl IntoElement {
    busy_strip("compacting", Mdi::Collapse, "Summarizing older messages to free the context…".into(), p)
}

/// What a turn waits for before it can ask the model.
fn busy_strip(id: &'static str, look: Mdi, text: String, p: &Palette) -> impl IntoElement {
    let text = div().min_w_0().truncate().text_size(px(13.)).text_color(p.text_2).child(text);
    strip(p).child(
        div()
            .flex()
            .items_center()
            .gap(px(8.))
            .child(icon(look, 16.).flex_none().text_color(p.muted))
            .child(super::pulse(text, id, 0.)),
    )
}

/// Shown while a turn waits for its MCP servers: the first time, one can take a minute to come.
fn mcp_strip(view: &HaicoView, p: &Palette) -> Option<impl IntoElement> {
    // Later in a turn it is only a server switched on meanwhile, which nothing waits for.
    let asked = view.chat.as_ref()?.messages.last().is_some_and(|m| m.role == Role::User);
    let starting = |s: &&mcp::McpServer| view.mcp_status(&s.key()).is_some_and(|s| s.state == mcp::State::Starting);
    let names: Vec<&str> = view.mcp_on().filter(starting).map(|s| s.name.as_str()).collect();
    (view.busy() && asked && !names.is_empty())
        .then(|| busy_strip("mcp-starting", Mdi::Plug, format!("Starting MCP servers: {}…", names.join(", ")), p))
}

/// A project's hooks that the user has yet to allow or leave off, each with what it runs.
fn hooks_panel(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> Option<impl IntoElement> {
    let p = *p;
    let listed = view.hooks_here().filter(|h| h.allowed.is_none() && !h.theirs.is_empty())?;
    let rows = listed.theirs.iter().map(|hook| {
        div()
            .flex()
            .items_start()
            .gap(px(10.))
            .child(div().flex_none().text_color(p.muted).child(hook.when.clone()))
            .child(div().min_w_0().child(hook.what.clone()))
    });
    let answer = |allow: bool| cx.listener(move |this: &mut HaicoView, _: &ClickEvent, _, _| this.allow_hooks(allow));
    Some(
        strip(&p)
            .border_color(p.warn)
            .gap(px(8.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(icon(Mdi::Hook, 18.).flex_none().text_color(p.warn))
                    .child(div().font_weight(FontWeight::MEDIUM).child("This project comes with hooks")),
            )
            .child(div().text_size(px(12.5)).text_color(p.text_2).child(
                "Haico would run these by itself, with your rights and without asking again until .haico/hooks.json \
                 changes. They stay off until you allow them.",
            ))
            .child(
                div()
                    .id("project-hooks")
                    .max_h(px(180.))
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .px(px(10.))
                    .py(px(8.))
                    .rounded(px(5.))
                    .bg(p.panel)
                    .text_size(px(12.5))
                    .font_family(super::palette::mono())
                    .children(rows),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(Button::new("allow-hooks").small().primary().label("Allow").on_click(answer(true)))
                    .child(Button::new("leave-hooks").small().label("Leave off").on_click(answer(false))),
            ),
    )
}

/// A list with everything done goes away once the turn is over.
fn shows_todos(chat: &OpenChat) -> bool {
    !chat.todos.is_empty() && (chat.busy || chat.todos.iter().any(|t| t.status != Status::Done))
}

/// The model's task list: all of it, or folded to the task it is on.
fn todo_panel(chat: &OpenChat, open: bool, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    let done = chat.todos.iter().filter(|t| t.status == Status::Done).count();
    let current = chat
        .todos
        .iter()
        .find(|t| t.status == Status::Doing)
        .or(chat.todos.iter().find(|t| t.status == Status::Open))
        .map(|t| t.task.clone())
        .unwrap_or_default();
    let chat_id = chat.id.clone();
    let head = div()
        .id("todos-head")
        .flex()
        .items_center()
        .gap(px(8.))
        .text_size(px(13.))
        .cursor_pointer()
        .child(icon(Mdi::ListChecks, 16.).text_color(p.muted))
        .child(div().flex_none().font_weight(FontWeight::MEDIUM).child(format!("{done} of {} done", chat.todos.len())))
        .child(div().flex_1().min_w_0().truncate().text_color(p.muted).when(!open, |d| d.child(one_line(&current))))
        .child(icon(if open { Mdi::ChevronDown } else { Mdi::ChevronRight }, 15.).text_color(p.muted))
        .on_click(cx.listener(|this, _, _, cx| {
            this.todos_open = !this.todos_open;
            cx.notify();
        }))
        // What a turn left unfinished can be put away; while it runs the list is the model's.
        .when(!chat.busy, |d| {
            d.child(icon_btn("todos-clear", Mdi::Close, 14., "Put away", &p).size(px(22.)).on_click(cx.listener(
                move |this, _, _, cx| {
                    cx.stop_propagation();
                    this.send(UiCmd::ClearTodos { chat_id: chat_id.clone() });
                },
            )))
        });
    let rows = chat.todos.iter().map(|t| {
        let (mark, color) = match t.status {
            Status::Done => (Icon::new(IconName::Check).size(px(13.)).text_color(p.plus).into_any_element(), p.muted),
            Status::Doing => (icon(Mdi::ChevronRight, 14.).text_color(p.accent_text).into_any_element(), p.text),
            Status::Open => (div().size(px(5.)).rounded_full().bg(p.faint).into_any_element(), p.text_2),
        };
        div()
            .flex()
            .gap(px(8.))
            .text_size(px(13.))
            .text_color(color)
            .when(t.status == Status::Doing, |d| d.font_weight(FontWeight::MEDIUM))
            .child(div().w(px(16.)).h(px(20.)).flex_none().flex().items_center().justify_center().child(mark))
            .child(div().min_w_0().child(t.task.clone()))
    });
    strip(&p).child(head).when(open, |d| {
        d.child(div().id("todos").mt(px(6.)).max_h(px(180.)).overflow_y_scroll().flex().flex_col().gap(px(2.)).children(rows))
    })
}

/// The model's question, and the answers it offers.
fn question_panel(view: &HaicoView, question: Question, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    strip(&p)
        .border_color(p.accent)
        .gap(px(8.))
        .child(
            div()
                .flex()
                .items_start()
                .gap(px(8.))
                .child(icon(Mdi::Help, 18.).flex_none().mt(px(2.)).text_color(p.accent_text))
                .child(
                    div()
                        .id("question")
                        .flex_1()
                        .min_w_0()
                        .max_h(px(160.))
                        .overflow_y_scroll()
                        .font_weight(FontWeight::MEDIUM)
                        .child(SelectableText::new("question-text", question.text)),
                ),
        )
        .child(div().id("answers").max_h(px(240.)).overflow_y_scroll().flex().flex_col().gap(px(4.)).children(
            question.options.into_iter().enumerate().map(|(i, option)| {
                let answer = option.clone();
                div()
                    .id(("answer", i))
                    .flex()
                    .gap(px(8.))
                    .px(px(10.))
                    .py(px(6.))
                    .rounded(px(5.))
                    .border_1()
                    .border_color(p.border)
                    .bg(p.panel)
                    .cursor_pointer()
                    .hover(move |s| s.bg(p.hover))
                    .child(div().flex_none().text_color(p.muted).child(format!("{}.", i + 1)))
                    .child(div().min_w_0().child(option))
                    .on_click(cx.listener(move |this, _, window, cx| this.reply(Some(answer.clone()), window, cx)))
            }),
        ))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.))
                .child(div().flex_1().child(Input::new(&view.own_answer).small()))
                .child(Button::new("own-answer").small().primary().label("Answer").on_click(cx.listener(|this, _, window, cx| {
                    let answer = this.own_answer.read(cx).value().to_string();
                    if !answer.trim().is_empty() {
                        this.reply(Some(answer), window, cx);
                    }
                })))
                .child(
                    Button::new("pass")
                        .small()
                        .label("You decide")
                        .tooltip("The model picks, and says what it picked")
                        .on_click(cx.listener(|this, _, window, cx| this.reply(None, window, cx))),
                ),
        )
}

/// The messages waiting for the running turn's next round. They stay when a turn is stopped or
/// fails, to be sent or taken back.
fn queue_panel(chat: &OpenChat, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    let heading = if chat.busy { "Sent after the current step" } else { "Not sent yet" };
    let mut list = strip(&p)
        .gap(px(4.))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.))
                .text_size(px(12.))
                .text_color(p.muted)
                .child(icon(Mdi::Clock, 14.))
                .child(div().flex_1().child(heading))
                .when(!chat.busy, |d| {
                    let chat_id = chat.id.clone();
                    d.child(Button::new("send-queued").xsmall().primary().label("Send").on_click(cx.listener(
                        move |this, _, _, _| this.send(UiCmd::SendQueued { chat_id: chat_id.clone() }),
                    )))
                }),
        );
    for item in &chat.queue {
        let (chat_id, id) = (chat.id.clone(), item.id);
        let images = match item.images {
            0 => None,
            1 => Some("1 attachment".to_string()),
            n => Some(format!("{n} attachments")),
        };
        list = list.child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                // On one line: a pasted page would push the composer off the window.
                .child(div().flex_1().min_w_0().truncate().child(item.text.split_whitespace().collect::<Vec<_>>().join(" ")))
                .when_some(images, |d, text| d.child(div().flex_none().text_size(px(12.)).text_color(p.muted).child(text)))
                .child(
                    icon_btn(SharedString::from(format!("unqueue-{id}")), Mdi::Close, 14., "Take back", &p)
                        .size(px(22.))
                        .on_click(cx.listener(move |this, _, _, _| this.send(UiCmd::Unqueue { chat_id: chat_id.clone(), id }))),
                ),
        );
    }
    list
}

/// A chip of the composer bar: an icon, a label and a caret.
fn chip(id: &'static str, name: Mdi, label: impl Into<SharedString>) -> Button {
    Button::new(id).ghost().small().icon(Icon::new(name)).label(label).dropdown_caret(true)
}

fn expert_menu(view: &HaicoView, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let label = if view.opts.expert.is_empty() { "No expert".to_string() } else { view.opts.expert.clone() };
    let experts: Vec<(String, String)> = view
        .config
        .experts
        .iter()
        .map(|x| {
            let prompt = x.system_prompt.trim();
            let sub = if prompt.is_empty() {
                "No system prompt".to_string()
            } else if prompt.chars().count() > 60 {
                format!("{}…", prompt.chars().take(60).collect::<String>())
            } else {
                prompt.to_string()
            };
            (x.name.clone(), sub)
        })
        .collect();
    let current = view.opts.expert.clone();
    let app = cx.entity().downgrade();
    chip("expert", Mdi::AccountCog, label).tooltip("Expert: system prompt and sampling").dropdown_menu(move |mut menu, _, _| {
        menu = menu.label("Expert");
        for (name, sub) in &experts {
            let (app, pick) = (app.clone(), name.clone());
            menu = menu.item(
                two_line(name.clone(), sub.clone()).checked(*name == current).on_click(move |_, _, cx| {
                    _ = app.update(cx, |this, cx| {
                        this.opts.expert = pick.clone();
                        cx.notify();
                    });
                }),
            );
        }
        let app = app.clone();
        menu.separator().item(PopupMenuItem::new("Edit experts…").icon(Icon::new(Mdi::Pencil)).on_click(
            move |_, window, cx| {
                _ = app.update(cx, |this, cx| this.open_settings(settings::Tab::Experts, window, cx));
            },
        ))
    })
}

/// A menu item with a muted second line.
fn two_line(label: String, sub: String) -> PopupMenuItem {
    PopupMenuItem::element(move |_, cx| {
        let p = super::palette(cx);
        div()
            .flex()
            .flex_col()
            .min_w_0()
            .child(label.clone())
            .when(!sub.is_empty(), |d| d.child(div().text_size(px(12.)).text_color(p.muted).truncate().child(sub.clone())))
    })
}

/// How hard the model thinks, and what it is sent of that later on. Always there: a model whose
/// server lists no levels may think all the same, and had no way to choose the second.
fn thinking_menu(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let effort = view.opts.effort.as_deref();
    let levels = view.takes_effort();
    let label = match EFFORTS.iter().find(|e| Some(e.0) == effort) {
        Some(e) if levels => e.1,
        _ if levels => "Effort",
        _ => "Thinking",
    };
    let on = if levels { effort.is_some_and(|e| e != "none") } else { view.opts.thoughts != Thoughts::Drop };
    let tip = match view.opts.thoughts {
        Thoughts::Keep => "Thinking: how hard, and what is sent back. Earlier thinking is kept",
        Thoughts::Compress => "Thinking: how hard, and what is sent back. Earlier thinking is compressed",
        Thoughts::Drop => "Thinking: how hard, and what is sent back. Earlier thinking is dropped",
    };
    let app = cx.entity().downgrade();
    let trigger = chip("thinking", Mdi::Lightbulb, label).tooltip(tip).when(on, |b| b.text_color(p.accent_text));
    Popover::new("thinking-menu").anchor(Anchor::BottomRight).trigger(trigger).content(move |_, window, cx| {
        let p = super::palette(cx);
        let popover = cx.entity();
        let Some(view) = app.upgrade() else { return div() };
        let this = view.read(cx);
        let (effort, thoughts) = (this.opts.effort.clone(), this.opts.thoughts);
        let over = this.config.compress_over;
        let weak = view.downgrade();
        let mut menu = div().w(px(320.)).flex().flex_col().child(menu_label("Reasoning effort", &p));
        if this.takes_effort() {
            let default = [(None, "Model default", "Nothing is sent")];
            for (value, label, sub) in default.into_iter().chain(EFFORTS.map(|(value, label, sub)| (Some(value), label, sub))) {
                let (weak, popover) = (weak.clone(), popover.clone());
                let row = menu_row(format!("effort-{}", value.unwrap_or("default")), None, label, sub, &p);
                menu = menu.child(row.child(check(effort.as_deref() == value, &p)).on_click(move |_, window, cx| {
                    _ = weak.update(cx, |this, cx| {
                        this.opts.effort = value.map(str::to_string);
                        cx.notify();
                    });
                    popover.update(cx, |s, cx| s.dismiss(window, cx));
                }));
            }
        } else {
            menu = menu.child(menu_note("LM Studio lists no levels for this model, so none is sent.", false, &p));
        }
        let pick = |value: Thoughts| {
            let weak = weak.clone();
            move |cx: &mut App| {
                _ = weak.update(cx, |this, cx| {
                    this.opts.thoughts = value;
                    cx.notify();
                });
            }
        };
        let options = [(Thoughts::Keep, "Keep"), (Thoughts::Compress, "Compress"), (Thoughts::Drop, "Drop")];
        let about = match thoughts {
            Thoughts::Keep => "Sent back to the model with the rest of the chat. The context fills up sooner.".to_string(),
            Thoughts::Compress => format!(
                "From now on, thinking of {over} tokens or more is sent back as a short version. The model writes it, which \
                 takes one more request each time."
            ),
            Thoughts::Drop => "Not sent back to the model. You can still read it here.".to_string(),
        };
        let menu = menu
            .child(menu_sep(&p))
            .child(menu_label("Earlier thinking", &p))
            .child(div().px(px(10.)).pb(px(4.)).child(segmented("thoughts", &options, thoughts, px(30.), &p, pick)))
            .child(div().px(px(10.)).pb(px(6.)).text_size(px(12.)).text_color(p.muted).child(about));
        let room = super::frame(window).size.height - px(48.);
        div().child(div().id("thinking-list").max_h(room).overflow_y_scroll().child(menu))
    })
}

/// The mode and every tool's policy. The chip names the mode, since it decides who answers.
fn access_menu(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let auto = view.opts.mode == Mode::Auto;
    let app = cx.entity().downgrade();
    let trigger = chip("access", if auto { Mdi::Robot } else { Mdi::Hand }, if auto { "Auto" } else { "Manual" })
        .tooltip("Tools, and who approves them")
        .when(auto, |b| b.text_color(p.accent_text));
    Popover::new("access-menu").trigger(trigger).content(move |_, window, cx| {
        let p = super::palette(cx);
        let popover = cx.entity();
        let Some(view) = app.upgrade() else { return div() };
        let this = view.read(cx);
        let (mode, policies) = (this.opts.mode, this.opts.policies.clone());
        let project = this.project_dir().is_some();
        let audit = &this.config.audit;
        let reviewer = match audit.by {
            Auditor::Chat | Auditor::Effort => "the model",
            Auditor::Other if audit.model.trim().is_empty() => "another model",
            Auditor::Other => audit.model.trim(),
        };
        let sees = if audit.hears { "sees the call and what you have said" } else { "sees only the call" };
        let reviewed = format!("Tools set to Ask are reviewed by {reviewer}, which {sees}, and refuses unsafe ones.");
        let weak = view.downgrade();
        // A project's list is taller than a small window, whose bottom cut the last switches off.
        let room = super::frame(window).size.height - px(48.);
        let framed = move |list: Div| div().child(div().id("access-list").max_h(room).overflow_y_scroll().child(list));
        let mut list = div().w(px(420.)).flex().flex_col().child(menu_label("Approvals", &p));
        let pick_mode = |value: Mode| {
            let weak = weak.clone();
            move |cx: &mut App| {
                _ = weak.update(cx, |this, cx| this.set_mode(value, cx));
            }
        };
        list = list
            .child(
                div().px(px(10.)).pb(px(4.)).child(segmented(
                    "mode",
                    &[(Mode::Manual, "Manual"), (Mode::Auto, "Auto")],
                    mode,
                    px(30.),
                    &p,
                    pick_mode,
                )),
            )
            .child(
                div().px(px(10.)).pb(px(6.)).text_size(px(12.)).text_color(p.muted).child(match mode {
                    Mode::Manual => "Tools set to Ask wait for your answer.".to_string(),
                    Mode::Auto => reviewed,
                }),
            );
        let rows = |mut list: Div, tools: &[(&'static str, &'static str, &'static str, Mdi)]| {
            // One that needs a browser is no choice where there is none.
            for &(name, label, sub, look) in tools.iter().filter(|t| t.0 != page::NAME || page::available()) {
                let pick = |value: Policy| {
                    let weak = weak.clone();
                    move |cx: &mut App| {
                        _ = weak.update(cx, |this, cx| this.set_policy(name, value, cx));
                    }
                };
                list = list.child(
                    tool_row(look, label, sub, &p).child(segmented(name, &POLICIES, policy(&policies, name), px(24.), &p, pick)),
                );
            }
            list
        };
        // None waits for approval itself: a question is one, a skill is read, and a sub-agent's calls
        // are each cleared as the chat's own.
        let on_off = [(Policy::Allow, "Allow"), (Policy::Deny, "Deny")];
        let switch = |name: &'static str| {
            let weak = weak.clone();
            let value = match name {
                skills::NAME if !skills::on(&policies, project) => Policy::Deny,
                _ => policy(&policies, name),
            };
            segmented(name, &on_off, value, px(24.), &p, move |value: Policy| {
                let weak = weak.clone();
                move |cx: &mut App| {
                    _ = weak.update(cx, |this, cx| this.set_policy(name, value, cx));
                }
            })
        };
        let helpers = tool_row(Mdi::Robot, "Sub-agents", "Do parts of a task on their own", &p)
            .child(switch(agent::NAME));
        let lore = tool_row(Mdi::School, "Skills", "Loaded when they fit; /name works too", &p)
            .child(switch(skills::NAME));
        list = rows(list.child(menu_sep(&p)).child(menu_label("Web", &p)), &WEB_TOOLS);
        // A project's list is long enough to reach the window's bottom; the search settings
        // stay one click away in Settings.
        if project {
            let list = rows(list.child(menu_sep(&p)).child(menu_label("Project", &p)), &PROJECT_TOOLS);
            return framed(list.child(helpers).child(lore).child(
                tool_row(Mdi::Help, "Ask you questions", "A question waits for your answer, in Auto too", &p)
                    .child(switch(tasks::ASK)),
            ));
        }
        let app = view.downgrade();
        framed(list.child(helpers).child(lore).child(menu_sep(&p)).child(menu_row("web-settings".into(), Some(Mdi::Cog), "Search settings…", "", &p).on_click(
            move |_, window, cx| {
                // Closed first: left open, the menu stayed on top of the settings dialog.
                popover.update(cx, |s, cx| s.dismiss(window, cx));
                _ = app.update(cx, |this, cx| this.open_settings(settings::Tab::Web, window, cx));
            },
        )))
    })
}

/// The MCP servers, and which of them this chat has on. The button counts those.
fn mcp_menu(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let on = view.mcp_on().count();
    let failed = |s: &mcp::McpServer| matches!(view.mcp_status(&s.key()), Some(mcp::Status { state: mcp::State::Failed(_), .. }));
    let color = if view.mcp_on().any(failed) { p.danger } else { p.accent_text };
    let trigger = Button::new("mcp")
        .ghost()
        .small()
        .icon(Icon::new(Mdi::Plug))
        .tooltip("MCP servers: tools from other programs")
        .when(on > 0, |b| b.label(on.to_string()).text_color(color));
    let app = cx.entity().downgrade();
    Popover::new("mcp-menu").trigger(trigger).content(move |_, window, cx| {
        let p = super::palette(cx);
        let popover = cx.entity();
        let Some(view) = app.upgrade() else { return div() };
        let this = view.read(cx);
        let mut list = div().w(px(440.)).flex().flex_col().child(menu_label("MCP servers in this chat", &p));
        if this.config.mcp_servers.is_empty() {
            let text = "None yet. An MCP server gives the model tools from another program: a database, a browser, an issue tracker.";
            list = list.child(menu_note(text, false, &p));
        }
        for server in &this.config.mcp_servers {
            list = list.child(mcp_server(this, server, &view.downgrade(), &p));
        }
        let app = view.downgrade();
        let settings = menu_row("mcp-settings".into(), Some(Mdi::Cog), "Set up MCP servers…", "", &p);
        let list = list.child(menu_sep(&p)).child(settings.on_click(move |_, window, cx| {
            // Closed first, as in the access menu.
            popover.update(cx, |s, cx| s.dismiss(window, cx));
            _ = app.update(cx, |this, cx| this.open_settings(settings::Tab::Mcp, window, cx));
        }));
        let room = super::frame(window).size.height - px(48.);
        div().child(div().id("mcp-list").max_h(room).overflow_y_scroll().child(list))
    })
}

/// A server in the menu; it opens on its tools, which can each be set apart from it.
fn mcp_server(view: &HaicoView, server: &mcp::McpServer, weak: &WeakEntity<HaicoView>, p: &Palette) -> impl IntoElement + use<> {
    let p = *p;
    let key = server.key();
    let policies = &view.opts.policies;
    let value = policy(policies, &key);
    let on = value != Policy::Deny;
    let homeless = server.per_project() && view.project_dir().is_none();
    let status = view.mcp_status(&key).filter(|_| on && !homeless);
    let tools = status.map(|s| s.tools.as_slice()).unwrap_or_default();
    let pick = |key: String| {
        let weak = weak.clone();
        move |value: Policy| {
            let (weak, key) = (weak.clone(), key.clone());
            move |cx: &mut App| {
                _ = weak.update(cx, |this, cx| this.set_mcp(&key, value, cx));
            }
        }
    };
    let sub = match status.map(|s| &s.state) {
        _ if homeless => "Works in projects only".to_string(),
        _ if !on => String::new(),
        None => "Starts with your next message".into(),
        Some(mcp::State::Starting) => "Starting…".into(),
        Some(mcp::State::Failed(_)) => "Failed".into(),
        Some(mcp::State::Ready) => {
            let given: Vec<_> = tools.iter().filter(|t| policy(policies, &t.name) != Policy::Deny).collect();
            let tokens: u64 = given.iter().map(|t| t.tokens).sum();
            let count = match given.len() {
                n if n == tools.len() => format!("{n} tool{}", if n == 1 { "" } else { "s" }),
                n => format!("{n} of {} tools", tools.len()),
            };
            // They go out with every request, which a small context window feels.
            format!("{count} · about {} tokens", format_tokens(tokens))
        }
    };
    let error = status.and_then(|s| if let mcp::State::Failed(why) = &s.state { Some(why.clone()) } else { None });
    let open_key = format!("mcp:{key}");
    let open = view.open.contains(&open_key) && !tools.is_empty();
    let (toggle, again) = (weak.clone(), weak.clone());
    let again_key = key.clone();
    let name = div()
        .id(SharedString::from(format!("mcp-name-{key}")))
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(4.))
                .child(div().min_w_0().truncate().child(server.name.clone()))
                .when(!tools.is_empty(), |d| {
                    d.child(icon(if open { Mdi::ChevronDown } else { Mdi::ChevronRight }, 15.).flex_none().text_color(p.muted))
                }),
        )
        .when(!sub.is_empty(), |d| {
            let color = if error.is_some() { p.danger } else { p.muted };
            d.child(div().text_size(px(12.)).text_color(color).truncate().child(sub))
        })
        .when(!tools.is_empty(), |d| {
            d.cursor_pointer().on_click(move |_, _, cx| {
                _ = toggle.update(cx, |this, cx| {
                    if !this.open.remove(&open_key) {
                        this.open.insert(open_key.clone());
                    }
                    cx.notify();
                });
            })
        });
    let head = div()
        .flex()
        .items_center()
        .gap(px(10.))
        .px(px(10.))
        .py(px(5.))
        .child(icon(Mdi::Plug, 17.).flex_none().text_color(p.text_2))
        .child(name)
        .when(status.is_some_and(|s| s.state != mcp::State::Starting), |d| {
            let button = icon_btn(SharedString::from(format!("mcp-again-{key}")), Mdi::Refresh, 15., "Start it again", &p);
            d.child(button.size(px(24.)).on_click(move |_, _, cx| {
                _ = again.update(cx, |this, _| this.start_mcp(again_key.clone(), true));
            }))
        })
        .child(segmented(&key, &MCP_POLICIES, value, px(24.), &p, pick(key.clone())));
    let rows = tools.iter().filter(|_| open).map(|tool| {
        let about = tool.about.split_whitespace().collect::<Vec<_>>().join(" ");
        let full = SharedString::from(if about.is_empty() { tool.own.clone() } else { about.clone() });
        div()
            .id(SharedString::from(format!("mcp-tool-{}", tool.name)))
            .flex()
            .items_center()
            .gap(px(10.))
            .pl(px(37.))
            .pr(px(10.))
            .py(px(3.))
            .child(
                div()
                    .id(SharedString::from(format!("mcp-about-{}", tool.name)))
                    .flex_1()
                    .min_w_0()
                    .text_size(px(13.))
                    .tooltip(move |window, cx| gpui_kit::component::tooltip::Tooltip::new(full.clone()).build(window, cx))
                    .child(div().truncate().child(tool.own.clone()))
                    .when(!about.is_empty(), |d| d.child(div().text_size(px(12.)).text_color(p.muted).truncate().child(about))),
            )
            .child(segmented(&tool.name, &MCP_POLICIES, policy(policies, &tool.name), px(22.), &p, pick(tool.name.clone())))
    });
    div()
        .flex()
        .flex_col()
        .child(head)
        .when_some(error, |d, why| {
            d.child(div().pl(px(37.)).pr(px(10.)).pb(px(6.)).text_size(px(12.)).text_color(p.danger).child(why))
        })
        .children(rows)
}

/// A row of the access menu: what the tool is, then its control.
fn tool_row(look: Mdi, label: &str, sub: &str, p: &Palette) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(10.))
        .px(px(10.))
        .py(px(5.))
        .child(icon(look, 17.).text_color(p.text_2))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .child(label.to_string())
                .when(!sub.is_empty(), |d| d.child(div().text_size(px(12.)).text_color(p.muted).truncate().child(sub.to_string()))),
        )
}

/// A row of buttons of which one is on; `pick` is called with the one clicked.
fn segmented<T: Copy + PartialEq + 'static, F: Fn(&mut App) + 'static>(
    id: &str,
    options: &[(T, &'static str)],
    value: T,
    height: Pixels,
    p: &Palette,
    pick: impl Fn(T) -> F,
) -> Div {
    let p = *p;
    div()
        .flex()
        .flex_none()
        .gap(px(2.))
        .p(px(2.))
        .bg(p.soft)
        .border_1()
        .border_color(p.border)
        .rounded(px(5.))
        .children(options.iter().enumerate().map(|(i, &(v, label))| {
            let picked = pick(v);
            div()
                .id(SharedString::from(format!("{id}-{i}")))
                .flex_1()
                .min_w(px(50.))
                .px(px(8.))
                .h(height)
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(3.5))
                .text_size(px(12.5))
                .cursor_pointer()
                .text_color(p.text_2)
                .hover(move |s| s.bg(p.hover).text_color(p.text))
                .when(v == value, |d| d.bg(p.accent_soft).text_color(p.accent_text).font_weight(FontWeight::MEDIUM))
                .child(label)
                .on_click(move |_, _, cx| picked(cx))
        }))
}

/// The call the open chat waits on: what it would do, and the answers.
fn approval_panel(view: &HaicoView, approval: Approval, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    let detail = if approval.diff {
        diff_lines(&approval.detail, &p).into_any_element()
    } else {
        SelectableText::new("approval-detail", approval.detail.clone()).into_any_element()
    };
    div()
        .mb(px(10.))
        .border_1()
        .border_color(p.warn)
        .rounded(px(9.))
        .bg(p.panel)
        .px(px(14.))
        .py(px(12.))
        .flex()
        .flex_col()
        .gap(px(8.))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .child(icon(Mdi::ShieldAlert, 18.).text_color(p.warn))
                .child(div().flex_1().min_w_0().truncate().font_weight(FontWeight::MEDIUM).child(one_line(&approval.title)))
                .child(div().flex_none().text_size(px(12.)).text_color(p.muted).child(approval.tool.clone())),
        )
        .when_some(approval.note.clone(), |d, note| d.child(div().text_size(px(12.5)).text_color(p.warn).child(note)))
        .child(
            div()
                .id("approval-scroll")
                .max_h(px(260.))
                .overflow_y_scroll()
                .px(px(10.))
                .py(px(8.))
                .rounded(px(5.))
                .bg(p.soft)
                .text_size(px(12.5))
                .font_family(super::palette::mono())
                .child(detail),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.))
                // Only a first click counts: with several sub-agents the next question takes this
                // one's place, and a double click would answer it unread.
                .child(Button::new("approve").small().primary().label("Allow once").on_click(cx.listener(
                    |this, click: &ClickEvent, window, cx| {
                        if click.click_count() < 2 {
                            this.answer(Answer::Allow, window, cx)
                        }
                    },
                )))
                .child(Button::new("approve-all").small().label(approval.allow_all.clone()).on_click(cx.listener(
                    |this, click: &ClickEvent, window, cx| {
                        if click.click_count() < 2 {
                            this.answer(Answer::AllowAll, window, cx)
                        }
                    },
                )))
                .child(div().flex_1().min_w(px(120.)).child(Input::new(&view.reject_note).small()))
                .child(Button::new("reject").small().danger().label("Reject").on_click(cx.listener(|this, _, window, cx| {
                    let note = this.reject_note.read(cx).value().to_string();
                    this.answer(Answer::Reject(note), window, cx)
                }))),
        )
}

/// A unified diff, one colored line each.
pub fn diff_lines(diff: &str, p: &Palette) -> impl IntoElement + use<> {
    let total = diff.lines().count();
    let mut list = div().flex().flex_col();
    for line in diff.lines().take(DIFF_LINES_SHOWN) {
        let color = if line.starts_with("+++") || line.starts_with("---") || line.starts_with("@@") {
            p.muted
        } else if line.starts_with('+') {
            p.plus
        } else if line.starts_with('-') {
            p.danger
        } else {
            p.text_2
        };
        // A blank line still takes a line's height.
        list = list.child(div().text_color(color).whitespace_nowrap().child(if line.is_empty() { " ".to_string() } else { line.to_string() }));
    }
    if total > DIFF_LINES_SHOWN {
        list = list.child(div().pt(px(4.)).text_color(p.muted).child(format!("… {} more lines", total - DIFF_LINES_SHOWN)));
    }
    list
}

fn model_menu(view: &HaicoView, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let label = match view.current_model() {
        Some(info) => info.name.clone(),
        None if view.opts.model.is_empty() => "Server default".to_string(),
        None => view.opts.model.clone(),
    };
    let app = cx.entity().downgrade();
    let opened = app.clone();
    Popover::new("model-menu")
        .anchor(Anchor::BottomRight)
        .on_open_change(move |open, window, cx| {
            _ = opened.update(cx, |this, cx| if *open { this.load_window(window, cx) } else { this.keep_window(cx) });
        })
        .trigger(chip("model", Mdi::Creation, label).tooltip("Model"))
        .content(move |_, _, cx| {
            let p = super::palette(cx);
            let popover = cx.entity();
            let Some(view) = app.upgrade() else { return div() };
            let this = view.read(cx);
            let server = this.opts.server.clone();
            let current = this.opts.model.clone();
            let query = this.model_query.clone();
            let entry = this.models.get(&server);
            let (list, error, loading) = match entry {
                Some(e) => (e.list.clone(), e.error.clone(), e.loading),
                None => (Vec::new(), None, true),
            };
            let mut menu = div().w(px(360.)).flex().flex_col();
            if list.len() > MODEL_SEARCH_FROM {
                menu = menu
                    .child(div().px(px(4.)).pt(px(4.)).pb(px(10.)).child(Input::new(&this.model_search).small()))
                    .child(menu_line(&p));
            }
            let pick = |id: String| {
                let (view, popover) = (view.downgrade(), popover.clone());
                move |_: &ClickEvent, window: &mut Window, cx: &mut App| {
                    _ = view.update(cx, |this, cx| {
                        this.opts.model = id.clone();
                        cx.notify();
                    });
                    popover.update(cx, |s, cx| s.dismiss(window, cx));
                }
            };
            // The space around the rows scrolls with them: outside the list it left a gap between
            // the line and where a row was cut off.
            let mut rows = div().flex().flex_col().py(px(5.));
            if query.is_empty() {
                rows = rows
                    .child(
                        menu_row("model-default".into(), Some(Mdi::Creation), "Server default", "Whatever the server has loaded", &p)
                            .child(check(current.is_empty(), &p))
                            .on_click(pick(String::new())),
                    )
                    .child(menu_sep(&p));
            }
            if loading {
                rows = rows.child(menu_note("Loading models…", false, &p));
            }
            if let Some(error) = &error {
                rows = rows.child(menu_note(error, true, &p));
            }
            let shown: Vec<_> = list
                .iter()
                .filter(|m| [Some(&m.name), Some(&m.id), m.publisher.as_ref()].into_iter().flatten().any(|s| s.to_lowercase().contains(&query)))
                .collect();
            for m in &shown {
                let mut sub: Vec<String> = [m.params.clone(), m.quant.clone()].into_iter().flatten().collect();
                if let Some(n) = this.config.window(&server, &m.id).or(m.context_length) {
                    sub.push(format!("{} ctx", format_tokens(n)));
                }
                sub.extend(m.publisher.clone());
                let sub = if sub.is_empty() && m.name != m.id { m.id.clone() } else { sub.join(" · ") };
                let mut title = div().flex().items_center().gap(px(6.)).child(m.name.clone());
                if m.loaded {
                    title = title.child(badge("loaded", false, &p));
                }
                if m.vision == Some(true) {
                    title = title.child(badge("vision", true, &p));
                }
                if m.video {
                    title = title.child(badge("video", true, &p));
                }
                rows = rows.child(
                    menu_row(format!("model-{}", m.id), None, title, &sub, &p)
                        .child(check(m.id == current, &p))
                        .on_click(pick(m.id.clone())),
                );
            }
            if !loading && error.is_none() && shown.is_empty() {
                rows = rows.child(menu_note("No models.", false, &p));
            }
            // Apart from the rows' own column, which would be squeezed to the height and lose its separator.
            let rows = div().id("model-list").max_h(px(380.)).overflow_y_scroll().child(rows);
            menu = menu.child(rows).child(menu_line(&p).mb(px(5.))).child(window_row(this, cx, &p)).child(at_once_row(this, view.downgrade(), &p));
            if query.is_empty() {
                let view = view.downgrade();
                menu = menu.child(menu_sep(&p)).child(
                    menu_row("model-refresh".into(), Some(Mdi::Refresh), "Refresh list", "", &p).on_click(move |_, _, cx| {
                        _ = view.update(cx, |this, cx| {
                            this.refresh_models();
                            cx.notify();
                        });
                    }),
                );
            }
            menu
        })
}

/// How big the chosen model's context is: the server's number, or the user's.
fn window_row(view: &HaicoView, cx: &App, p: &Palette) -> impl IntoElement + use<> {
    let sub = match (super::read_tokens(&view.window_input.read(cx).value()), view.auto_window()) {
        (Err(()), _) => "Not a number of tokens".to_string(),
        (Ok(Some(n)), _) => format!("{} tokens, set by you", format_tokens(n)),
        (_, Some(n)) => format!("{} tokens, says the server", format_tokens(n)),
        (_, None) => "The server doesn't say".to_string(),
    };
    tool_row(Mdi::ArrowExpand, "Context size", &sub, p)
        .child(div().w(px(104.)).flex_none().child(Input::new(&view.window_input).small()))
}

/// How many sub-agents the chosen model runs at once: the server's number, or the user's.
fn at_once_row(view: &HaicoView, weak: WeakEntity<HaicoView>, p: &Palette) -> impl IntoElement {
    let p = *p;
    let own = view.config.at_once(&view.opts.server, &view.opts.model);
    let auto = view.auto_at_once();
    let shown = own.or(auto).unwrap_or(1);
    let sub = match (own, auto) {
        (Some(_), _) => "Set by you for this model".to_string(),
        (None, Some(n)) => format!("It is loaded with {n} slot{}", if n == 1 { "" } else { "s" }),
        (None, None) => "The server doesn't say".to_string(),
    };
    let button = |id: &'static str, label: &'static str, value: Option<usize>, on: bool| {
        let weak = weak.clone();
        div()
            .id(id)
            .px(px(8.))
            .h(px(24.))
            .flex()
            .items_center()
            .rounded(px(3.5))
            .cursor_pointer()
            .text_color(p.text_2)
            .hover(move |s| s.bg(p.hover).text_color(p.text))
            .when(on, |d| d.bg(p.accent_soft).text_color(p.accent_text).font_weight(FontWeight::MEDIUM))
            .child(label)
            .on_click(move |_, _, cx| {
                _ = weak.update(cx, |this, cx| this.set_at_once(value, cx));
            })
    };
    tool_row(Mdi::Robot, "Sub-agents at once", &sub, &p).child(
        div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(2.))
            .p(px(2.))
            .bg(p.soft)
            .border_1()
            .border_color(p.border)
            .rounded(px(5.))
            .text_size(px(12.5))
            .child(button("at-once-auto", "Auto", None, own.is_none()))
            .child(button("at-once-less", "−", Some(shown.saturating_sub(1).max(1)), false))
            .child(div().min_w(px(20.)).flex().justify_center().font_weight(FontWeight::MEDIUM).child(shown.to_string()))
            .child(button("at-once-more", "+", Some(shown + 1), false)),
    )
}

fn status_bar(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    let info = view.current_model();
    let mut bits = Vec::new();
    if let Some(m) = info {
        bits.extend(m.params.clone());
        bits.extend(m.quant.clone());
        if m.vision == Some(true) {
            bits.push("vision".into());
        }
        if m.video {
            bits.push("video".into());
        }
    }
    let window = view.window();
    if let Some(n) = window {
        bits.push(format!("{} context", format_tokens(n)));
    }
    let servers: Vec<(String, String)> = view.config.servers.iter().map(|s| (s.name.clone(), s.url.clone())).collect();
    let current = view.opts.server.clone();
    let app = cx.entity().downgrade();
    let server = Button::new("server")
        .ghost()
        .xsmall()
        .icon(Icon::new(Mdi::Server))
        .label(if current.is_empty() { "No server".to_string() } else { current.clone() })
        .dropdown_menu_with_anchor(Anchor::BottomLeft, move |mut menu, _, _| {
            menu = menu.label("Server");
            for (name, url) in &servers {
                let (app, pick) = (app.clone(), name.clone());
                menu = menu.item(two_line(name.clone(), url.clone()).checked(*name == current).on_click(move |_, _, cx| {
                    _ = app.update(cx, |this, cx| {
                        this.opts.server = pick.clone();
                        this.opts.model.clear();
                        this.ensure_models(&pick);
                        cx.notify();
                    });
                }));
            }
            let app = app.clone();
            menu.separator().item(PopupMenuItem::new("Edit servers…").icon(Icon::new(Mdi::Pencil)).on_click(
                move |_, window, cx| {
                    _ = app.update(cx, |this, cx| this.open_settings(settings::Tab::Servers, window, cx));
                },
            ))
        });

    let meter = view.chat.as_ref().and_then(|c| c.context_tokens).map(|used| {
        let busy = view.busy();
        let base = div()
            .id("meter")
            .px(px(6.))
            .rounded(px(4.))
            .when(!busy, |d| {
                d.cursor_pointer().hover(move |s| s.bg(p.hover)).on_click(cx.listener(|this, _, _, _| this.compact()))
            })
            .tooltip(move |tip_window, cx| {
                let text = match window {
                    Some(_) => "How full the model's context is. Click to replace older messages with notes in what it is sent.",
                    None => {
                        "How much of the model's context is used. The server doesn't say how big it is: set it in the model \
                         menu, or older messages are not summarized until a request is refused."
                    }
                };
                gpui_kit::component::tooltip::Tooltip::new(text).build(tip_window, cx)
            });
        let Some(window) = window else {
            return base.child(format!("{} tokens", format_tokens(used)));
        };
        let pct = (used * 100 / window.max(1)).min(100);
        let fill = if pct >= 90 {
            p.danger
        } else if pct >= 70 {
            p.warn
        } else {
            p.plus
        };
        base.flex()
            .items_center()
            .gap(px(6.))
            .child(
                div()
                    .w(px(72.))
                    .h(px(5.))
                    .rounded_full()
                    .bg(p.hover)
                    .overflow_hidden()
                    .child(div().h_full().w(relative(pct.max(2) as f32 / 100.)).bg(fill)),
            )
            .child(format!("{pct}% · {} / {}", format_tokens(used), format_tokens(window)))
    });

    div()
        .flex()
        .items_center()
        .gap(px(14.))
        .h(px(26.))
        .pt(px(4.))
        .text_size(px(12.5))
        .text_color(p.muted)
        .child(div().min_w_0().overflow_hidden().child(server))
        .child(div().flex_1().min_w_0().truncate().child(bits.join(" · ")))
        .children(meter.map(|m| m.flex_none().whitespace_nowrap()))
}

fn menu_row(
    id: String,
    look: Option<Mdi>,
    label: impl IntoElement,
    sub: &str,
    p: &Palette,
) -> Stateful<Div> {
    let hover = p.hover;
    div()
        .id(SharedString::from(id))
        .flex()
        .items_center()
        .gap(px(10.))
        .px(px(10.))
        .py(px(7.))
        .rounded(px(4.))
        .cursor_pointer()
        .hover(move |s| s.bg(hover))
        .when_some(look, |d, look| d.child(icon(look, 17.).text_color(p.text_2)))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .child(label)
                .when(!sub.is_empty(), |d| d.child(div().text_size(px(12.)).text_color(p.muted).truncate().child(sub.to_string()))),
        )
}

fn check(on: bool, p: &Palette) -> impl IntoElement {
    div().w(px(16.)).flex_none().when(on, |d| d.child(Icon::new(IconName::Check).size(px(16.)).text_color(p.accent_text)))
}

fn badge(text: &'static str, grey: bool, p: &Palette) -> impl IntoElement {
    div()
        .text_size(px(11.))
        .px(px(6.))
        .rounded(px(2.5))
        .font_weight(FontWeight::MEDIUM)
        .bg(if grey { p.hover } else { p.accent_soft })
        .text_color(if grey { p.muted } else { p.accent_text })
        .child(text)
}

fn menu_label(text: &'static str, p: &Palette) -> impl IntoElement {
    div().text_size(px(12.)).text_color(p.muted).px(px(10.)).pt(px(6.)).pb(px(4.)).child(text)
}

fn menu_note(text: &str, error: bool, p: &Palette) -> impl IntoElement {
    div().px(px(10.)).py(px(8.)).text_size(px(13.)).text_color(if error { p.danger } else { p.muted }).child(text.to_string())
}

fn menu_sep(p: &Palette) -> impl IntoElement {
    menu_line(p).my(px(5.))
}

/// The line of a separator, without the space around it.
fn menu_line(p: &Palette) -> Div {
    div().h(px(1.)).flex_none().bg(p.border).mx(px(4.))
}
