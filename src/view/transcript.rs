//! The transcript: one virtual list row per message.
//!
//! Model output is untrusted, as in the Servo build: raw HTML shows as the text it is,
//! only http(s) and mailto links stay links, and images in replies are never fetched.

use super::{HaicoView, Mdi, Palette, changes, composer, duration_text, format_tokens, icon, icon_btn, math, pulse};
use crate::agent;
use crate::controller::{MessageView, ToolView};
use crate::gate::Stage;
use crate::mcp;
use crate::page;
use crate::skills;
use crate::store::{Compaction, HookNote, Judge, Role, Stats, Verdict, dir_name, frame_time, same_video};
use crate::turn::estimate_tokens;
use gpui_kit::base::SelectableText;
use gpui_kit::component::{
    Icon, IconName, Sizable as _,
    button::{Button, ButtonVariants as _},
    input::{Textarea, TextareaState},
    scroll::{ScrollableElement as _, ScrollbarHandle},
    text::{MarkdownExtensions, TextView, TextViewState},
};
use gpui_kit::{prelude::FluentBuilder as _, *};
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// The frames of a video its tool card shows: each takes a megabyte once it is decoded.
const STRIP: usize = 12;

/// The widest the messages' column gets, and the room kept at its sides.
pub const COLUMN: f32 = 792.;
pub const SIDE: f32 = 24.;

/// The parsed texts of the open chat's rows, by row and by name.
///
/// GPUI drops the state of an element that isn't drawn, and a text over 4 KB is parsed in the
/// background: a long reply that came into view was a line high for a frame, and the list kept
/// that height, so scrolling up into it threw the rows below down by all of its real one.
#[derive(Clone, Default)]
pub struct Texts(Rc<RefCell<HashMap<usize, HashMap<String, Entity<TextViewState>>>>>);

impl Texts {
    pub fn clear(&self) {
        self.0.borrow_mut().clear();
    }

    /// Whether row `ix` is as high as it will be.
    pub fn ready(&self, ix: usize, cx: &App) -> bool {
        self.0.borrow().get(&ix).is_none_or(|row| row.values().all(|text| !text.read(cx).is_parsing()))
    }

    fn state(&self, ix: usize, name: &str, text: &str, view: &WeakEntity<HaicoView>, cx: &mut App) -> Entity<TextViewState> {
        let known = self.0.borrow().get(&ix).and_then(|row| row.get(name)).cloned();
        if let Some(state) = known {
            state.update(cx, |state, cx| state.set_text(text, cx));
            return state;
        }
        let state = cx.new(|cx| TextViewState::markdown(text, cx));
        // A row past the edge is measured but not drawn, so its parse would end unnoticed.
        let view = view.clone();
        cx.observe(&state, move |_, cx| _ = view.update(cx, |_, cx| cx.notify())).detach();
        self.0.borrow_mut().entry(ix).or_default().insert(name.to_string(), state.clone());
        state
    }
}

/// The transcript's list for its scrollbar, which tells the view when the user moves it.
#[derive(Clone)]
struct Bar {
    list: ListState,
    moved: Rc<Cell<bool>>,
}

impl ScrollbarHandle for Bar {
    fn viewport_bounds(&self) -> Bounds<Pixels> {
        self.list.viewport_bounds()
    }

    fn offset(&self) -> Point<Pixels> {
        ScrollbarHandle::offset(&self.list)
    }

    fn set_offset(&self, offset: Point<Pixels>) {
        self.moved.set(true);
        ScrollbarHandle::set_offset(&self.list, offset);
    }

    fn content_size(&self) -> Size<Pixels> {
        self.list.content_size()
    }

    fn start_drag(&self) {
        self.list.start_drag();
    }

    fn end_drag(&self) {
        self.list.end_drag();
    }
}

/// What every row needs to draw itself.
struct Rows {
    chat_id: String,
    messages: Vec<Rc<MessageView>>,
    compactions: Vec<Compaction>,
    busy: bool,
    open: HashSet<String>,
    editing: Option<usize>,
    edit_input: Entity<TextareaState>,
    view: WeakEntity<HaicoView>,
    texts: Texts,
    p: Palette,
    last_user: Option<usize>,
}

pub fn render(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> AnyElement {
    let Some(chat) = view.chat.as_ref().filter(|c| !c.messages.is_empty()) else {
        return empty(view, p);
    };
    let rows = Rc::new(Rows {
        chat_id: chat.id.clone(),
        messages: chat.messages.clone(),
        compactions: chat.compactions.clone(),
        busy: chat.busy,
        open: view.open.clone(),
        editing: view.editing,
        edit_input: view.edit_input.clone(),
        view: cx.entity().downgrade(),
        texts: view.texts.clone(),
        p: *p,
        last_user: chat.messages.iter().rposition(|m| m.role == Role::User),
    });
    let spacer = view.spacer;
    let state = &view.list;
    let scrolled_up = !view.at_end();
    let bg = p.bg;
    let plain = !view.backdrop.shows();
    div()
        .id("transcript")
        .relative()
        .flex_1()
        .min_h_0()
        .child(
            list(state.clone(), move |ix, _, cx| {
                // The last row is the spacer under the messages (see `HaicoView::layout_pin`).
                let row = if ix == rows.messages.len() { div().h(spacer).into_any_element() } else { row(&rows, ix, cx) };
                match rows.compactions.iter().rposition(|c| c.at == ix) {
                    Some(n) => div().w_full().child(summarized(&rows, ix, n, cx)).child(row).into_any_element(),
                    None => row,
                }
            })
            .size_full(),
        )
        .vertical_scrollbar(&Bar { list: state.clone(), moved: view.moved.clone() })
        // There is more below: a fade says so, unless it would blot out the picture behind, and a
        // button goes there.
        .when(scrolled_up && plain, |d| {
            d.child(
                div()
                    .absolute()
                    .left_0()
                    .right_0()
                    .bottom_0()
                    .h(px(48.))
                    .bg(linear_gradient(180., linear_color_stop(bg.opacity(0.), 0.), linear_color_stop(bg, 1.))),
            )
        })
        .when(scrolled_up, |d| {
            d.child(
                div().absolute().left_0().right_0().bottom(px(12.)).flex().justify_center().child(
                    Button::new("jump-to-latest")
                        .icon(IconName::ArrowDown)
                        .tooltip("Jump to latest")
                        .rounded(px(999.))
                        .on_click(cx.listener(|this, _, _, cx| this.jump_to_latest(cx))),
                ),
            )
        })
        .into_any_element()
}

fn empty(view: &HaicoView, p: &Palette) -> AnyElement {
    let project = view.project_dir().map(|dir| {
        let name = view.project().map_or_else(|| dir_name(dir), |p| p.name.clone());
        (name, dir.display().to_string())
    });
    let instructions = match &view.chat {
        Some(chat) => chat.instructions,
        None => view.new_instructions,
    };
    let in_project = project.is_some();
    let hint = if view.config.servers.is_empty() {
        "Add a server in Settings to start."
    } else if project.is_some() {
        "The model can list, search, read, create and edit files in this folder, and run commands in it."
    } else {
        "Pick a model below and start typing."
    };
    let (look, heading) = match &project {
        Some((title, _)) => (Mdi::CodeBlockBraces, title.clone()),
        None => (Mdi::Chat, "What can I help with?".into()),
    };
    div()
        .flex_1()
        .flex()
        .flex_col()
        .items_center()
        .pt(px(130.))
        .px(px(SIDE))
        .child(icon(look, 44.).text_color(p.accent_text).mb(px(10.)))
        .child(div().text_size(px(26.)).font_weight(FontWeight::SEMIBOLD).mb(px(6.)).child(heading))
        .when_some(project, |d, (_, dir)| d.child(div().text_color(p.text_2).mb(px(4.)).child(dir)))
        .child(div().text_color(p.muted).child(hint))
        .when(in_project, |d| {
            d.child(div().text_color(p.muted).mt(px(4.)).child(match instructions {
                Some(name) => format!("It follows the instructions in {name}."),
                None => "Add an AGENTS.md or CLAUDE.md to give it instructions for this project.".to_string(),
            }))
        })
        .into_any_element()
}

/// The line above row `ix` where notes took the place of the messages before it in what the
/// model is sent; it opens to the notes.
fn summarized(rows: &Rows, ix: usize, n: usize, cx: &mut App) -> impl IntoElement {
    let p = rows.p;
    let key = format!("{}:notes{n}", rows.chat_id);
    let open = rows.open.contains(&key);
    let view = rows.view.clone();
    let rule = || div().flex_1().h(px(1.)).bg(p.border);
    div().w_full().flex().justify_center().px(px(SIDE)).pt(px(16.)).child(
        div()
            .w_full()
            .max_w(px(COLUMN))
            .child(
                div().flex().items_center().gap(px(8.)).child(rule()).child(
                    section_head(format!("notes-{n}"), Mdi::Collapse, &p)
                        .flex_none()
                        .cursor_pointer()
                        .child("Earlier messages summarized for the model")
                        .child(caret(open))
                        .on_click(move |_, _, cx| {
                            _ = view.update(cx, |this, cx| this.toggle_open(key.clone(), ix, cx));
                        }),
                )
                .child(rule()),
            )
            .when(open, |d| {
                d.child(
                    div()
                        .mt(px(6.))
                        .px(px(14.))
                        .py(px(10.))
                        .rounded(px(7.))
                        .bg(p.soft)
                        .text_color(p.text_2)
                        .text_size(px(13.5))
                        .child(markdown(rows, ix, &format!("notes{n}"), &rows.compactions[n].text, cx)),
                )
            }),
    )
}

fn row(rows: &Rows, ix: usize, cx: &mut App) -> AnyElement {
    let Some(m) = rows.messages.get(ix) else { return div().into_any_element() };
    let is_step = |m: &MessageView| m.role == Role::Assistant && (!m.tools.is_empty() || m.go_on.is_some());
    // A reply that used tools spans several messages; they read as one.
    let after_step = ix > 0 && m.role == Role::Assistant && rows.messages.get(ix - 1).is_some_and(|m| is_step(m));
    let (mut top, bottom) = match m.role {
        Role::User => (18., 0.),
        Role::Assistant => (
            match ix.checked_sub(1).and_then(|i| rows.messages.get(i)) {
                _ if after_step => 0.,
                // The question's row of buttons, there even while hidden, is room enough.
                Some(prev) if prev.role == Role::User => 4.,
                _ => 18.,
            },
            if is_step(m) { 0. } else { 26. },
        ),
    };
    if ix == 0 {
        top += 8.;
    }
    let body = match m.role {
        Role::User => user(rows, ix, m),
        Role::Assistant => assistant(rows, ix, m, cx),
    };
    div()
        .w_full()
        .flex()
        .justify_center()
        .px(px(SIDE))
        .pt(px(top))
        .pb(px(bottom))
        .child(div().w_full().max_w(px(COLUMN)).child(body))
        .into_any_element()
}

fn user(rows: &Rows, ix: usize, m: &Rc<MessageView>) -> AnyElement {
    let p = rows.p;
    let group = SharedString::from(format!("msg-{ix}"));
    let editing = rows.editing == Some(ix);
    let mut body = div().w_full().flex().flex_col().items_end().group(group.clone());
    if !m.images.is_empty() {
        body = body.child(
            div().flex().flex_wrap().justify_end().gap(px(6.)).mb(px(6.)).max_w(relative(0.85)).children(
                videos_and_images(&m.images).map(|shown| {
                    let first = img(shown[0].clone()).h(px(160.)).flex_shrink_0().rounded(px(5.)).border_1().border_color(p.border);
                    let film = is_frame(&shown[0]).then(|| composer::film_badge(Some(frames(shown.len()))));
                    div().relative().flex().flex_shrink_0().child(first).children(film)
                }),
            ),
        );
    }
    if editing {
        return body.child(edit_box(rows)).into_any_element();
    }
    if !m.text.trim().is_empty() {
        body = body.child(
            div()
                .max_w(relative(0.85))
                .bg(p.bubble)
                .rounded(px(8.))
                .px(px(15.))
                .py(px(9.))
                .line_height(relative(1.5))
                .child(SelectableText::new(SharedString::from(format!("{}/{ix}", rows.chat_id)), m.text.clone())),
        );
    }
    if !m.mentions.is_empty() {
        body = body.child(div().flex().flex_wrap().justify_end().gap(px(6.)).mt(px(6.)).max_w(relative(0.85)).children(
            m.mentions.iter().enumerate().map(|(n, (path, about))| {
                let name = path.rsplit('/').next().unwrap_or(path).to_string();
                let tip = SharedString::from(format!("{path} ({about}): sent with the message"));
                let look = match about.as_str() {
                    // As a skill's path begins, and no file's.
                    _ if path.starts_with('/') => Mdi::School,
                    "folder" => Mdi::Folder,
                    about if about.contains(" image, ") => Mdi::Image,
                    about if about.starts_with("video, ") => Mdi::Movie,
                    _ => Mdi::FileDocument,
                };
                div()
                    .id(SharedString::from(format!("mention-{ix}-{n}")))
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .max_w(px(360.))
                    .px(px(8.))
                    .py(px(2.))
                    .rounded(px(5.))
                    .border_1()
                    .border_color(p.border)
                    .text_size(px(12.5))
                    .text_color(p.text_2)
                    .child(icon(look, 14.).flex_none())
                    .child(div().flex_none().max_w(px(200.)).truncate().child(name))
                    .child(div().min_w_0().truncate().text_color(p.muted).child(about.clone()))
                    .tooltip(move |window, cx| gpui_kit::component::tooltip::Tooltip::new(tip.clone()).build(window, cx))
            }),
        ));
    }
    // Not a line like the others: it says that the model never got the message.
    let held = m.blocked.as_ref().map(|why| {
        let why = if why.is_empty() { String::new() } else { format!(": {why}") };
        HookNote { text: format!("A hook held this message back, so the model never got it{why}"), bad: true }
    });
    if held.is_some() || !m.hooks.is_empty() {
        let notes = hook_notes(rows, ix, &format!("{}:{ix}", rows.chat_id), held.iter().chain(&m.hooks));
        body = body.child(div().flex().flex_col().items_end().mt(px(6.)).max_w(relative(0.85)).children(notes));
    }
    let last = ix + 1 == rows.messages.len();
    let mut actions = div().flex().items_center().gap(px(2.)).h(px(30.)).mt(px(2.)).opacity(0.).group_hover(group, |s| s.opacity(1.));
    actions = actions.child(copy_btn(format!("copy-{ix}"), m.text.clone(), &p));
    if rows.last_user == Some(ix) && !rows.busy {
        let (view, text) = (rows.view.clone(), m.text.clone());
        actions = actions.child(icon_btn(SharedString::from(format!("edit-{ix}")), Mdi::Pencil, 16., "Edit", &p).on_click(
            move |_, window, cx| {
                _ = view.update(cx, |this, cx| this.start_edit(ix, &text, window, cx));
            },
        ));
    }
    if last && !rows.busy {
        // A question left unanswered by a delete gets its reply here.
        actions = actions.child(regenerate_btn(rows, ix));
    }
    if !rows.busy {
        actions = actions.child(delete_btn(rows, ix));
    }
    body.child(actions).into_any_element()
}

fn edit_box(rows: &Rows) -> impl IntoElement {
    let p = rows.p;
    let (cancel_view, send_view) = (rows.view.clone(), rows.view.clone());
    div()
        .w(relative(0.85))
        .border_1()
        .border_color(p.border_strong)
        .rounded(px(7.))
        .bg(p.panel)
        // The textarea brings its own padding.
        .child(Textarea::new(&rows.edit_input).appearance(false).text_base())
        .child(
            div()
                .flex()
                .justify_end()
                .gap(px(6.))
                .px(px(8.))
                .pb(px(8.))
                .child(Button::new("edit-cancel").small().label("Cancel").on_click(move |_, _, cx| {
                    _ = cancel_view.update(cx, |this, cx| this.cancel_edit(cx));
                }))
                .child(Button::new("edit-send").small().primary().label("Send").on_click(move |_, window, cx| {
                    _ = send_view.update(cx, |this, cx| this.send_edit(window, cx));
                })),
        )
}

fn assistant(rows: &Rows, ix: usize, m: &Rc<MessageView>, cx: &mut App) -> AnyElement {
    let p = rows.p;
    let key = format!("{}:{ix}", rows.chat_id);
    let group = SharedString::from(format!("msg-{ix}"));
    let mut body = div().w_full().flex().flex_col().group(group.clone());

    if !m.reasoning.is_empty() {
        let open = rows.open.contains(&key);
        let label = if m.thinking {
            "Thinking…".to_string()
        } else if let Some(ms) = m.stats.as_ref().and_then(|s| s.thinking_ms) {
            format!("Thought for {}s", (ms as f64 / 1000.0).round().max(1.0))
        } else {
            "Thoughts".to_string()
        };
        let label = if m.short_reasoning.is_some() { format!("{label} · shortened") } else { label };
        let (view, toggle_key) = (rows.view.clone(), key.clone());
        body = body.child(
            div().flex().mb(px(if open { 0. } else { 12. })).child(
                section_head(format!("reasoning-{ix}"), Mdi::Lightbulb, &p)
                    .cursor_pointer()
                    .child(div().when(m.thinking, |d| d.text_color(p.text_2)).child(label))
                    .child(caret(open))
                    .on_click(move |_, _, cx| {
                        _ = view.update(cx, |this, cx| this.toggle_open(toggle_key.clone(), ix, cx));
                    }),
            ),
        );
        if open {
            let short = m.short_reasoning.as_ref().map(|short| {
                let size = |text: &str| format_tokens(estimate_tokens(text));
                div()
                    .mb(px(10.))
                    .pb(px(6.))
                    .border_b_1()
                    .border_color(p.border)
                    .child(div().mb(px(4.)).text_size(px(12.)).text_color(p.text_2).child(format!(
                        "Short version for the model, about {} tokens instead of {}",
                        size(short),
                        size(&m.reasoning)
                    )))
                    .child(markdown(rows, ix, "short", short, cx))
            });
            body = body.child(
                div()
                    .ml(px(13.))
                    .mt(px(6.))
                    .mb(px(12.))
                    .pl(px(16.))
                    .py(px(2.))
                    .border_l_2()
                    .border_color(p.border)
                    .text_color(p.muted)
                    .text_size(px(13.5))
                    .children(short)
                    .child(markdown(rows, ix, "reasoning", &m.reasoning, cx)),
            );
        }
    }

    if !m.text.trim().is_empty() {
        body = body.child(markdown(rows, ix, "text", &m.text, cx));
    } else if m.streaming && !m.thinking && m.drafting.is_empty() {
        body = body.child(typing(&p));
    }
    if !m.drafting.is_empty() {
        body = body.child(drafting(rows, ix, m));
    }

    if let Some(error) = &m.error {
        body = body.child(
            div()
                .flex()
                .items_start()
                .gap(px(8.))
                .mt(px(10.))
                .px(px(12.))
                .py(px(10.))
                .rounded(px(5.))
                .text_color(p.danger)
                .bg(p.soft)
                .border_1()
                .border_color(p.border)
                .text_size(px(13.))
                .child(icon(Mdi::Alert, 17.).flex_none())
                .child(div().flex_1().min_w_0().child(SelectableText::new(
                    SharedString::from(format!("{}/{ix}/error", rows.chat_id)),
                    error.clone(),
                ))),
        );
    }

    if !m.tools.is_empty() {
        body = body.child(tools(rows, ix, m, &key, cx));
    }
    let go_on = m.go_on.as_ref().map(|why| HookNote { text: format!("Stop hook sent the model back to work: {why}"), bad: false });
    if go_on.is_some() || !m.hooks.is_empty() {
        body = body.child(div().mt(px(8.)).children(hook_notes(rows, ix, &key, m.hooks.iter().chain(&go_on))));
    }
    if m.stopped {
        body = body.child(div().mt(px(8.)).text_size(px(12.5)).text_color(p.muted).child("Stopped."));
    }

    if !m.streaming && let Some(changed) = changes::of_reply(&rows.messages, ix, rows.busy) {
        body = body.child(changes::card(ix, changed, rows.busy, &rows.view, &p));
    }

    // A message that called tools, or that a hook answered, is a step of the reply; the actions go
    // under its end.
    if !m.streaming && (m.tools.is_empty() && m.go_on.is_none() || m.stopped || m.error.is_some()) {
        let last = ix + 1 == rows.messages.len();
        let mut actions = div().flex().items_center().gap(px(2.)).h(px(30.)).mt(px(12.));
        if last && !rows.busy && (m.stopped || m.error.is_some()) {
            let view = rows.view.clone();
            actions = actions.child(
                Button::new("continue")
                    .small()
                    .icon(Icon::new(Mdi::Play))
                    .label("Continue")
                    .tooltip("Go on from here, keeping the steps done so far")
                    .mr(px(6.))
                    .on_click(move |_, _, cx| {
                        _ = view.update(cx, |this, _| this.continue_turn());
                    }),
            );
        }
        actions = actions.child(copy_btn(format!("copy-{ix}"), m.text.clone(), &p));
        if last && !rows.busy {
            actions = actions.child(regenerate_btn(rows, ix));
        }
        if !rows.busy {
            actions = actions.child(delete_btn(rows, ix));
        }
        let (muted, faint) = (p.muted, p.faint);
        actions = actions.child(
            div()
                .ml(px(8.))
                .text_size(px(12.))
                .text_color(faint)
                .group_hover(group, move |s| s.text_color(muted))
                .min_w_0()
                .truncate()
                .child(stats_text(m.stats.as_ref())),
        );
        body = body.child(actions);
    }
    body.into_any_element()
}

/// The head of a collapsible section: an icon, then the caller's text and `caret`.
fn section_head(id: String, name: Mdi, p: &Palette) -> Stateful<Div> {
    let (hover, text_2) = (p.hover, p.text_2);
    div()
        .id(SharedString::from(id))
        .flex()
        .items_center()
        .gap(px(6.))
        .h(px(28.))
        .pl(px(6.))
        .pr(px(8.))
        .rounded(px(4.))
        .text_size(px(13.))
        .text_color(p.muted)
        .hover(move |s| s.bg(hover).text_color(text_2))
        .child(icon(name, 16.))
}

fn caret(open: bool) -> Icon {
    icon(if open { Mdi::ChevronDown } else { Mdi::ChevronRight }, 15.).flex_none()
}

/// The room above a message's tool chips: more under text, which they would stick to otherwise.
fn chips_top(m: &MessageView) -> f32 {
    if m.text.trim().is_empty() && m.error.is_none() { 2. } else { 10. }
}

fn tools(rows: &Rows, ix: usize, m: &MessageView, key: &str, cx: &mut App) -> impl IntoElement {
    let p = rows.p;
    let mut list = div().flex().flex_col().gap(px(2.)).mt(px(chips_top(m))).mb(px(if m.stopped { 10. } else { 4. }));
    for (i, call) in m.tools.iter().enumerate() {
        if call.name == agent::NAME {
            // Those called in a row run together, and are counted together.
            let first = i == 0 || m.tools[i - 1].name != agent::NAME;
            let group: Vec<&ToolView> = m.tools[i..].iter().take_while(|c| c.name == agent::NAME).collect();
            if first && group.len() > 1 {
                let done = group.iter().filter(|c| c.result.is_some()).count();
                list = list.child(
                    div()
                        .pl(px(6.))
                        .pt(px(4.))
                        .text_size(px(12.5))
                        .text_color(p.muted)
                        .child(format!("Sub-agents · {done} of {} done", group.len())),
                );
            }
            list = list.child(sub_agent(rows, ix, i, m, call, format!("{key}:tool{i}"), cx));
            continue;
        }
        let change = call.changes.first();
        let (look, doing, done) = tool_look(&call.name);
        // An MCP tool keeps its plug: it is what tells whose it is.
        let look = match call.images.first().filter(|_| mcp::shown(&call.name).is_none()) {
            Some(first) => if is_frame(first) { Mdi::Movie } else { Mdi::Image },
            None => look,
        };
        let tool_key = format!("{key}:tool{i}");
        let open = rows.open.contains(&tool_key);
        let pending = call.result.is_none() && rows.busy && !m.stopped;
        let refused = call.verdict.as_ref().is_some_and(|v| !v.allowed);
        let verb = match (&call.result, pending, call.stage) {
            (_, true, Some(Stage::Reviewing)) => "Reviewing".to_string(),
            (_, true, Some(Stage::Waiting)) => "Waiting for approval".to_string(),
            (_, true, None) => doing.to_string(),
            (Some(_), _, _) if refused => format!("{done} (refused)"),
            (Some(_), _, _) if call.error => format!("{done} (failed)"),
            (Some(_), _, _) => done.to_string(),
            (None, _, _) => format!("{done} (not run)"),
        };
        let color = match call.stage {
            Some(Stage::Waiting) if pending => p.warn,
            _ if call.error || refused => p.danger,
            _ => p.text_2,
        };
        // What there is to open: the result, or a running command's output so far.
        let body = call.result.as_ref().or(call.live.as_ref());
        let (view, toggle_key) = (rows.view.clone(), tool_key);
        let head = section_head(format!("tool-{ix}-{i}"), look, &p)
            .max_w_full()
            .map(|d| {
                let verb = div().flex_none().text_color(color).child(verb);
                if pending {
                    d.child(pulse(verb, SharedString::from(format!("tool-pulse-{ix}-{i}")), 0.))
                } else {
                    d.child(verb)
                }
            })
            .child(div().min_w_0().max_w(px(560.)).truncate().child(one_line(&call.label)))
            .when_some(change, |d, change| {
                d.child(changes::counts(change.added, change.removed, &p))
                    .when(change.undone, |d| d.child(div().flex_none().text_color(p.muted).child("undone")))
            })
            .when(body.is_some(), |d| {
                d.cursor_pointer().child(caret(open)).on_click(move |_, _, cx| {
                    _ = view.update(cx, |this, cx| this.toggle_open(toggle_key.clone(), ix, cx));
                })
            });
        list = list.child(div().flex().child(head));
        if let Some(verdict) = &call.verdict {
            list = list.child(verdict_line(verdict, &p));
        }
        list = list.child(div().ml(px(28.)).children(hook_notes(rows, ix, &format!("{key}:tool{i}"), call.hooks.iter())));
        if open && let Some(result) = body {
            // What a write came to is its diff; its result only says that it went through.
            let content = match change {
                Some(change) => composer::diff_lines(&change.diff, &p).into_any_element(),
                None => SelectableText::new(SharedString::from(format!("{}/{ix}/tool{i}", rows.chat_id)), result.clone())
                    .into_any_element(),
            };
            list = list.child(
                div()
                    .id(SharedString::from(format!("tool-body-{ix}-{i}")))
                    .ml(px(13.))
                    .mt(px(4.))
                    .mb(px(6.))
                    .px(px(12.))
                    .py(px(8.))
                    .max_h(px(320.))
                    .overflow_y_scroll()
                    .border_l_2()
                    .border_color(p.border)
                    .text_color(p.muted)
                    .text_size(px(12.))
                    .font_family(super::palette::mono())
                    .child(content)
                    .children(videos_and_images(&call.images).map(|shown| {
                        if is_frame(&shown[0]) {
                            return film_strip(shown);
                        }
                        // In a row of its own, or it would be stretched to the column's width.
                        let picture = img(shown[0].clone()).h(px(240.)).max_w_full().object_fit(ObjectFit::Contain);
                        div().flex().mt(px(8.)).child(picture.rounded(px(5.)))
                    })),
            );
        }
    }
    list
}

fn file_name(path: &Path) -> &str {
    path.file_name().and_then(|n| n.to_str()).unwrap_or_default()
}

fn is_frame(path: &Path) -> bool {
    frame_time(file_name(path)).is_some()
}

/// Each image by itself, and a video's frames together.
fn videos_and_images(paths: &[PathBuf]) -> impl Iterator<Item = &[PathBuf]> {
    paths.chunk_by(|a, b| same_video(file_name(a), file_name(b)))
}

fn frames(n: usize) -> String {
    format!("{n} frame{}", if n == 1 { "" } else { "s" })
}

/// A video as the model was shown it: some of its frames, spread evenly, each with its time.
fn film_strip(paths: &[PathBuf]) -> Div {
    let n = paths.len().min(STRIP);
    let some = (0..n).map(|i| &paths[i * paths.len() / n]).map(|path| {
        let at = frame_time(file_name(path)).unwrap_or_default() as f64 / 1000.;
        let picture = img(path.clone()).h(px(84.)).flex_shrink_0().object_fit(ObjectFit::Contain).rounded(px(3.));
        div().flex().flex_col().flex_shrink_0().child(div().flex().child(picture)).child(format!("{at:.1}s"))
    });
    let strip = div().flex().flex_wrap().gap(px(8.)).children(some);
    let left_out = (n < paths.len()).then(|| div().mt(px(6.)).child(format!("{n} of the {} it was shown", frames(paths.len()))));
    div().mt(px(8.)).child(strip).children(left_out)
}

/// A sub-agent's row: what it is about, what it is doing or what came of it. It opens on its
/// steps and its report.
fn sub_agent(rows: &Rows, ix: usize, i: usize, m: &MessageView, call: &ToolView, key: String, cx: &mut App) -> Div {
    let p = rows.p;
    let open = rows.open.contains(&key);
    let pending = call.result.is_none() && rows.busy && !m.stopped;
    let refused = call.verdict.as_ref().is_some_and(|v| !v.allowed);
    let steps = call.agent.as_ref().map(|a| a.steps.as_slice()).unwrap_or_default();
    let count = format!("{} step{}", steps.len(), if steps.len() == 1 { "" } else { "s" });
    let step = steps.last().filter(|s| !s.done).map(|s| format!("{} {}", tool_look(&s.tool).1, one_line(&s.label)));
    let state = match (pending, call.stage) {
        // A call of its own can be what waits, so that is named too.
        (true, Some(stage)) => {
            let doing = if stage == Stage::Waiting { "Waiting for approval" } else { "Reviewing" };
            step.map_or(doing.to_string(), |s| format!("{doing} · {s}"))
        }
        (true, None) if call.agent.is_none() => "Waiting to start".into(),
        (true, None) => step.unwrap_or_else(|| "Thinking…".into()),
        _ if refused => "Refused".into(),
        _ if call.result.is_none() && call.agent.is_none() => "Not run".into(),
        _ if call.result.is_none() => format!("Stopped after {count}"),
        _ => {
            let took = call.agent.as_ref().and_then(|a| a.took_ms).map(|ms| format!(" · {}", duration_text(ms)));
            let how = if call.error { "Failed · " } else { "" };
            format!("{how}{count}{}", took.unwrap_or_default())
        }
    };
    let waits = pending && call.stage == Some(Stage::Waiting);
    let color = if waits { p.warn } else if call.error || refused { p.danger } else { p.muted };
    let mut files: Vec<&str> = call.changes.iter().map(|c| c.path.as_str()).collect();
    files.sort_unstable();
    files.dedup();
    let (added, removed) = call.changes.iter().fold((0, 0), |(a, r), c| (a + c.added, r + c.removed));
    let has_body = !steps.is_empty() || call.result.is_some();
    let notes = hook_notes(rows, ix, &key, call.hooks.iter());
    let (view, toggle_key) = (rows.view.clone(), key);
    let head = section_head(format!("tool-{ix}-{i}"), Mdi::Robot, &p)
        .max_w_full()
        .map(|d| {
            let title = div().flex_none().max_w(px(280.)).truncate().text_color(p.text_2).child(one_line(&call.label));
            if pending && call.agent.is_some() {
                d.child(pulse(title, SharedString::from(format!("agent-pulse-{ix}-{i}")), 0.))
            } else {
                d.child(title)
            }
        })
        .child(div().min_w_0().max_w(px(400.)).truncate().text_color(color).child(state))
        .when(!files.is_empty(), |d| {
            let undone = call.changes.iter().all(|c| c.undone);
            d.child(div().flex_none().child(format!("{} file{}", files.len(), if files.len() == 1 { "" } else { "s" })))
                .child(changes::counts(added, removed, &p))
                .when(undone, |d| d.child(div().flex_none().text_color(p.muted).child("undone")))
        })
        .when(has_body, |d| {
            d.cursor_pointer().child(caret(open)).on_click(move |_, _, cx| {
                _ = view.update(cx, |this, cx| this.toggle_open(toggle_key.clone(), ix, cx));
            })
        });
    let mut card = div().flex().flex_col().child(div().flex().child(head));
    if let Some(verdict) = &call.verdict {
        card = card.child(verdict_line(verdict, &p));
    }
    card = card.child(div().ml(px(28.)).children(notes));
    if !open || !has_body {
        return card;
    }
    let mut list = div().flex().flex_col().gap(px(2.)).text_size(px(12.5)).text_color(p.muted);
    for step in steps {
        let (look, doing, done) = tool_look(&step.tool);
        let refused = step.verdict.as_ref().filter(|v| !v.allowed);
        let verb = match step.done {
            false => doing.to_string(),
            true if refused.is_some() => format!("{done} (refused)"),
            true if step.error => format!("{done} (failed)"),
            true => done.to_string(),
        };
        list = list
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(icon(look, 14.).flex_none())
                    .child(div().flex_none().when(step.error, |d| d.text_color(p.danger)).child(verb))
                    .child(div().min_w_0().truncate().child(one_line(&step.label))),
            )
            .children(refused.map(|v| verdict_line(v, &p)));
    }
    if let Some(result) = &call.result {
        list = list.child(
            div()
                .when(!steps.is_empty(), |d| d.mt(px(8.)).pt(px(8.)).border_t_1().border_color(p.border))
                .text_size(px(13.5))
                .text_color(p.text_2)
                .child(markdown(rows, ix, &format!("agent{i}"), result, cx)),
        );
    }
    card.child(
        div()
            .id(SharedString::from(format!("tool-body-{ix}-{i}")))
            .ml(px(13.))
            .mt(px(4.))
            .mb(px(6.))
            .px(px(12.))
            .py(px(8.))
            .max_h(px(420.))
            .overflow_y_scroll()
            .border_l_2()
            .border_color(p.border)
            .child(list),
    )
}

/// A label on one line: a command can have several, and the row has room for one. `truncate`
/// does not see to it: GPUI cuts nothing when each line fits the width, and a script of short
/// lines was drawn whole, over the rows around it.
pub fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Who let a call run or refused it, and why, under its card.
fn verdict_line(verdict: &Verdict, p: &Palette) -> impl IntoElement {
    let who = match (verdict.by, verdict.allowed) {
        (Judge::User, true) if verdict.reason.is_empty() => "Allowed by you".to_string(),
        // An "Allow all" keeps what it covered as its reason.
        (Judge::User, true) => format!("Allowed by you · {}", verdict.reason.trim_start_matches("Allow ")),
        (Judge::User, false) if verdict.reason.is_empty() => "Rejected by you".to_string(),
        (Judge::User, false) => format!("Rejected by you: {}", verdict.reason),
        (Judge::Reviewer, true) => format!("Allowed by the reviewer: {}", verdict.reason),
        (Judge::Reviewer, false) => format!("Refused by the reviewer: {}", verdict.reason),
        (Judge::Rule, _) => verdict.reason.clone(),
        (Judge::Hook, allowed) => {
            let done = if allowed { "Allowed by a hook" } else { "Refused by a hook" };
            if verdict.reason.is_empty() { done.to_string() } else { format!("{done}: {}", verdict.reason) }
        }
    };
    let (look, color) = if verdict.allowed { (Mdi::ShieldCheck, p.muted) } else { (Mdi::ShieldOff, p.danger) };
    div()
        .flex()
        .items_start()
        .gap(px(6.))
        .ml(px(28.))
        .mb(px(4.))
        .text_size(px(12.))
        .text_color(color)
        .child(icon(look, 14.).flex_none().mt(px(1.)))
        .child(div().min_w_0().max_w(px(620.)).child(who))
}

/// Lines of a long hook note shown until it is opened: a hook can say pages.
const NOTE_LINES: usize = 3;

/// What hooks said about a message or a call, a line each; a click shows a long one whole.
fn hook_notes<'a>(rows: &Rows, ix: usize, key: &str, notes: impl Iterator<Item = &'a HookNote>) -> Vec<Stateful<Div>> {
    let p = rows.p;
    let line = |(i, note): (usize, &HookNote)| {
        let key = format!("{key}:hook{i}");
        let open = rows.open.contains(&key);
        let long = note.text.lines().count() > NOTE_LINES || note.text.chars().count() > 90 * NOTE_LINES;
        let view = rows.view.clone();
        div()
            .id(SharedString::from(key.clone()))
            .flex()
            .items_start()
            .gap(px(6.))
            .mb(px(4.))
            .text_size(px(12.))
            .text_color(if note.bad { p.danger } else { p.muted })
            .child(icon(Mdi::Hook, 14.).flex_none().mt(px(1.)))
            .child(div().min_w_0().max_w(px(620.)).when(!open, |d| d.line_clamp(NOTE_LINES).text_ellipsis()).child(note.text.clone()))
            .when(long, |d| {
                d.cursor_pointer().child(caret(open)).on_click(move |_, _, cx| {
                    _ = view.update(cx, |this, cx| this.toggle_open(key.clone(), ix, cx));
                })
            })
    };
    notes.enumerate().map(line).collect()
}

/// A tool's icon and its verbs while running and once done.
fn tool_look(name: &str) -> (Mdi, Cow<'static, str>, Cow<'static, str>) {
    // Nobody but the server knows its verbs.
    if let Some(tool) = mcp::shown(name) {
        return (Mdi::Plug, tool.clone().into(), tool.into());
    }
    let (look, doing, done) = match name {
        "run_command" => (Mdi::Console, "Running", "Ran"),
        "run_background" => (Mdi::Console, "Starting", "Started"),
        "background_output" => (Mdi::Console, "Reading the output of", "Read the output of"),
        "background_stop" => (Mdi::Stop, "Stopping", "Stopped"),
        "web_search" => (Mdi::Magnify, "Searching", "Searched"),
        "web_get" => (Mdi::FileDocument, "Reading", "Read"),
        "web_fetch" => (Mdi::TextBoxSearch, "Extracting from", "Extracted from"),
        "list_dir" => (Mdi::Folder, "Listing", "Listed"),
        "glob" => (Mdi::FolderSearch, "Finding files", "Found files"),
        "grep" => (Mdi::FileSearch, "Searching for", "Searched for"),
        "read_file" => (Mdi::FileDocument, "Reading", "Read"),
        page::NAME => (Mdi::Eye, "Looking at", "Looked at"),
        "write_file" => (Mdi::FilePlus, "Writing", "Wrote"),
        "edit_file" => (Mdi::Pencil, "Editing", "Edited"),
        "append_to_file" => (Mdi::TextBoxPlus, "Adding to", "Added to"),
        "todo_write" => (Mdi::ListChecks, "Updating the task list", "Updated the task list"),
        "ask_user" => (Mdi::Help, "Asking", "Asked"),
        skills::NAME => (Mdi::School, "Reading the skill", "Read the skill"),
        agent::NAME => (Mdi::Robot, "Starting", "Started"),
        other => return (Mdi::Web, other.to_string().into(), other.to_string().into()),
    };
    (look, doing.into(), done.into())
}

/// The tool calls the model is still writing out: a pulsing chip each, with what the call is
/// about once known and how much of it has come, so a long one (a whole file) visibly moves.
fn drafting(rows: &Rows, ix: usize, m: &MessageView) -> impl IntoElement {
    let p = rows.p;
    let mut list = div().flex().flex_col().gap(px(2.)).mt(px(chips_top(m))).mb(px(4.));
    for (i, draft) in m.drafting.iter().enumerate() {
        let look = if draft.name.is_empty() { Mdi::Creation } else { tool_look(&draft.name).0 };
        let verb = div().flex_none().text_color(p.text_2).child("Generating tool call…");
        let head = section_head(format!("draft-{ix}-{i}"), look, &p)
            .max_w_full()
            .child(pulse(verb, SharedString::from(format!("draft-pulse-{ix}-{i}")), 0.))
            .when_some(draft.label.clone(), |d, label| d.child(div().min_w_0().max_w(px(480.)).truncate().child(one_line(&label))))
            .when(draft.bytes > 0, |d| {
                d.child(div().flex_none().text_color(p.faint).whitespace_nowrap().child(size_text(draft.bytes)))
            });
        list = list.child(div().flex().child(head));
    }
    list
}

/// 900 → "900 B", 12700 → "12.4 KB".
fn size_text(bytes: usize) -> String {
    match bytes {
        n if n < 1024 => format!("{n} B"),
        n if n < 1024 * 1024 => format!("{:.1} KB", n as f64 / 1024.0),
        n => format!("{:.1} MB", n as f64 / (1024.0 * 1024.0)),
    }
}

fn typing(p: &Palette) -> impl IntoElement {
    div()
        .flex()
        .gap(px(4.))
        .py(px(8.))
        .children((0..3).map(|i| {
            pulse(div().size(px(6.)).rounded_full().bg(p.faint), ("typing", i as usize), 0.2 * i as f32)
        }))
}

fn copy_btn(id: String, text: String, p: &Palette) -> Stateful<Div> {
    icon_btn(SharedString::from(id), Mdi::Copy, 16., "Copy", p).on_click(move |_, window, cx| HaicoView::copy(&text, window, cx))
}

fn regenerate_btn(rows: &Rows, ix: usize) -> Stateful<Div> {
    let view = rows.view.clone();
    icon_btn(SharedString::from(format!("regen-{ix}")), Mdi::Refresh, 16., "Regenerate", &rows.p).on_click(move |_, _, cx| {
        _ = view.update(cx, |this, _| this.regenerate());
    })
}

fn delete_btn(rows: &Rows, ix: usize) -> Stateful<Div> {
    let view = rows.view.clone();
    icon_btn(SharedString::from(format!("delete-{ix}")), Mdi::Trash, 16., "Delete", &rows.p).on_click(move |_, _, cx| {
        _ = view.update(cx, |this, _| this.delete_message(ix));
    })
}

/// A reply's markdown, with the untrusted parts defused (see the module doc).
/// A text of row `ix`, which `name` tells from the row's others.
fn markdown(rows: &Rows, ix: usize, name: &str, text: &str, cx: &mut App) -> TextView {
    TextView::new(&rows.texts.state(ix, name, &crate::markdown::latex_delimiters(text), &rows.view, cx))
        .markdown_extensions(
            MarkdownExtensions::default().raw_html(false).plugin(math::InlineMath).plugin(math::BlockMath),
        )
        .link(|link, _| safe_link(&link.url).then(|| link.clone()))
        .image_source(|_| ImageSource::Resource(Resource::Embedded(SharedString::default())))
        .code_block_actions(|block, _, _| {
            let code = block.code();
            Button::new("code-copy").ghost().xsmall().icon(Icon::new(Mdi::Copy)).tooltip("Copy code").on_click(
                move |_, window, cx| HaicoView::copy(&code, window, cx),
            )
        })
        .selectable(true)
}

fn safe_link(url: &str) -> bool {
    let url = url.trim_start().to_ascii_lowercase();
    ["http://", "https://", "mailto:"].iter().any(|scheme| url.starts_with(scheme))
}

fn stats_text(stats: Option<&Stats>) -> String {
    let Some(s) = stats else { return String::new() };
    let mut parts = Vec::new();
    if !s.model.is_empty() {
        parts.push(s.model.clone());
    }
    if let Some(n) = s.completion_tokens.filter(|n| *n > 0) {
        parts.push(format!("{n} tokens"));
    }
    if let Some(tps) = s.tokens_per_sec {
        parts.push(format!("{tps:.1} tok/s"));
    }
    if let Some(ms) = s.ttft_ms.filter(|ms| *ms > 0) {
        parts.push(format!("{:.2}s to first token", ms as f64 / 1000.0));
    }
    if s.duration_ms > 0 {
        parts.push(format!("{} total", duration_text(s.duration_ms)));
    }
    parts.join(" · ")
}
