//! What the model changed in the project: the card under a reply that changed files, the panel
//! with the whole chat's changes, and the questions about undoing them.

use super::{HaicoView, Mdi, Palette, icon, icon_btn, palette, sidebar};
use crate::changes::{FileChange, Undo};
use crate::controller::{MessageView, Then, UiCmd};
use gpui_kit::component::{
    Icon, Sizable as _, WindowExt as _,
    button::{Button, ButtonVariants as _},
    h_flex,
    scroll::ScrollableElement as _,
};
use gpui_kit::{prelude::FluentBuilder as _, *};
use std::collections::HashSet;
use std::ops::Range;
use std::rc::Rc;

/// Files the card under a reply names; the panel shows them all.
const CARD_FILES: usize = 8;
/// Every row of the panel, a file's name or a line of its diff: the list needs them alike.
const ROW: Pixels = px(22.);
const TEXT: Pixels = px(12.);
/// Left of a line's text: its number, and its sign.
const NUMBER: f32 = 44.;
const SIGN: f32 = 22.;
/// Right of a line's text, where the scrollbar is.
const TEXT_END: f32 = 14.;
/// The part of the window's width the panel takes until the user resizes it.
const SHARE: f32 = 0.40;
/// The narrowest the panel is dragged: its header's buttons need this much, Close among them.
const PANEL_MIN: f32 = 380.;
/// The narrowest the conversation gets beside the panel.
const CHAT_MIN: f32 = 480.;
/// The strip at the panel's left edge that resizes it.
const HANDLE: f32 = 6.;

/// The open chat's changed files, laid out as the panel's rows.
#[derive(Default)]
pub struct Panel {
    pub open: bool,
    /// The part of the window's width the user gave the panel.
    pub share: Option<f32>,
    pub files: Rc<Vec<FileChange>>,
    /// Files folded to just their name.
    folded: HashSet<String>,
    rows: Rc<Vec<Row>>,
    /// The rows as the list has them: a line too long for the panel takes several.
    shown: Rc<Vec<Shown>>,
    /// The width of text `shown` was made for; None once `rows` has changed.
    wrapped: Option<Pixels>,
    /// The newest list so far (`Event::Changes`).
    pub rev: u64,
}

enum Row {
    /// The file at this index.
    File(usize),
    /// Lines left out between two parts of a diff.
    Gap,
    Line { sign: char, number: usize, text: String },
}

/// One row of the list.
#[derive(Clone, Debug, PartialEq)]
struct Shown {
    /// The `Row` it is of.
    row: usize,
    /// The part of the line's text it shows.
    part: Range<usize>,
    /// Spaces before that part, which keep a wrapped line under its own indent.
    indent: usize,
}

impl Panel {
    pub fn set(&mut self, files: Vec<FileChange>) {
        self.files = Rc::new(files);
        self.lay_out();
    }

    fn fold(&mut self, path: &str) {
        if !self.folded.remove(path) {
            self.folded.insert(path.to_string());
        }
        self.lay_out();
    }

    pub fn totals(&self) -> (usize, usize) {
        self.files.iter().fold((0, 0), |(a, r), f| (a + f.added, r + f.removed))
    }

    fn lay_out(&mut self) {
        let mut rows = Vec::new();
        for (i, file) in self.files.iter().enumerate() {
            rows.push(Row::File(i));
            if !self.folded.contains(&file.path) {
                rows.extend(diff_rows(&file.diff));
            }
        }
        self.rows = Rc::new(rows);
        self.wrapped = None;
    }

    /// Wraps the lines to this width of text, unless they already are.
    fn wrap(&mut self, width: Pixels, scroll: &UniformListScrollHandle, cx: &App) {
        if self.wrapped == Some(width) {
            return;
        }
        let system = cx.text_system();
        let mono = font(palette::mono());
        let advance = system.em_advance(system.resolve_font(&mono), TEXT).unwrap_or(TEXT);
        let mut wrapper = system.line_wrapper(mono, TEXT);
        let shown = wrap_rows(&self.rows, |text| {
            // Most lines fit, and dragging the panel's edge comes here for all of them every frame.
            if text.is_ascii() && advance * text.len() as f32 <= width {
                return Vec::new();
            }
            // Under a deep indent a narrow panel would have room for a letter or two per row.
            let indent = text.len() - text.trim_start_matches(' ').len();
            let adjust = if advance * indent as f32 > width / 2. {
                IndentAdjustment::NoIndent
            } else {
                IndentAdjustment::SameIndent
            };
            let fragments = [LineFragment::text(text)];
            wrapper.wrap_line(&fragments, width, adjust).map(|b| (b.ix, b.next_indent as usize)).collect()
        });
        // What is at the top stays there while the panel is resized, however many rows the lines above it take now.
        if self.wrapped.is_some() && !self.shown.is_empty() {
            let state = scroll.0.borrow();
            let height = state.last_item_size.map_or(ROW, |s| s.contents.height / self.shown.len() as f32);
            let offset = state.base_handle.offset();
            let top = (-offset.y / height).max(0.);
            if let Some(old) = self.shown.get(top as usize) {
                let y = -height * (find(&shown, old) as f32 + top.fract());
                state.base_handle.set_offset(point(offset.x, y));
            }
        }
        self.shown = Rc::new(shown);
        self.wrapped = Some(width);
    }
}

/// The rows of the list, with each line broken where `breaks` says: at which byte, and how many
/// spaces go before what follows.
fn wrap_rows(rows: &[Row], mut breaks: impl FnMut(&str) -> Vec<(usize, usize)>) -> Vec<Shown> {
    let mut shown = Vec::with_capacity(rows.len());
    for (row, r) in rows.iter().enumerate() {
        let text = if let Row::Line { text, .. } = r { text.as_str() } else { "" };
        let (mut start, mut indent) = (0, 0);
        for (end, next) in breaks(text) {
            shown.push(Shown { row, part: start..end, indent });
            (start, indent) = (end, next);
        }
        shown.push(Shown { row, part: start..text.len(), indent });
    }
    shown
}

/// Where the text that `old` begins with is, now that the lines are wrapped anew.
fn find(shown: &[Shown], old: &Shown) -> usize {
    shown.partition_point(|s| (s.row, s.part.start) <= (old.row, old.part.start)).saturating_sub(1)
}

/// A unified diff's lines, numbered as in the file they are in: the new one, or for a removed
/// line the old one.
fn diff_rows(diff: &str) -> Vec<Row> {
    let mut rows = Vec::new();
    let (mut old, mut new) = (0, 0);
    // The first two lines name the files.
    for line in diff.lines().skip(2) {
        if let Some(hunk) = line.strip_prefix("@@ -") {
            let start = |s: &str| s.split([',', ' ']).next().and_then(|n| n.parse::<usize>().ok()).unwrap_or(1);
            old = start(hunk);
            new = hunk.split_once(" +").map(|(_, s)| start(s)).unwrap_or(1);
            if !rows.is_empty() || new > 1 {
                rows.push(Row::Gap);
            }
            continue;
        }
        let sign = line.chars().next().unwrap_or(' ');
        // "\ No newline at end of file" is about the line before it.
        if sign == '\\' {
            continue;
        }
        let number = if sign == '-' { old } else { new };
        old += usize::from(sign != '+');
        new += usize::from(sign != '-');
        // Tabs draw as nothing wide enough to see.
        rows.push(Row::Line { sign, number, text: line.get(1..).unwrap_or_default().replace('\t', "    ") });
    }
    rows
}

/// "+12 −2", in the colors of a diff.
pub fn counts(added: usize, removed: usize, p: &Palette) -> Div {
    div()
        .flex()
        .flex_none()
        .gap(px(5.))
        .text_size(px(12.))
        .when(added > 0 || removed == 0, |d| d.child(div().text_color(p.plus).child(format!("+{added}"))))
        .when(removed > 0, |d| d.child(div().text_color(p.danger).child(format!("−{removed}"))))
}

/// The files a reply changed, under its end.
pub struct Changed {
    /// Where the reply starts: undoing goes back to before this message.
    pub from: usize,
    files: Vec<(String, usize, usize)>,
    undone: bool,
    /// Replies after this one changed files too, and undoing this one undoes them.
    later: bool,
}

/// What the reply ending at `ix` changed; None when nothing, or when it doesn't end there.
pub fn of_reply(messages: &[Rc<MessageView>], ix: usize, busy: bool) -> Option<Changed> {
    let user = |i: usize| messages.get(i).map(|m| m.role == crate::store::Role::User);
    // The last message of a running turn may still be followed by more of it.
    if !user(ix + 1).unwrap_or(!busy) {
        return None;
    }
    let from = (0..=ix).rev().find(|&i| user(i) == Some(true)).map_or(0, |i| i + 1);
    let changes = |range: Range<usize>| messages[range].iter().flat_map(|m| &m.tools).flat_map(|t| &t.changes);
    let mut files: Vec<(String, usize, usize)> = Vec::new();
    let mut undone = true;
    for change in changes(from..ix + 1) {
        undone &= change.undone;
        match files.iter_mut().find(|f| f.0 == change.path) {
            Some(file) => {
                file.1 += change.added;
                file.2 += change.removed;
            }
            None => files.push((change.path.clone(), change.added, change.removed)),
        }
    }
    let later = changes(ix + 1..messages.len()).any(|c| !c.undone);
    (!files.is_empty()).then_some(Changed { from, files, undone, later })
}

pub fn card(ix: usize, changed: Changed, busy: bool, view: &WeakEntity<HaicoView>, p: &Palette) -> impl IntoElement {
    let Changed { from, files, undone, later } = changed;
    let (added, removed) = files.iter().fold((0, 0), |(a, r), f| (a + f.1, r + f.2));
    let (review, undo) = (view.clone(), view.clone());
    let tip = if later {
        "Put the files back to how they were before this reply; what later replies changed goes too"
    } else {
        "Put the files back to how they were before this reply"
    };
    let title = format!("{} file{} changed", files.len(), if files.len() == 1 { "" } else { "s" });
    let more = files.len().saturating_sub(CARD_FILES);
    div()
        .mt(px(12.))
        .border_1()
        .border_color(p.border)
        .rounded(px(7.))
        .bg(p.soft)
        .px(px(12.))
        .py(px(8.))
        .flex()
        .flex_col()
        .gap(px(3.))
        .text_size(px(13.))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .child(div().font_weight(FontWeight::MEDIUM).child(title))
                .child(counts(added, removed, p))
                .child(div().flex_1())
                .when(undone, |d| d.child(div().text_color(p.muted).child("Undone")))
                .when(!undone, |d| {
                    d.child(Button::new(("review", ix)).ghost().xsmall().label("Review").on_click(move |_, _, cx| {
                        _ = review.update(cx, |this, cx| this.show_changes(true, cx));
                    }))
                })
                .when(!undone && !busy, |d| {
                    d.child(
                        Button::new(("undo", ix)).ghost().xsmall().icon(Icon::new(Mdi::Undo)).label("Undo").tooltip(tip).on_click(
                            move |_, _, cx| {
                                _ = undo.update(cx, |this, _| this.undo_from(from));
                            },
                        ),
                    )
                }),
        )
        .children(files.into_iter().take(CARD_FILES).map(|(path, added, removed)| {
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .text_color(p.text_2)
                .child(div().min_w_0().truncate().child(path))
                .child(counts(added, removed, p))
        }))
        .when(more > 0, |d| d.child(div().text_color(p.muted).child(format!("and {more} more, all under Review"))))
}

/// The panel's edge is being dragged.
struct Resizing;

/// How wide the panel is in a window this wide, when it is to take `share` of it.
fn width(share: f32, window: f32, sidebar: f32) -> f32 {
    let room = window - sidebar;
    // In a small window the two share what there is.
    let chat = if window >= 2. * CHAT_MIN { CHAT_MIN } else { room / 4. };
    let most = (room - chat).max(0.);
    (share * window).clamp(PANEL_MIN.min(most), most)
}

/// The whole chat's changes, right of the conversation.
pub fn panel(view: &mut HaicoView, p: &Palette, window: &Window, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    let sidebar = if view.sidebar_open { sidebar::WIDTH } else { 0. };
    let across = f32::from(super::frame(window).size.width);
    let wide = width(view.changes.share.unwrap_or(SHARE), across, sidebar);
    // Less the border as well.
    view.changes.wrap(px((wide - 1. - NUMBER - SIGN - TEXT_END).max(0.)), &view.changes_scroll, cx);
    let panel = &view.changes;
    let (rows, shown, files) = (panel.rows.clone(), panel.shown.clone(), panel.files.clone());
    let folded: Rc<HashSet<String>> = Rc::new(panel.folded.clone());
    let (added, removed) = panel.totals();
    let busy = view.busy();
    let weak = cx.entity().downgrade();
    let list = uniform_list("changes", shown.len(), move |range, _, _| {
        range.map(|i| row(i, &shown[i], &rows[shown[i].row], &files, &folded, &weak, &p)).collect::<Vec<_>>()
    })
    .track_scroll(&view.changes_scroll)
    .size_full();
    div()
        .relative()
        .w(px(wide))
        .flex_none()
        .overflow_hidden()
        .h_full()
        .flex()
        .flex_col()
        .bg(p.bg)
        .border_l_1()
        .border_color(p.border)
        .children(view.backdrop.layer())
        .child(
            div()
                .h(px(40.))
                .flex_none()
                .flex()
                .items_center()
                .gap(px(8.))
                .pl(px(14.))
                .pr(px(8.))
                .border_b_1()
                .border_color(p.border)
                .child(div().font_weight(FontWeight::MEDIUM).child("Changes"))
                .child(counts(added, removed, &p))
                .child(div().flex_1())
                .when(!panel.files.is_empty() && !busy, |d| {
                    d.child(
                        Button::new("keep-changes")
                            .ghost()
                            .xsmall()
                            .label("Mark reviewed")
                            .tooltip("Clear this list; the files stay as they are, and replies can still be undone")
                            .on_click(cx.listener(|this, _, _, _| this.send_for_chat(|chat_id| UiCmd::KeepChanges { chat_id }))),
                    )
                    .child(
                        Button::new("undo-all")
                            .ghost()
                            .xsmall()
                            .icon(Icon::new(Mdi::Undo))
                            .label("Undo all")
                            .tooltip("Put every file back to how it was before this chat")
                            .on_click(cx.listener(|this, _, _, _| this.undo_from(0))),
                    )
                })
                .child(
                    icon_btn("changes-refresh", Mdi::Refresh, 16., "Read the files again", &p)
                        .on_click(cx.listener(|this, _, _, _| this.send_for_chat(|chat_id| UiCmd::ListChanges { chat_id }))),
                )
                .child(
                    icon_btn("changes-close", Mdi::Close, 16., "Close", &p)
                        .on_click(cx.listener(|this, _, _, cx| this.show_changes(false, cx))),
                ),
        )
        .child(if panel.files.is_empty() {
            div()
                .p(px(14.))
                .text_size(px(13.))
                .text_color(p.muted)
                .child("No changes to review. Files the model writes and edits show up here; what its commands change does not.")
                .into_any_element()
        } else {
            div()
                .relative()
                .flex_1()
                .min_h_0()
                .font_family(palette::mono())
                .text_size(TEXT)
                .child(list)
                .vertical_scrollbar(&view.changes_scroll)
                .into_any_element()
        })
        // Inside the panel, since the transcript's scrollbar is right at the other side of the edge.
        .child(
            div()
                .id("changes-resize")
                .absolute()
                .left_0()
                .top_0()
                .h_full()
                .w(px(HANDLE))
                .occlude()
                .cursor_col_resize()
                .hover(move |s| s.bg(p.border_strong))
                .drag_over::<Resizing>(move |s, _, _, _| s.bg(p.border_strong))
                .on_drag(Resizing, |_, _, _, cx| cx.new(|_| EmptyView))
                .on_drag_move(cx.listener(move |this, e: &DragMoveEvent<Resizing>, window, cx| {
                    let frame = super::frame(window);
                    let across = f32::from(frame.size.width);
                    let wanted = f32::from(frame.right() - e.event.position.x) + HANDLE / 2.;
                    // What is kept is what shows, or dragging back from past an end would do nothing at first.
                    this.changes.share = Some(width(wanted / across, across, sidebar) / across);
                    cx.notify();
                })),
        )
}

fn row(
    i: usize,
    shown: &Shown,
    row: &Row,
    files: &[FileChange],
    folded: &HashSet<String>,
    view: &WeakEntity<HaicoView>,
    p: &Palette,
) -> AnyElement {
    let base = div().h(ROW).w_full().flex().items_center().whitespace_nowrap();
    match row {
        Row::File(n) => {
            let file = &files[*n];
            let (view, path) = (view.clone(), file.path.clone());
            let look = if folded.contains(&file.path) { Mdi::ChevronRight } else { Mdi::ChevronDown };
            base.id(("changed-file", i))
                .gap(px(8.))
                .px(px(10.))
                .bg(p.active)
                .cursor_pointer()
                .child(icon(look, 14.).flex_none())
                .child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .text_ellipsis_start()
                        .font_weight(FontWeight::MEDIUM)
                        .child(file.path.clone()),
                )
                .when(file.created, |d| d.child(div().flex_none().text_color(p.muted).child("new")))
                .child(counts(file.added, file.removed, p))
                .on_click(move |_, _, cx| {
                    _ = view.update(cx, |this, cx| {
                        this.changes.fold(&path);
                        cx.notify();
                    });
                })
                .into_any_element()
        }
        Row::Gap => base.pl(px(62.)).bg(p.soft).text_color(p.faint).child("⋯").into_any_element(),
        Row::Line { sign, number, text } => {
            let (color, ground) = match sign {
                '+' => (p.plus, p.plus.opacity(0.10)),
                '-' => (p.danger, p.danger.opacity(0.10)),
                _ => (p.text_2, p.bg),
            };
            // The rest of a wrapped line has no number, which tells it from a line of its own.
            let (number, sign) =
                if shown.part.start == 0 { (number.to_string(), sign.to_string()) } else { Default::default() };
            let text = format!("{:indent$}{}", "", &text[shown.part.clone()], indent = shown.indent);
            base.bg(ground)
                .child(div().w(px(NUMBER)).flex_none().flex().justify_end().text_color(p.faint).child(number))
                .child(div().w(px(SIGN)).flex_none().flex().justify_center().text_color(color).child(sign))
                .child(div().flex_none().text_color(color).child(text))
                .into_any_element()
        }
    }
}

/// Asks whether files go back to how they were, and does what it was asked for.
pub fn ask_undo(chat_id: String, files: Vec<Undo>, then: Then, window: &mut Window, cx: &mut Context<HaicoView>) {
    let p = super::palette(cx);
    let app = cx.entity().downgrade();
    let (title, text) = match &then {
        Then::Undo { .. } => ("Undo these changes?", "These files go back to how they were:"),
        Then::Regenerate { .. } => (
            "Undo the old reply's changes too?",
            "The reply you are replacing changed these files. If you keep them as they are, they can't be undone here later.",
        ),
        Then::Edit { .. } => (
            "Undo the old reply's changes too?",
            "The reply to your old message changed these files. If you keep them as they are, they can't be undone here later.",
        ),
    };
    let since = files.iter().any(|f| f.changed_since);
    let only_undo = matches!(then, Then::Undo { .. });
    let files = Rc::new(files);
    window.open_dialog(cx, move |dialog, _, _| {
        let act = |undo: bool| {
            let (app, chat_id, then) = (app.clone(), chat_id.clone(), then.clone());
            move |_: &ClickEvent, window: &mut Window, cx: &mut App| {
                let (chat_id, undo) = (chat_id.clone(), Some(undo));
                _ = app.update(cx, |this, _| {
                    this.send(match then.clone() {
                        Then::Undo { from } => UiCmd::Undo { chat_id, from, sure: true },
                        Then::Regenerate { options } => UiCmd::Regenerate { chat_id, options, undo },
                        Then::Edit { text, options } => UiCmd::EditLast { chat_id, text, options, undo },
                    })
                });
                window.close_dialog(cx);
            }
        };
        let list = div().id("undo-files").max_h(px(260.)).overflow_y_scroll().flex().flex_col().gap(px(4.)).children(files.iter().map(|f| {
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .text_size(px(13.))
                .child(div().min_w_0().truncate().child(f.path.clone()))
                .when(f.delete, |d| d.child(div().flex_none().text_color(p.muted).child("will be deleted")))
                .when(f.changed_since, |d| d.child(div().flex_none().text_color(p.warn).child("changed since")))
        }));
        dialog
            .title(title)
            .w(px(520.))
            .child(
                div().flex().flex_col().gap(px(10.)).child(text).child(list).when(since, |d| {
                    d.child(
                        div()
                            .flex()
                            .gap(px(6.))
                            .text_size(px(13.))
                            .text_color(p.warn)
                            .child(icon(Mdi::Alert, 15.).flex_none().mt(px(2.)))
                            .child(div().min_w_0().child(
                                "Files marked “changed since” were changed by you or by a command after the model wrote them. Undoing loses that too.",
                            )),
                    )
                }),
            )
            .footer(
                h_flex()
                    .justify_end()
                    .gap_2()
                    .child(Button::new("undo-cancel").label("Cancel").on_click(|_, window, cx| window.close_dialog(cx)))
                    .when(!only_undo, |d| d.child(Button::new("undo-keep").label("Keep the files").on_click(act(false))))
                    .child(Button::new("undo-ok").danger().label("Undo changes").on_click(act(true))),
            )
    });
}

#[cfg(test)]
mod tests {
    // Not `*`, which brings in GPUI's own `test` attribute.
    use super::{CHAT_MIN, PANEL_MIN, Row, Shown, diff_rows, find, width, wrap_rows};

    #[test]
    fn the_panel_and_the_conversation_keep_their_room() {
        assert_eq!(width(0.5, 2000., 264.), 1000.);
        assert_eq!(width(0.01, 2000., 264.), PANEL_MIN);
        assert_eq!(width(0.99, 2000., 264.), 2000. - 264. - CHAT_MIN);
        // No room for both: the conversation's comes first.
        assert_eq!(width(0.5, 1000., 264.), 1000. - 264. - CHAT_MIN);
        // Too small for that as well.
        assert_eq!(width(0.99, 640., 264.), 282.);
    }

    #[test]
    fn long_lines_take_several_rows() {
        let line = |text: &str| Row::Line { sign: ' ', number: 1, text: text.into() };
        let rows = [Row::File(0), line("short"), line("  a long one"), line("")];
        // Every five bytes, as a wrapper would break the long one only.
        let breaks = |text: &str| if text.len() > 5 { vec![(5, 2), (10, 2)] } else { Vec::new() };
        let shown = wrap_rows(&rows, breaks);
        let row = |row, part, indent| Shown { row, part, indent };
        assert_eq!(
            shown,
            [row(0, 0..0, 0), row(1, 0..5, 0), row(2, 0..5, 0), row(2, 5..10, 2), row(2, 10..12, 2), row(3, 0..0, 0)]
        );

        // In a wider panel, what was at the top is found in the row that has it now.
        let wide = wrap_rows(&rows, |_| Vec::new());
        assert_eq!(find(&wide, &shown[4]), 2);
        assert_eq!(find(&wide, &shown[5]), 3);
        assert_eq!(find(&shown, &wide[3]), 5);
        assert_eq!(find(&shown, &wide[0]), 0);
    }

    #[test]
    fn diff_lines_are_numbered_as_in_their_file() {
        let diff = "--- a/x\n+++ b/x\n@@ -3,3 +3,3 @@\n same\n-old\n+new\n@@ -20 +20,2 @@\n end\n+more\n\\ No newline at end of file\n";
        let shown: Vec<String> = diff_rows(diff)
            .iter()
            .map(|r| match r {
                Row::Line { sign, number, text } => format!("{number}{sign}{text}"),
                Row::Gap => "gap".into(),
                Row::File(_) => unreachable!(),
            })
            .collect();
        assert_eq!(shown, ["gap", "3 same", "4-old", "4+new", "gap", "20 end", "21+more"]);
    }
}
