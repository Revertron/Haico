//! The list over the composer while a file or folder of the project is being named with an @, or a
//! skill with a /. Which names there are comes from the controller (`UiCmd::ListFiles`,
//! `UiCmd::ListSkills`), asked for each time the list opens; matching what is typed against them is
//! done here.

use super::{HaicoView, Mdi, Palette, icon};
use crate::controller::UiCmd;
use crate::mention;
use crate::skills::{self, Skill};
use gpui_kit::base::input::{Enter, Escape, IndentInline, MoveDown, MoveUp};
use gpui_kit::{prelude::FluentBuilder as _, *};
use std::borrow::Cow;
use std::path::PathBuf;

/// Rows the list draws; more matches than that are counted under it.
const ROWS: usize = 50;
const ROW: f32 = 28.;

/// What the project of the open chat has to name.
#[derive(Default)]
pub struct Files {
    pub dir: PathBuf,
    /// None until the first list has come.
    pub names: Option<Vec<String>>,
}

/// The skills there are where the open chat is, those switched off in Settings too.
#[derive(Default)]
pub struct Skills {
    pub project: Option<PathBuf>,
    /// None until the first list has come.
    pub list: Option<Vec<Skill>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    File,
    Skill,
}

pub struct Menu {
    kind: Kind,
    /// Where the @ is.
    start: usize,
    typed: String,
    /// The matches as indexes into the names, best first.
    found: Vec<usize>,
    selected: usize,
    /// Put away with Escape, until another mention is begun.
    hidden: bool,
    scroll: ScrollHandle,
}

impl HaicoView {
    /// Opens, narrows or closes the list to fit the text before the cursor. Done every frame,
    /// since moving the cursor changes it too and is not reported.
    pub fn track_mention(&mut self, window: &Window, cx: &mut Context<Self>) {
        let state = self.composer.read(cx);
        // Not `composer_focused`, which ends when the window goes to the back: looking something up
        // in another program would close the list.
        let focused = state.focus_handle(cx).is_focused(window);
        let (text, cursor) = (state.value(), state.cursor());
        let project = self.project_dir().cloned();
        let file = || project.as_ref().and_then(|_| mention::typed(&text, cursor)).map(|t| (Kind::File, t));
        let skill = || skills::typed(&text, cursor).map(|t| (Kind::Skill, t));
        let Some((kind, (range, typed))) = file().or_else(skill).filter(|_| focused) else {
            self.mention = None;
            return;
        };
        let same = self.mention.as_ref().filter(|m| m.start == range.start && m.kind == kind);
        match (kind, project) {
            (Kind::File, Some(dir)) => {
                if self.files.dir != dir {
                    self.files = Files { dir: dir.clone(), names: None };
                }
                if same.is_none() {
                    self.send(UiCmd::ListFiles { dir });
                }
            }
            _ if same.is_none() => self.list_skills(),
            _ => {}
        }
        let same = self.mention.as_ref().filter(|m| m.start == range.start && m.kind == kind);
        if same.is_none_or(|m| m.typed != typed) {
            let hidden = same.is_some_and(|m| m.hidden);
            let scroll = same.map_or_else(ScrollHandle::new, |m| m.scroll.clone());
            scroll.set_offset(point(px(0.), px(0.)));
            self.mention = Some(Menu { kind, start: range.start, typed, found: Vec::new(), selected: 0, hidden, scroll });
            self.match_mention();
        }
    }

    pub fn set_files(&mut self, dir: PathBuf, names: Vec<String>) {
        if self.files.dir == dir {
            self.files.names = Some(names);
            self.match_mention();
        }
    }

    /// Asks for the skills where the open chat is.
    pub fn list_skills(&mut self) {
        let project = self.project_dir().cloned();
        if self.skills.project != project {
            self.skills = Skills { project: project.clone(), list: None };
        }
        self.send(UiCmd::ListSkills { project });
    }

    pub fn set_skills(&mut self, project: Option<PathBuf>, list: Vec<Skill>) {
        if self.skills.project == project {
            self.skills.list = Some(list);
            self.match_mention();
        }
    }

    /// A skill the user can start, by its name.
    fn skill(&self, name: &str) -> Option<&Skill> {
        self.skills.list.as_ref()?.iter().find(|s| s.name == name)
    }

    /// What the open list picks from; None until it has come.
    fn names(&self, kind: Kind) -> Option<Cow<'_, [String]>> {
        match kind {
            Kind::File => self.files.names.as_deref().map(Cow::Borrowed),
            Kind::Skill => {
                let offered = |s: &&Skill| s.for_user && !self.config.skills_off.contains(&s.name);
                Some(self.skills.list.as_ref()?.iter().filter(offered).map(|s| s.name.clone()).collect())
            }
        }
    }

    fn match_mention(&mut self) {
        let Some(names) = self.mention.as_ref().and_then(|m| self.names(m.kind)).map(Cow::into_owned) else { return };
        if let Some(menu) = &mut self.mention {
            menu.found = mention::matching(&names, &menu.typed);
            menu.selected = menu.selected.min(menu.found.len().saturating_sub(1));
        }
    }

    /// The open list, when there is something in it to pick.
    fn picking(&mut self) -> Option<&mut Menu> {
        self.mention.as_mut().filter(|m| !m.hidden && !m.found.is_empty())
    }

    fn names_whole_skill(&self) -> bool {
        let Some(menu) = self.mention.as_ref().filter(|m| m.kind == Kind::Skill) else { return false };
        let picked = menu.found.get(menu.selected).and_then(|&i| self.names(menu.kind)?.get(i).cloned());
        picked.is_some_and(|name| name == menu.typed)
    }

    fn move_mention(&mut self, down: bool, cx: &mut Context<Self>) {
        let Some(menu) = self.picking() else { return };
        let count = menu.found.len().min(ROWS);
        menu.selected = if down { menu.selected + 1 } else { menu.selected + count - 1 } % count;
        menu.scroll.scroll_to_item(menu.selected);
        cx.stop_propagation();
        cx.notify();
    }

    /// Writes the picked name into the text. `into` a folder goes on in it instead of ending
    /// the name there.
    fn pick_mention(&mut self, row: usize, into: bool, window: &mut Window, cx: &mut Context<Self>) {
        let picked = |m: &Menu| Some((m.kind, self.names(m.kind)?.get(*m.found.get(row)?)?.clone()));
        let Some((kind, name)) = self.mention.as_ref().and_then(picked) else { return };
        self.composer.update(cx, |state, cx| {
            let text = state.value();
            let (typed, mut written) = match kind {
                Kind::File => (mention::typed(&text, state.cursor()), mention::written(&name)),
                Kind::Skill => (skills::typed(&text, state.cursor()), format!("/{name}")),
            };
            let Some((range, _)) = typed else { return };
            if into && name.ends_with('/') {
                // Open to the right, for the rest of the path.
                written.truncate(written.trim_end_matches('"').len());
            } else if !text[range.end..].starts_with(char::is_whitespace) {
                written.push(' ');
            }
            state.set_selected_range(range, cx);
            state.replace(written, window, cx);
            state.focus(window, cx);
        });
        cx.notify();
    }
}

/// Wraps the composer's text so the open list gets the keys it is worked with before the text
/// does.
pub fn with_keys(text: Div, cx: &mut Context<HaicoView>) -> Div {
    text.capture_action(cx.listener(|this, _: &MoveUp, _, cx| this.move_mention(false, cx)))
        .capture_action(cx.listener(|this, _: &MoveDown, _, cx| this.move_mention(true, cx)))
        .capture_action(cx.listener(|this, enter: &Enter, window, cx| {
            // Shift+Enter is still a new line. A skill whose name is all there is sent.
            let sent = this.names_whole_skill();
            if let Some(row) = this.picking().map(|m| m.selected).filter(|_| !enter.shift && !sent) {
                cx.stop_propagation();
                this.pick_mention(row, false, window, cx);
            }
        }))
        .capture_action(cx.listener(|this, _: &IndentInline, window, cx| {
            if let Some(row) = this.picking().map(|m| m.selected) {
                cx.stop_propagation();
                this.pick_mention(row, true, window, cx);
            }
        }))
        .capture_action(cx.listener(|this, _: &Escape, _, cx| {
            // Closes the list only: the same key stops a running turn.
            if let Some(menu) = this.mention.as_mut().filter(|m| !m.hidden) {
                menu.hidden = true;
                cx.stop_propagation();
                cx.notify();
            }
        }))
}

/// The list, over whatever is above the composer.
pub fn list(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> Option<impl IntoElement + use<>> {
    let p = *p;
    let menu = view.mention.as_ref().filter(|m| !m.hidden)?;
    let note = |text: String| div().px(px(10.)).py(px(6.)).text_size(px(12.)).text_color(p.muted).child(text);
    let names = view.names(menu.kind);
    let shown = names.iter().flat_map(|names| menu.found.iter().take(ROWS).filter_map(|&i| names.get(i)));
    let rows = shown.enumerate().map(|(row, name)| {
        let (look, own, about) = match menu.kind {
            Kind::Skill => (Mdi::School, format!("/{name}"), view.skill(name).map(|s| s.about.clone()).unwrap_or_default()),
            Kind::File => {
                let path = name.trim_end_matches('/');
                let (parent, own) = path.rsplit_once('/').unwrap_or(("", path));
                (if name.ends_with('/') { Mdi::Folder } else { Mdi::FileDocument }, own.to_string(), parent.to_string())
            }
        };
        div()
            .id(("mention", row))
            .flex()
            .flex_none()
            .items_center()
            .gap(px(8.))
            .h(px(ROW))
            .px(px(8.))
            .rounded(px(4.5))
            .cursor_pointer()
            .hover(move |s| s.bg(p.hover))
            .when(row == menu.selected, |d| d.bg(p.active))
            .child(icon(look, 16.).flex_none().text_color(p.muted))
            .child(div().flex_none().max_w(relative(0.7)).truncate().child(own))
            .child(div().flex_1().min_w_0().truncate().text_size(px(12.5)).text_color(p.muted).child(about))
            .on_click(cx.listener(move |this, _, window, cx| this.pick_mention(row, false, window, cx)))
    });
    let rows: Vec<_> = rows.collect();
    let below = match (&names, menu.found.len()) {
        (None, _) if menu.kind == Kind::Skill => Some("Looking for skills…".to_string()),
        (None, _) => Some("Looking through the project…".to_string()),
        // A path begins with a / too, and is no reason for a list with nothing in it.
        (_, 0) if menu.kind == Kind::Skill && !menu.typed.is_empty() => return None,
        (_, 0) if menu.kind == Kind::Skill => Some("No skills yet. Settings has where they go.".to_string()),
        (_, 0) => Some("No file or folder by that name.".to_string()),
        (_, n) if n > ROWS => Some(format!("{} more match. Type on to narrow them down.", n - ROWS)),
        _ => None,
    };
    Some(deferred(
        div()
            .absolute()
            .left_0()
            .right_0()
            .bottom(relative(1.))
            .mb(px(6.))
            .occlude()
            .p(px(4.))
            .rounded(px(9.))
            .border_1()
            .border_color(p.border_strong)
            .bg(p.panel)
            .shadow_md()
            // A click here would take the focus from the text, and that closes the list.
            .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
            .child(
                div()
                    .id("mentions")
                    .max_h(px(8. * ROW))
                    .overflow_y_scroll()
                    .track_scroll(&menu.scroll)
                    .flex()
                    .flex_col()
                    .children(rows),
            )
            .when_some(below, |d, text| d.child(note(text))),
    ))
}
