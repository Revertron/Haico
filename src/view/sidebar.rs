//! The sidebar: new chat or project, search, the folders, the unfiled projects with their chats,
//! the other unfiled chats by day, settings and theme. Chats and projects are filed by their
//! menu or by dragging a row onto a folder, and unfiled by dragging it below the folders.

use super::{HaicoView, Mdi, Palette, icon, icon_btn, pulse, settings};
use crate::controller::{ChatMeta, Place, UiCmd};
use crate::store::{Folder, Project, now_ms};
use std::rc::Rc;
use gpui_kit::component::{
    Icon, Sizable as _, h_flex,
    button::{Button, ButtonVariant, ButtonVariants as _},
    input::{Input, InputEvent, InputState},
    menu::{ContextMenuExt as _, DropdownMenu as _, PopupMenu, PopupMenuItem},
    WindowExt as _,
    scroll::{Scrollbar, ScrollbarMode},
};
use gpui_kit::{prelude::FluentBuilder as _, *};

const MS_PER_DAY: u64 = 86_400_000;

pub const WIDTH: f32 = 264.;
/// The room around the sidebar.
const SIDE: f32 = 6.;
/// The height of a sidebar row, and the room at its sides.
const ROW: f32 = 28.;
const ROW_PAD: f32 = 8.;
/// The room the chat list leaves for its scrollbar.
const SCROLLBAR: f32 = 12.;
/// Where a row's text starts: past its padding, its icon and the gap after that.
const ROW_TEXT: f32 = ROW_PAD + 16. + 8.;
/// A project's newest chats, shown before its "Show all"; besides them only the open one and
/// those at work.
const PROJECT_CHATS: usize = 5;

pub fn render(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    div()
        .w(px(WIDTH))
        .flex_none()
        .h_full()
        .flex()
        .flex_col()
        .p(px(SIDE))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .h(px(32.))
                .pl(px(ROW_PAD))
                .mb(px(2.))
                .child(icon(Mdi::Chat, 20.).text_color(p.accent_text))
                .child(div().text_size(px(16.)).font_weight(FontWeight::SEMIBOLD).child("Haico"))
                .child(div().flex_1())
                .child(icon_btn("collapse", Mdi::DockLeft, 18., "Hide sidebar", &p).on_click(cx.listener(|this, _, _, cx| {
                    this.sidebar_open = false;
                    cx.notify();
                }))),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .child(
                    nav_item("new-chat", Mdi::SquareEdit, &p)
                        .child(div().flex_1().child("New chat"))
                        .child(div().text_size(px(11.5)).text_color(p.faint).child("Ctrl N"))
                        .on_click(cx.listener(|this, _, window, cx| this.new_chat(window, cx))),
                )
                .child(
                    nav_item("new-project", Mdi::CodeBlockBraces, &p)
                        .child(div().flex_1().child("New project"))
                        .child(div().text_size(px(11.5)).text_color(p.faint).child("Ctrl Shift N"))
                        .on_click(cx.listener(|this, _, _, _| this.new_project(None))),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .h(px(ROW))
                        .px(px(ROW_PAD))
                        .rounded(px(4.5))
                        .hover(move |s| s.bg(p.hover))
                        .child(icon(Mdi::Magnify, 16.).text_color(p.text_2))
                        // Without its own padding, so the text lines up with the rows around it.
                        .child(div().flex_1().child(Input::new(&view.search).appearance(false).small().px_0())),
                ),
        )
        .child(chat_list(view, &p, cx))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(4.))
                .border_t_1()
                .border_color(p.border)
                .pt(px(4.))
                .child(
                    nav_item("open-settings", Mdi::Cog, &p)
                        .flex_1()
                        .child("Settings")
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.open_settings(settings::Tab::Servers, window, cx)
                        })),
                )
                .child(theme_button(view, &p, cx)),
        )
}

/// A full-width row of the sidebar: an icon, then whatever the caller adds.
fn nav_item(id: &'static str, name: Mdi, p: &Palette) -> Stateful<Div> {
    let hover = p.hover;
    div()
        .id(id)
        .flex()
        .items_center()
        .gap(px(8.))
        .h(px(ROW))
        .px(px(ROW_PAD))
        .rounded(px(4.5))
        .cursor_pointer()
        .hover(move |s| s.bg(hover))
        .child(icon(name, 16.).text_color(p.text_2))
}

/// A chat or project being dragged onto a folder, or out of one.
#[derive(Clone)]
pub struct Dragged {
    id: String,
    title: SharedString,
    project: bool,
    folder: Option<String>,
}

impl Render for Dragged {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = super::palette(cx);
        div()
            .flex()
            .items_center()
            .gap(px(8.))
            .h(px(ROW))
            .px(px(ROW_PAD))
            .max_w(px(240.))
            .rounded(px(4.5))
            .bg(p.panel)
            .border_1()
            .border_color(p.border_strong)
            .text_color(p.text)
            .child(icon(if self.project { Mdi::CodeBlockBraces } else { Mdi::Message }, 16.).flex_none())
            .child(div().min_w_0().truncate().child(self.title.clone()))
    }
}

fn chat_list(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    let query = view.filter.trim();
    let matches = |c: &&ChatMeta| query.is_empty() || c.title.to_lowercase().contains(query);
    let mut list = div()
        .id("chat-list")
        .size_full()
        .overflow_y_scroll()
        .track_scroll(&view.sidebar_scroll)
        .flex()
        .flex_col()
        .pr(px(SCROLLBAR));
    let mut shown = false;
    // The ones worked on last come first, like chats.
    let mut projects: Vec<&Project> = view.projects.iter().collect();
    projects.sort_by_cached_key(|p| {
        let newest = view.chats.iter().filter(|c| c.project.as_ref() == Some(&p.dir)).map(|c| c.updated).max();
        std::cmp::Reverse(newest.unwrap_or_default().max(p.created))
    });

    if query.is_empty() {
        list = list.child(
            div()
                .flex()
                .flex_none()
                .items_center()
                .h(px(26.))
                .pl(px(ROW_PAD))
                .pr(px(2.))
                .text_size(px(12.5))
                .text_color(p.muted)
                .child(div().flex_1().child("Folders"))
                .child(
                    icon_btn("new-folder", Mdi::FolderPlus, 16., "New folder", &p)
                        .size(px(24.))
                        .on_click(cx.listener(|_, _, window, cx| new_folder(None, window, cx))),
                ),
        );
    }
    for folder in &view.folders {
        let inside: Vec<&ChatMeta> =
            view.chats.iter().filter(|c| c.folder.as_deref() == Some(folder.id.as_str())).filter(matches).collect();
        let filed: Vec<&Project> =
            projects.iter().copied().filter(|p| p.folder.as_deref() == Some(folder.id.as_str())).collect();
        let open = !folder.collapsed || !query.is_empty();
        let blocks: Vec<Div> = match open {
            true => filed.iter().filter_map(|p2| project_block(view, p2, true, query, &p, cx)).collect(),
            false => Vec::new(),
        };
        // While searching, a folder shows only for what matched in it, opened.
        if !query.is_empty() && inside.is_empty() && blocks.is_empty() {
            continue;
        }
        shown = true;
        let in_projects = view.chats.iter().filter(|c| filed.iter().any(|p| c.project.as_ref() == Some(&p.dir)));
        let hidden: Vec<&ChatMeta> = if open { Vec::new() } else { inside.iter().copied().chain(in_projects).collect() };
        let id = folder.id.clone();
        let mut block = div()
            .flex()
            .flex_col()
            .flex_none()
            .rounded(px(4.5))
            .drag_over::<Dragged>({
                let id = id.clone();
                move |s, d, _, _| if d.folder.as_deref() == Some(id.as_str()) { s } else { s.bg(p.active) }
            })
            .on_drop(cx.listener(move |this, d: &Dragged, _, _| {
                this.send(UiCmd::Move { id: d.id.clone(), folder: Some(id.clone()) });
            }))
            .child(folder_row(folder, open, mark(view, &hidden, &folder.id, &p), &p, cx));
        if open {
            let empty = inside.is_empty() && blocks.is_empty();
            block = block.children(blocks);
            for chat in &inside {
                block = block.child(chat_row(view, chat, ROW_TEXT, &p, cx));
            }
            if empty {
                block = block.child(div().h(px(24.)).pl(px(ROW_TEXT)).text_size(px(12.5)).text_color(p.faint).child("Empty"));
            }
        }
        list = list.child(block);
    }

    // The unfiled ones: projects, then chats by day. Dropping a filed one here takes it out of
    // its folder. It grows to the bottom, so there is room to drop even when nothing is unfiled,
    // but never shrinks below its rows, or the list around it would have nothing taller than
    // itself to scroll.
    let mut unfiled = div()
        .flex()
        .flex_col()
        .flex_grow(1.)
        .flex_shrink_0()
        .min_h(px(48.))
        .rounded(px(4.5))
        .drag_over::<Dragged>(move |s, d, _, _| if d.folder.is_some() { s.bg(p.active) } else { s })
        .on_drop(cx.listener(|this, d: &Dragged, _, _| {
            this.send(UiCmd::Move { id: d.id.clone(), folder: None });
        }));
    let heading = |label| div().text_size(px(12.5)).text_color(p.muted).pt(px(8.)).px(px(ROW_PAD)).pb(px(2.)).child(label);
    let blocks: Vec<Div> = projects
        .iter()
        .filter(|p| p.folder.is_none())
        .filter_map(|project| project_block(view, project, false, query, &p, cx))
        .collect();
    if !blocks.is_empty() {
        shown = true;
        unfiled = unfiled.child(heading("Projects")).children(blocks);
    }
    let today = start_of_today();
    let mut group = "";
    for chat in view.chats.iter().filter(|c| c.folder.is_none() && c.project.is_none()).filter(matches) {
        shown = true;
        let label = day_group(chat.updated, today);
        if label != group {
            group = label;
            unfiled = unfiled.child(heading(label));
        }
        unfiled = unfiled.child(chat_row(view, chat, ROW_PAD, &p, cx));
    }
    if !shown || (query.is_empty() && view.chats.is_empty()) {
        let text = if query.is_empty() { "No chats yet." } else { "No chats match." };
        unfiled = unfiled.child(div().p(px(ROW_PAD)).text_size(px(13.)).text_color(p.muted).child(text));
    }
    // Rows go right up to what is above and below the list, a line marking the edge while some
    // are scrolled past it.
    let scrolled = view.sidebar_scroll.offset().y < px(0.);
    div()
        .relative()
        .flex_1()
        .min_h_0()
        // Into the sidebar's own margin, so the scrollbar runs along its edge.
        .mr(px(-SIDE))
        .child(list.child(unfiled))
        .when(scrolled, |d| d.child(div().absolute().top_0().left_0().right(px(SIDE)).h(px(1.)).bg(p.border)))
        .child(
            div()
                .absolute()
                .inset_0()
                .child(Scrollbar::vertical(&view.sidebar_scroll).id("chat-list-scrollbar").mode(ScrollbarMode::Always)),
        )
}

/// The dot that says something is going on in one of these chats: amber when it waits for the
/// user, pulsing while it works, still when it ended unseen. None when there is nothing to say.
fn mark(view: &HaicoView, chats: &[&ChatMeta], id: &str, p: &Palette) -> Option<AnyElement> {
    let dot = div().flex_none().size(px(8.)).ml(px(8.)).rounded_full();
    // A chat waiting for the user, about a tool call or with a question, says so wherever it is.
    let waiting = chats.iter().any(|c| c.waiting);
    if waiting || chats.iter().any(|c| c.busy) {
        let dot = dot.bg(if waiting { p.warn } else { p.accent_text });
        return Some(pulse(dot, SharedString::from(format!("busy-{id}")), 0.).into_any_element());
    }
    chats.iter().any(|c| view.unseen.contains(&c.id)).then(|| dot.bg(p.accent_text).into_any_element())
}

/// A project and its chats; None when the search finds nothing in it.
fn project_block(
    view: &HaicoView,
    project: &Project,
    filed: bool,
    query: &str,
    p: &Palette,
    cx: &mut Context<HaicoView>,
) -> Option<Div> {
    let p = *p;
    let named = project.name.to_lowercase().contains(query);
    let own: Vec<&ChatMeta> = view.chats.iter().filter(|c| c.project.as_ref() == Some(&project.dir)).collect();
    let chats: Vec<&ChatMeta> = own.iter().copied().filter(|c| named || c.title.to_lowercase().contains(query)).collect();
    if !named && chats.is_empty() {
        return None;
    }
    let searching = !query.is_empty();
    let open = !project.collapsed || searching;
    let all = searching || view.all_chats.contains(&project.id);
    let is_open = |c: &ChatMeta| view.chat.as_ref().is_some_and(|o| o.id == c.id);
    let left = if filed { ROW_TEXT } else { ROW_PAD };
    // Under the project's name, with no icon: they are all the same.
    let inner = left + ROW_TEXT - ROW_PAD;
    let mut block = div().flex().flex_col().flex_none().child(project_row(view, project, &own, open, left, &p, cx));
    if !open {
        return Some(block);
    }
    for (i, chat) in chats.iter().enumerate() {
        if all || i < PROJECT_CHATS || chat.busy || is_open(chat) || view.unseen.contains(&chat.id) {
            block = block.child(chat_row(view, chat, inner, &p, cx));
        }
    }
    if chats.len() > PROJECT_CHATS && !searching {
        let id = project.id.clone();
        let text = if all { "Show fewer".to_string() } else { format!("Show all {}", chats.len()) };
        block = block.child(
            div()
                .id(SharedString::from(format!("all-{}", project.id)))
                .flex()
                .flex_none()
                .items_center()
                .h(px(24.))
                .pl(px(inner))
                .rounded(px(4.5))
                .cursor_pointer()
                .text_size(px(12.5))
                .text_color(p.muted)
                .hover(move |s| s.bg(p.hover).text_color(p.text))
                .child(text)
                .on_click(cx.listener(move |this, _, _, cx| {
                    if !this.all_chats.remove(&id) {
                        this.all_chats.insert(id.clone());
                    }
                    cx.notify();
                })),
        );
    }
    Some(block)
}

fn project_row(
    view: &HaicoView,
    project: &Project,
    own: &[&ChatMeta],
    open: bool,
    left: f32,
    p: &Palette,
    cx: &mut Context<HaicoView>,
) -> impl IntoElement + use<> {
    let p = *p;
    let row = SharedString::from(format!("project-row-{}", project.id));
    let drafting = view.chat.is_none() && matches!(&view.new_in, Place::Project(dir) if *dir == project.dir);
    let (menu_view, menu_id) = (cx.entity().downgrade(), project.id.clone());
    let (id, dir) = (project.id.clone(), project.dir.clone());
    let tip = SharedString::from(project.dir.display().to_string());
    let dragged = Dragged { id: id.clone(), title: project.name.clone().into(), project: true, folder: project.folder.clone() };
    div()
        .id(SharedString::from(format!("project-{}", project.id)))
        .group(row.clone())
        .flex()
        .flex_none()
        .items_center()
        .h(px(ROW))
        .pl(px(left))
        .pr(px(4.))
        .rounded(px(4.5))
        .cursor_pointer()
        .text_color(p.text_2)
        .hover(move |s| s.bg(p.hover).text_color(p.text))
        // The chat being written there has no row of its own yet.
        .when(drafting, |d| d.bg(p.active).text_color(p.text))
        .tooltip(move |window, cx| gpui_kit::component::tooltip::Tooltip::new(tip.clone()).build(window, cx))
        .on_drag(dragged, |d, _, _, cx| cx.new(|_| d.clone()))
        .on_click(cx.listener(move |this, _, _, cx| {
            if let Some(project) = this.projects.iter_mut().find(|p| p.id == id) {
                project.collapsed = !project.collapsed;
                let collapsed = project.collapsed;
                this.send(UiCmd::SetProjectCollapsed { id: id.clone(), collapsed });
                cx.notify();
            }
        }))
        .child(icon(Mdi::CodeBlockBraces, 16.).flex_none().mr(px(8.)))
        .child(div().min_w_0().truncate().child(project.name.clone()))
        .when(!open && !own.is_empty(), |d| {
            d.child(div().flex_none().ml(px(6.)).text_size(px(11.5)).text_color(p.faint).child(own.len().to_string()))
        })
        .child(div().flex_1())
        .children(if open { None } else { mark(view, own, &project.id, &p) })
        .child(
            icon_btn(SharedString::from(format!("project-new-{}", project.id)), Mdi::Plus, 16., "New chat in this project", &p)
                .size(px(22.))
                .ml(px(4.))
                .opacity(0.)
                .group_hover(row, |s| s.opacity(1.))
                .on_click(cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    this.send(UiCmd::DraftIn { dir: dir.clone() });
                })),
        )
        .context_menu(move |menu, window, cx| project_actions(menu, &menu_view, &menu_id, window, cx))
}

fn folder_row(
    folder: &Folder,
    open: bool,
    mark: Option<AnyElement>,
    p: &Palette,
    cx: &mut Context<HaicoView>,
) -> impl IntoElement + use<> {
    let p = *p;
    let row = SharedString::from(format!("folder-row-{}", folder.id));
    let (view, menu_id) = (cx.entity().downgrade(), folder.id.clone());
    let id = folder.id.clone();
    div()
        .id(SharedString::from(format!("folder-{}", folder.id)))
        .group(row.clone())
        .flex()
        .flex_none()
        .items_center()
        .h(px(ROW))
        .pl(px(ROW_PAD))
        .pr(px(4.))
        .rounded(px(4.5))
        .cursor_pointer()
        .text_color(p.text_2)
        .hover(move |s| s.bg(p.hover).text_color(p.text))
        .on_click(cx.listener(move |this, _, _, cx| {
            if let Some(folder) = this.folders.iter_mut().find(|f| f.id == id) {
                folder.collapsed = !folder.collapsed;
                let collapsed = folder.collapsed;
                this.send(UiCmd::SetFolderCollapsed { id: id.clone(), collapsed });
                cx.notify();
            }
        }))
        .child(icon(if open { Mdi::FolderOpen } else { Mdi::Folder }, 16.).flex_none().mr(px(8.)))
        .child(div().flex_1().min_w_0().truncate().child(folder.name.clone()))
        // Something inside is working, out of sight.
        .children(mark)
        .child(
            div()
                .flex()
                .flex_none()
                .opacity(0.)
                .group_hover(row, |s| s.opacity(1.))
                .child(folder_new_menu(folder.id.clone(), cx)),
        )
        .context_menu(move |menu, _, cx| folder_actions(menu, &view, &menu_id, cx))
}

/// A chat, `left` in from the sidebar's edge to sit under what it is filed in.
fn chat_row(view: &HaicoView, chat: &ChatMeta, left: f32, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement + use<> {
    let p = *p;
    let active = view.chat.as_ref().is_some_and(|c| c.id == chat.id);
    let id = chat.id.clone();
    let (menu_view, menu_id) = (cx.entity().downgrade(), chat.id.clone());
    let in_project = chat.project.is_some();
    let dragged =
        Dragged { id: chat.id.clone(), title: chat.title.clone().into(), project: false, folder: chat.folder.clone() };
    div()
        .id(SharedString::from(format!("chat-{}", chat.id)))
        .relative()
        .flex()
        .flex_none()
        .items_center()
        .h(px(ROW))
        .pl(px(left))
        .pr(px(ROW_PAD))
        .rounded(px(4.5))
        .cursor_pointer()
        .text_color(p.text_2)
        .hover(move |s| s.bg(p.hover).text_color(p.text))
        .when(active, |d| d.bg(p.active).text_color(p.text))
        .on_click(cx.listener(move |this, _, _, _| this.open_chat(id.clone())))
        // A project's chat stays with it; the project is what is filed.
        .when(!in_project, |d| {
            d.on_drag(dragged, |d, _, _, cx| cx.new(|_| d.clone()))
                .child(icon(Mdi::Message, 16.).flex_none().mr(px(8.)))
        })
        // Bold on the title only: the context menu is the row's child and would inherit it.
        .child(
            div()
                .flex_1()
                .min_w_0()
                .truncate()
                .when(active, |d| d.font_weight(FontWeight::MEDIUM))
                .child(chat.title.clone()),
        )
        .children(mark(view, &[chat], &chat.id, &p))
        .context_menu(move |menu, window, cx| chat_actions(menu, &menu_view, &menu_id, window, cx))
}

/// The "…" button in the chat's header, with the menu its sidebar row opens on a right click.
pub fn chat_menu(id: String, chat_id: String, cx: &mut Context<HaicoView>) -> impl IntoElement + use<> {
    let view = cx.entity().downgrade();
    Button::new(SharedString::from(id))
        .ghost()
        .xsmall()
        .icon(Icon::new(Mdi::Dots))
        .tooltip("More")
        .dropdown_menu(move |menu, window, cx| chat_actions(menu, &view, &chat_id, window, cx))
}

/// Adds "Move to folder" for the chat or project `id`, now in `current`.
fn move_to_folder(
    menu: PopupMenu,
    view: &WeakEntity<HaicoView>,
    id: &str,
    current: Option<String>,
    window: &mut Window,
    cx: &mut Context<PopupMenu>,
) -> PopupMenu {
    // Read when the menu opens, so it lists the folders as they are now.
    let folders = view.upgrade().map(|v| v.read(cx).folders.clone()).unwrap_or_default();
    let (view, id) = (view.clone(), id.to_string());
    menu.submenu_with_icon(Some(Icon::new(Mdi::Folder)), "Move to folder", window, cx, move |mut sub, _, _| {
        let pick = |folder: Option<String>| {
            let (view, id) = (view.clone(), id.clone());
            move |_: &ClickEvent, _: &mut Window, cx: &mut App| {
                _ = view.update(cx, |this, _| this.send(UiCmd::Move { id: id.clone(), folder: folder.clone() }));
            }
        };
        sub = sub.item(PopupMenuItem::new("No folder").checked(current.is_none()).on_click(pick(None)));
        if !folders.is_empty() {
            sub = sub.separator();
        }
        for folder in &folders {
            let checked = current.as_deref() == Some(folder.id.as_str());
            sub = sub.item(PopupMenuItem::new(folder.name.clone()).checked(checked).on_click(pick(Some(folder.id.clone()))));
        }
        let (view, id) = (view.clone(), id.clone());
        sub.separator().item(PopupMenuItem::new("New folder…").icon(Icon::new(Mdi::FolderPlus)).on_click(
            move |_, window, cx| {
                _ = view.update(cx, |_, cx| new_folder(Some(id.clone()), window, cx));
            },
        ))
    })
}

/// What a right click on a project offers: a new chat in it, rename, move to a folder, delete.
fn project_actions(
    menu: PopupMenu,
    view: &WeakEntity<HaicoView>,
    id: &str,
    window: &mut Window,
    cx: &mut Context<PopupMenu>,
) -> PopupMenu {
    let danger = super::palette(cx).danger;
    let Some(project) = view.upgrade().and_then(|v| v.read(cx).projects.iter().find(|p| p.id == id).cloned()) else {
        return menu;
    };
    let (v1, v2, v3) = (view.clone(), view.clone(), view.clone());
    let (dir, name, id2) = (project.dir.clone(), project.name.clone(), project.id.clone());
    let menu = menu
        .item(PopupMenuItem::new("New chat").icon(Icon::new(Mdi::SquareEdit)).on_click(move |_, _, cx| {
            _ = v1.update(cx, |this, _| this.send(UiCmd::DraftIn { dir: dir.clone() }));
        }))
        .item(PopupMenuItem::new("Rename").icon(Icon::new(Mdi::Pencil)).on_click(move |_, window, cx| {
            _ = v2.update(cx, |_, cx| {
                let id = id2.clone();
                name_dialog("Rename project", name.clone(), "Rename", window, cx, move |this, name| {
                    this.send(UiCmd::RenameProject { id: id.clone(), name })
                });
            });
        }));
    move_to_folder(menu, view, &project.id, project.folder.clone(), window, cx).separator().item(
        PopupMenuItem::element(|_, cx| div().text_color(super::palette(cx).danger).child("Delete"))
            .icon(Icon::new(Mdi::Trash).text_color(danger))
            .on_click(move |_, window, cx| {
                _ = v3.update(cx, |this, cx| delete_project(this, &project, window, cx));
            }),
    )
}

/// A chat's actions: rename, move to a folder, export, delete.
fn chat_actions(
    menu: PopupMenu,
    view: &WeakEntity<HaicoView>,
    chat_id: &str,
    window: &mut Window,
    cx: &mut Context<PopupMenu>,
) -> PopupMenu {
    let danger = super::palette(cx).danger;
    let chat = view.upgrade().and_then(|v| v.read(cx).chats.iter().find(|c| c.id == chat_id).cloned());
    let (v1, v2, v3) = (view.clone(), view.clone(), view.clone());
    let (c1, c2, c3) = (chat_id.to_string(), chat_id.to_string(), chat_id.to_string());
    let menu = menu.item(PopupMenuItem::new("Rename").icon(Icon::new(Mdi::Pencil)).on_click(move |_, window, cx| {
        _ = v1.update(cx, |this, cx| rename_chat(this, &c1, window, cx));
    }));
    let menu = match chat {
        // A project's chat stays with it.
        Some(chat) if chat.project.is_none() => move_to_folder(menu, view, chat_id, chat.folder, window, cx),
        _ => menu,
    };
    menu.item(PopupMenuItem::new("Export as Markdown").icon(Icon::new(Mdi::Export)).on_click(move |_, _, cx| {
        _ = v2.update(cx, |this, _| this.send(UiCmd::ExportChat { id: c2.clone() }));
    }))
    .separator()
    .item(
        PopupMenuItem::element(|_, cx| div().text_color(super::palette(cx).danger).child("Delete"))
            .icon(Icon::new(Mdi::Trash).text_color(danger))
            .on_click(move |_, window, cx| {
                _ = v3.update(cx, |this, cx| delete_chat(this, &c3, window, cx));
            }),
    )
}

/// A folder's "+" button: a new chat or project filed in it.
fn folder_new_menu(folder: String, cx: &mut Context<HaicoView>) -> impl IntoElement + use<> {
    let view = cx.entity().downgrade();
    Button::new(SharedString::from(format!("folder-new-{folder}")))
        .ghost()
        .xsmall()
        .icon(Icon::new(Mdi::Plus))
        .tooltip("New in this folder")
        .dropdown_menu(move |menu, _, _| new_in_folder(menu, &view, &folder))
}

fn new_in_folder(menu: PopupMenu, view: &WeakEntity<HaicoView>, folder: &str) -> PopupMenu {
    let (v1, v2) = (view.clone(), view.clone());
    let (f1, f2) = (folder.to_string(), folder.to_string());
    menu.item(PopupMenuItem::new("New chat here").icon(Icon::new(Mdi::SquareEdit)).on_click(move |_, window, cx| {
        _ = v1.update(cx, |this, cx| this.new_chat_in(f1.clone(), window, cx));
    }))
    .item(PopupMenuItem::new("New project here").icon(Icon::new(Mdi::CodeBlockBraces)).on_click(move |_, _, cx| {
        _ = v2.update(cx, |this, _| this.new_project(Some(f2.clone())));
    }))
}

/// What a right click on a folder offers: a new chat or project in it, rename, delete.
fn folder_actions(menu: PopupMenu, view: &WeakEntity<HaicoView>, folder: &str, cx: &mut Context<PopupMenu>) -> PopupMenu {
    let danger = super::palette(cx).danger;
    let (v1, v2) = (view.clone(), view.clone());
    let (f1, f2) = (folder.to_string(), folder.to_string());
    new_in_folder(menu, view, folder)
        .separator()
        .item(PopupMenuItem::new("Rename").icon(Icon::new(Mdi::Pencil)).on_click(move |_, window, cx| {
            _ = v1.update(cx, |this, cx| {
                let Some(name) = this.folders.iter().find(|f| f.id == f1).map(|f| f.name.clone()) else { return };
                let id = f1.clone();
                name_dialog("Rename folder", name, "Rename", window, cx, move |this, name| {
                    this.send(UiCmd::RenameFolder { id: id.clone(), name })
                });
            });
        }))
        .separator()
        .item(
            PopupMenuItem::element(|_, cx| div().text_color(super::palette(cx).danger).child("Delete"))
                .icon(Icon::new(Mdi::Trash).text_color(danger))
                .on_click(move |_, window, cx| {
                    _ = v2.update(cx, |this, cx| delete_folder(this, &f2, window, cx));
                }),
        )
}

/// Asks for a new folder's name; the chat or project `with` is filed in it once made.
fn new_folder(with: Option<String>, window: &mut Window, cx: &mut Context<HaicoView>) {
    name_dialog("New folder", String::new(), "Create", window, cx, move |this, name| {
        this.send(UiCmd::CreateFolder { name, with: with.clone() })
    });
}

/// A dialog asking for a name, for renaming a chat or a folder or naming a new folder.
fn name_dialog(
    heading: &'static str,
    initial: String,
    ok: &'static str,
    window: &mut Window,
    cx: &mut Context<HaicoView>,
    on_commit: impl Fn(&mut HaicoView, String) + 'static,
) {
    let input = cx.new(|cx| InputState::new(window, cx).default_value(initial));
    let app = cx.entity().downgrade();
    let on_commit = Rc::new(on_commit);
    let commit = {
        let (input, on_commit) = (input.clone(), on_commit.clone());
        move |window: &mut Window, cx: &mut App| {
            let name = input.read(cx).value().to_string();
            _ = app.update(cx, |this, _| on_commit(this, name));
            window.close_dialog(cx);
        }
    };
    // Enter is heard while the view is already being updated, so it commits through `this`:
    // going through `app.update` there, as the button does, panicked on a nested update and
    // closed the app whenever Enter confirmed a rename.
    cx.subscribe_in(&input, window, move |this, input, event: &InputEvent, window, cx| {
        if let InputEvent::PressEnter { .. } = event {
            let name = input.read(cx).value().to_string();
            on_commit(this, name);
            window.close_dialog(cx);
        }
    })
    .detach();
    input.update(cx, |s, cx| s.focus(window, cx));
    window.open_dialog(cx, move |dialog, _, _| {
        let commit = commit.clone();
        dialog
            .title(heading)
            .w(px(440.))
            .child(Input::new(&input))
            .footer(
                h_flex()
                    .justify_end()
                    .gap_2()
                    .child(Button::new("cancel").label("Cancel").on_click(|_, window, cx| window.close_dialog(cx)))
                    .child(Button::new("ok").primary().label(ok).on_click(move |_, window, cx| commit(window, cx))),
            )
    });
}

fn rename_chat(view: &mut HaicoView, id: &str, window: &mut Window, cx: &mut Context<HaicoView>) {
    let Some(chat) = view.chats.iter().find(|c| c.id == id) else { return };
    let id = id.to_string();
    name_dialog("Rename chat", chat.title.clone(), "Rename", window, cx, move |this, title| {
        this.send(UiCmd::RenameChat { id: id.clone(), title })
    });
}

fn delete_chat(view: &mut HaicoView, id: &str, window: &mut Window, cx: &mut Context<HaicoView>) {
    let Some(chat) = view.chats.iter().find(|c| c.id == id) else { return };
    let mut text = format!("“{}” will be deleted for good.", chat.title);
    if chat.project.is_some() {
        text.push_str(" The project's files are not touched, but what the chat changed in them can't be undone here any more.");
    }
    let id = id.to_string();
    confirm_delete("Delete chat?", text, window, cx, move |this, window, cx| {
        this.send(UiCmd::DeleteChat { id: id.clone() });
        if this.chat.as_ref().is_some_and(|c| c.id == id) {
            this.new_chat_here(window, cx);
        }
    });
}

fn delete_project(view: &mut HaicoView, project: &Project, window: &mut Window, cx: &mut Context<HaicoView>) {
    let (id, dir) = (project.id.clone(), project.dir.clone());
    let what = match view.chats.iter().filter(|c| c.project.as_ref() == Some(&dir)).count() {
        0 => format!("The project “{}” will be removed.", project.name),
        1 => format!("The project “{}” and its chat will be deleted for good.", project.name),
        n => format!("The project “{}” and its {n} chats will be deleted for good.", project.name),
    };
    let text = format!("{what} The folder {} and its files are not touched.", dir.display());
    confirm_delete("Delete project?", text, window, cx, move |this, window, cx| {
        this.send(UiCmd::DeleteProject { id: id.clone() });
        if this.project_dir() == Some(&dir) {
            this.new_chat(window, cx);
        }
    });
}

fn confirm_delete(
    heading: &'static str,
    text: String,
    window: &mut Window,
    cx: &mut Context<HaicoView>,
    delete: impl Fn(&mut HaicoView, &mut Window, &mut Context<HaicoView>) + 'static,
) {
    let app = cx.entity().downgrade();
    let delete = Rc::new(delete);
    window.open_alert_dialog(cx, move |alert, _, _| {
        let (app, delete) = (app.clone(), delete.clone());
        alert
            .title(heading)
            .description(text.clone())
            .confirm()
            .ok_text("Delete")
            .ok_variant(ButtonVariant::Danger)
            .on_ok(move |_, window, cx| {
                _ = app.update(cx, |this, cx| delete(this, window, cx));
                true
            })
    });
}

/// Deleting a folder that holds something asks whether that goes too or is kept, unfiled.
fn delete_folder(view: &mut HaicoView, id: &str, window: &mut Window, cx: &mut Context<HaicoView>) {
    let Some(folder) = view.folders.iter().find(|f| f.id == id) else { return };
    let name = folder.name.clone();
    let dirs: Vec<_> = view.projects.iter().filter(|p| p.folder.as_deref() == Some(id)).map(|p| p.dir.clone()).collect();
    let filed: Vec<String> = view.chats.iter().filter(|c| c.folder.as_deref() == Some(id)).map(|c| c.id.clone()).collect();
    let (chats, projects) = (filed.len(), dirs.len());
    let app = cx.entity().downgrade();
    let id = id.to_string();
    if chats + projects == 0 {
        confirm_delete("Delete folder?", format!("The folder “{name}” will be deleted."), window, cx, move |this, _, _| {
            this.send(UiCmd::DeleteFolder { id: id.clone(), with_contents: false })
        });
        return;
    }
    let count = |n: usize, one: &str| format!("{n} {one}{}", if n == 1 { "" } else { "s" });
    let holds = match (chats, projects) {
        (c, 0) => count(c, "chat"),
        (0, p) => count(p, "project"),
        (c, p) => format!("{} and {}", count(c, "chat"), count(p, "project")),
    };
    let (them, keep) = if chats + projects == 1 { ("it", "Keep it") } else { ("them", "Keep them") };
    let mut text = format!("“{name}” holds {holds}. Keep {them}, out of the folder, or delete {them} too?");
    if projects > 0 {
        text.push_str(" Deleting a project deletes its chats, and never touches its files on disk.");
    }
    window.open_dialog(cx, move |dialog, _, _| {
        let (keep_app, keep_id) = (app.clone(), id.clone());
        let (all_app, all_id, all_ids, all_dirs) = (app.clone(), id.clone(), filed.clone(), dirs.clone());
        dialog.title("Delete folder?").w(px(480.)).child(div().child(text.clone())).footer(
            h_flex()
                .justify_end()
                .gap_2()
                .child(Button::new("cancel").label("Cancel").on_click(|_, window, cx| window.close_dialog(cx)))
                .child(Button::new("keep").label(keep).on_click(move |_, window, cx| {
                    _ = keep_app.update(cx, |this, _| this.send(UiCmd::DeleteFolder { id: keep_id.clone(), with_contents: false }));
                    window.close_dialog(cx);
                }))
                .child(Button::new("delete-all").danger().label("Delete all").on_click(move |_, window, cx| {
                    _ = all_app.update(cx, |this, cx| {
                        this.send(UiCmd::DeleteFolder { id: all_id.clone(), with_contents: true });
                        let in_project = this.project_dir().is_some_and(|dir| all_dirs.contains(dir));
                        if in_project || this.chat.as_ref().is_some_and(|c| all_ids.contains(&c.id)) {
                            this.new_chat(window, cx);
                        }
                    });
                    window.close_dialog(cx);
                })),
        )
    });
}

fn theme_button(view: &HaicoView, _: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let current = view.config.theme.clone();
    let app = cx.entity().downgrade();
    Button::new("theme")
        .ghost()
        .small()
        .icon(Icon::new(Mdi::ThemeLightDark))
        .tooltip("Theme")
        .dropdown_menu_with_anchor(Anchor::BottomLeft, move |mut menu, _, _| {
            menu = menu.label("Theme");
            for (value, label) in [("system", "System"), ("light", "Light"), ("dark", "Dark")] {
                let app = app.clone();
                menu = menu.item(PopupMenuItem::new(label).checked(current == value).on_click(move |_, window, cx| {
                    _ = app.update(cx, |this, cx| this.set_theme(value, window, cx));
                }));
            }
            menu
        })
}

/// Local midnight in ms since the epoch, so chats group by the user's days rather than UTC's.
fn start_of_today() -> u64 {
    let now = now_ms() as i64 + local_offset_ms();
    (now - now.rem_euclid(MS_PER_DAY as i64) - local_offset_ms()) as u64
}

/// The local time zone's offset from UTC, from the OS.
#[cfg(windows)]
fn local_offset_ms() -> i64 {
    #[repr(C)]
    struct TimeZoneInformation {
        bias: i32,
        standard_name: [u16; 32],
        standard_date: [u16; 8],
        standard_bias: i32,
        daylight_name: [u16; 32],
        daylight_date: [u16; 8],
        daylight_bias: i32,
    }
    unsafe extern "system" {
        fn GetTimeZoneInformation(info: *mut TimeZoneInformation) -> u32;
    }
    let mut info: TimeZoneInformation = unsafe { std::mem::zeroed() };
    // 2 is TIME_ZONE_ID_DAYLIGHT: summer time is in effect.
    let which = unsafe { GetTimeZoneInformation(&mut info) };
    let bias = info.bias + if which == 2 { info.daylight_bias } else { info.standard_bias };
    -(bias as i64) * 60_000
}

#[cfg(not(windows))]
fn local_offset_ms() -> i64 {
    0
}

fn day_group(ms: u64, today: u64) -> &'static str {
    if ms >= today {
        "Today"
    } else if ms + MS_PER_DAY >= today {
        "Yesterday"
    } else if ms + 7 * MS_PER_DAY >= today {
        "Previous 7 days"
    } else if ms + 30 * MS_PER_DAY >= today {
        "Previous 30 days"
    } else {
        "Older"
    }
}
