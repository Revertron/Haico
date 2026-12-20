//! The sidebar: new chat or project, search, the chats and projects by day, settings and theme.

use super::{HaicoView, Mdi, Palette, icon, icon_btn, pulse, settings};
use crate::controller::UiCmd;
use crate::store::now_ms;
use gpui_kit::component::{
    Icon, Sizable as _, h_flex,
    button::{Button, ButtonVariant, ButtonVariants as _},
    input::{Input, InputEvent, InputState},
    menu::{DropdownMenu as _, PopupMenuItem},
    WindowExt as _,
};
use gpui_kit::{prelude::FluentBuilder as _, *};

const MS_PER_DAY: u64 = 86_400_000;

pub fn render(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    div()
        .w(px(264.))
        .flex_none()
        .h_full()
        .flex()
        .flex_col()
        .pt(px(10.))
        .pb(px(10.))
        .pl(px(12.))
        .pr(px(10.))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .h(px(40.))
                .pl(px(6.))
                .pr(px(4.))
                .mb(px(6.))
                .child(icon(Mdi::Chat, 22.).text_color(p.accent_text))
                .child(div().text_size(px(16.)).font_weight(FontWeight::SEMIBOLD).child("Haico"))
                .child(div().flex_1())
                .child(icon_btn("collapse", Mdi::DockLeft, 18., &p).on_click(cx.listener(|this, _, _, cx| {
                    this.sidebar_open = false;
                    cx.notify();
                }))),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.))
                .mb(px(14.))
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
                        .on_click(cx.listener(|this, _, _, _| this.new_project())),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(10.))
                        .h(px(36.))
                        .px(px(10.))
                        .rounded(px(4.5))
                        .hover(move |s| s.bg(p.hover))
                        .child(icon(Mdi::Magnify, 18.).text_color(p.text_2))
                        .child(div().flex_1().child(Input::new(&view.search).appearance(false).small())),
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
                .pt(px(8.))
                .mt(px(8.))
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
        .gap(px(10.))
        .h(px(36.))
        .px(px(10.))
        .rounded(px(4.5))
        .cursor_pointer()
        .hover(move |s| s.bg(hover))
        .child(icon(name, 18.).text_color(p.text_2))
}

fn chat_list(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    let query = view.filter.trim();
    let mut list = div().id("chat-list").flex_1().min_h_0().overflow_y_scroll().flex().flex_col();
    let shown: Vec<_> = view.chats.iter().filter(|c| query.is_empty() || c.title.to_lowercase().contains(query)).collect();
    if shown.is_empty() {
        let text = if query.is_empty() { "No chats yet." } else { "No chats match." };
        return list.child(div().p(px(10.)).text_size(px(13.)).text_color(p.muted).child(text));
    }
    let today = start_of_today();
    let mut group = "";
    for chat in shown {
        let label = day_group(chat.updated, today);
        if label != group {
            group = label;
            list = list.child(
                div().text_size(px(12.5)).text_color(p.muted).pt(px(12.)).px(px(10.)).pb(px(4.)).child(label),
            );
        }
        let active = view.chat.as_ref().is_some_and(|c| c.id == chat.id);
        let id = chat.id.clone();
        let row = SharedString::from(format!("chat-row-{}", chat.id));
        let look = if chat.project.is_some() { Mdi::CodeBlockBraces } else { Mdi::Message };
        let folder = chat.project.as_ref().map(|d| d.display().to_string());
        list = list.child(
            div()
                .id(SharedString::from(format!("chat-{}", chat.id)))
                .when_some(folder, |d, folder| {
                    d.tooltip(move |window, cx| {
                        gpui_kit::component::tooltip::Tooltip::new(folder.clone()).build(window, cx)
                    })
                })
                .group(row.clone())
                .relative()
                .flex()
                .flex_none()
                .items_center()
                .h(px(34.))
                .pl(px(10.))
                .pr(px(4.))
                .rounded(px(4.5))
                .cursor_pointer()
                .text_color(p.text_2)
                .hover(move |s| s.bg(p.hover).text_color(p.text))
                .when(active, |d| d.bg(p.active).text_color(p.text).font_weight(FontWeight::MEDIUM))
                .on_click(cx.listener(move |this, _, _, _| this.open_chat(id.clone())))
                .child(icon(look, 16.).flex_none().mr(px(8.)))
                .child(div().flex_1().min_w_0().truncate().child(chat.title.clone()))
                .when(chat.busy, |d| {
                    let dot = div().flex_none().size(px(8.)).mr(px(8.)).rounded_full().bg(p.accent_text);
                    d.child(pulse(dot, SharedString::from(format!("busy-{}", chat.id)), 0.))
                })
                .child(
                    div()
                        .flex_none()
                        .opacity(0.)
                        .group_hover(row, |s| s.opacity(1.))
                        .child(chat_menu(format!("chat-more-{}", chat.id), chat.id.clone(), cx)),
                ),
        );
    }
    list
}

/// The "…" button with a chat's actions: rename, export, delete.
pub fn chat_menu(id: String, chat_id: String, cx: &mut Context<HaicoView>) -> impl IntoElement + use<> {
    let view = cx.entity().downgrade();
    let danger = super::palette(cx).danger;
    Button::new(SharedString::from(id))
        .ghost()
        .xsmall()
        .icon(Icon::new(Mdi::Dots))
        .tooltip("More")
        .dropdown_menu(move |menu, _, _| {
            let (v1, v2, v3) = (view.clone(), view.clone(), view.clone());
            let (c1, c2, c3) = (chat_id.clone(), chat_id.clone(), chat_id.clone());
            menu.item(PopupMenuItem::new("Rename").icon(Icon::new(Mdi::Pencil)).on_click(move |_, window, cx| {
                _ = v1.update(cx, |this, cx| rename_chat(this, &c1, window, cx));
            }))
            .item(PopupMenuItem::new("Export as Markdown").icon(Icon::new(Mdi::Export)).on_click(move |_, _, cx| {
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
        })
}

fn rename_chat(view: &mut HaicoView, id: &str, window: &mut Window, cx: &mut Context<HaicoView>) {
    let Some(chat) = view.chats.iter().find(|c| c.id == id) else { return };
    let heading = if chat.project.is_some() { "Rename project" } else { "Rename chat" };
    let input = cx.new(|cx| InputState::new(window, cx).default_value(chat.title.clone()));
    let app = cx.entity().downgrade();
    let id = id.to_string();
    let commit = {
        let (input, app, id) = (input.clone(), app.clone(), id.clone());
        move |window: &mut Window, cx: &mut App| {
            let title = input.read(cx).value().to_string();
            _ = app.update(cx, |this, _| this.send(UiCmd::RenameChat { id: id.clone(), title }));
            window.close_dialog(cx);
        }
    };
    let on_enter = commit.clone();
    cx.subscribe_in(&input, window, move |_, _, event: &InputEvent, window, cx| {
        if let InputEvent::PressEnter { .. } = event {
            on_enter(window, cx);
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
                    .child(Button::new("rename").primary().label("Rename").on_click(move |_, window, cx| commit(window, cx))),
            )
    });
}

fn delete_chat(view: &mut HaicoView, id: &str, window: &mut Window, cx: &mut Context<HaicoView>) {
    let Some(chat) = view.chats.iter().find(|c| c.id == id) else { return };
    let (heading, text) = match &chat.project {
        Some(dir) => (
            "Delete project?",
            format!("The conversation “{}” will be deleted for good. The folder {} and its files are not touched.", chat.title, dir.display()),
        ),
        None => ("Delete chat?", format!("“{}” will be deleted for good.", chat.title)),
    };
    let app = cx.entity().downgrade();
    let id = id.to_string();
    window.open_alert_dialog(cx, move |alert, _, _| {
        let (app, id) = (app.clone(), id.clone());
        alert
            .title(heading)
            .description(text.clone())
            .confirm()
            .ok_text("Delete")
            .ok_variant(ButtonVariant::Danger)
            .on_ok(move |_, window, cx| {
                _ = app.update(cx, |this, cx| {
                    this.send(UiCmd::DeleteChat { id: id.clone() });
                    if this.chat.as_ref().is_some_and(|c| c.id == id) {
                        this.new_chat(window, cx);
                    }
                });
                true
            })
    });
}

fn theme_button(view: &HaicoView, _: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let current = view.config.theme.clone();
    let app = cx.entity().downgrade();
    Button::new("theme")
        .ghost()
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
