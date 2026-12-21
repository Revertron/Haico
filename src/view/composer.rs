//! The composer under the transcript, with its option chips, and the status bar under it.

use super::{HaicoView, Mdi, Palette, format_tokens, icon, icon_btn, settings, transcript::{COLUMN, SIDE}};
use crate::controller::UiCmd;
use crate::gate::{Answer, Approval};
use crate::store::{Mode, Policy, ServerKind, policy};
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
const EFFORTS: [(&str, &str, &str); 5] = [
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
const PROJECT_TOOLS: [(&str, &str, &str, Mdi); 8] = [
    ("list_dir", "List folders", "See what is in a folder", Mdi::Folder),
    ("glob", "Find files", "By name pattern", Mdi::FolderSearch),
    ("grep", "Search contents", "Regular expressions across files", Mdi::FileSearch),
    ("read_file", "Read files", "", Mdi::FileDocument),
    ("edit_file", "Edit files", "Replace part of a file", Mdi::Pencil),
    ("write_file", "Write files", "Create or replace whole files", Mdi::FilePlus),
    ("run_command", "Run commands", "In the shell set in Settings", Mdi::Console),
    ("run_background", "Background jobs", "Dev servers, watchers; reading and stopping them never asks", Mdi::Console),
];

const POLICIES: [(Policy, &str); 3] = [(Policy::Allow, "Allow"), (Policy::Ask, "Ask"), (Policy::Deny, "Deny")];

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
            .when_some(view.approval().cloned(), |d, approval| d.child(approval_panel(view, approval, &p, cx)))
            .child(
                div()
                    .border_1()
                    .border_color(if view.composer_focused { p.faint } else { p.border_strong })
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
                        div()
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

fn attachments(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    div().flex().flex_wrap().gap(px(8.)).pt(px(10.)).px(px(12.)).children(view.attachments.iter().map(|a| {
        let id = a.id;
        let name = a.name.clone();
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
    let send = div()
        .id("send")
        .size(px(30.))
        .ml(px(4.))
        .rounded(px(5.5))
        .flex()
        .items_center()
        .justify_center()
        .map(|d| {
            if busy {
                d.bg(p.text).text_color(p.bg).cursor_pointer().child(icon(Mdi::Stop, 15.))
            } else if empty {
                d.bg(p.hover).text_color(p.faint).child(icon(Mdi::ArrowUp, 19.))
            } else {
                let hover = p.accent_hover;
                d.bg(p.accent).text_color(rgb(0xffffff)).cursor_pointer().hover(move |s| s.bg(hover)).child(icon(Mdi::ArrowUp, 19.))
            }
        })
        .tooltip(move |window, cx| {
            gpui_kit::component::tooltip::Tooltip::new(if busy { "Stop" } else { "Send (Enter)" }).build(window, cx)
        })
        .on_click(cx.listener(|this, _, window, cx| this.submit(window, cx)));

    div()
        .flex()
        .items_center()
        .gap(px(4.))
        .pb(px(6.))
        .px(px(6.))
        .child(
            icon_btn("attach", Mdi::Paperclip, 19., "Attach images", &p)
                .on_click(cx.listener(|this, _, _, _| this.send(UiCmd::PickImages))),
        )
        .child(expert_menu(view, cx))
        .child(access_menu(view, &p, cx))
        .child(div().flex_1())
        .when(effort_shown(view), |d| d.child(effort_menu(view, &p, cx)))
        .child(model_menu(view, cx))
        .child(send)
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

/// Only LM Studio says which models reason; other servers' models get the chip either way.
fn effort_shown(view: &HaicoView) -> bool {
    let lmstudio = view.config.server(&view.opts.server).is_some_and(|s| matches!(s.kind, ServerKind::Lmstudio));
    !(lmstudio && view.current_model().is_some_and(|m| m.reasoning.is_empty()))
}

fn effort_menu(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let current = view.opts.effort.clone();
    let label = EFFORTS.iter().find(|e| Some(e.0) == current.as_deref()).map(|e| e.1).unwrap_or("Effort");
    let on = current.as_deref().is_some_and(|e| e != "none");
    let app = cx.entity().downgrade();
    chip("effort", Mdi::Lightbulb, label)
        .tooltip("Reasoning effort")
        .when(on, |b| b.text_color(p.accent_text))
        .dropdown_menu_with_anchor(Anchor::BottomRight, move |mut menu, _, _| {
            let pick = |value: Option<&'static str>| {
                let app = app.clone();
                move |_: &ClickEvent, _: &mut Window, cx: &mut App| {
                    _ = app.update(cx, |this, cx| {
                        this.opts.effort = value.map(str::to_string);
                        cx.notify();
                    });
                }
            };
            menu = menu
                .label("Reasoning effort")
                .item(two_line("Model default".into(), "Nothing is sent".into()).checked(current.is_none()).on_click(pick(None)))
                .separator();
            for (value, label, sub) in EFFORTS {
                menu = menu.item(
                    two_line(label.into(), sub.into()).checked(current.as_deref() == Some(value)).on_click(pick(Some(value))),
                );
            }
            menu
        })
}

/// The mode and every tool's policy. The chip names the mode, since it decides who answers.
fn access_menu(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let auto = view.opts.mode == Mode::Auto;
    let app = cx.entity().downgrade();
    let trigger = chip("access", if auto { Mdi::Robot } else { Mdi::Hand }, if auto { "Auto" } else { "Manual" })
        .tooltip("Tools, and who approves them")
        .when(auto, |b| b.text_color(p.accent_text));
    Popover::new("access-menu").trigger(trigger).content(move |_, _, cx| {
        let p = super::palette(cx);
        let popover = cx.entity();
        let Some(view) = app.upgrade() else { return div() };
        let this = view.read(cx);
        let (mode, policies) = (this.opts.mode, this.opts.policies.clone());
        let project = this.chat.as_ref().is_some_and(|c| c.project.is_some());
        let weak = view.downgrade();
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
                    Mode::Manual => "Tools set to Ask wait for your answer.",
                    Mode::Auto => {
                        "Tools set to Ask are reviewed by the model, which sees only the call and refuses unsafe ones."
                    }
                }),
            );
        let rows = |mut list: Div, tools: &[(&'static str, &'static str, &'static str, Mdi)]| {
            for &(name, label, sub, look) in tools {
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
        list = rows(list.child(menu_sep(&p)).child(menu_label("Web", &p)), &WEB_TOOLS);
        // A project's list is long enough to reach the window's bottom; the search settings
        // stay one click away in Settings.
        if project {
            return rows(list.child(menu_sep(&p)).child(menu_label("Project", &p)), &PROJECT_TOOLS);
        }
        let app = view.downgrade();
        list.child(menu_sep(&p)).child(menu_row("web-settings".into(), Some(Mdi::Cog), "Search settings…", "", &p).on_click(
            move |_, window, cx| {
                // Closed first: left open, the menu stayed on top of the settings dialog.
                popover.update(cx, |s, cx| s.dismiss(window, cx));
                _ = app.update(cx, |this, cx| this.open_settings(settings::Tab::Web, window, cx));
            },
        ))
    })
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
    id: &'static str,
    options: &[(T, &'static str)],
    value: T,
    height: Pixels,
    p: &Palette,
    pick: impl Fn(T) -> F,
) -> impl IntoElement {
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
                .child(div().flex_1().min_w_0().truncate().font_weight(FontWeight::MEDIUM).child(approval.title.clone()))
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
                .font_family("Cascadia Mono")
                .child(detail),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.))
                .child(Button::new("approve").small().primary().label("Allow once").on_click(cx.listener(
                    |this, _, window, cx| this.answer(Answer::Allow, window, cx),
                )))
                .child(Button::new("approve-all").small().label(approval.allow_all.clone()).on_click(cx.listener(
                    |this, _, window, cx| this.answer(Answer::AllowAll, window, cx),
                )))
                .child(div().flex_1().min_w(px(120.)).child(Input::new(&view.reject_note).small()))
                .child(Button::new("reject").small().danger().label("Reject").on_click(cx.listener(|this, _, window, cx| {
                    let note = this.reject_note.read(cx).value().to_string();
                    this.answer(Answer::Reject(note), window, cx)
                }))),
        )
}

/// A unified diff, one colored line each.
fn diff_lines(diff: &str, p: &Palette) -> impl IntoElement {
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
    Popover::new("model-menu")
        .anchor(Anchor::BottomRight)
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
                menu = menu.child(div().px(px(4.)).pt(px(4.)).pb(px(6.)).child(Input::new(&this.model_search).small()));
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
            let mut rows = div().id("model-list").max_h(px(380.)).overflow_y_scroll().flex().flex_col();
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
                .filter(|m| query.is_empty() || m.name.to_lowercase().contains(&query) || m.id.to_lowercase().contains(&query))
                .collect();
            for m in &shown {
                let mut sub: Vec<String> = [m.params.clone(), m.quant.clone()].into_iter().flatten().collect();
                if let Some(n) = m.context_length {
                    sub.push(format!("{} ctx", format_tokens(n)));
                }
                let sub = if sub.is_empty() && m.name != m.id { m.id.clone() } else { sub.join(" · ") };
                let mut title = div().flex().items_center().gap(px(6.)).child(m.name.clone());
                if m.loaded {
                    title = title.child(badge("loaded", false, &p));
                }
                if m.vision {
                    title = title.child(badge("vision", true, &p));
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
            menu = menu.child(rows);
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

fn status_bar(view: &HaicoView, p: &Palette, cx: &mut Context<HaicoView>) -> impl IntoElement {
    let p = *p;
    let info = view.current_model();
    let mut bits = Vec::new();
    if let Some(m) = info {
        bits.extend(m.params.clone());
        bits.extend(m.quant.clone());
        if let Some(n) = m.context_length {
            bits.push(format!("{} context", format_tokens(n)));
        }
        if m.vision {
            bits.push("vision".into());
        }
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

    let meter = info.and_then(|m| m.context_length).zip(view.chat.as_ref().and_then(|c| c.context_tokens)).map(
        |(window, used)| {
            let pct = (used * 100 / window.max(1)).min(100);
            let fill = if pct >= 90 {
                p.danger
            } else if pct >= 70 {
                p.warn
            } else {
                p.plus
            };
            div()
                .flex()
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
        },
    );

    div()
        .flex()
        .items_center()
        .gap(px(14.))
        .h(px(26.))
        .pt(px(4.))
        .text_size(px(12.5))
        .text_color(p.muted)
        .child(server)
        .child(div().whitespace_nowrap().child(bits.join(" · ")))
        .child(div().flex_1())
        .children(meter)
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
    div().h(px(1.)).bg(p.border).mx(px(4.)).my(px(5.))
}
