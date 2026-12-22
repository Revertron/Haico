//! Telling the user that a turn ended or needs them, when they are not looking at its chat: a
//! Windows notification while they are in another program, one in the window while they are in
//! another chat, and a mark on the chat's row until they open it.

use super::HaicoView;
use crate::controller::Why;
use gpui_kit::component::{WindowExt as _, notification::Notification};
use gpui_kit::*;

/// Haico's name to Windows, which files its notifications under it.
const APP_ID: &str = "Revertron.Haico";

/// Opens the chat of a Windows notification that is clicked.
pub fn listen(window: &Window, cx: &mut Context<HaicoView>) {
    let (window, view) = (window.window_handle(), cx.entity().downgrade());
    cx.on_system_notification_response(move |response, cx| {
        _ = window.update(cx, |_, window, cx| {
            window.activate_window();
            _ = view.update(cx, |this, _| this.open_chat(response.tag.to_string()));
        });
    });
}

impl HaicoView {
    pub fn on_attention(
        &mut self,
        chat_id: String,
        title: String,
        why: Why,
        text: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let away = !window.is_window_active();
        let open = self.chat.as_ref().is_some_and(|c| c.id == chat_id);
        if open && !away {
            return;
        }
        if matches!(why, Why::Done | Why::Failed) {
            self.unseen.insert(chat_id.clone());
        }
        if !self.config.notify {
            return;
        }
        let head = match why {
            Why::Done => "Finished",
            Why::Failed => "Failed",
            Why::Approval => "Needs your approval",
            Why::Question => "Asks you",
        };
        let body = if text.is_empty() { head.to_string() } else { format!("{head}: {text}") };
        if away {
            // Said here rather than at startup. It names the whole process, and a window opened
            // after that no longer belongs to a Haico pinned to the taskbar: it gets a button of
            // its own beside the pinned one.
            if !std::mem::replace(&mut self.named, true) {
                cx.set_app_identity(APP_ID, "Haico");
            }
            cx.show_system_notification(SystemNotification {
                tag: chat_id.into(),
                title: title.into(),
                body: body.into(),
                actions: Vec::new(),
            });
            window.request_attention();
            return;
        }
        let view = cx.entity().downgrade();
        let id = SharedString::from(chat_id.clone());
        // By chat, so a newer one takes the place of the last.
        let note = Notification::new().id1::<Why>(id).title(title).message(body).on_click(move |_, _, cx| {
            _ = view.update(cx, |this, _| this.open_chat(chat_id.clone()));
        });
        window.push_notification(note, cx);
    }

    /// The user is looking at the open chat: nothing has to say so any more.
    pub fn attended(&mut self, window: &Window, cx: &mut Context<Self>) {
        let Some(id) = self.chat.as_ref().map(|c| c.id.clone()).filter(|_| window.is_window_active()) else { return };
        if self.unseen.remove(&id) {
            cx.notify();
        }
        if self.named {
            cx.dismiss_system_notification(&id).detach();
        }
    }
}
