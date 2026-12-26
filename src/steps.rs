//! What `view_page` does in a page before it takes the picture (`page.rs`): clicks, typing and the
//! like, as a call lists them.

use serde_json::{Value, json};

/// Finds a step's element in the page.
pub const FIND: &str = include_str!("steps.js");

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Click(String),
    Hover(String),
    /// A text, and the field it goes into; the one with the focus when there is none.
    Type(String, Option<String>),
    Press(Key),
    ScrollTo(String),
    WaitFor(String),
}

/// A key as the browser wants to hear of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Key {
    /// As the call has it, such as "Shift+Tab".
    name: String,
    key: String,
    code: String,
    /// Windows' number for it, which scripts still read as `keyCode`.
    number: u32,
    /// What it types; nothing for a key that only does something.
    text: String,
    modifiers: u32,
}

const KINDS: &str = "click, hover, type (with into), press, scroll_to or wait_for";

pub fn schema() -> Value {
    let text = |about: &str| json!({ "type": "string", "description": about });
    json!({
        "type": "array",
        "description": "What to do in the page before the screenshots, in this order, at every width; one thing in each",
        "items": {
            "type": "object",
            "properties": {
                "click": text("A CSS selector, or the text on a button or link"),
                "hover": text("The same, to point at it"),
                "type": text("A text to put in a field in place of what it has, or the option of a select. Say which with into"),
                "into": text("With type: the field, as a CSS selector"),
                "press": text("A key, such as \"Enter\", \"Escape\", \"Tab\" or \"Ctrl+K\""),
                "scroll_to": text("A CSS selector"),
                "wait_for": text("A CSS selector, or a text, that is to show up first")
            }
        }
    })
}

/// The steps of a call. Err names the one that can't be read.
pub fn read(args: &Value) -> Result<Vec<Step>, String> {
    let given = match &args["steps"] {
        Value::Null => return Ok(Vec::new()),
        Value::Array(list) => list.as_slice(),
        one => std::slice::from_ref(one),
    };
    given.iter().map(step).collect()
}

fn step(given: &Value) -> Result<Step, String> {
    let bad = |why: &str| Err(format!("The step {given} can't be done: {why}."));
    let Some(fields) = given.as_object() else {
        return bad(&format!("each has to be an object such as {{\"click\": \"#menu\"}}, with one of {KINDS}"));
    };
    let mut fields: Vec<(&str, &Value)> = fields.iter().filter(|(_, v)| !v.is_null()).map(|(k, v)| (k.as_str(), v)).collect();
    // What `into` belongs to is the other one.
    let into = fields.iter().position(|(k, _)| *k == "into").map(|i| fields.remove(i).1);
    let [(kind, value)] = fields[..] else { return bad(&format!("it needs exactly one of {KINDS}")) };
    // A number to type is still a text.
    let value = value.as_str().map_or_else(|| if value.is_number() { value.to_string() } else { String::new() }, String::from);
    let name = value.trim().to_string();
    if name.is_empty() && kind != "type" {
        return bad(&format!("{kind} needs a text"));
    }
    match kind {
        "click" => Ok(Step::Click(name)),
        "hover" => Ok(Step::Hover(name)),
        "type" => {
            let into = into.and_then(Value::as_str).map(str::trim).filter(|i| !i.is_empty());
            Ok(Step::Type(value, into.map(String::from)))
        }
        "press" => match key(&name) {
            Some(key) => Ok(Step::Press(key)),
            None => bad("there is no such key"),
        },
        "scroll_to" => Ok(Step::ScrollTo(name)),
        "wait_for" => Ok(Step::WaitFor(name)),
        _ => bad(&format!("it needs exactly one of {KINDS}")),
    }
}

impl std::fmt::Display for Step {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Step::Click(at) => write!(f, "click {at}"),
            Step::Hover(at) => write!(f, "hover {at}"),
            Step::Type(text, Some(into)) => write!(f, "type {text:?} into {into}"),
            Step::Type(text, None) => write!(f, "type {text:?}"),
            Step::Press(key) => write!(f, "press {}", key.name),
            Step::ScrollTo(at) => write!(f, "scroll to {at}"),
            Step::WaitFor(at) => write!(f, "wait for {at}"),
        }
    }
}

/// A key by its name, with what is held down along with it before a +.
pub fn key(name: &str) -> Option<Key> {
    let (mut modifiers, mut rest) = (0, name);
    // The last + may be the key itself.
    while let Some((held, after)) = rest.split_once('+').filter(|(held, after)| !held.is_empty() && !after.is_empty()) {
        modifiers |= match held.trim().to_lowercase().as_str() {
            "alt" => 1,
            "ctrl" | "control" => 2,
            "meta" | "cmd" | "win" => 4,
            "shift" => 8,
            _ => return None,
        };
        rest = after.trim();
    }
    let (key, code, number, text) = match rest.to_lowercase().as_str() {
        "enter" | "return" => ("Enter", "Enter", 13, "\r"),
        "escape" | "esc" => ("Escape", "Escape", 27, ""),
        "tab" => ("Tab", "Tab", 9, ""),
        "space" | " " => (" ", "Space", 32, " "),
        "backspace" => ("Backspace", "Backspace", 8, ""),
        "delete" | "del" => ("Delete", "Delete", 46, ""),
        "home" => ("Home", "Home", 36, ""),
        "end" => ("End", "End", 35, ""),
        "pageup" => ("PageUp", "PageUp", 33, ""),
        "pagedown" => ("PageDown", "PageDown", 34, ""),
        "arrowleft" | "left" => ("ArrowLeft", "ArrowLeft", 37, ""),
        "arrowup" | "up" => ("ArrowUp", "ArrowUp", 38, ""),
        "arrowright" | "right" => ("ArrowRight", "ArrowRight", 39, ""),
        "arrowdown" | "down" => ("ArrowDown", "ArrowDown", 40, ""),
        _ => {
            let mut chars = rest.chars();
            let (Some(c), None) = (chars.next(), chars.next()) else { return None };
            let upper = c.to_ascii_uppercase();
            let code = match upper {
                'A'..='Z' => format!("Key{upper}"),
                '0'..='9' => format!("Digit{upper}"),
                _ => String::new(),
            };
            let number = if upper.is_ascii_alphanumeric() { upper as u32 } else { 0 };
            // Shift makes it a capital. Shortcuts are written with one, but scripts are told of a `k`
            // for Ctrl+K, which types nothing.
            let key = match (modifiers & 8 != 0, modifiers & 7 != 0) {
                (true, _) => upper,
                (false, true) => c.to_ascii_lowercase(),
                (false, false) => c,
            };
            let key = key.to_string();
            let text = if modifiers & 7 != 0 { String::new() } else { key.clone() };
            return Some(Key { name: name.into(), key, code, number, text, modifiers });
        }
    };
    let text = if modifiers & 7 != 0 { "" } else { text };
    Some(Key { name: name.into(), key: key.into(), code: code.into(), number, text: text.into(), modifiers })
}

impl Key {
    /// It going down, and up again, for `Input.dispatchKeyEvent`.
    pub fn events(&self) -> [Value; 2] {
        // Without a text the browser is to be told that there is none.
        let down = if self.text.is_empty() { "rawKeyDown" } else { "keyDown" };
        [down, "keyUp"].map(|kind| {
            let mut event = json!({
                "type": kind, "key": self.key, "code": self.code, "windowsVirtualKeyCode": self.number, "modifiers": self.modifiers
            });
            if kind == "keyDown" {
                event["text"] = json!(self.text);
            }
            event
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_read_as_models_write_them() {
        let one = |v: Value| read(&json!({ "steps": v })).map(|s| s.iter().map(Step::to_string).collect::<Vec<_>>().join("; "));
        assert_eq!(one(Value::Null).unwrap(), "");
        let all = json!([
            { "click": " #menu " }, { "type": "a b ", "into": "#q" }, { "type": 5, "into": null }, { "type": "" }, { "press": "ctrl+k" },
            { "hover": "Menu", "click": null }, { "scroll_to": "footer" }, { "wait_for": ".done" }
        ]);
        let shown = r##"click #menu; type "a b " into #q; type "5"; type ""; press ctrl+k; hover Menu; scroll to footer; wait for .done"##;
        assert_eq!(one(all).unwrap(), shown);
        assert_eq!(one(json!({ "click": "a" })).unwrap(), "click a");
        for bad in [
            json!(["#menu"]), json!([{}]), json!([{ "click": "a", "press": "Enter" }]), json!([{ "click": "" }]), json!([{ "tap": "a" }]),
            json!([{ "press": "Entr" }]), json!([{ "into": "#q" }]),
        ] {
            assert!(one(bad.clone()).unwrap_err().contains("can't be done"), "{bad}");
        }
    }

    #[test]
    fn keys_go_by_their_names() {
        let read = |name: &str| key(name).map(|k| (k.key, k.code, k.number, k.text, k.modifiers));
        let is = |key: &str, code: &str, number, text: &str, held| Some((key.to_string(), code.to_string(), number, text.to_string(), held));
        assert_eq!(read("Enter"), is("Enter", "Enter", 13, "\r", 0));
        assert_eq!(read("Shift+Tab"), is("Tab", "Tab", 9, "", 8));
        assert_eq!(read("a"), is("a", "KeyA", 65, "a", 0));
        assert_eq!(read("Shift+a"), is("A", "KeyA", 65, "A", 8));
        assert_eq!(read("A"), is("A", "KeyA", 65, "A", 0));
        assert_eq!(read("Ctrl+K"), is("k", "KeyK", 75, "", 2));
        assert_eq!(read("Ctrl+Shift+K"), is("K", "KeyK", 75, "", 10));
        assert_eq!(read("+"), is("+", "", 0, "+", 0));
        assert_eq!(read("Ctrl++"), is("+", "", 0, "", 2));
        assert_eq!((read("F13x"), read("Hyper+a"), read("")), (None, None, None));
    }
}
