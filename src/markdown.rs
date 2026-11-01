//! Markdown to HTML for the transcript.
//!
//! The model's text is untrusted: raw HTML in it is shown as text, never parsed, and links
//! only keep http(s)/mailto targets (the shell opens those in the system browser).

use pulldown_cmark::{CodeBlockKind, CowStr, Event, Options, Parser, Tag, TagEnd, html};

pub fn to_html(text: &str) -> String {
    let options = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let mut in_code = false;
    // Servo numbers every <ol> item "0.", so ordered lists carry their numbers as text.
    // One entry per open list: the next number for an ordered one, None for a bullet one.
    let mut lists: Vec<Option<u64>> = Vec::new();
    let events = Parser::new_ext(text, options).map(|event| match event {
        Event::Start(Tag::List(start)) => {
            lists.push(start);
            Event::Html(CowStr::from(if start.is_some() { "<ol class=\"num\">" } else { "<ul>" }))
        }
        Event::End(TagEnd::List(ordered)) => {
            lists.pop();
            Event::Html(CowStr::from(if ordered { "</ol>" } else { "</ul>" }))
        }
        Event::Start(Tag::Item) => match lists.last_mut() {
            Some(Some(n)) => {
                let html = format!("<li><span class=\"li-n\">{n}.</span>");
                *n += 1;
                Event::Html(CowStr::from(html))
            }
            _ => Event::Html(CowStr::from("<li>")),
        },
        Event::End(TagEnd::Item) => Event::Html(CowStr::from("</li>")),
        Event::Html(raw) | Event::InlineHtml(raw) => Event::Text(raw),
        Event::Start(Tag::Link { link_type, dest_url, title, id }) => {
            let safe = ["http://", "https://", "mailto:"].iter().any(|p| dest_url.to_ascii_lowercase().starts_with(p));
            let dest_url = if safe { dest_url } else { CowStr::from("") };
            Event::Start(Tag::Link { link_type, dest_url, title, id })
        }
        Event::Start(Tag::Image { dest_url, .. }) => {
            // No remote images: the page would fetch them as it renders.
            Event::Text(CowStr::from(format!("[image: {dest_url}]")))
        }
        Event::End(TagEnd::Image) => Event::Text(CowStr::from("")),
        Event::Start(Tag::CodeBlock(kind)) => {
            in_code = true;
            let lang = match kind {
                CodeBlockKind::Fenced(lang) => lang.split_whitespace().next().unwrap_or("").to_string(),
                CodeBlockKind::Indented => String::new(),
            };
            let label = if lang.is_empty() { "code".to_string() } else { escape(&lang) };
            Event::Html(CowStr::from(format!(
                "<div class=\"code\"><div class=\"code-head\"><span>{label}</span>\
                 <button class=\"code-copy i-content-copy\" title=\"Copy\"></button></div><pre><code>"
            )))
        }
        Event::End(TagEnd::CodeBlock) => {
            in_code = false;
            Event::Html(CowStr::from("</code></pre></div>"))
        }
        Event::SoftBreak if !in_code => Event::SoftBreak,
        other => other,
    });
    let mut out = String::with_capacity(text.len() * 3 / 2);
    html::push_html(&mut out, events);
    out
}

pub fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

/// Splits a `<think>…</think>` preamble off content, for servers that leave the model's
/// reasoning inline instead of in a field of its own. An unclosed tag is reasoning still
/// being written.
pub fn split_think(content: &str) -> (Option<&str>, &str) {
    let trimmed = content.trim_start();
    let Some(rest) = trimmed.strip_prefix("<think>") else {
        return (None, content);
    };
    match rest.find("</think>") {
        Some(end) => (Some(&rest[..end]), rest[end + "</think>".len()..].trim_start()),
        None => (Some(rest), ""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_html_is_text() {
        let out = to_html("hi <script>alert(1)</script>");
        assert!(!out.contains("<script>"), "{out}");
        assert!(out.contains("&lt;script&gt;"), "{out}");
    }

    #[test]
    fn javascript_links_lose_their_target() {
        let out = to_html("[x](javascript:alert(1))");
        assert!(!out.contains("javascript:"), "{out}");
    }

    #[test]
    fn code_blocks_get_a_header() {
        let out = to_html("```rust\nfn main() {}\n```");
        assert!(out.contains("<span>rust</span>"), "{out}");
        assert!(out.contains("fn main() {}"), "{out}");
    }

    #[test]
    fn ordered_lists_carry_their_numbers() {
        let out = to_html("3. a\n4. b\n\n- x");
        assert!(out.contains("<span class=\"li-n\">3.</span>a"), "{out}");
        assert!(out.contains("<span class=\"li-n\">4.</span>b"), "{out}");
        assert!(out.contains("<ul>\n<li>x</li>") || out.contains("<ul><li>x</li>"), "{out}");
    }

    #[test]
    fn think_tags_split() {
        assert_eq!(split_think("<think>hm</think>\n\nAnswer"), (Some("hm"), "Answer"));
        assert_eq!(split_think("<think>still"), (Some("still"), ""));
        assert_eq!(split_think("plain"), (None, "plain"));
    }
}
