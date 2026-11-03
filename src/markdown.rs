//! Markdown to HTML for the transcript.
//!
//! The model's text is untrusted: raw HTML in it is shown as text, never parsed, and links
//! only keep http(s)/mailto targets (the shell opens those in the system browser).
//!
//! Formulas (`$…$`, `$$…$$`, `\(…\)`, `\[…\]`) come out as `<span class="math">` holding
//! the TeX as text; the page typesets them with KaTeX.

use pulldown_cmark::{CodeBlockKind, CowStr, Event, Options, Parser, Tag, TagEnd, html};
use std::borrow::Cow;

pub fn to_html(text: &str) -> String {
    let options =
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS | Options::ENABLE_MATH;
    let text = &*latex_delimiters(text);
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
        Event::InlineMath(tex) => Event::Html(CowStr::from(format!("<span class=\"math\">{}</span>", escape(&tex)))),
        Event::DisplayMath(tex) => {
            Event::Html(CowStr::from(format!("<span class=\"math display\">{}</span>", escape(tex.trim()))))
        }
        Event::SoftBreak if !in_code => Event::SoftBreak,
        other => other,
    });
    let mut out = String::with_capacity(text.len() * 3 / 2);
    html::push_html(&mut out, events);
    out
}

/// Rewrites LaTeX's `\(…\)` and `\[…\]`, which models use as often as dollars, to `$…$` and
/// `$$…$$`: to Markdown they are only escaped brackets. Code spans and fenced blocks are left
/// alone, and an opener with no closer yet (a reply still streaming) stays as it is.
fn latex_delimiters(text: &str) -> Cow<'_, str> {
    if !text.contains("\\(") && !text.contains("\\[") {
        return Cow::Borrowed(text);
    }
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut copied = 0;
    let mut i = 0;
    let mut line_start = true;
    let mut fence: Option<(u8, usize)> = None;
    while i < b.len() {
        if line_start {
            line_start = false;
            let line_end = text[i..].find('\n').map_or(b.len(), |n| i + n + 1);
            let line = text[i..line_end].trim();
            let run = |c: u8| line.bytes().take_while(|&x| x == c).count();
            let opener = [b'`', b'~'].into_iter().map(|c| (c, run(c))).find(|&(_, n)| n >= 3);
            let in_fence = match (fence, opener) {
                (None, Some(open)) => {
                    fence = Some(open);
                    true
                }
                (Some((c, n)), Some((oc, on))) if c == oc && on >= n && on == line.len() => {
                    fence = None;
                    true
                }
                (Some(_), _) => true,
                (None, None) => false,
            };
            if in_fence {
                i = line_end;
                line_start = true;
                continue;
            }
        }
        match b[i] {
            b'\n' => {
                line_start = true;
                i += 1;
            }
            b'`' => {
                // A code span ends at the next run of exactly as many backticks.
                let n = b[i..].iter().take_while(|&&c| c == b'`').count();
                let mut j = i + n;
                i += n;
                while j < b.len() {
                    let m = b[j..].iter().take_while(|&&c| c == b'`').count();
                    if m == n {
                        i = j + m;
                        break;
                    }
                    j += m.max(1);
                }
            }
            b'\\' if i + 1 < b.len() && (b[i + 1] == b'(' || b[i + 1] == b'[') => {
                let (close, dollars) = if b[i + 1] == b'(' { ("\\)", "$") } else { ("\\]", "$$") };
                let found = text[i + 2..].find(close).map(|n| i + 2 + n);
                // A blank line ends a paragraph, and the formula with it.
                match found.filter(|&end| !text[i + 2..end].contains("\n\n")) {
                    Some(end) => {
                        out.push_str(&text[copied..i]);
                        out.push_str(dollars);
                        out.push_str(text[i + 2..end].trim());
                        out.push_str(dollars);
                        i = end + 2;
                        copied = i;
                    }
                    None => i += 2,
                }
            }
            // `\\` is an escaped backslash, so `\\[` opens nothing.
            b'\\' => i += 2,
            _ => i += 1,
        }
    }
    out.push_str(&text[copied.min(b.len())..]);
    Cow::Owned(out)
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
    fn dollar_math() {
        let out = to_html("Euler: $e^{i\\pi} + 1 = 0$.\n\n$$\n\\int_0^1 x\\,dx < \\tfrac12\n$$");
        assert!(out.contains("<span class=\"math\">e^{i\\pi} + 1 = 0</span>"), "{out}");
        assert!(out.contains("<span class=\"math display\">\\int_0^1 x\\,dx &lt; \\tfrac12</span>"), "{out}");
    }

    #[test]
    fn latex_delimiters_become_math() {
        let out = to_html("Inline \\( a_1 \\) and\n\\[\nx = \\frac{1}{2}\n\\]");
        assert!(out.contains("<span class=\"math\">a_1</span>"), "{out}");
        assert!(out.contains("<span class=\"math display\">x = \\frac{1}{2}</span>"), "{out}");
    }

    #[test]
    fn latex_delimiters_skip_code() {
        let text = "`\\(x\\)` and\n```\n\\[y\\]\n```\n";
        assert_eq!(latex_delimiters(text), text);
        assert_eq!(latex_delimiters("a \\\\[b\\]"), "a \\\\[b\\]");
        assert_eq!(latex_delimiters("open \\[ x"), "open \\[ x");
    }

    #[test]
    fn prices_are_not_math() {
        let out = to_html("It costs $5 and $10.");
        assert!(!out.contains("class=\"math"), "{out}");
    }

    #[test]
    fn think_tags_split() {
        assert_eq!(split_think("<think>hm</think>\n\nAnswer"), (Some("hm"), "Answer"));
        assert_eq!(split_think("<think>still"), (Some("still"), ""));
        assert_eq!(split_think("plain"), (None, "plain"));
    }
}
