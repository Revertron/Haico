//! What the transcript needs from model text before gpui-kit's markdown view draws it.

use std::borrow::Cow;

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

/// Rewrites LaTeX's `\(…\)` and `\[…\]`, which models use as often as dollars, to `$…$` and
/// `$$…$$`: to Markdown they are only escaped brackets. Code spans and fenced blocks are left
/// alone, and an opener with no closer yet (a reply still streaming) stays as it is.
///
/// A display formula standing on lines of its own, `\[…\]` or a one-line `$$…$$`, becomes a
/// fenced `$$` block: written on one line, Markdown reads it as inline math in a paragraph,
/// and it would not be set apart and centered.
pub fn latex_delimiters(text: &str) -> Cow<'_, str> {
    if !text.contains("\\(") && !text.contains("\\[") && !text.contains("$$") {
        return Cow::Borrowed(text);
    }
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 16);
    let mut copied = 0;
    let mut i = 0;
    let mut line_start = true;
    let mut line_begin = 0;
    let mut fence: Option<(u8, usize)> = None;
    while i < b.len() {
        if line_start {
            line_start = false;
            line_begin = i;
            let line_end = text[i..].find('\n').map_or(b.len(), |n| i + n + 1);
            let line = text[i..line_end].trim();
            let run = |c: u8| line.bytes().take_while(|&x| x == c).count();
            // A `$$` fence carries no `$` after it; with one, the line is inline math.
            let opener = [(b'`', 3), (b'~', 3), (b'$', 2)]
                .into_iter()
                .map(|(c, min)| (c, run(c), min))
                .find(|&(c, n, min)| n >= min && (c != b'$' || !line[n..].contains('$')))
                .map(|(c, n, _)| (c, n));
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
            let alone = line.strip_prefix("$$").and_then(|l| l.strip_suffix("$$"));
            if let Some(tex) = alone.filter(|tex| !tex.trim().is_empty() && !tex.contains('$')) {
                let row = &text[i..line_end];
                let indent = &row[..row.len() - row.trim_start().len()];
                out.push_str(&text[copied..i]);
                push_fenced(&mut out, indent, tex.trim());
                if row.ends_with('\n') {
                    out.push('\n');
                }
                i = line_end;
                copied = i;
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
                let display = b[i + 1] == b'[';
                let close = if display { "\\]" } else { "\\)" };
                let found = text[i + 2..].find(close).map(|n| i + 2 + n);
                // A blank line ends a paragraph, and the formula with it.
                match found.filter(|&end| !text[i + 2..end].contains("\n\n")) {
                    Some(end) => {
                        let tex = text[i + 2..end].trim();
                        out.push_str(&text[copied..i]);
                        let before = &text[line_begin..i];
                        let line_end = text[end + 2..].find('\n').map_or(b.len(), |n| end + 2 + n);
                        if display && before.trim().is_empty() && text[end + 2..line_end].trim().is_empty() {
                            push_fenced(&mut out, before, tex);
                            i = line_end;
                        } else {
                            let dollars = if display { "$$" } else { "$" };
                            out.push_str(dollars);
                            out.push_str(tex);
                            out.push_str(dollars);
                            i = end + 2;
                        }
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

/// A `$$` block whose fences sit at `indent`, so it stays inside a list item it was in.
fn push_fenced(out: &mut String, indent: &str, tex: &str) {
    out.push_str("$$\n");
    out.push_str(indent);
    out.push_str(tex);
    out.push('\n');
    out.push_str(indent);
    out.push_str("$$");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn think_tags_split() {
        assert_eq!(split_think("<think>hm</think>\n\nAnswer"), (Some("hm"), "Answer"));
        assert_eq!(split_think("<think>still"), (Some("still"), ""));
        assert_eq!(split_think("plain"), (None, "plain"));
    }

    #[test]
    fn latex_delimiters_become_math() {
        assert_eq!(
            latex_delimiters("Inline \\( a_1 \\) and\n\\[\nx = \\frac{1}{2}\n\\]\nafter"),
            "Inline $a_1$ and\n$$\nx = \\frac{1}{2}\n$$\nafter"
        );
        assert_eq!(latex_delimiters("so \\[x\\] here"), "so $$x$$ here");
        assert_eq!(latex_delimiters("- item\n  \\[ y \\]"), "- item\n  $$\n  y\n  $$");
    }

    #[test]
    fn display_dollars_alone_on_a_line_are_fenced() {
        assert_eq!(latex_delimiters("Energy:\n$$ E = mc^2 $$\nso"), "Energy:\n$$\nE = mc^2\n$$\nso");
        assert_eq!(latex_delimiters("a $$x$$ b"), "a $$x$$ b");
        // An existing block is left as it is, and so is what is inside it.
        let block = "$$\n\\(x\\)\n$$\n";
        assert_eq!(latex_delimiters(block), block);
    }

    #[test]
    fn latex_delimiters_skip_code() {
        let text = "`\\(x\\)` and\n```\n\\[y\\]\n$$z$$\n```\n";
        assert_eq!(latex_delimiters(text), text);
        assert_eq!(latex_delimiters("a \\\\[b\\]"), "a \\\\[b\\]");
        assert_eq!(latex_delimiters("open \\[ x"), "open \\[ x");
    }
}
