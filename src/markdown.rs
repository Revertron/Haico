//! What the transcript needs from model text before gpui-kit's markdown view draws it.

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
    fn think_tags_split() {
        assert_eq!(split_think("<think>hm</think>\n\nAnswer"), (Some("hm"), "Answer"));
        assert_eq!(split_think("<think>still"), (Some("still"), ""));
        assert_eq!(split_think("plain"), (None, "plain"));
    }
}
