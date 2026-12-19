//! Formulas in replies, typeset by RaTeX (a KaTeX port in Rust) and drawn as images in the
//! text's color. `$…$` sits in its line on the text's baseline; a `$$` block is centered and
//! scrolls sideways when it is wider than the column. A formula RaTeX can't read stays the
//! text it was written as. `\(…\)` and `\[…\]` reach here as dollars (`latex_delimiters`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use gpui_kit::base::text::{
    InlineElement, InlineRenderContext, MarkdownNode, MarkdownParseContext, MarkdownPlugin, markdown_ast as mdast,
};
use gpui_kit::component::Theme;
use gpui_kit::*;
use ratex_layout::{LayoutOptions, layout, to_display_list};
use ratex_render::{RenderOptions, render_to_png};
use ratex_types::color::Color;
use ratex_types::display_item::{DisplayItem, DisplayList};
use ratex_types::math_style::MathStyle;

/// Formula sizes relative to the text, as the Servo page set KaTeX's.
const INLINE_SCALE: f32 = 1.12;
const DISPLAY_SCALE: f32 = 1.18;
/// Room around the glyphs, in logical pixels, so their antialiased edges aren't cut off.
const PAD: f32 = 1.0;
/// Rendered formulas kept for reuse; past this the least recently drawn one is dropped and
/// its GPU memory freed. Each is a few dozen KB.
const CACHE_LIMIT: usize = 500;

/// A formula that parsed and laid out; drawing it waits for a size and a color.
struct Formula {
    tex: SharedString,
    display: bool,
    list: DisplayList,
}

/// `$…$`, and `$$…$$` written within a line (set in display style, but in the line).
pub struct InlineMath;

/// A fenced `$$` block.
pub struct BlockMath;

impl MarkdownPlugin for InlineMath {
    fn name(&self) -> &str {
        "math"
    }

    fn parse(&self, node: &mdast::Node, cx: &MarkdownParseContext<'_>) -> Option<MarkdownNode> {
        let mdast::Node::InlineMath(math) = node else { return None };
        let source = cx.node_source(node)?;
        let display = source.starts_with("$$");
        let after = node.position().and_then(|p| cx.source().get(p.end.offset..)).and_then(|s| s.chars().next());
        if !display && !dollar_math(&math.value, after) {
            return None;
        }
        let list = typeset(&math.value, display)?;
        let formula = Formula { tex: math.value.clone().into(), display, list };
        Some(MarkdownNode::new("math", formula).text(math.value.clone()).markdown(source.to_string()))
    }

    fn render_inline(
        &self,
        node: &MarkdownNode,
        context: &InlineRenderContext,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<InlineElement> {
        let formula = node.data::<Formula>()?;
        let size = f32::from(context.font_size()) * INLINE_SCALE;
        let r = rendered(formula, size, context.text_style().color, window, cx)?;
        Some(InlineElement::new(img(r.image).w(px(r.width)).h(px(r.height))).with_baseline(px(r.baseline)))
    }
}

impl MarkdownPlugin for BlockMath {
    fn is_block(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        "math-block"
    }

    fn parse(&self, node: &mdast::Node, cx: &MarkdownParseContext<'_>) -> Option<MarkdownNode> {
        let mdast::Node::Math(math) = node else { return None };
        let list = typeset(&math.value, true)?;
        let formula = Formula { tex: math.value.clone().into(), display: true, list };
        let source = cx.node_source(node).unwrap_or_default().to_string();
        Some(MarkdownNode::new("math-block", formula).text(math.value.clone()).markdown(source))
    }

    fn render(&self, node: &MarkdownNode, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let Some(formula) = node.data::<Formula>() else { return div().into_any_element() };
        let size = f32::from(Theme::global(cx).font_size) * DISPLAY_SCALE;
        let color = super::palette(cx).text;
        let Some(r) = rendered(formula, size, color, window, cx) else {
            return div().child(node.as_text().to_string()).into_any_element();
        };
        let at = node.source_range().map_or(0, |range| range.start);
        div()
            .id(("math", at))
            .w_full()
            .flex()
            .overflow_x_scroll()
            .py(px(4.))
            // Auto margins center it, and unlike centering they leave a wide one's left edge
            // where scrolling can reach it.
            .child(img(r.image).flex_none().mx_auto().w(px(r.width)).h(px(r.height)))
            .into_any_element()
    }
}

/// Whether `$…$` holds math rather than two prices ("$5 and $10"), by Pandoc's rule: no space
/// just inside either dollar, and no digit right after the closing one.
fn dollar_math(tex: &str, after: Option<char>) -> bool {
    let starts = tex.chars().next().is_some_and(|c| !c.is_whitespace());
    let ends = tex.chars().next_back().is_some_and(|c| !c.is_whitespace());
    starts && ends && !after.is_some_and(|c| c.is_ascii_digit())
}

/// Parses and lays out `tex`; `None` if RaTeX can't read it. Model output is untrusted, so a
/// panic in RaTeX costs the formula, not the app.
fn typeset(tex: &str, display: bool) -> Option<DisplayList> {
    catch_unwind(|| {
        let nodes = ratex_parser::parse(tex).ok()?;
        let style = if display { MathStyle::Display } else { MathStyle::Text };
        let list = to_display_list(&layout(&nodes, &LayoutOptions { style, ..LayoutOptions::default() }));
        (!list.items.is_empty()).then_some(list)
    })
    .ok()
    .flatten()
}

#[derive(Clone)]
struct Rendered {
    image: Arc<RenderImage>,
    width: f32,
    height: f32,
    /// From the top edge to the formula's baseline, in logical pixels.
    baseline: f32,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    tex: SharedString,
    display: bool,
    size: u32,
    scale: u32,
    color: [u32; 4],
}

#[derive(Default)]
struct Cache {
    /// A formula that failed to draw is kept as `None`, so it isn't tried again every frame.
    map: HashMap<Key, (Option<Rendered>, u64)>,
    tick: u64,
}

thread_local! {
    static CACHE: RefCell<Cache> = RefCell::default();
}

/// `formula` drawn at `size` in `color` for this window's pixel density, from the cache when
/// it was drawn so before.
fn rendered(formula: &Formula, size: f32, color: Hsla, window: &mut Window, cx: &mut App) -> Option<Rendered> {
    let scale = window.scale_factor();
    let ink = color.to_rgb();
    let key = Key {
        tex: formula.tex.clone(),
        display: formula.display,
        size: size.to_bits(),
        scale: scale.to_bits(),
        color: [ink.r, ink.g, ink.b, ink.a].map(f32::to_bits),
    };
    let mut evicted = None;
    let out = CACHE.with_borrow_mut(|cache| {
        cache.tick += 1;
        let tick = cache.tick;
        if let Some((r, used)) = cache.map.get_mut(&key) {
            *used = tick;
            return r.clone();
        }
        if cache.map.len() >= CACHE_LIMIT {
            let oldest = cache.map.iter().min_by_key(|(_, (_, used))| *used).map(|(key, _)| key.clone());
            evicted = oldest.and_then(|key| cache.map.remove(&key)).and_then(|(r, _)| r);
        }
        let r = rasterize(&formula.list, size, scale, ink);
        cache.map.insert(key, (r.clone(), tick));
        r
    });
    // GPUI keeps an image in its atlas until told to let it go.
    if let Some(old) = evicted {
        cx.drop_image(old.image, Some(window));
    }
    out
}

fn rasterize(list: &DisplayList, size: f32, scale: f32, ink: Rgba) -> Option<Rendered> {
    // RaTeX lays out in black; black becomes the text's color, and colors the formula
    // asks for (`\color{red}`) stay.
    let ink = Color { r: ink.r, g: ink.g, b: ink.b, a: ink.a };
    let mut list = list.clone();
    for item in &mut list.items {
        let (DisplayItem::GlyphPath { color, .. }
        | DisplayItem::Line { color, .. }
        | DisplayItem::Rect { color, .. }
        | DisplayItem::Path { color, .. }) = item;
        if *color == Color::BLACK {
            *color = ink;
        }
    }
    let options = RenderOptions {
        font_size: size,
        padding: PAD,
        background_color: Color { r: 0., g: 0., b: 0., a: 0. },
        device_pixel_ratio: scale,
        ..RenderOptions::default()
    };
    let png = catch_unwind(AssertUnwindSafe(|| render_to_png(&list, &options))).ok()?.ok()?;
    let mut pixels = image::load_from_memory_with_format(&png, image::ImageFormat::Png).ok()?.into_rgba8();
    // GPUI's images are BGRA.
    for px in pixels.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    let (w, h) = pixels.dimensions();
    Some(Rendered {
        image: Arc::new(RenderImage::new(vec![image::Frame::new(pixels)])),
        width: w as f32 / scale,
        height: h as f32 / scale,
        baseline: PAD + list.height as f32 * size,
    })
}

#[cfg(test)]
mod tests {
    use super::{Rgba, dollar_math, rasterize, typeset};

    #[test]
    fn prices_are_not_math() {
        assert!(!dollar_math("5 and ", Some('1')));
        assert!(!dollar_math(" x", None));
        assert!(dollar_math("x^2", Some('.')));
        assert!(dollar_math("x", None));
    }

    #[test]
    fn formulas_typeset_and_draw() {
        let list = typeset(r"\frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", true).expect("typesets");
        let ink = Rgba { r: 1., g: 0., b: 0., a: 1. };
        let r = rasterize(&list, 18., 2., ink).expect("draws");
        assert!(r.width > 0. && r.height > r.baseline && r.baseline > 0.);
        assert!(typeset(r"\frac{1}{", false).is_none());
    }
}
