//! The user's picture behind the window. Each pane paints its share of it over its own ground and
//! under its text, all as one picture that covers the window.

use super::HaicoView;
use anyhow::{Context as _, Result};
use gpui_kit::component::WindowExt as _;
use gpui_kit::*;
use image::ImageDecoder as _;
use std::sync::Arc;

/// The pictures it can be.
pub const EXTENSIONS: [&str; 6] = ["png", "jpg", "jpeg", "webp", "bmp", "gif"];

#[derive(Default)]
pub struct Backdrop {
    /// The file `image` is from, or will be once `load` is done; empty for none.
    file: String,
    image: Option<Arc<RenderImage>>,
    opacity: f32,
    load: Option<Task<()>>,
}

impl Backdrop {
    pub fn shows(&self) -> bool {
        self.image.is_some()
    }

    /// The picture as far as it is behind the pane this is a child of: the first one, so that the
    /// rest is painted over it.
    pub fn layer(&self) -> Option<impl IntoElement + use<>> {
        let image = self.image.clone()?;
        let paint = canvas(
            |_, _, _| (),
            move |pane, _, window, _| {
                let whole = cover(window.viewport_size(), image.size(0));
                if let Err(e) = window.paint_image(pane, whole, Corners::default(), image, 0, false) {
                    eprintln!("painting the background picture: {e:#}");
                }
            },
        );
        Some(div().absolute().inset_0().opacity(self.opacity).child(paint.size_full()))
    }
}

impl HaicoView {
    /// Has the backdrop follow the settings: the dialog's while it is open, so that a picture can
    /// be judged before it is saved.
    pub fn update_backdrop(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let dialog = self.settings.as_ref().and_then(|s| s.upgrade());
        let config = dialog.as_ref().map_or(&self.config, |s| s.read(cx).draft());
        self.backdrop.opacity = f32::from(config.background_opacity.min(100)) / 100.;
        if config.background == self.backdrop.file {
            return;
        }
        let file = config.background.clone();
        self.backdrop.file = file.clone();
        if file.is_empty() {
            self.backdrop.load = None;
            self.set_backdrop(None, window, cx);
            return;
        }
        let screens = cx.displays().iter().map(|d| d.bounds().size).fold(window.viewport_size(), |a, b| a.max(&b));
        let most = screens.map(|n| f32::from(n) * window.scale_factor());
        let read = cx.background_spawn({
            let file = file.clone();
            async move { read(&file, most) }
        });
        self.backdrop.load = Some(cx.spawn_in(window, async move |this, cx| {
            let result = read.await;
            _ = this.update_in(cx, |this, window, cx| {
                if let Err(e) = &result {
                    window.push_notification(format!("Can't show the background picture {file}: {e:#}"), cx);
                }
                this.set_backdrop(result.ok(), window, cx);
            });
        }));
    }

    fn set_backdrop(&mut self, image: Option<Arc<RenderImage>>, window: &mut Window, cx: &mut Context<Self>) {
        // GPUI keeps an image in its atlas until told to let it go.
        if let Some(old) = std::mem::replace(&mut self.backdrop.image, image) {
            cx.drop_image(old, Some(window));
        }
        cx.notify();
    }
}

/// Where a picture goes to cover all of `area` in its own proportions, centered.
fn cover(area: Size<Pixels>, picture: Size<DevicePixels>) -> Bounds<Pixels> {
    let (w, h) = (picture.width.0.max(1) as f32, picture.height.0.max(1) as f32);
    let scale = (f32::from(area.width) / w).max(f32::from(area.height) / h);
    let size = size(px(w * scale), px(h * scale));
    Bounds { origin: point((area.width - size.width) / 2., (area.height - size.height) / 2.), size }
}

/// Reads a picture, made no bigger than it takes to cover `most`, in physical pixels: a camera's
/// would hold hundreds of megabytes of video memory, and look rough shrunk by the GPU.
fn read(file: &str, most: Size<f32>) -> Result<Arc<RenderImage>> {
    let reader = image::ImageReader::open(file)?.with_guessed_format()?;
    let mut decoder = reader.into_decoder().context("not a picture Haico can read")?;
    // Phones save portraits lying on their side, with a note of which way is up.
    let orientation = decoder.orientation()?;
    let mut picture = image::DynamicImage::from_decoder(decoder)?;
    picture.apply_orientation(orientation);
    let (w, h) = (picture.width() as f32, picture.height() as f32);
    let scale = (most.width / w).max(most.height / h);
    if scale < 1. {
        let (w, h) = ((w * scale).ceil() as u32, (h * scale).ceil() as u32);
        picture = picture.resize_exact(w, h, image::imageops::FilterType::Triangle);
    }
    let mut pixels = picture.into_rgba8();
    // GPUI's images are BGRA.
    for px in pixels.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    Ok(Arc::new(RenderImage::new(vec![image::Frame::new(pixels)])))
}

#[cfg(test)]
mod tests {
    use super::{cover, read};
    use gpui_kit::{Bounds, DevicePixels, point, px, size};

    #[test]
    fn a_picture_covers_the_window_and_is_centered() {
        let area = size(px(1000.), px(500.));
        let wide = cover(area, size(DevicePixels(400), DevicePixels(100)));
        assert_eq!(wide, Bounds { origin: point(px(-500.), px(0.)), size: size(px(2000.), px(500.)) });
        let tall = cover(area, size(DevicePixels(100), DevicePixels(100)));
        assert_eq!(tall, Bounds { origin: point(px(0.), px(-250.)), size: size(px(1000.), px(1000.)) });
    }

    #[test]
    fn a_big_picture_is_shrunk_and_a_small_one_kept() {
        let dir = std::env::temp_dir().join(format!("haico-backdrop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("red.png");
        image::RgbaImage::from_pixel(400, 200, image::Rgba([255, 0, 0, 255])).save(&file).unwrap();
        let read = |w, h| read(file.to_str().unwrap(), size(w, h)).unwrap();
        assert_eq!(read(100., 100.).size(0), size(DevicePixels(200), DevicePixels(100)));
        let kept = read(4000., 1000.);
        assert_eq!(kept.size(0), size(DevicePixels(400), DevicePixels(200)));
        assert_eq!(&kept.as_bytes(0).unwrap()[..4], &[0, 0, 255, 255]);
        std::fs::write(&file, "text").unwrap();
        assert!(super::read(file.to_str().unwrap(), size(1., 1.)).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
