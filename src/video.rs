//! Videos as the model is shown them: frames, each sent as an image after its time. Models that take
//! video turn it into that themselves (Muse Glimmer: 2 frames a second, 256 tokens each, "Time:
//! 0.5s" before every one), but few servers let one through: LM Studio refuses any content that
//! isn't text or an image. Frames get to every model that can see, without the sound.
//!
//! Where the server says that the model takes video (`ModelInfo::video`), the file goes out as it
//! is: Muse Glimmer packs four frames of one into the tokens of a single image. The frames are kept
//! beside it all the same, for the user to see and for a model or a server that doesn't take it.
//!
//! Decoded by Media Foundation, so what can be read is what Windows can play; elsewhere by the user's
//! ffmpeg (`ffmpeg.rs`).

use crate::files::Picture;
use image::RgbImage;
use std::path::Path;
use std::sync::atomic::AtomicBool;

pub const EXTENSIONS: [&str; 7] = ["mp4", "m4v", "mov", "webm", "mkv", "avi", "wmv"];

/// The most pixels of a frame: 256 tokens of 28 by 28, what Muse Glimmer makes of one itself. Sent
/// as it is, a frame is an image like any other, and one of full HD takes 2700.
pub const FRAME_PIXELS: u32 = 256 * 28 * 28;
/// What a frame of that size is counted as.
pub const FRAME_TOKENS: u64 = 256;
/// What a second of a whole video is counted as: Muse Glimmer took 98 on llama.cpp, which shows it 4
/// frames a second.
const SECOND_TOKENS: u64 = 100;
const JPEG_QUALITY: u8 = 85;

/// A frame this little before the time asked for is the one that was meant.
pub const SLACK: f64 = 0.02;
/// From this far apart, in seconds, frames are sought rather than read up to: decoding all that
/// lies between those of an hour takes minutes.
pub const SEEK_FROM: f64 = 2.;
/// How many times the distance between frames seeking may lead back before it is given up.
pub const SEEK_BACK: f64 = 3.;

/// What a whole video of this many milliseconds is counted as.
pub fn whole_tokens(ms: u64) -> u64 {
    ms * SECOND_TOKENS / 1000
}

/// How much of a video is shown, as the user has set it.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub fps: f64,
    /// The most frames; a longer video's are further apart.
    pub frames: usize,
    /// The largest file that is sent whole, in megabytes; 0 when none is.
    pub whole_mb: u64,
}

/// Frames of a video, or of a part of it.
pub struct Clip {
    pub frames: Vec<Picture>,
    /// The file itself, with its length as its time, when it can be sent instead.
    pub whole: Option<Picture>,
    /// The whole video's length in seconds, where the file says it.
    pub length: Option<f64>,
    /// The user's limit has them further apart than the user's rate.
    pub sparse: bool,
}

impl Clip {
    /// What it is, for the model and the user.
    pub fn about(&self) -> String {
        let length = self.length.map(|s| format!(", {} long", clock(s))).unwrap_or_default();
        if self.whole.is_some() {
            return format!("video{length}");
        }
        let n = self.frames.len();
        format!("video{length}, {n} frame{}", if n == 1 { "" } else { "s" })
    }
}

/// 75.4 → "1:15".
pub fn clock(seconds: f64) -> String {
    let s = seconds.round() as u64;
    match s / 3600 {
        0 => format!("{}:{:02}", s / 60, s % 60),
        h => format!("{h}:{:02}:{:02}", s / 60 % 60, s % 60),
    }
}

/// Whether a file is a video, by its first 12 bytes: MP4 and MOV, WebM and MKV, AVI, WMV.
pub fn is_video(head: &[u8]) -> bool {
    // HEIC and AVIF photos have the same container as MP4.
    let photo = |brand: &[u8]| [&b"heic"[..], b"heix", b"mif1", b"msf1", b"avif", b"avis"].contains(&brand);
    head.len() >= 12
        && (head[4..8] == *b"ftyp" && !photo(&head[8..12])
            || head.starts_with(&[0x1a, 0x45, 0xdf, 0xa3])
            || head.starts_with(b"RIFF") && head[8..12] == *b"AVI "
            || head.starts_with(&[0x30, 0x26, 0xb2, 0x75]))
}

/// The times to show, in seconds, and whether they are further apart than asked for. None of them
/// when the length is unknown.
pub fn times(from: f64, to: f64, sampling: Sampling) -> (Vec<f64>, bool) {
    let span = (to - from).max(0.);
    let wanted = (span * sampling.fps).ceil().max(1.) as usize;
    let n = wanted.min(sampling.frames.max(1));
    ((0..n).map(|i| from + span * i as f64 / n as f64).collect(), n < wanted)
}

/// The part of a video of this length that is shown: from the one time to the other.
pub fn part(from: Option<f64>, to: Option<f64>, length: Option<f64>, sampling: Sampling) -> Result<(f64, f64), String> {
    let from = from.unwrap_or(0.).max(0.);
    if let Some(length) = length.filter(|l| from >= *l) {
        return Err(format!("it is only {length:.1} seconds long"));
    }
    // One that doesn't say how long it is, as a recording cut short, is shown from its start on.
    let most = from + sampling.frames.max(1) as f64 / sampling.fps;
    let to = to.unwrap_or(f64::MAX).min(length.unwrap_or(most));
    if to <= from {
        return Err("the `end` has to come after the `start`".into());
    }
    Ok((from, to))
}

/// A frame as it is sent, taken at this many seconds.
pub fn jpeg(frame: &RgbImage, at: f64) -> Option<Picture> {
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, JPEG_QUALITY).encode_image(frame).ok()?;
    Some(Picture { ext: "jpg", bytes, at: Some((at * 1000.).round().max(0.) as u64) })
}

#[cfg(unix)]
use crate::ffmpeg as decode;

/// Frames of a video between two times in seconds, evenly spread. Blocks for as long as it takes to
/// decode; `cancel` ends it early.
pub fn read(path: &Path, from: Option<f64>, to: Option<f64>, sampling: Sampling, cancel: &AtomicBool) -> Result<Clip, String> {
    let mut clip = decode::read(path, from, to, sampling, cancel)?;
    let all = from.is_none_or(|s| s <= 0.) && to.is_none_or(|s| clip.length.is_some_and(|l| s >= l));
    if all {
        clip.whole = whole(path, &clip, sampling.whole_mb);
    }
    Ok(clip)
}

/// The file as it is, unless it is too big, or so long that its frames take fewer tokens: servers
/// show the model as many as there are, and an hour of them would leave room for nothing else.
fn whole(path: &Path, clip: &Clip, max_mb: u64) -> Option<Picture> {
    let ms = (clip.length? * 1000.) as u64;
    if whole_tokens(ms) > clip.frames.len() as u64 * FRAME_TOKENS {
        return None;
    }
    let ext = path.extension()?.to_string_lossy().to_lowercase();
    let ext = EXTENSIONS.into_iter().find(|e| *e == ext)?;
    let size = path.metadata().ok()?.len();
    let bytes = (size <= max_mb.saturating_mul(1024 * 1024)).then(|| std::fs::read(path).ok())??;
    Some(Picture { ext, bytes, at: Some(ms) })
}

#[cfg(windows)]
mod decode {
    use super::{Clip, FRAME_PIXELS, SEEK_BACK, SEEK_FROM, SLACK, Sampling, jpeg, part, times};
    use crate::files::Picture;
    use image::{RgbImage, imageops};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows::Win32::Media::MediaFoundation::*;
    use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
    use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoUninitialize};
    use windows::core::{GUID, HSTRING};

    /// Media Foundation's unit of time, in a second.
    const TICKS: f64 = 10_000_000.;

    const VIDEO: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;

    /// COM and Media Foundation, for as long as the thread needs them.
    struct Session {
        com: bool,
    }

    impl Session {
        fn start() -> windows::core::Result<Session> {
            // Fails on a thread that has COM in its other mode, which will do as well.
            let com = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.is_ok();
            let started = unsafe { MFStartup(MF_VERSION, MFSTARTUP_LITE) };
            if started.is_err() && com {
                unsafe { CoUninitialize() };
            }
            started.map(|_| Session { com })
        }
    }

    impl Drop for Session {
        fn drop(&mut self) {
            unsafe {
                let _ = MFShutdown();
                if self.com {
                    CoUninitialize();
                }
            }
        }
    }

    /// How the decoded frames lie in memory, and what has to be done to them.
    struct Layout {
        width: usize,
        height: usize,
        /// Bytes from one row to the next; negative when the last row comes first.
        stride: isize,
        /// The part that is meant to be seen, as x, y, width and height: codecs work in blocks, and a
        /// video 1080 high is decoded as 1088.
        shown: (u32, u32, u32, u32),
        /// Degrees it has to be turned clockwise.
        turn: u32,
    }

    impl Layout {
        fn of(reader: &IMFSourceReader) -> windows::core::Result<Layout> {
            let kind = unsafe { reader.GetCurrentMediaType(VIDEO) }?;
            let size = unsafe { kind.GetUINT64(&MF_MT_FRAME_SIZE) }?;
            let (width, height) = ((size >> 32) as u32, size as u32);
            let stride = unsafe { kind.GetUINT32(&MF_MT_DEFAULT_STRIDE) }.map_or(width as isize * 4, |s| s as i32 as isize);
            let mut area = [0u8; 16];
            let mut shown = (0, 0, width, height);
            if unsafe { kind.GetBlob(&MF_MT_MINIMUM_DISPLAY_APERTURE, &mut area, None) }.is_ok() {
                // An MFVideoArea: two offsets of a fraction and a whole part, and a size.
                let whole = |at: usize| i16::from_le_bytes([area[at + 2], area[at + 3]]).max(0) as u32;
                let long = |at: usize| u32::from_le_bytes([area[at], area[at + 1], area[at + 2], area[at + 3]]);
                let (x, y, w, h) = (whole(0), whole(4), long(8), long(12));
                if w > 0 && h > 0 && x + w <= width && y + h <= height {
                    shown = (x, y, w, h);
                }
            }
            let turn = unsafe { reader.GetNativeMediaType(VIDEO, 0)?.GetUINT32(&MF_MT_VIDEO_ROTATION) }.unwrap_or(0);
            Ok(Layout { width: width as usize, height: height as usize, stride, shown, turn })
        }

        fn picture(&self, pixels: &[u8], at: f64) -> Option<Picture> {
            let pitch = self.stride.unsigned_abs();
            if pitch < self.width * 4 || pixels.len() < pitch * (self.height - 1) + self.width * 4 {
                return None;
            }
            let (x, y, w, h) = self.shown;
            let frame = RgbImage::from_fn(w, h, |i, j| {
                let row = (y + j) as usize;
                let row = if self.stride < 0 { self.height - 1 - row } else { row };
                let p = row * pitch + (x + i) as usize * 4;
                image::Rgb([pixels[p + 2], pixels[p + 1], pixels[p]])
            });
            let scale = (FRAME_PIXELS as f64 / (w as f64 * h as f64)).sqrt().min(1.);
            let to = |n: u32| ((n as f64 * scale) as u32).max(1);
            let frame = if scale < 1. { imageops::thumbnail(&frame, to(w), to(h)) } else { frame };
            let frame = match self.turn {
                90 => imageops::rotate90(&frame),
                180 => imageops::rotate180(&frame),
                270 => imageops::rotate270(&frame),
                _ => frame,
            };
            jpeg(&frame, at)
        }
    }

    /// The path as Media Foundation takes it: not the \\?\ form that `canonicalize` gives.
    fn plain(path: &Path) -> HSTRING {
        let text = path.display().to_string();
        HSTRING::from(match (text.strip_prefix(r"\\?\UNC\"), text.strip_prefix(r"\\?\")) {
            (Some(share), _) => format!(r"\\{share}"),
            (_, Some(local)) => local.to_string(),
            _ => text,
        })
    }

    fn open(path: &Path) -> windows::core::Result<IMFSourceReader> {
        unsafe {
            let mut attributes = None;
            MFCreateAttributes(&mut attributes, 1)?;
            // Has it turn what the decoder gives into RGB.
            if let Some(a) = &attributes {
                a.SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1)?;
            }
            let reader = MFCreateSourceReaderFromURL(&plain(path), attributes.as_ref())?;
            reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false)?;
            reader.SetStreamSelection(VIDEO, true)?;
            let rgb = MFCreateMediaType()?;
            rgb.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
            rgb.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32)?;
            reader.SetCurrentMediaType(VIDEO, None, &rgb)?;
            Ok(reader)
        }
    }

    fn length(reader: &IMFSourceReader) -> Option<f64> {
        let value = unsafe { reader.GetPresentationAttribute(MF_SOURCE_READER_MEDIASOURCE.0 as u32, &MF_PD_DURATION) }.ok()?;
        u64::try_from(&value).ok().filter(|t| *t > 0).map(|t| t as f64 / TICKS)
    }

    fn seek(reader: &IMFSourceReader, to: f64) -> windows::core::Result<()> {
        let to = PROPVARIANT::from((to * TICKS) as i64);
        unsafe { reader.SetCurrentPosition(&GUID::zeroed(), &to) }
    }

    /// The next frame and its time; None at the end.
    fn next(reader: &IMFSourceReader, layout: &mut Layout) -> windows::core::Result<Option<(f64, IMFSample)>> {
        loop {
            let (mut flags, mut at, mut sample) = (0u32, 0i64, None);
            unsafe { reader.ReadSample(VIDEO, 0, None, Some(&mut flags), Some(&mut at), Some(&mut sample)) }?;
            if flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32 != 0 {
                *layout = Layout::of(reader)?;
            }
            if let Some(sample) = sample {
                return Ok(Some((at as f64 / TICKS, sample)));
            }
            if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
                return Ok(None);
            }
        }
    }

    fn picture(layout: &Layout, sample: &IMFSample, at: f64) -> windows::core::Result<Option<Picture>> {
        unsafe {
            let buffer = sample.ConvertToContiguousBuffer()?;
            let (mut start, mut size) = (std::ptr::null_mut(), 0u32);
            buffer.Lock(&mut start, None, Some(&mut size))?;
            let picture = layout.picture(std::slice::from_raw_parts(start, size as usize), at);
            buffer.Unlock()?;
            Ok(picture)
        }
    }

    pub fn read(path: &Path, from: Option<f64>, to: Option<f64>, sampling: Sampling, cancel: &AtomicBool) -> Result<Clip, String> {
        let failed = |e: windows::core::Error| match e.code() {
            MF_E_TOPO_CODEC_NOT_FOUND | MF_E_INVALIDMEDIATYPE => {
                "Windows has no decoder for it. The Microsoft Store has them for HEVC (H.265) and AV1".to_string()
            }
            MF_E_INVALIDSTREAMNUMBER => "there is no picture in it".to_string(),
            _ => format!("Windows can't play it: {}", e.message().trim()),
        };
        // First, to be dropped after all that needs it.
        let _session = Session::start().map_err(failed)?;
        let reader = open(path).map_err(failed)?;
        let mut layout = Layout::of(&reader).map_err(failed)?;
        let length = length(&reader);
        let (from, to) = part(from, to, length, sampling)?;
        let (times, sparse) = times(from, to, sampling);
        let step = times.get(1).map_or(0., |t| t - times[0]);
        let mut seeking = step >= SEEK_FROM;
        let mut frames = Vec::new();
        let mut last = f64::MIN;
        for (i, want) in times.into_iter().enumerate() {
            // Where nothing moves a recording has no frames, and the last one covers this time too.
            if last + SLACK >= want {
                continue;
            }
            let mut landed = seeking && i > 0;
            if landed || i == 0 && from > 0. {
                seek(&reader, want).map_err(failed)?;
            }
            let found = loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("it was stopped".into());
                }
                let Some((at, sample)) = next(&reader, &mut layout).map_err(failed)? else { break None };
                // Seeking leads to the nearest frame before that is stored whole, which will do: each
                // is shown with its own time. When that is one from before the last, there is all in
                // between to read again; where such frames are rare that takes longer than going on.
                if std::mem::take(&mut landed) {
                    if at > last {
                        break Some((at, sample));
                    }
                    seeking = want - at < step * SEEK_BACK;
                }
                if at + SLACK >= want {
                    break Some((at, sample));
                }
            };
            let Some((at, sample)) = found else { break };
            last = at;
            frames.extend(picture(&layout, &sample, at).map_err(failed)?);
        }
        if frames.is_empty() {
            return Err("there is no picture in it".into());
        }
        Ok(Clip { frames, whole: None, length, sparse })
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Red for 3 seconds, green for 3 and blue for 3, 10 frames a second, those at 0 and 4.5 seconds
    /// stored whole.
    fn colors(from: Option<f64>, to: Option<f64>, fps: f64, frames: usize) -> Result<Clip, String> {
        let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/testdata/colors.mp4");
        read(&clip.canonicalize().unwrap(), from, to, Sampling { fps, frames, whole_mb: 1 }, &AtomicBool::new(false))
    }

    /// Each frame's time and color.
    fn seen(clip: &Clip) -> Vec<(u64, char)> {
        let color = |f: &Picture| {
            let pixel = image::load_from_memory(&f.bytes).unwrap().to_rgb8().get_pixel(80, 45).0;
            ['r', 'g', 'b'][(0..3).max_by_key(|i| pixel[*i]).unwrap()]
        };
        clip.frames.iter().map(|f| (f.at.unwrap(), color(f))).collect()
    }

    /// The tests of videos need ffmpeg where there is no Media Foundation.
    pub fn no_decoder() -> bool {
        #[cfg(unix)]
        if crate::ffmpeg::find().is_none() {
            eprintln!("skipped: ffmpeg isn't installed here");
            return true;
        }
        false
    }

    #[test]
    fn a_video_is_shown_as_frames_with_their_own_times() {
        if no_decoder() {
            return;
        }
        let clip = colors(None, None, 1., 96).unwrap();
        assert_eq!((clip.about().as_str(), clip.sparse), ("video, 0:09 long", false));
        assert_eq!(clip.whole.as_ref().map(|w| (w.ext, w.at)), Some(("mp4", Some(9000))));
        let all: Vec<_> = (0..9).map(|i| (i * 1000, ['r', 'g', 'b'][i as usize / 3])).collect();
        assert_eq!(seen(&clip), all);
        // A part of it, from between two of the frames stored whole.
        let part = colors(Some(5.), Some(7.), 1., 96).unwrap();
        assert_eq!(seen(&part), [(5000, 'g'), (6000, 'b')]);
        // Which the whole file is not; nor does it go where so few frames cost less.
        assert!(part.whole.is_none() && colors(None, None, 1., 3).unwrap().whole.is_none());
        // Further apart they are sought: the second is read up to from the start, as there is none
        // stored whole in between, and the one at 4.5 seconds stands for that at 6.
        let clip = colors(None, None, 1., 3).unwrap();
        assert_eq!((seen(&clip), clip.sparse), (vec![(0, 'r'), (3000, 'g'), (4500, 'g')], true));
        assert!(colors(Some(20.), None, 1., 3).err().unwrap().contains("only 9.0 seconds long"));
        assert!(colors(Some(2.), Some(1.), 1., 3).err().unwrap().contains("after the `start`"));
    }

    #[test]
    fn videos_are_told_by_their_bytes() {
        assert!(is_video(b"\0\0\0\x20ftypisom") && is_video(b"RIFF\0\0\0\0AVI ") && is_video(b"\x1a\x45\xdf\xa3\0\0\0\0\0\0\0\0"));
        assert!(!is_video(b"\0\0\0\x20ftypheic") && !is_video(b"RIFF\0\0\0\0WEBP") && !is_video(b"ftyp"));
        assert_eq!([75.4, 3700.].map(clock), ["1:15", "1:01:40"]);
    }
}
