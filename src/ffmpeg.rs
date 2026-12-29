//! Takes frames out of a video (`video.rs`) where there is no Media Foundation: with the `ffmpeg` and
//! `ffprobe` that are installed. The frames come out as PPM pictures one after another, and their
//! times are what the `showinfo` filter prints about each.

use crate::video::{Clip, FRAME_PIXELS, SEEK_BACK, SEEK_FROM, SLACK, Sampling, jpeg, times};
use image::RgbImage;
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// What may be opened: a playlist called .mp4 would have ffmpeg read other files, or addresses.
const ONLY: [&str; 4] = ["-protocol_whitelist", "file,pipe", "-format_whitelist", "mov,matroska,avi,asf,mpegts,mpeg,flv,ogg"];
/// The first video stream that isn't a cover picture.
const STREAM: &str = "V:0";

/// What to say when it isn't installed.
pub const MISSING: &str = "ffmpeg isn't installed, which Haico needs for videos (on Ubuntu: sudo apt install ffmpeg)";

/// ffmpeg and ffprobe, looked for every time: the user may install them while Haico runs.
pub fn find() -> Option<(PathBuf, PathBuf)> {
    Some((crate::shell::find_on_path("ffmpeg")?, crate::shell::find_on_path("ffprobe")?))
}

/// A frame and its time in the video.
type Frame = (f64, RgbImage);

/// A running ffmpeg. Dropping it ends it.
struct Run {
    child: Child,
    frames: Receiver<Frame>,
    /// The first error it has printed.
    error: Arc<Mutex<Option<String>>>,
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Video<'a> {
    program: PathBuf,
    path: &'a Path,
    cancel: &'a AtomicBool,
}

impl Video<'_> {
    /// Gives frames from `start` on, those that `select` lets through, or, when it has none, a single
    /// one: from exactly there, or, as that takes next to no decoding, from the nearest one before that
    /// is stored whole.
    fn run(&self, start: f64, exact: bool, select: Option<String>) -> Result<Run, String> {
        let mut command = Command::new(&self.program);
        command.args(["-hide_banner", "-nostats", "-nostdin", "-loglevel", "repeat+level+info"]).args(ONLY);
        if start > 0. {
            command.args(["-ss", &format!("{start:.6}")]);
        }
        if !exact {
            command.arg("-noaccurate_seek");
        }
        let single = select.is_none();
        let select = select.map(|s| format!("select='{s}',")).unwrap_or_default();
        let scale = format!("min(1,sqrt({FRAME_PIXELS}/(iw*ih)))");
        // The times given at the end are made up: with their own, frames would be repeated or left out
        // to make up a steady rate, which old and new versions have different options against.
        let filter = format!(
            "{select}scale='max(1,trunc(iw*{scale}))':'max(1,trunc(ih*{scale}))',showinfo,settb=1/25,setpts=N"
        );
        command.arg("-i").arg(self.path).args(["-map", &format!("0:{STREAM}"), "-vf", &filter, "-r", "25"]);
        if single {
            command.args(["-frames:v", "1"]);
        }
        command.args(["-c:v", "ppm", "-pix_fmt", "rgb24", "-f", "image2pipe", "-"]);
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        let mut child = command.spawn().map_err(|e| format!("ffmpeg can't be started: {e}"))?;
        crate::shell::contain_group(child.id());

        let error = Arc::new(Mutex::new(None));
        let (time, times) = channel();
        let (printed, first_error) = (child.stderr.take().unwrap(), error.clone());
        std::thread::spawn(move || {
            for line in BufReader::new(printed).split(b'\n').map_while(Result::ok) {
                let line = String::from_utf8_lossy(&line);
                if let Some(at) = shown_at(&line) {
                    let _ = time.send(at);
                } else if let Some((_, why)) = line.split_once("[error] ").or_else(|| line.split_once("[fatal] ")) {
                    first_error.lock().unwrap().get_or_insert_with(|| why.trim().to_string());
                }
            }
        });
        let (frame, frames) = sync_channel(1);
        let mut pictures = BufReader::new(child.stdout.take().unwrap());
        std::thread::spawn(move || {
            while let Some(picture) = next_ppm(&mut pictures) {
                // Printed before the frame came out, but not always read by now.
                let Ok(at) = times.recv() else { return };
                // Counted from where it was told to start.
                if frame.send((start + at, picture)).is_err() {
                    return;
                }
            }
        });
        Ok(Run { child, frames, error })
    }

    /// The next frame; None at the end.
    fn next(&self, run: &Run) -> Result<Option<Frame>, String> {
        loop {
            if self.cancel.load(Ordering::Relaxed) {
                return Err("it was stopped".into());
            }
            match run.frames.recv_timeout(Duration::from_millis(50)) {
                Ok(frame) => return Ok(Some(frame)),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(None),
            }
        }
    }

    /// A single frame.
    fn one(&self, start: f64, exact: bool) -> Result<Option<Frame>, String> {
        self.next(&self.run(start, exact, None)?)
    }
}

/// The time in a line of `showinfo`; 0 for a frame that has none. None for any other line.
fn shown_at(line: &str) -> Option<f64> {
    let (_, rest) = line.split_once("showinfo").and_then(|(_, rest)| rest.split_once(" pts_time:"))?;
    Some(rest.split_whitespace().next().and_then(|t| t.parse().ok()).unwrap_or(0.))
}

/// The next picture of a row of them; None at the end, or where one is cut short.
fn next_ppm(from: &mut impl BufRead) -> Option<RgbImage> {
    // "P6", the size and the highest value, each on a line of its own.
    let mut line = || {
        let mut line = String::new();
        from.read_line(&mut line).ok().filter(|n| *n > 0).map(|_| line)
    };
    if line()?.trim() != "P6" {
        return None;
    }
    let size = line()?;
    let (width, height) = size.trim().split_once(' ')?;
    let (width, height): (u32, u32) = (width.parse().ok()?, height.parse().ok()?);
    line()?;
    let mut pixels = vec![0; width as usize * height as usize * 3];
    from.read_exact(&mut pixels).ok()?;
    RgbImage::from_raw(width, height, pixels)
}

/// The length in seconds, where the file says it.
fn length(ffprobe: &Path, path: &Path) -> Result<Option<f64>, String> {
    let mut command = Command::new(ffprobe);
    command.args(["-v", "error", "-of", "json", "-show_entries", "format=duration:stream=index", "-select_streams", STREAM]);
    let out = command.args(ONLY).arg(path).stdin(Stdio::null()).output().map_err(|e| format!("ffprobe can't be started: {e}"))?;
    if !out.status.success() {
        let printed = String::from_utf8_lossy(&out.stderr);
        let line = printed.lines().find(|l| !l.trim().is_empty()).unwrap_or("it gives no reason");
        // After the part of ffmpeg it comes from, as in "[mov,mp4 @ 0x55d0] moov atom not found".
        let why = line.strip_prefix('[').and_then(|l| l.split_once("] ")).map_or(line, |(_, why)| why);
        return Err(format!("ffmpeg can't read it: {}", why.trim()));
    }
    let said: Value = serde_json::from_slice(&out.stdout).unwrap_or_default();
    if said["streams"].as_array().is_none_or(|s| s.is_empty()) {
        return Err("there is no picture in it".into());
    }
    Ok(said["format"]["duration"].as_str().and_then(|s| s.parse().ok()).filter(|s| *s > 0.))
}

/// Chooses the same frames as `decode::read` does on Windows, but with every seek a process of its own.
pub fn read(path: &Path, from: Option<f64>, to: Option<f64>, sampling: Sampling, cancel: &AtomicBool) -> Result<Clip, String> {
    let (ffmpeg, ffprobe) = find().ok_or(MISSING)?;
    let length = length(&ffprobe, path)?;
    let (from, to) = crate::video::part(from, to, length, sampling)?;
    let (times, sparse) = times(from, to, sampling);
    let step = times.get(1).map_or(0., |t| t - times[0]);
    let video = Video { program: ffmpeg, path, cancel };
    // The first one from this time on, give or take the slack.
    let exactly = |want: f64| (want - SLACK).max(0.);

    let mut frames: Vec<Frame> = Vec::new();
    // From this time on, frames are read one after another rather than sought.
    let mut in_a_row = (step < SEEK_FROM).then_some(0);
    if in_a_row.is_none() {
        for (i, want) in times.iter().copied().enumerate() {
            let last = frames.last().map_or(f64::MIN, |f| f.0);
            // Where nothing moves a recording has no frames, and the last one covers this time too.
            if last + SLACK >= want {
                continue;
            }
            // The nearest frame before that is stored whole will do: each is shown with its own time.
            if i > 0 && let Some((at, frame)) = video.one(want, false)? {
                if at > last {
                    frames.push((at, frame));
                    continue;
                }
                // Where such frames are rare, seeking would read the same again and again.
                if want - at >= step * SEEK_BACK {
                    in_a_row = Some(i);
                    break;
                }
            }
            match video.one(exactly(want), true)? {
                Some(frame) => frames.push(frame),
                None => break,
            }
        }
    }
    let mut why = None;
    if let Some(first) = in_a_row {
        let start = exactly(times[first]);
        // The first frame for each of the times, which are counted from the first of them.
        let ahead = start + SLACK - times[first];
        let select = (times.len() - first > 1).then(|| {
            let nth = |t: &str| format!("floor(({t}+{ahead:.6})/{step:.6})");
            format!("if(isnan(prev_selected_t),1,gt({},{}))", nth("t"), nth("prev_selected_t"))
        });
        let run = video.run(start, true, select)?;
        let last = times[times.len() - 1];
        while let Some((at, frame)) = video.next(&run)? {
            frames.push((at, frame));
            if at + SLACK >= last {
                break;
            }
        }
        why = run.error.lock().unwrap().clone();
    }
    if frames.is_empty() {
        return Err(why.map_or("there is no picture in it".into(), |why| format!("ffmpeg can't read it: {why}")));
    }
    let frames = frames.iter().filter_map(|(at, frame)| jpeg(frame, *at)).collect();
    Ok(Clip { frames, whole: None, length, sparse })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_ffmpeg_puts_out_is_read_and_a_picture_cut_short_is_not() {
        let line = |time: &str| format!("[Parsed_showinfo_2 @ 0x5581] [info] n:   1 pts:  10240 pts_time:{time} duration:   1024 fmt:rgb24");
        assert_eq!([line("1.5"), line("-1.5"), line("NOPTS")].map(|l| shown_at(&l)), [Some(1.5), Some(-1.5), Some(0.)]);
        assert_eq!(shown_at("[Parsed_showinfo_2 @ 0x5581] [info] config in time_base: 1/10240, frame_rate: 10/1"), None);
        // The pixels are bytes like any other, line ends too.
        let mut two = &b"P6\n2 1\n255\n\n\n\n123P6\n1 1\n255\nabcP6\n9 9\n255\nabc"[..];
        assert_eq!(next_ppm(&mut two).unwrap().into_raw(), b"\n\n\n123");
        assert_eq!(next_ppm(&mut two).unwrap().dimensions(), (1, 1));
        assert!(next_ppm(&mut two).is_none() && next_ppm(&mut two).is_none());
    }

    #[test]
    fn a_playlist_that_calls_itself_a_video_opens_nothing() {
        if crate::video::tests::no_decoder() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("haico-ffmpeg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/testdata/colors.mp4");
        let file = dir.join("list.mp4");
        let sampling = Sampling { fps: 1., frames: 3, whole_mb: 1 };
        let read = || read(&file, None, None, sampling, &AtomicBool::new(false)).map(|c| c.frames.len());
        for list in [format!("ffconcat version 1.0\nfile '{}'\n", clip.display()), format!("#EXTM3U\n#EXTINF:9,\n{}\n", clip.display())] {
            std::fs::write(&file, &list).unwrap();
            assert!(read().is_err_and(|why| why.starts_with("ffmpeg can't read it: ")), "{list}");
        }
        std::fs::copy(&clip, &file).unwrap();
        assert_eq!(read(), Ok(3));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
