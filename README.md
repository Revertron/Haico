# Haico

Haico is a small, fast desktop app for chatting with language models: the ones you run yourself in [LM Studio](https://lmstudio.ai), or any service that speaks the OpenAI API.

It looks and feels like a modern chat app, but it isn't built on Electron or Chromium. The window is drawn by [Servo](https://servo.org), a lightweight web engine written in Rust, and everything Haico needs is packed into one executable.

![Haico in dark mode: a small local model searches the web, reads the Rust releases page, and answers with its sources](images/screenshot.png)

## What you can do with it

Pick a model and start typing. Replies stream in as they're written, with proper formatting, code blocks you can copy with one click, and, for models that think before they answer, a "Thought for 12s" section you can open to see the reasoning.

A few things that make everyday use nicer:

- **Switch freely** between servers and models, even in the middle of a conversation. With LM Studio, Haico shows friendly model names, which ones are loaded, and how much of the context window you've used.
- **Experts** are saved presets: a system prompt plus optional settings like temperature. Make one for coding, one for translation, one for whatever you do often.
- **Show it pictures.** Attach an image or just drop it onto the window, if the model can see.
- **Let it look things up.** Turn on the globe button and the model can search the web and read pages before answering. Searches go through DuckDuckGo out of the box; you can switch to your own SearxNG or to TinyFish in Settings.
- **Fix the conversation:** edit your last message, regenerate a reply, delete messages you don't want the model to see, or export the whole chat as Markdown.
- **See how fast it is:** every reply shows its speed and how long the first word took.

It follows your system's light or dark theme, or you can pick one yourself.

Handy keys: **Enter** sends, **Shift+Enter** adds a line, **Esc** stops a reply, **Ctrl+N** starts a new chat, **Ctrl+,** opens Settings.

## Getting started

Haico currently runs on Windows (it's tested on Windows 11). It's three files that must stay together in one folder: `haico_agent.exe`, `libEGL.dll` and `libGLESv2.dll`.

1. Start LM Studio and turn on its local server.
2. Run `haico_agent.exe`. It looks for LM Studio at `http://localhost:1234` by default.
3. Choose your model in the bottom-right corner and say hello.

To use another server, open Settings and add it with its address and API key. Anything that offers an OpenAI-style `/v1/chat/completions` endpoint works.

Your chats and settings live in `%APPDATA%\haico_agent`. API keys are kept there in plain text, so treat that folder accordingly.

## Building it yourself

You'll need:

- [Rust](https://rustup.rs)
- Visual Studio Build Tools, with "Desktop development with C++"
- [LLVM](https://github.com/llvm/llvm-project/releases), version 19 or newer
- Python 3

Then run:

```sh
cargo build --release
```

Be patient the first time: the build compiles a JavaScript engine and a graphics layer from source, which takes a good while. When it's done, you'll find the exe and the two DLLs in `target\release`.

If the build warns that the DLLs didn't appear in time, copy `libEGL.dll` and `libGLESv2.dll` from `target\release\build\mozangle-*\out` next to the exe yourself.

## Hacking on it

The app is two halves. The Rust side (`src/`) opens the window, runs Servo, talks to model servers and does the web searches. The interface (`ui/`) is a plain HTML page with one JavaScript file and one stylesheet, built into the executable.

Icons come from [Material Design Icons](https://pictogrammers.com/library/mdi/). Servo can't recolor inline SVG, so they're packed into a font. If you add an icon to `ui/icons`, rebuild the font with `python scripts/build_icons.py` (it needs `pip install fonttools`).

For automated checks, Haico reads three environment variables. `HAICO_EVAL` runs a bit of JavaScript once the page loads, `HAICO_SCREENSHOT` saves a picture of the window to a file and quits, and `HAICO_SCREENSHOT_DELAY` sets how many milliseconds to wait before taking it.
