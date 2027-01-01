# Haico

Haico is a small, fast desktop app for chatting with language models: the ones you run yourself, with llama.cpp, Ollama, LM Studio, vLLM and the like, or those of any online service that speaks the OpenAI API.

It looks and feels like a modern chat app, but it isn't built on Electron or Chromium. There's no web page inside at all: the window is drawn on the GPU by [GPUI](https://www.gpui.rs), the UI framework behind the Zed editor, and everything Haico needs is packed into one executable.

![Haico in dark mode: a local model explains quadratic equations, with the formulas typeset](images/screenshot.png)

## What you can do with it

Pick a model and start typing. Replies stream in as they're written, with proper formatting, typeset math, highlighted code you can copy with one click, and, for models that think before they answer, a "Thought for 12s" section you can open to see the reasoning.

A few things that make everyday use nicer:

- **Switch freely** between servers and models, even in the middle of a conversation. Haico shows how much of the context window you've used; where a server doesn't tell its size, type it into **Context size** in the model menu. What else a server tells is used too: LM Studio, for one, gives friendly model names and says which models are loaded.
- **Experts** are saved presets: a system prompt plus optional sampling settings (temperature, top P, top K, min P, penalties, seed). Make one for coding, one for translation, one for whatever you do often.
- **Show it pictures and videos.** Attach an image, paste a screenshot or just drop a file onto the window, if the model can see. In a project it can also open the images and videos among the files itself, or you can name one with **@**. A video is shown to the model as frames with their times, without the sound: 2 a second and 96 at most, unless you set something else in Settings. That works with any model that can see images. Where the server says that its model takes video, as llama.cpp's `llama-server` and OpenRouter do, the video goes there whole, which costs fewer tokens. Haico plays what Windows can; for HEVC (H.265) and AV1, Windows needs an extension from the Microsoft Store. On Linux it needs `ffmpeg` to be installed.
- **Let it look things up.** The web tools are off until you allow them in the **Manual** / **Auto** menu at the bottom of the message box; then the model can search the web and read pages before answering. Searches go through DuckDuckGo out of the box; you can switch to your own SearxNG or to TinyFish in Settings.
- **Plug in more tools with MCP.** Add MCP servers in Settings, as a program on your computer or an HTTP address; the JSON from a server's instructions can be pasted as it is. Then switch them on with the plug under the message box, for each chat by itself: a server, or any one of its tools, can be set to Allow, Ask or Off. New chats in a project start with what its last chat had on. Images a tool returns, such as a browser's screenshots, are shown to the model if it can see. Haico uses the servers' tools (not their prompts or resources), and can't sign in to a server through the browser; one that takes a token gets it in a header.
- **Teach it with skills.** A skill is a folder with a `SKILL.md`: instructions for one kind of task, in the same format Claude Code and other agents use, so the ones you have just work. Haico finds them in a project's `.haico/skills`, `.agents/skills` and `.claude/skills`, in the same places in your home folder, and in its own. In a project the model loads one when it fits the task; in any chat you can start one yourself by typing **/** and its name. In plain chats the model isn't told about them until you allow Skills in the **Manual** / **Auto** menu. Settings lists them all and can leave any of them out.
- **Run your own commands with hooks.** A hook is a command (or an HTTP address) that Haico runs at a fixed point: before or after a tool call, when you send a message, when the model wants to stop. Use one to format files after every edit, refuse certain commands, or send the model back until the tests pass. The format is Claude Code's, with Haico's tool names (`run_command`, `edit_file`). Your own go in `%APPDATA%\haico\hooks.json`, which **Settings › Hooks** opens for you, and run in every chat; a project's go in its `.haico/hooks.json` and stay off until you allow them.
- **Split work between sub-agents.** The model can hand parts of a task to helpers that each start with an empty context and come back with a short report, so its own context stays small. It tells each one where to write its files; you approve that once per helper, and the files show up among the changes, where you can undo them. Helpers can't overwrite each other's files, but they can all add their findings to a shared one. How many run at the same time depends on the model: Haico goes by the number you set in the model menu, else by what the server says (LM Studio does), and otherwise runs one at a time.
- **Work on a project.** Point Haico at a folder and the model can look through its files, edit them and run commands there. Reading is allowed from the start; edits and commands wait for your approval, or, in Auto mode, for a safety check by the model itself (or by another one: see below). You can set each tool to Allow, Ask or Deny. If it makes a web page, it can look at it in a hidden Edge or Chrome, at desktop and phone widths, open its menus and fill in its forms, and is told of errors in the console, files that didn't load and whatever sticks out of the screen. A model that can see gets screenshots as well, 6 at a time unless you set something else in Settings. The browser has no access to the internet; when a page needs a site, such as one with fonts, the model has to ask you for it by name. It follows the project's `AGENTS.md` or `CLAUDE.md`, keeps a task list you can watch, and can ask you when a decision is yours. A project can hold as many chats as you like, and they can work at the same time. Type **@** to name a file or folder: its contents go along with your message.
- **Choose who checks in Auto mode.** By default the chat's own model takes a second look at each call. It is shown the call and what you have said in the chat (your messages, your answers, what you refused), but not what the model says for itself: what you asked for outright can run, and what you ruled out can't. You can have it see the call alone. In **Settings › Audit** you can give that check a reasoning effort of its own, or hand it to a different model with its own address, token and effort. That can also be a decision model, which answers with probabilities instead of text over `/v1/systemone` (llama.cpp, Ollama, vLLM, OpenRouter and others have them): it is quick, and you set how sure it has to be for a call to run.
- **See and undo what it changed.** Every reply that changed files says which, a side panel you can resize shows the whole diff, and one click puts the files back to how they were before that reply. (Files changed by commands it ran are not covered.)
- **Go do something else.** Haico tells you when a turn finishes, fails or needs an answer: with a Windows notification while you are in another program, or in its window while you are in another chat. You can turn that off in Settings.
- **Steer it while it works.** Send a message during a turn and the model gets it at its next step. A turn that was stopped or failed can be continued from where it was.
- **Long conversations keep going.** When the model's context fills up, older messages are replaced by notes in what the model is sent; you still see everything. Click the context meter to do it yourself.
- **Choose what it remembers of its thinking.** The Thinking menu next to the model sets, for each chat, whether the model gets its earlier thinking back: all of it, a short version it writes itself, or none (the default). You can read all of it either way.
- **Keep things tidy:** group chats and projects into folders, and search them from the sidebar.
- **Fix the conversation:** edit your last message, regenerate a reply, delete messages you don't want the model to see, or export the whole chat as Markdown.
- **See how fast it is:** every reply shows its speed and how long the first word took.

It follows your system's light or dark theme, or you can pick one yourself. In **Settings › General** you can put a picture of your own behind the whole window, as faint or as strong as you like.

Handy keys: **Enter** sends (during a reply too), **Shift+Enter** adds a line, **Esc** stops a reply, **Ctrl+N** starts a new chat, **Ctrl+T** starts one in the project you are in, **Ctrl+Shift+N** opens a folder as a project, **Ctrl+,** opens Settings.

## Getting started

Haico runs on Windows (it's tested on Windows 11) and on Linux. Ready-made builds of both, for x86_64, are attached to each [release](https://github.com/Revertron/Haico/releases). Unpack one anywhere you like: it's a single file, `haico.exe` or `haico`. The Linux one needs glibc 2.35 or newer (Ubuntu 22.04, Debian 12) and `libxkbcommon-x11`, which most desktops have already.

1. Have a server to talk to. That can be one on your own computer, such as llama.cpp's `llama-server`, Ollama, LM Studio or vLLM, or an online service, such as OpenRouter or OpenAI. Anything that offers an OpenAI-style `/v1/chat/completions` endpoint works.
2. Run Haico. LM Studio and Ollama are set up from the start, at their usual addresses on your computer (`http://localhost:1234` and `http://localhost:11434`). For anything else, open **Settings › Servers** and add the server's address, without the `/v1`, and its API key if it needs one.
3. Choose your server at the bottom of the window and your model in the bottom-right corner, and say hello.

You can add as many servers as you like.

Your chats and settings live in `%APPDATA%\haico`, on Linux in `~/.config/haico`. API keys are kept there in plain text, the reviewer's too, and so are the variables and headers of MCP servers, so treat that folder accordingly.

## Building it yourself

You'll need:

- [Rust](https://rustup.rs) 1.100 or newer
- On Windows, Visual Studio Build Tools, with "Desktop development with C++". Keep the Windows SDK selected: its `fxc.exe` compiles the shaders.
- On Linux, a C compiler, `pkg-config` and the development packages of fontconfig and xkbcommon. On Ubuntu: `sudo apt install build-essential pkg-config libfontconfig-dev libxkbcommon-dev libxkbcommon-x11-dev`

Then run:

```sh
cargo build --release
```

The first build compiles every dependency and takes several minutes. When it's done, the program is in `target/release`.

## Hacking on it

It's all Rust. A controller (`src/controller.rs`) owns the chats and settings, talks to the model servers and runs the tools; the window (`src/view/`) only shows what the controller tells it and sends back what you do. The widgets come from [gpui-kit](https://gpui-kit.com). `CLAUDE.md` describes the design in more detail.

`cargo build` makes a debug version that keeps a console open for error output, and `cargo test` runs the unit tests.

Icons come from [Material Design Icons](https://pictogrammers.com/library/mdi/). To add one, put its SVG into `ui/icons` and list it in `src/view/icons.rs`.

To check the interface without clicking through it, set these environment variables before starting Haico:

- `HAICO_OPEN` opens a chat by its id, or the newest one with `first`. Add `HAICO_TOP=1` to start at the top of it.
- `HAICO_PROJECT` opens a folder as a project and starts a chat in it.
- `HAICO_SEND` sends a message.
- `HAICO_SETTINGS` opens Settings on a tab: `servers`, `experts`, `web`, `mcp`, `skills`, `projects`, `audit`, `media` or `general`.

They work on your real chats. To keep those out of it, point `APPDATA` at another folder first.
