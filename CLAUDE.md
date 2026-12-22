# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Haico is a Windows desktop LLM chat client for OpenAI-compatible servers and LM Studio.
The UI is drawn by **GPUI** (Zed's GPU UI framework) with widgets from **gpui-kit** (gpui-component); the whole app is one exe.
It is a desktop app based on Haico coding agent (E:\Projects\Rust\haico).

## Commands

```sh
cargo build --release          # one exe in target/release
cargo build                    # debug: console window stays, eprintln! output is visible
cargo test                     # unit tests (llm.rs, markdown.rs, readable.rs, tools.rs)
cargo test markdown::          # one module's tests; or a single test by name
```

Needs Rust 1.100+: gpui 0.3.0's macros use APIs that 1.99 still has unstable.
gpui-kit is pinned exactly (`=1.1.0`) because its API still changes between releases. The pin holds gpui itself (`=0.3.0`) but not gpui-component and gpui-base, which `cargo update` moves within 1.x: `Cargo.lock` has them at 1.1.0. Read the source in the cargo registry (`gpui-component-1.1.0`, `gpui-base-1.1.0`, `gpui-0.3.0`; older copies may sit next to them) rather than docs for newer versions.

There is no rustfmt config and the code uses lines up to ~120 columns, so don't run `cargo fmt` over whole files.

### Checking the UI without clicking

The app reads env vars at startup (`run_checks` in `view/mod.rs`):
- `HAICO_OPEN=<chat id>` opens a chat (`first` for the newest); `HAICO_TOP=1` starts it scrolled to the top.
- `HAICO_PROJECT=<folder>` makes a project of a folder and opens it (skips the folder dialog).
- `HAICO_SEND=<text>` sends a message (into the opened chat or project, or a new chat).
- `HAICO_SETTINGS=servers|experts|web|general` opens the settings dialog.

GPUI can't screenshot itself on Windows: capture the window from outside (e.g. PowerShell `CopyFromScreen` on its rect).

User data (config, chats) lives in `%APPDATA%\haico_agent` — the real one, shared with the user's installed app.
For anything that writes (sending, settings), point `APPDATA` at a scratch folder holding a copy of `config.toml`: the store finds its folder through it.

## Architecture

Three threads of control, connected by channels:

1. **View** (`view/`, main thread): the GPUI window. One `HaicoView` entity mirrors what the controller tells it (chat list, the open chat, models, attachments) and sends commands back; it owns no chat data beyond that mirror. Window placement is saved when the window closes.
2. **Controller** (`controller.rs`): a single actor on a 2-thread tokio runtime that owns all app state (config, chats, running turns, pending attachments). Knows nothing about GPUI or the window. Streaming text is batched and sent to the view every `FLUSH_EVERY` (100 ms).
3. **Turn tasks**: each reply runs as its own tokio task (`start_turn`) that streams from the server (`llm.rs`) and, when web tools are on, loops tool rounds (`tools.rs`) until the model answers without tool calls; rounds are not capped (Stop is the only brake). Tasks report back to the controller only via `Input` messages, so the controller stays the sole owner of chats.

### View ↔ controller

- **View → controller**: `UiCmd` values through the `Input` channel (`HaicoView::send`). Adding a command means a `UiCmd` variant + a `handle_ui` arm + the call in the view.
- **Controller → view**: typed `Event`s (`Init`, `Chats`, `Chat`, `Msg`, `Models`, `Toast`, …) through a second channel; the view drains it in a task spawned on the window (`spawn_in`) and handles a whole batch in one frame (`on_event`). Messages arrive as `MessageView`s: `<think>` already split off, image paths resolved.
- The view keeps per-window UI state only: open reasoning/tool sections, the message being edited, the sidebar, menu queries.

### View modules

- `mod.rs` — `HaicoView`: state, event handling, actions (Ctrl+N, Ctrl+,, Escape), root layout, window placement, shared helpers (`icon`, `icon_btn`).
- `sidebar.rs` — folders (one level, by name; collapse kept in `folders.json`), then unfiled chats grouped by local day; search; right-click menus on chats (rename/move to folder/export/delete; also the "…" in the chat header) and folders, theme menu. Rows drag onto a folder (`DraggedChat`) or onto the day groups to unfile. A dialog's Enter handler runs inside the view's update: commit through `this`, never `app.update` (nested update panics).
- `transcript.rs` — the virtual list and its rows, scrollbar, jump-to-latest button. Model output is untrusted: raw HTML shows as text (`raw_html(false)`), only http(s)/mailto links stay links, images in replies are never fetched (`image_source` returns nothing).
- `math.rs` — formulas in replies (see below).
- `composer.rs` — composer, attachments, the expert/web tools/effort/model chips and their menus, status bar with the context meter.
- `settings.rs` — the settings dialog, editing a draft `Config` that is only sent on Save.
- `palette.rs` + `theme.json` — Haico's own colors (`Palette`, used for Haico's own elements) and the gpui-kit light/dark themes built from them (for gpui-kit's widgets and code highlighting).
- `icons.rs` — Material Design Icons from `ui/icons/*.svg`, embedded and tinted with the text color (`Mdi`); gpui-kit's Lucide icons are served next to them. Icons come from Material Design Icons, outline variants preferred.

### GPUI/gpui-kit details the code relies on

- The transcript is GPUI's `list` over `HaicoView::list` (a `ListState`): one row per message, then a spacer row. After a send the question is pinned to the top and the spacer grows to leave its answer room (`pin_to`, `layout_pin`), as the Servo page did; it uses the rows' measured bounds from the last frame. A row whose height changes (streaming, opening a section, editing) must be remeasured (`remeasure_items`), and a new message goes in before the spacer (`splice`).
- An `img` in a flex row needs a definite height, or the row can shrink it to nothing.
- Popover/menu content closures are rebuilt every frame and must not own the view: they hold a `WeakEntity<HaicoView>`.
- Math: gpui-kit's markdown parses `$…$`/`$$` but has no renderer; `view/math.rs` adds two `MarkdownPlugin`s that typeset with RaTeX (a KaTeX port, fonts embedded) and draw the formula as a `RenderImage` in the text color, cached per size/color/scale. A cached image must be freed with `cx.drop_image` when evicted, or it stays in GPUI's atlas. A formula RaTeX rejects is left unclaimed and shows as its source. `markdown::latex_delimiters` rewrites `\(…\)`/`\[…\]` to dollars before parsing.

### Other modules

- `store.rs` — `config.toml` + `chats/<id>.json` + `folders.json` (a chat names its folder by id), images in `chats/<id>/`, window placement in `window.toml`; atomic writes. API keys stored in plain text.
- `llm.rs` — OpenAI-compatible streaming client with reasoning, retries only before any output arrived, model listing (LM Studio's native `/api/v1/models` for display names, loaded state, vision, context length).
- `tools.rs` — `web_search` (DuckDuckGo, SearxNG or TinyFish), `web_get` and `web_fetch` (the page is read by the chat's own model, which extracts what the call's prompt asks for), each switched on per chat; requests impersonate Firefox (`FIREFOX_VERSION`).
- `files.rs` — a project's file tools (`list_dir`, `glob`, `grep`, `read_file`, `write_file`, `edit_file`), offered in a project unless set to Deny, and confined to its folder (`resolve` canonicalizes and refuses anything outside). `glob`/`grep` walk with the `ignore` crate (.gitignore honored, .git skipped, links not followed); Stop cancels a running search through `CancelOnDrop`. A project is a `Chat` with `project: Some(folder)`; it is created as soon as the folder is picked and named after it.
- `command.rs` + `shell.rs` — a project's `run_command` (from haico's `tools/shell.rs`/`shells.rs`): the shell from `shell` in the config (auto = Git Bash, else cmd), started in the project folder or a `cwd` inside it, no stdin, `CREATE_NO_WINDOW`, killed with its whole tree on timeout or Stop; output streams to the tool card (`Input::ToolOutput`).
- `gate.rs` — every tool call is cleared here before it runs: `permissions::refusal` (catastrophic commands, whatever the policy), the tool's `Policy` (Allow / Ask / Deny, per chat; Deny = not offered), an earlier "Allow all" (`permissions::Grants`, session-only), then Manual (the user, via `Input::Ask` → `Event::Approval` → `UiCmd::Answer`) or Auto (`audit.rs`: the chat's own model sees only the call, a diff for writes, a run script's contents; allow runs, deny refuses, no verdict twice falls to the user). Mode and policies are per chat, live mid-turn (`UiCmd::SetAccess`); a call's verdict is saved on its `ToolCall`.
- `permissions.rs` — command splitting (every shell's escape reading), prefixes and the "Allow all" scopes, from haico's `permissions.rs`.
- `readable.rs` — reader-mode extraction of fetched pages (Readability + html2text, tables re-rendered as markdown).
- `markdown.rs` — `split_think`, for servers that leave reasoning inline in `<think>` tags; `latex_delimiters` for math.

`llm.rs`, `tools.rs` and `readable.rs` were adapted from a sibling project called "haico"; their comments refer to it.

Release profile is optimized for speed (the default `opt-level = 3`, thin LTO, one codegen unit); release builds use the Windows GUI subsystem, so stderr isn't visible there.
