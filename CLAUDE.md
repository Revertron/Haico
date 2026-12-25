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
cargo test                     # unit tests in most modules, and whole turns (controller_tests.rs)
cargo test markdown::          # one module's tests; or a single test by name
```

`controller_tests.rs` drives a real `Controller` the way the view does, against `testserver.rs`, a scripted model server that keeps every request it got: what the model is sent is usually the thing to assert.

If an unchanged build recompiles `cpufeatures` and everything above it (30 s), set `RUSTC` to `%USERPROFILE%\.cargo\bin\rustc.exe`, the value cargo records for it.

Needs Rust 1.100+: gpui 0.3.0's macros use APIs that 1.99 still has unstable.
gpui-kit is pinned exactly (`=1.1.0`) because its API still changes between releases. The pin holds gpui itself (`=0.3.0`) but not gpui-component and gpui-base, which `cargo update` moves within 1.x: `Cargo.lock` has them at 1.1.0. Read the source in the cargo registry (`gpui-component-1.1.0`, `gpui-base-1.1.0`, `gpui-0.3.0`; older copies may sit next to them) rather than docs for newer versions.

There is no rustfmt config and the code uses lines up to ~120 columns, so don't run `cargo fmt` over whole files.

### Checking the UI without clicking

The app reads env vars at startup (`run_checks` in `view/mod.rs`):
- `HAICO_OPEN=<chat id>` opens a chat (`first` for the newest); `HAICO_TOP=1` starts it scrolled to the top.
- `HAICO_PROJECT=<folder>` makes a project of a folder (or finds the one it has) and starts a chat in it (skips the folder dialog).
- `HAICO_SEND=<text>` sends a message (into the opened chat or project, or a new chat).
- `HAICO_SETTINGS=servers|experts|web|mcp|skills|hooks|projects|audit|media|general` opens the settings dialog.

GPUI can't screenshot itself on Windows: capture the window from outside (e.g. PowerShell `CopyFromScreen` on its rect).

User data (config, chats) lives in `%APPDATA%\haico_agent` — the real one, shared with the user's installed app.
For anything that writes (sending, settings), point `APPDATA` at a scratch folder holding a copy of `config.toml`: the store finds its folder through it.

## Architecture

Three threads of control, connected by channels:

1. **View** (`view/`, main thread): the GPUI window. One `HaicoView` entity mirrors what the controller tells it (chat list, the open chat, models, attachments) and sends commands back; it owns no chat data beyond that mirror. Window placement is saved when the window closes.
2. **Controller** (`controller.rs`): a single actor on a 2-thread tokio runtime that owns all app state (config, chats, running turns, pending attachments). Knows nothing about GPUI or the window. Streaming text is batched and sent to the view every `FLUSH_EVERY` (100 ms).
3. **Turn tasks** (`turn.rs`, started by `Controller::start`): each reply runs as its own tokio task that streams from the server (`llm.rs`) and loops tool rounds (`tools.rs`) until the model answers without tool calls. Rounds are not capped; Stop and the `LoopGuard` (identical calls in a row, `loop_limit` in the config) are the brakes. Tasks report back to the controller only via `Input` messages, so the controller stays the sole owner of chats.

Before every round the task asks the controller what to send (`Input::NextRound` → `next_round`), which is where everything that joins a running turn joins it: messages sent meanwhile (`queued`), what the model has yet to be told (`Chat::untold`), and compaction. The request is built from the saved messages each time (`request.rs`), so whatever the model should see has to be in the `Chat`: a user message's `note` and a call's `note` are sent but not shown as the user's or the tool's words. The system prompt is made once per turn, since a change to it makes the server read the whole conversation again.

### View ↔ controller

- **View → controller**: `UiCmd` values through the `Input` channel (`HaicoView::send`). Adding a command means a `UiCmd` variant + a `handle_ui` arm + the call in the view.
- **Controller → view**: typed `Event`s (`Init`, `Chats`, `Chat`, `Msg`, `Models`, `Toast`, …) through a second channel; the view drains it in a task spawned on the window (`spawn_in`) and handles a whole batch in one frame (`on_event`). Messages arrive as `MessageView`s: `<think>` already split off, image paths resolved.
- The view keeps per-window UI state only: open reasoning/tool sections, the message being edited, the sidebar, menu queries.

### View modules

- `mod.rs` — `HaicoView`: state, event handling, actions (Ctrl+N, Ctrl+,, Escape), root layout, window placement, shared helpers (`icon`, `icon_btn`).
- `sidebar.rs` — folders (one level, by name; collapse kept in `folders.json`), then unfiled projects with their chats, then the other unfiled chats grouped by local day; search; right-click menus on chats (rename/move to folder/export/delete; also the "…" in the chat header) and folders, theme menu. Chats and projects drag onto a folder (`Dragged`) or below the folders to unfile; a project's chat stays with it. A dialog's Enter handler runs inside the view's update: commit through `this`, never `app.update` (nested update panics).
- `transcript.rs` — the virtual list and its rows, scrollbar, jump-to-latest button. Model output is untrusted: raw HTML shows as text (`raw_html(false)`), only http(s)/mailto links stay links, images in replies are never fetched (`image_source` returns nothing).
- `math.rs` — formulas in replies (see below).
- `composer.rs` — composer, attachments, the expert/web tools/MCP/thinking/model chips and their menus, status bar with the context meter (a click compacts); above it the panels for waiting messages, the task list, the model's question and an approval.
- `mentions.rs` — the list over the composer while a name is typed after an @, or a skill's after a /; it takes the keys in the capture phase, before the text does.
- `notices.rs` — a Windows toast (GPUI's `show_system_notification`, always silent) and a taskbar flash while the window is in the background, an in-window notice while another chat is open. The controller sends `Event::Attention` whenever a turn ends or waits; the view knows whether the user is looking.
- `changes.rs` — the card under a reply that changed files, the changes panel (a `uniform_list`, so every row has one height: a long line is wrapped into several rows by `Panel::wrap`, anew when the width changes; its left edge drags, and the width is kept as a share of the window's in `window.toml`), and the undo dialogs.
- `settings.rs` — the settings dialog, editing a draft `Config` that is only sent on Save.
- `palette.rs` + `theme.json` — Haico's own colors (`Palette`, used for Haico's own elements) and the gpui-kit light/dark themes built from them (for gpui-kit's widgets and code highlighting).
- `icons.rs` — Material Design Icons from `ui/icons/*.svg`, embedded and tinted with the text color (`Mdi`); gpui-kit's Lucide icons are served next to them. Icons come from Material Design Icons, outline variants preferred.

### GPUI/gpui-kit details the code relies on

- The transcript is GPUI's `list` over `HaicoView::list` (a `ListState`): one row per message, then a spacer row. After a send the question is pinned to the top and the spacer grows to leave its answer room (`pin_to`, `layout_pin`), as the Servo page did; it uses the rows' measured bounds from the last frame. A row whose height changes (streaming, opening a section, editing) must be remeasured (`remeasure_items`), and a new message goes in before the spacer (`splice`).
- An `img` in a flex row needs a definite height, or the row can shrink it to nothing.
- Popover/menu content closures are rebuilt every frame and must not own the view: they hold a `WeakEntity<HaicoView>`.
- Math: gpui-kit's markdown parses `$…$`/`$$` but has no renderer; `view/math.rs` adds two `MarkdownPlugin`s that typeset with RaTeX (a KaTeX port, fonts embedded) and draw the formula as a `RenderImage` in the text color, cached per size/color/scale. A cached image must be freed with `cx.drop_image` when evicted, or it stays in GPUI's atlas. A formula RaTeX rejects is left unclaimed and shows as its source. `markdown::latex_delimiters` rewrites `\(…\)`/`\[…\]` to dollars before parsing.

### Other modules

- `store.rs` — `config.toml` + `chats/<id>.json` + `projects.json` + `folders.json` (a chat or a project names its folder by id), images in `chats/<id>/`, what files held before the model changed them in `checkpoints/<id>/`, window placement in `window.toml`; atomic writes. API keys stored in plain text. Remove a chat's messages with `Chat::truncate`/`remove_messages`, which keep the compactions in step.
- `agent.rs` — sub-agents (`sub_agent`). The call waits for the helper's report; calls made in a row in one reply run side by side (`Runner::run_agents`), up to the model's `Slots`, which all chats share: the user's number (`Config::sub_agents`, per server and model), else the `parallel` LM Studio loaded the model with (asked again as helpers start), else 1. All are cleared before any starts. A helper writes only in the places its call's `write_to` lists (a file of its own and a shared one, say); that is approved once, as a write (`gate::rule`). Helpers of one reply can share a folder but not a file: one that another has written can only be added to (`Claims`, `append_to_file`). Its other calls go through the gate as its own (`Gate::agent`), it has its own `seen`, and it lives in the turn's task, so Stop drops it. The chat keeps its steps and the changes it made on the `ToolCall`, not what it read. Its context isn't compacted: near `compact_at` (80% when that is 0), or in a loop, it has to report.
- `project.rs` — the system prompt: the expert's, the web tools, and in a project how to work, the environment, git state (found once per chat) and the first of `HAICO.md`, `AGENTS.md`, `CLAUDE.md`, read every turn.
- `seen.rs` — what the model has read of each file: `write_file` over an existing file and `replace_all` need its current version read whole. Also what it has added with `append_to_file`, since models repeat a call and the text would be there twice. Forgotten when the history they were in is cut or summarized.
- `changes.rs` — a write's `Change` is kept on its `ToolCall` (a sub-agent's call has all of its), recorded on the writing thread (`files::Record`) because Stop drops the call's future after the write has landed. Undo puts files back to before a message, later changes included, and tells the model. Changes made by commands are not tracked.
- `compact.rs` — replaces older messages, in what is sent only, by notes the model writes: at `compact_at` percent of the window, when the server refuses a request for its length, or by hand. `Chat::compactions` says from which message on the history is sent as it is.
- `thoughts.rs` — what is sent of the thinking in earlier replies is the chat's choice (`store::Thoughts`: Keep, Compress, Drop, the default), made when the request is built (`request::thoughts`); the chat keeps all of it. With Compress the model writes a short version of each reply's thinking from `compress_over` tokens on (`Message::short_reasoning`), on the side (`Controller::shorten_last`); the next round waits for it, so that what the server has read doesn't change after.
- `mention.rs` — files and folders named in a message with an @: read when the message joins the conversation (and again on Regenerate and Edit), kept on it (`Message::mentions`) and sent with it, and counted as read for `seen.rs`. Also what the composer's list matches.
- `tasks.rs` — `todo_write` and `ask_user`, offered in projects; run in `turn.rs` (`user_tool`), since they only concern the user.
- `llm.rs` — OpenAI-compatible streaming client with reasoning, retries only before any output arrived, model listing (LM Studio's native `/api/v1/models` for display names, loaded state, vision, context length; elsewhere the context size as each server names it in `/v1/models`, or llama.cpp's `/props`). The user's number for a server and model (`Config::window`, set in the model menu) goes before any of them.
- `tools.rs` — `web_search` (DuckDuckGo, SearxNG or TinyFish), `web_get` and `web_fetch` (the page is read by the chat's own model, which extracts what the call's prompt asks for), each switched on per chat; requests impersonate Firefox (`FIREFOX_VERSION`).
- `skills.rs` — skills (from haico's `skills.rs`): folders with a `SKILL.md`, from the project's and the home folder's `.haico`, `.agents` and `.claude`, and `%APPDATA%\haico_agent\skills`; found anew every turn, less the config's `skills_off`. The system prompt has their names and descriptions (`index`), and the `skill` tool returns the instructions, or with `file` one of the skill's own files, which the file tools can't reach. Offered in projects unless switched off, in plain chats only once switched on (`skills::on`) or after the user has started one. `/name` at the start of a message or a paragraph of it puts the instructions with the message, as a `Mention` whose path begins with a /. `Store::at` has no home folder, so tests don't find the developer's skills.
- `hooks.rs` — hooks (from haico's `hooks/`): the user's commands or HTTP endpoints, in Claude Code's format and protocol, from `%APPDATA%\haico_agent\hooks.json` (every chat) and a project's `.haico/hooks.json`, which runs only once the user has allowed it as it stands (`hook-approvals.json` keeps their word under the file's fingerprint; the panel over the composer asks). Both are read anew every turn into one `Hooks` that the turn's `Gate` holds. `Gate::fire` runs them; `PreToolUse` and `PermissionRequest` in `Gate::clear`, `PostToolUse(Failure)` in `Gate::after`, the rest in `turn.rs`, `Notification` with `Controller::attention`. Arguments a hook changed are checked from the start again (`Gate::allowed`, and a sub-agent's places), or a hook could move a call past a boundary. A user message is `unchecked` until `UserPromptSubmit` has seen it (`Next::Check`); one held back stays in the chat as `blocked` and must be left out of everything the model reads. What a `Stop` hook answers a reply with is the reply's `go_on`. What the user sees of hooks is `HookNote`s on the message or the call. No cap on time or on how often `Stop` sends the model back: the hook's `timeout` and Stop are the brakes.
- `mcp.rs` — MCP servers (from haico's `mcp/`, over rmcp): `[[mcp_servers]]` in the config, as a program (stdio) or at a URL (streamable HTTP); tools only, no browser sign-in. `Hub` starts a server when a turn first needs it or when it is switched on, and all chats share it; one whose settings contain `${workspaceFolder}` runs once per project. On or off is a policy like a tool's, under `mcp__<server>` (off by default), and its tools `mcp__<server>__<tool>` follow it until set by themselves (`store::policy`), so it is per chat and a project's next chat starts with it. The turn waits for its servers before the first round (`Runner::add_mcp_tools`) and keeps the tools it began with. One that has died is started again by the next call. Images in a result go to the model as `read_file`'s do (`Output::images`). Sub-agents get only the tools marked `readOnlyHint`. A process is in a job object, so `npx`'s child goes with it.
- `files.rs` — a project's file tools (`list_dir`, `glob`, `grep`, `read_file`, `write_file`, `edit_file`, `append_to_file`), offered in a project unless set to Deny, and confined to its folder (`resolve` canonicalizes and refuses anything outside). Writes run one at a time across the app (`WRITING`) and are numbered (`Change::at`), which is the order undo goes by. `append_to_file` has `write_file`'s policy until it is set by itself. `glob`/`grep` walk with the `ignore` crate (.gitignore honored, .git skipped, links not followed); Stop cancels a running search through `CancelOnDrop`. A `Project` is a record of its own (`projects.json`), and its chats are the ones whose `project` is its `dir`, always spelled the same (`Store::load_projects` sees to it, and makes projects of chats saved when a project was a single chat). `read_file` gives a PNG, JPEG, GIF or WebP (told by its bytes; WebP goes out as PNG, up to `max_image_mb`) as `Output::images`, which are kept with the chat's images and named on the `ToolCall` (`Mention::image` for one named with an @). A tool result can only hold text, so `request.rs` sends them in a user message after the round's results, with the user's next words if there are any. `Chat::blind` leaves them out, but not the user's attachments: set when LM Studio lists the model without vision, or when a server refuses the request for them (`llm::refuses_images`, `Need::Blind`). A sub-agent's images are deleted when it is done.
- `video.rs` — a video (`read_file`, or attached) goes to the model as frames, JPEGs of at most 256 tokens' size, each after a "Time: 1.5s" text, as Muse Glimmer's own processor has them: LM Studio's API refuses every content type but `text` and `image_url`. `Config::video_fps` and `video_frames` set how many. Decoded with Media Foundation (what Windows can play; HEVC and AV1 need the Store's extensions). Frames are images like any other, with their time in the file name (`store::frame_time`); a run of rising times is one video (`same_video`). To a model whose server lists `video` among its `input_modalities` (`ModelInfo::video`, llama.cpp and OpenRouter; `Chat::watches`) the file goes whole, as a `video_url`: kept before its frames among the chat's images, with its length in the name (`store::video_length`), unless it is over `max_video_mb`, only a part was asked for, or its frames take fewer tokens (llama.cpp has no cap on frames). A refusal has the frames sent instead (`Need::Blind`, before images are given up). An @ only names a video, for the model to open: decoding takes seconds, and mentions are read on the controller's thread.
- `command.rs` + `shell.rs` — a project's `run_command` (from haico's `tools/shell.rs`/`shells.rs`): the shell from `shell` in the config (auto = Git Bash, else cmd), started in the project folder or a `cwd` inside it, no stdin, `CREATE_NO_WINDOW`, killed with its whole tree on timeout or Stop; output streams to the tool card (`Input::ToolOutput`).
- `gate.rs` — every tool call is cleared here before it runs: `permissions::refusal` (catastrophic commands, whatever the policy), the tool's `Policy` (Allow / Ask / Deny, per chat; Deny = not offered), the user's hooks (one that asks gets the user, in Auto too), an earlier "Allow all" (`permissions::Grants`, session-only), then Manual (the user, via `Input::Ask` → `Event::Approval` → `UiCmd::Answer`) or Auto (`audit.rs`: a `Reviewer` sees the call, a diff for writes, a run script's contents, and unless `Audit::hears` is off what the user has said (`audit::said`, asked of the controller with `Input::Said`: their messages with code blocks marked as pasted, answers, refusals, "Allow all"; never the model's words, a tool's result, or a call allowed once); allow runs, deny refuses, no verdict twice falls to the user). The reviewer is made at the start of a turn from `Config::audit`: the chat's own model, the same at another effort, or a connection of its own, which may be a decision model (`Client::decide`, `/v1/systemone`): one `choice` question over `audit::KINDS`, where the probability of `ordinary` has to reach `allow_from`. Remembered allows count for the reviewer that gave them (`Reviewer::key`). Mode and policies are per chat, live mid-turn (`UiCmd::SetAccess`); a call's verdict is saved on its `ToolCall`.
- `permissions.rs` — command splitting (every shell's escape reading), prefixes and the "Allow all" scopes, from haico's `permissions.rs`.
- `readable.rs` — reader-mode extraction of fetched pages (Readability + html2text, tables re-rendered as markdown).
- `markdown.rs` — `split_think`, for servers that leave reasoning inline in `<think>` tags; `latex_delimiters` for math.

`llm.rs`, `tools.rs` and `readable.rs` were adapted from a sibling project called "haico"; their comments refer to it.

Release profile is optimized for speed (the default `opt-level = 3`, thin LTO, one codegen unit); release builds use the Windows GUI subsystem, so stderr isn't visible there.
