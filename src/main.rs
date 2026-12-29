#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod agent;
mod audit;
mod browser;
mod changes;
mod command;
mod compact;
mod controller;
#[cfg(unix)]
mod ffmpeg;
mod files;
mod gate;
mod hooks;
mod llm;
mod markdown;
mod mcp;
mod mention;
mod page;
mod permissions;
mod project;
mod readable;
mod request;
mod seen;
mod shell;
mod skills;
mod steps;
mod store;
mod tasks;
mod thoughts;
#[cfg(test)]
mod testserver;
mod tools;
mod turn;
mod video;
mod view;

fn main() -> anyhow::Result<()> {
    rustls::crypto::aws_lc_rs::default_provider().install_default().ok();

    let store = store::Store::open()?;
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().worker_threads(2).build()?;

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let (events_tx, events_rx) = tokio::sync::mpsc::unbounded_channel();
    let core = controller::Controller::new(store.clone(), events_tx, tx.clone());
    let theme = core.theme();
    runtime.spawn(core.run(rx));
    #[cfg(unix)]
    runtime.spawn(end_on_signal());

    // Runs until the window closes; the runtime lives as long, for the controller and turns.
    view::run(store, tx, events_rx, theme);
    // Not dropped, which waits for every blocking thread: on Windows those read a background
    // job's pipes, and a dev server never closes them, so the app would linger unseen after its
    // window closed. Exiting closes the job object, which kills the jobs (`shell::contain`).
    runtime.shutdown_background();
    #[cfg(unix)]
    shell::end_all();
    Ok(())
}

/// Ctrl+C in the terminal, logging out or `kill`: what the app has started is in process groups of
/// its own, which none of these reach.
#[cfg(unix)]
async fn end_on_signal() {
    use tokio::signal::unix::{SignalKind, signal};
    let (Ok(mut int), Ok(mut term), Ok(mut hup)) =
        (signal(SignalKind::interrupt()), signal(SignalKind::terminate()), signal(SignalKind::hangup()))
    else {
        return;
    };
    let number = tokio::select! {
        _ = int.recv() => libc::SIGINT,
        _ = term.recv() => libc::SIGTERM,
        _ = hup.recv() => libc::SIGHUP,
    };
    shell::end_all();
    // At once, as the signal would have: `exit` runs the graphics driver's cleanup under a window
    // that is still drawing.
    unsafe { libc::_exit(128 + number) }
}
