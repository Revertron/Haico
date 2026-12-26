#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod agent;
mod audit;
mod browser;
mod changes;
mod command;
mod compact;
mod controller;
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

    // Runs until the window closes; the runtime lives as long, for the controller and turns.
    view::run(store, tx, events_rx, theme);
    // Not dropped, which waits for every blocking thread: on Windows those read a background
    // job's pipes, and a dev server never closes them, so the app would linger unseen after its
    // window closed. Exiting closes the job object, which kills the jobs (`shell::contain`).
    runtime.shutdown_background();
    Ok(())
}
