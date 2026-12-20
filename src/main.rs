#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod controller;
mod files;
mod llm;
mod markdown;
mod readable;
mod store;
mod tools;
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
    Ok(())
}
