#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod controller;
mod keyutils;
mod llm;
mod markdown;
mod readable;
mod shell;
mod store;
mod tools;

use winit::event_loop::EventLoop;

fn main() -> anyhow::Result<()> {
    rustls::crypto::aws_lc_rs::default_provider().install_default().ok();

    let store = store::Store::open()?;
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().worker_threads(2).build()?;

    let event_loop = EventLoop::<shell::AppEvent>::with_user_event().build()?;
    let proxy = event_loop.create_proxy();
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let core = controller::Controller::new(store.clone(), proxy.clone(), tx.clone());
    let theme = core.theme();
    runtime.spawn(core.run(rx));

    let mut app = shell::App::new(proxy, tx, store, theme);
    event_loop.run_app(&mut app)?;
    Ok(())
}
