//! Haico's icons: Material Design Icons (outline variants) from ui/icons, embedded and drawn
//! as SVGs tinted with the text color. gpui-kit's own icons are served alongside them.

use gpui_kit::component::IconNamed;
use gpui_kit::{AssetSource, SharedString};
use std::borrow::Cow;

macro_rules! mdi {
    ($($variant:ident => $file:literal),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Mdi { $($variant),* }

        impl IconNamed for Mdi {
            fn path(self) -> SharedString {
                match self { $(Mdi::$variant => concat!("mdi/", $file, ".svg")),* }.into()
            }
        }

        fn embedded(path: &str) -> Option<&'static [u8]> {
            match path {
                $(concat!("mdi/", $file, ".svg") => Some(include_bytes!(concat!("../../ui/icons/", $file, ".svg"))),)*
                _ => None,
            }
        }
    };
}

mdi! {
    AccountCog => "account-cog-outline",
    Alert => "alert-circle-outline",
    ArrowExpand => "arrow-expand-horizontal",
    ArrowUp => "arrow-up",
    Clock => "clock-outline",
    Collapse => "arrow-collapse-vertical",
    Help => "help-circle-outline",
    Hook => "hook",
    ListChecks => "format-list-checks",
    Play => "play-outline",
    CodeBlockBraces => "code-block-braces",
    Chat => "chat-outline",
    Console => "console",
    Hand => "hand-back-right-outline",
    Robot => "robot-outline",
    ShieldAlert => "shield-alert-outline",
    ShieldCheck => "shield-check-outline",
    ShieldOff => "shield-off-outline",
    ChevronDown => "chevron-down",
    ChevronRight => "chevron-right",
    Close => "close",
    Cog => "cog-outline",
    Copy => "content-copy",
    Creation => "creation-outline",
    DockLeft => "dock-left",
    DockRight => "dock-right",
    Undo => "undo-variant",
    Dots => "dots-horizontal",
    Export => "export-variant",
    Eye => "eye-outline",
    FileDocument => "file-document-outline",
    Image => "image-outline",
    Movie => "movie-outline",
    FilePlus => "file-plus-outline",
    FileSearch => "file-search-outline",
    Folder => "folder-outline",
    FolderOpen => "folder-open-outline",
    FolderPlus => "folder-plus-outline",
    FolderSearch => "folder-search-outline",
    Lightbulb => "lightbulb-outline",
    Magnify => "magnify",
    Message => "message-outline",
    Paperclip => "paperclip",
    Pencil => "pencil-outline",
    Plug => "power-plug-outline",
    Plus => "plus",
    Refresh => "refresh",
    School => "school-outline",
    Server => "server-outline",
    SquareEdit => "square-edit-outline",
    Stop => "stop",
    TextBoxPlus => "text-box-plus-outline",
    TextBoxSearch => "text-box-search-outline",
    ThemeLightDark => "theme-light-dark",
    Trash => "trash-can-outline",
    Web => "web",
}

/// Haico's icons first, then gpui-kit's (its widgets draw Lucide icons).
pub struct Assets;

impl AssetSource for Assets {
    fn load(&self, path: &str) -> gpui_kit::Result<Option<Cow<'static, [u8]>>> {
        match embedded(path) {
            Some(bytes) => Ok(Some(Cow::Borrowed(bytes))),
            None => gpui_kit::assets::Assets.load(path),
        }
    }

    fn list(&self, path: &str) -> gpui_kit::Result<Vec<SharedString>> {
        gpui_kit::assets::Assets.list(path)
    }
}
