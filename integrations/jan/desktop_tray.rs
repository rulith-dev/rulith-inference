//! Windows presentation of Jan's desktop tray. The main WebView stays mounted.
use crate::core::app::settings_store::{flush_settings, settings_get, settings_set};
use serde_json::Value;
use std::sync::OnceLock;
use tauri::{menu::MenuItem, AppHandle, Listener, Manager, Wry};
use windows::{
    core::HSTRING,
    Data::Xml::Dom::XmlDocument,
    UI::Notifications::{ToastNotification, ToastNotificationManager},
};

fn preferences() -> Value {
    settings_get("setting-general".into())
        .and_then(|blob| serde_json::from_str::<Value>(&blob).ok())
        .and_then(|blob| blob.get("state").cloned())
        .unwrap_or_default()
}

pub fn start_hidden() -> bool {
    preferences()["startInTray"].as_bool().unwrap_or(false)
}

pub fn show(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

fn messages(chinese: bool) -> &'static Value {
    static EN: OnceLock<Value> = OnceLock::new();
    static ZH: OnceLock<Value> = OnceLock::new();
    let (cache, source) = if chinese {
        (
            &ZH,
            include_str!("../../web-app/src/locales/zh-CN/strixllama.json"),
        )
    } else {
        (
            &EN,
            include_str!("../../web-app/src/locales/en/strixllama.json"),
        )
    };
    cache.get_or_init(|| serde_json::from_str(source).expect("invalid tray locale"))
}

fn message<'a>(locale: &'a Value, key: &str) -> &'a str {
    locale["tray"][key].as_str().expect("missing tray message")
}

fn notify_hidden(app: &AppHandle, body: &str) -> windows::core::Result<()> {
    let xml = XmlDocument::new()?;
    xml.LoadXml(&HSTRING::from("<toast><visual><binding template=\"ToastGeneric\"><text>Rulith Inference</text><text/></binding></visual></toast>"))?;
    let text = xml.GetElementsByTagName(&HSTRING::from("text"))?.Item(1)?;
    text.AppendChild(&xml.CreateTextNode(&HSTRING::from(body))?)?;
    ToastNotificationManager::CreateToastNotifierWithId(&HSTRING::from(&*app.config().identifier))?
        .Show(&ToastNotification::CreateToastNotification(&xml)?)
}

pub fn hide_on_close(app: &AppHandle) -> bool {
    let prefs = preferences();
    if !prefs["closeToTray"].as_bool().unwrap_or(true) || app.tray_by_id("tray").is_none() {
        return false;
    }
    let Some(window) = app.get_webview_window("main") else {
        return false;
    };
    if window.hide().is_err() {
        return false;
    }

    const NOTICE: &str = "rulith-tray-notified";
    if settings_get(NOTICE.into()).as_deref() != Some("true") {
        let locale = messages(prefs["currentLanguage"] == "zh-CN");
        match notify_hidden(app, message(locale, "notice")) {
            Ok(()) => {
                let _ = settings_set(NOTICE.into(), "true".into());
                flush_settings();
            }
            Err(error) => log::warn!("Tray notification: {error}"),
        }
    }
    true
}

pub fn bind_menu(app: &AppHandle, open: MenuItem<Wry>, unload: MenuItem<Wry>, quit: MenuItem<Wry>) {
    let set_labels = move |locale: &Value| -> tauri::Result<()> {
        open.set_text(message(locale, "show"))?;
        quit.set_text(message(locale, "quit"))
    };
    let locale = messages(preferences()["currentLanguage"] == "zh-CN");
    let _ = set_labels(locale);
    let _ = unload.set_text(message(locale, "unload"));
    let handle = app.clone();
    app.listen("rulith-tray-state", move |event| {
        #[derive(serde::Deserialize)]
        struct State {
            phase: String,
            enabled: bool,
            chinese: bool,
        }
        let Ok(state) = serde_json::from_str::<State>(event.payload()) else {
            return;
        };
        let locale = messages(state.chinese);
        let Some(phase) = locale["tray"][&state.phase].as_str() else {
            return;
        };
        let _ = set_labels(locale);
        let _ = unload.set_text(message(locale, "unload"));
        let _ = unload.set_enabled(state.enabled);
        if let Some(tray) = handle.tray_by_id("tray") {
            let _ = tray.set_tooltip(Some(format!("Rulith Inference · {phase}")));
        }
    });
}
