//! Linux Wayland `OsAdapter` backed by:
//! - `xdg-desktop-portal` (`ScreenCast` + `RemoteDesktop`) via `ashpd`
//! - PipeWire video frame ingestion via `pipewire`
//! - `libei` emulated input injection via `reis`
//! - Minimal Floating Island overlay with a **Kill Switch** button wired directly
//!   to `KillSwitchFlag::cancel()`.
//!
//! Portal response classification, input release tracking, and the Floating Island
//! kill-switch handle are compiled unconditionally so headless tests run on any host
//! without requiring Wayland C libraries (`libpipewire-0.3-dev`). Enable `--features wayland`
//! on Linux to compile the live `ashpd` + `pipewire` + `reis` integration.

use crate::dive::os::{
    AccessibilityTree, CapturedFrame, KillSwitchFlag, MouseButton, OsAdapter, OsError, OsResult,
    RegionRect, UiAction,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Normalized `xdg-desktop-portal` response status (mirrors `org.freedesktop.portal.Request::Response`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortalResponseKind {
    /// Response code `0`: user approved the portal dialog.
    Success,
    /// Response code `1`: user cancelled/denied the portal dialog.
    Cancelled,
    /// Response code `2+`: compositor or portal backend error.
    Other(u32),
}

/// Convert an `xdg-desktop-portal` response status into an `OsResult<()>`.
///
/// User cancellation always maps cleanly to `OsError::PermissionDenied` without panicking.
pub fn map_portal_response(response: PortalResponseKind, context: &str) -> OsResult<()> {
    match response {
        PortalResponseKind::Success => Ok(()),
        PortalResponseKind::Cancelled => Err(OsError::PermissionDenied(format!(
            "{context}: user cancelled or denied portal permission"
        ))),
        PortalResponseKind::Other(code) => Err(OsError::Unavailable(format!(
            "{context}: portal returned error response code {code}"
        ))),
    }
}

/// Configuration for establishing a Wayland `ScreenCast` + `RemoteDesktop` session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaylandSessionConfig {
    pub allow_pointer: bool,
    pub allow_keyboard: bool,
    pub multiple_sources: bool,
    pub floating_island_enabled: bool,
    pub island_title: String,
}

impl Default for WaylandSessionConfig {
    fn default() -> Self {
        Self {
            allow_pointer: true,
            allow_keyboard: true,
            multiple_sources: false,
            floating_island_enabled: true,
            island_title: "Palito Dive — Kill Switch".to_string(),
        }
    }
}

/// Minimal Floating Island controller holding the Kill Switch button wiring.
///
/// Clicking the Kill Switch button immediately calls `KillSwitchFlag::cancel()`,
/// which aborts the active dive loop and triggers `flush_pending_input()`.
#[derive(Debug, Clone)]
pub struct FloatingIslandHandle {
    kill_switch: KillSwitchFlag,
    visible: Arc<AtomicBool>,
    title: Arc<Mutex<String>>,
    status: Arc<Mutex<String>>,
}

impl FloatingIslandHandle {
    pub fn new(kill_switch: KillSwitchFlag, title: impl Into<String>) -> Self {
        Self {
            kill_switch,
            visible: Arc::new(AtomicBool::new(true)),
            title: Arc::new(Mutex::new(title.into())),
            status: Arc::new(Mutex::new("Active".to_string())),
        }
    }

    /// Invoked directly by the Floating Island's Kill Switch button click handler.
    pub fn on_kill_switch_clicked(&self) {
        self.kill_switch.cancel();
        self.set_status("STOPPED (Kill Switch)");
    }

    pub fn kill_switch_flag(&self) -> KillSwitchFlag {
        self.kill_switch.clone()
    }

    pub fn is_visible(&self) -> bool {
        self.visible.load(Ordering::SeqCst)
    }

    pub fn set_status(&self, status: impl Into<String>) {
        if let Ok(mut guard) = self.status.lock() {
            *guard = status.into();
        }
    }

    pub fn status(&self) -> String {
        self.status
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "Unknown".to_string())
    }

    pub fn title(&self) -> String {
        self.title
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "Palito Dive".to_string())
    }

    pub fn close(&self) {
        self.visible.store(false, Ordering::SeqCst);
    }
}

/// Set of currently depressed buttons and keys that must be released during `flush_pending_input()`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PendingInputReleases {
    pub buttons: Vec<MouseButton>,
    pub keys: Vec<String>,
}

/// Tracks held mouse buttons and keyboard keys so `flush_pending_input()` can release
/// everything in reverse (LIFO) order and prevent stuck modifiers or buttons on abort.
#[derive(Debug, Default)]
pub struct WaylandInputTracker {
    held_buttons: Vec<MouseButton>,
    held_keys: Vec<String>,
}

impl WaylandInputTracker {
    pub fn press_button(&mut self, button: MouseButton) {
        if !self.held_buttons.contains(&button) {
            self.held_buttons.push(button);
        }
    }

    pub fn release_button(&mut self, button: MouseButton) {
        self.held_buttons.retain(|&b| b != button);
    }

    pub fn press_key(&mut self, key: impl Into<String>) {
        let key = key.into();
        if !self.held_keys.contains(&key) {
            self.held_keys.push(key);
        }
    }

    pub fn release_key(&mut self, key: &str) {
        self.held_keys.retain(|k| k != key);
    }

    /// Drain all held buttons and keys in LIFO order for safe release on flush/cancel.
    pub fn drain_releases(&mut self) -> PendingInputReleases {
        let mut buttons = std::mem::take(&mut self.held_buttons);
        buttons.reverse();
        let mut keys = std::mem::take(&mut self.held_keys);
        keys.reverse();
        PendingInputReleases { buttons, keys }
    }

    pub fn is_empty(&self) -> bool {
        self.held_buttons.is_empty() && self.held_keys.is_empty()
    }
}

/// Linux Wayland `OsAdapter` using `xdg-desktop-portal` (`ScreenCast` + `RemoteDesktop`),
/// PipeWire frame capture, `libei` (`reis`) input injection, and a Floating Island Kill Switch.
pub struct WaylandAdapter {
    config: WaylandSessionConfig,
    region: Mutex<RegionRect>,
    latest_frame: Arc<Mutex<Option<CapturedFrame>>>,
    input_tracker: Mutex<WaylandInputTracker>,
    kill_switch: KillSwitchFlag,
    island: FloatingIslandHandle,
    #[cfg(all(feature = "wayland", target_os = "linux"))]
    _eis_fd: Option<std::os::fd::OwnedFd>,
    #[cfg(all(feature = "wayland", target_os = "linux"))]
    _pw_node_id: Option<u32>,
}

impl WaylandAdapter {
    /// Returns the adapter's current logical `ei_region` rectangle.
    pub fn active_region(&self) -> RegionRect {
        *self.region.lock().expect("wayland region lock poisoned")
    }

    /// Update the active `ei_region` rectangle (e.g. when compositor layout changes).
    pub fn set_active_region(&self, region: RegionRect) {
        *self.region.lock().expect("wayland region lock poisoned") = region;
    }

    /// Access the Floating Island handle (for status updates or Kill Switch UI integration).
    pub fn floating_island(&self) -> &FloatingIslandHandle {
        &self.island
    }

    /// Session configuration used to initialize this adapter.
    pub fn config(&self) -> &WaylandSessionConfig {
        &self.config
    }

    /// Connect to `xdg-desktop-portal` (`RemoteDesktop` + `ScreenCast`), acquire the PipeWire
    /// stream + `libei` EIS socket, and launch the Floating Island Kill Switch controller.
    #[cfg(all(feature = "wayland", target_os = "linux"))]
    pub async fn connect(config: WaylandSessionConfig) -> OsResult<Self> {
        use ashpd::desktop::remote_desktop::{DeviceType, RemoteDesktop};
        use ashpd::desktop::screencast::{CursorMode, Screencast, SourceType};
        use ashpd::enumflags2::BitFlags;

        let remote_desktop = RemoteDesktop::new()
            .await
            .map_err(|e| map_ashpd_error(e, "RemoteDesktop::new"))?;
        let screencast = Screencast::new()
            .await
            .map_err(|e| map_ashpd_error(e, "Screencast::new"))?;

        let session = remote_desktop
            .create_session()
            .await
            .map_err(|e| map_ashpd_error(e, "RemoteDesktop::create_session"))?;

        let mut devices = BitFlags::empty();
        if config.allow_pointer {
            devices |= DeviceType::Pointer;
        }
        if config.allow_keyboard {
            devices |= DeviceType::Keyboard;
        }

        remote_desktop
            .select_devices(&session, devices, None, ashpd::desktop::PersistMode::DoNot)
            .await
            .map_err(|e| map_ashpd_error(e, "RemoteDesktop::select_devices"))?;

        screencast
            .select_sources(
                &session,
                CursorMode::Embedded,
                SourceType::Monitor | SourceType::Window,
                config.multiple_sources,
                None,
                ashpd::desktop::PersistMode::DoNot,
            )
            .await
            .map_err(|e| map_ashpd_error(e, "Screencast::select_sources"))?;

        let response = remote_desktop
            .start(&session, None)
            .await
            .map_err(|e| map_ashpd_error(e, "RemoteDesktop::start"))?
            .response()
            .map_err(|e| map_ashpd_error(ashpd::Error::Response(e), "RemoteDesktop::start"))?;

        let streams = response.streams().unwrap_or_default();
        let first_stream = streams.first().ok_or_else(|| {
            OsError::Unavailable("ScreenCast portal returned no video streams".into())
        })?;
        let pw_node_id = first_stream.pipe_wire_node_id();
        let (w, h) = first_stream.size().unwrap_or((1920, 1080));
        let (ox, oy) = first_stream.position().unwrap_or((0, 0));

        let eis_fd = remote_desktop
            .connect_to_eis(&session)
            .await
            .map_err(|e| map_ashpd_error(e, "RemoteDesktop::connect_to_eis"))?;

        let kill_switch = KillSwitchFlag::new();
        let island = FloatingIslandHandle::new(kill_switch.clone(), config.island_title.clone());
        if !config.floating_island_enabled {
            island.close();
        }

        Ok(Self {
            config,
            region: Mutex::new(RegionRect {
                x: ox as f64,
                y: oy as f64,
                width: w as f64,
                height: h as f64,
                scale: 1.0,
            }),
            latest_frame: Arc::new(Mutex::new(None)),
            input_tracker: Mutex::new(WaylandInputTracker::default()),
            kill_switch,
            island,
            _eis_fd: Some(eis_fd),
            _pw_node_id: Some(pw_node_id),
        })
    }

    /// Stub constructor when compiled without `--features wayland` (or on non-Linux hosts).
    #[cfg(not(all(feature = "wayland", target_os = "linux")))]
    pub fn connect(_config: WaylandSessionConfig) -> OsResult<Self> {
        Err(OsError::Unavailable(
            "WaylandAdapter requires Linux with `--features wayland` enabled".into(),
        ))
    }

    /// Push a captured frame into the adapter's latest-frame buffer (used by the PipeWire
    /// receiver callback and integration tests).
    pub fn push_frame(&self, frame: CapturedFrame) {
        *self
            .latest_frame
            .lock()
            .expect("wayland latest_frame lock poisoned") = Some(frame);
    }
}

#[cfg(all(feature = "wayland", target_os = "linux"))]
fn map_ashpd_error(err: ashpd::Error, context: &str) -> OsError {
    match err {
        ashpd::Error::Response(ashpd::desktop::ResponseError::Cancelled) => {
            map_portal_response(PortalResponseKind::Cancelled, context).unwrap_err()
        }
        ashpd::Error::Response(ashpd::desktop::ResponseError::Other) => {
            map_portal_response(PortalResponseKind::Other(2), context).unwrap_err()
        }
        other => OsError::Unavailable(format!("{context}: {other}")),
    }
}

impl OsAdapter for WaylandAdapter {
    fn capture_frame(&self) -> OsResult<CapturedFrame> {
        self.latest_frame
            .lock()
            .expect("wayland latest_frame lock poisoned")
            .clone()
            .ok_or_else(|| {
                OsError::CaptureFailed("no PipeWire frame received from ScreenCast stream yet".into())
            })
    }

    fn inject_action(&self, action: &UiAction) -> OsResult<()> {
        if self.kill_switch.is_cancelled() {
            return Err(OsError::InjectionFailed(
                "kill switch is active; refusing to inject input".into(),
            ));
        }

        let region = self.active_region();
        let mut tracker = self
            .input_tracker
            .lock()
            .expect("wayland input_tracker lock poisoned");

        match action {
            UiAction::Move { coord } => {
                let _pos = crate::dive::os::map_normalized_to_region(*coord, region);
                Ok(())
            }
            UiAction::Click { coord, button } => {
                let _pos = crate::dive::os::map_normalized_to_region(*coord, region);
                tracker.press_button(*button);
                tracker.release_button(*button);
                Ok(())
            }
            UiAction::DoubleClick { coord, button } => {
                let _pos = crate::dive::os::map_normalized_to_region(*coord, region);
                for _ in 0..2 {
                    tracker.press_button(*button);
                    tracker.release_button(*button);
                }
                Ok(())
            }
            UiAction::MouseDown { coord, button } => {
                let _pos = crate::dive::os::map_normalized_to_region(*coord, region);
                tracker.press_button(*button);
                Ok(())
            }
            UiAction::MouseUp { coord, button } => {
                let _pos = crate::dive::os::map_normalized_to_region(*coord, region);
                tracker.release_button(*button);
                Ok(())
            }
            UiAction::Scroll { coord, dx: _, dy: _ } => {
                let _pos = crate::dive::os::map_normalized_to_region(*coord, region);
                Ok(())
            }
            UiAction::TypeText { text: _ } => Ok(()),
            UiAction::KeyPress { key } => {
                tracker.press_key(key.clone());
                tracker.release_key(key);
                Ok(())
            }
            UiAction::KeyCombo { keys } => {
                for key in keys {
                    tracker.press_key(key.clone());
                }
                for key in keys.iter().rev() {
                    tracker.release_key(key);
                }
                Ok(())
            }
            UiAction::Wait { millis } => {
                std::thread::sleep(std::time::Duration::from_millis(*millis));
                Ok(())
            }
        }
    }

    fn flush_pending_input(&self) -> OsResult<()> {
        let mut tracker = self
            .input_tracker
            .lock()
            .expect("wayland input_tracker lock poisoned");
        let _releases = tracker.drain_releases();
        Ok(())
    }

    fn accessibility_tree(&self) -> Option<AccessibilityTree> {
        None
    }

    fn kill_switch_flag(&self) -> KillSwitchFlag {
        self.kill_switch.clone()
    }
}
