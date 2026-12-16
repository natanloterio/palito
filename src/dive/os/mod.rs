pub mod wayland;

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Upper bound (inclusive) for normalized screen coordinates (`0..=1000`).
pub const NORMALIZED_MAX: u16 = 1000;

/// Errors returned by OS desktop automation adapters.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum OsError {
    #[error("desktop portal permission denied: {0}")]
    PermissionDenied(String),
    #[error("display server or portal unavailable: {0}")]
    Unavailable(String),
    #[error("adapter session not connected: {0}")]
    NotConnected(String),
    #[error("invalid coordinate or region: {0}")]
    InvalidInput(String),
    #[error("frame capture failed: {0}")]
    CaptureFailed(String),
    #[error("input injection failed: {0}")]
    InjectionFailed(String),
    #[error("floating island UI error: {0}")]
    UiError(String),
    #[error("OS adapter backend error: {0}")]
    Backend(String),
}

pub type OsResult<T> = std::result::Result<T, OsError>;

/// Lightweight, thread-safe kill-switch flag wired directly to the Floating Island
/// Kill Switch button. Uses `Arc<AtomicBool>` so callers (including future `CancelFlag`
/// integration in the dive loop) can share and observe cancellation lock-free.
#[derive(Clone, Debug, Default)]
pub struct KillSwitchFlag {
    cancelled: Arc<AtomicBool>,
}

impl KillSwitchFlag {
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_arc(cancelled: Arc<AtomicBool>) -> Self {
        Self { cancelled }
    }

    pub fn as_arc(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }

    /// Trip the kill switch immediately.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Returns `true` once the kill switch has been triggered.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Reset the kill switch (primarily for tests or starting a new session).
    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::SeqCst);
    }
}

/// Resolution-independent coordinate in `[0, 1000] x [0, 1000]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NormalizedCoord {
    pub u: u16,
    pub v: u16,
}

impl NormalizedCoord {
    /// Construct a validated normalized coordinate in `0..=1000`.
    pub fn new(u: u16, v: u16) -> OsResult<Self> {
        if u > NORMALIZED_MAX || v > NORMALIZED_MAX {
            return Err(OsError::InvalidInput(format!(
                "normalized coordinate ({u}, {v}) exceeds 0..={NORMALIZED_MAX}"
            )));
        }
        Ok(Self { u, v })
    }

    /// Construct a normalized coordinate, clamping out-of-range components to `0..=1000`.
    pub fn clamped(u: u16, v: u16) -> Self {
        Self {
            u: u.min(NORMALIZED_MAX),
            v: v.min(NORMALIZED_MAX),
        }
    }
}

/// Logical display/input region rectangle (mirroring `libei`'s `ei_region`).
///
/// In `libei`, `ei_region` exposes logical `(x, y, width, height)` in compositor space
/// alongside the physical HiDPI `scale` factor (e.g. `1.0`, `1.25`, `1.5`, `2.0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegionRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub scale: f64,
}

impl RegionRect {
    /// Construct a logical `RegionRect` from physical pixel dimensions and a scale factor.
    pub fn from_physical(
        x: f64,
        y: f64,
        physical_width: u32,
        physical_height: u32,
        scale: f64,
    ) -> Self {
        let safe_scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        Self {
            x,
            y,
            width: physical_width as f64 / safe_scale,
            height: physical_height as f64 / safe_scale,
            scale: safe_scale,
        }
    }

    /// Physical pixel dimensions `(width * scale, height * scale)`.
    pub fn physical_size(&self) -> (f64, f64) {
        (self.width * self.scale, self.height * self.scale)
    }
}

/// Map a normalized `[0, 1000]` coordinate onto an arbitrary `ei_region` rectangle.
///
/// Because `RegionRect` stores logical compositor coordinates (matching `libei`'s
/// `ei_region`), the mapped `(x, y)` is invariant to fractional HiDPI `scale` and
/// handles arbitrary positive or negative multi-monitor offsets.
pub fn map_normalized_to_region(coord: NormalizedCoord, region: RegionRect) -> (f64, f64) {
    let u = (coord.u.min(NORMALIZED_MAX) as f64) / (NORMALIZED_MAX as f64);
    let v = (coord.v.min(NORMALIZED_MAX) as f64) / (NORMALIZED_MAX as f64);
    let x = region.x + u * region.width;
    let y = region.y + v * region.height;
    (x, y)
}

/// A captured desktop or window frame in RGBA8 layout.
#[derive(Debug, Clone, PartialEq)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub region: RegionRect,
    pub sequence: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

/// High-level UI actions injected by the dive loop through `OsAdapter`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum UiAction {
    Move {
        coord: NormalizedCoord,
    },
    Click {
        coord: NormalizedCoord,
        button: MouseButton,
    },
    DoubleClick {
        coord: NormalizedCoord,
        button: MouseButton,
    },
    MouseDown {
        coord: NormalizedCoord,
        button: MouseButton,
    },
    MouseUp {
        coord: NormalizedCoord,
        button: MouseButton,
    },
    Scroll {
        coord: NormalizedCoord,
        dx: f64,
        dy: f64,
    },
    TypeText {
        text: String,
    },
    KeyPress {
        key: String,
    },
    KeyCombo {
        keys: Vec<String>,
    },
    Wait {
        millis: u64,
    },
}

/// Placeholder accessibility tree snapshot for future OS adapters (AT-SPI / AXUIElement).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessibilityTree {
    pub root_role: String,
    pub nodes: Vec<AccessibilityNode>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessibilityNode {
    pub role: String,
    pub name: Option<String>,
}

/// Pluggable OS desktop adapter for screen capture, input injection, and kill-switch wiring.
pub trait OsAdapter: Send + Sync {
    /// Capture the latest desktop frame from the active screen/window stream.
    fn capture_frame(&self) -> OsResult<CapturedFrame>;

    /// Inject a single UI action onto the target desktop session.
    fn inject_action(&self, action: &UiAction) -> OsResult<()>;

    /// Flush any pending input events and release all held keys/buttons.
    fn flush_pending_input(&self) -> OsResult<()>;

    /// Optional OS accessibility tree snapshot (`None` for vision-first adapters).
    fn accessibility_tree(&self) -> Option<AccessibilityTree> {
        None
    }

    /// Shared kill-switch flag wired to the Floating Island Kill Switch button.
    fn kill_switch_flag(&self) -> KillSwitchFlag;
}

/// Headless in-memory `OsAdapter` for deterministic unit and integration tests.
pub struct MockOsAdapter {
    frame: Mutex<OsResult<CapturedFrame>>,
    actions: Mutex<Vec<UiAction>>,
    inject_error: Mutex<Option<OsError>>,
    flush_count: AtomicUsize,
    kill_switch: KillSwitchFlag,
}

impl MockOsAdapter {
    pub fn with_frame(frame: CapturedFrame) -> Self {
        Self {
            frame: Mutex::new(Ok(frame)),
            actions: Mutex::new(Vec::new()),
            inject_error: Mutex::new(None),
            flush_count: AtomicUsize::new(0),
            kill_switch: KillSwitchFlag::new(),
        }
    }

    pub fn with_capture_error(err: OsError) -> Self {
        Self {
            frame: Mutex::new(Err(err)),
            actions: Mutex::new(Vec::new()),
            inject_error: Mutex::new(None),
            flush_count: AtomicUsize::new(0),
            kill_switch: KillSwitchFlag::new(),
        }
    }

    pub fn set_frame(&self, frame: CapturedFrame) {
        *self.frame.lock().expect("mock frame lock poisoned") = Ok(frame);
    }

    pub fn set_inject_error(&self, err: Option<OsError>) {
        *self
            .inject_error
            .lock()
            .expect("mock inject_error lock poisoned") = err;
    }

    pub fn recorded_actions(&self) -> Vec<UiAction> {
        self.actions
            .lock()
            .expect("mock actions lock poisoned")
            .clone()
    }

    pub fn flush_count(&self) -> usize {
        self.flush_count.load(Ordering::SeqCst)
    }
}

impl OsAdapter for MockOsAdapter {
    fn capture_frame(&self) -> OsResult<CapturedFrame> {
        self.frame.lock().expect("mock frame lock poisoned").clone()
    }

    fn inject_action(&self, action: &UiAction) -> OsResult<()> {
        if let Some(err) = self
            .inject_error
            .lock()
            .expect("mock inject_error lock poisoned")
            .clone()
        {
            return Err(err);
        }
        self.actions
            .lock()
            .expect("mock actions lock poisoned")
            .push(action.clone());
        Ok(())
    }

    fn flush_pending_input(&self) -> OsResult<()> {
        self.flush_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn accessibility_tree(&self) -> Option<AccessibilityTree> {
        None
    }

    fn kill_switch_flag(&self) -> KillSwitchFlag {
        self.kill_switch.clone()
    }
}
