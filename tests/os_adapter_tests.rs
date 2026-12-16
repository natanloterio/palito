use palito::dive::os::wayland::{
    FloatingIslandHandle, PortalResponseKind, WaylandInputTracker, map_portal_response,
};
use palito::dive::os::{
    CapturedFrame, KillSwitchFlag, MockOsAdapter, MouseButton, NormalizedCoord, OsAdapter, OsError,
    RegionRect, UiAction, map_normalized_to_region,
};

#[test]
fn test_normalized_coord_mapping_invariant_to_region_offset_and_scale() {
    // 1. Standard 1080p primary monitor at origin, scale 1.0
    let primary = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        scale: 1.0,
    };
    assert_eq!(
        map_normalized_to_region(NormalizedCoord::new(0, 0).unwrap(), primary),
        (0.0, 0.0)
    );
    assert_eq!(
        map_normalized_to_region(NormalizedCoord::new(500, 500).unwrap(), primary),
        (960.0, 540.0)
    );
    assert_eq!(
        map_normalized_to_region(NormalizedCoord::new(1000, 1000).unwrap(), primary),
        (1920.0, 1080.0)
    );

    // 2. Secondary 4K monitor with negative/non-zero offset and 1.5x fractional scaling
    // Physical 3840x2160 at 1.5x => logical 2560x1440
    let secondary_frac = RegionRect::from_physical(1920.0, -360.0, 3840, 2160, 1.5);
    assert!((secondary_frac.width - 2560.0).abs() < 1e-9);
    assert!((secondary_frac.height - 1440.0).abs() < 1e-9);

    let (x0, y0) = map_normalized_to_region(NormalizedCoord::new(0, 0).unwrap(), secondary_frac);
    assert!((x0 - 1920.0).abs() < 1e-9);
    assert!((y0 - (-360.0)).abs() < 1e-9);

    let (xm, ym) = map_normalized_to_region(NormalizedCoord::new(500, 500).unwrap(), secondary_frac);
    assert!((xm - (1920.0 + 1280.0)).abs() < 1e-9);
    assert!((ym - (-360.0 + 720.0)).abs() < 1e-9);

    let (x1, y1) =
        map_normalized_to_region(NormalizedCoord::new(1000, 1000).unwrap(), secondary_frac);
    assert!((x1 - (1920.0 + 2560.0)).abs() < 1e-9);
    assert!((y1 - (-360.0 + 1440.0)).abs() < 1e-9);

    // 3. Invariance across fractional scale metadata for the same logical ei_region rect
    let same_logical_125 = RegionRect {
        x: 500.0,
        y: 250.0,
        width: 2048.0,
        height: 1152.0,
        scale: 1.25,
    };
    let same_logical_200 = RegionRect {
        scale: 2.0,
        ..same_logical_125
    };
    for coord in [
        NormalizedCoord::new(0, 0).unwrap(),
        NormalizedCoord::new(250, 750).unwrap(),
        NormalizedCoord::new(500, 500).unwrap(),
        NormalizedCoord::new(1000, 1000).unwrap(),
    ] {
        let p1 = map_normalized_to_region(coord, same_logical_125);
        let p2 = map_normalized_to_region(coord, same_logical_200);
        assert!((p1.0 - p2.0).abs() < 1e-9);
        assert!((p1.1 - p2.1).abs() < 1e-9);
    }

    // 4. Out-of-range coordinates rejected by `new`, clamped by `clamped` and `map_normalized_to_region`
    assert!(matches!(
        NormalizedCoord::new(1001, 0),
        Err(OsError::InvalidInput(_))
    ));
    assert!(matches!(
        NormalizedCoord::new(0, 1001),
        Err(OsError::InvalidInput(_))
    ));
    let clamped = NormalizedCoord::clamped(5000, 2000);
    assert_eq!(clamped, NormalizedCoord { u: 1000, v: 1000 });
}

#[test]
fn test_portal_denial_returns_permission_denied() {
    let denied = map_portal_response(PortalResponseKind::Cancelled, "ScreenCast::start");
    assert!(
        matches!(denied, Err(OsError::PermissionDenied(_))),
        "expected OsError::PermissionDenied, got {denied:?}"
    );

    let other = map_portal_response(PortalResponseKind::Other(2), "RemoteDesktop::start");
    assert!(
        matches!(other, Err(OsError::Unavailable(_))),
        "expected OsError::Unavailable, got {other:?}"
    );

    assert_eq!(
        map_portal_response(PortalResponseKind::Success, "ScreenCast::start"),
        Ok(())
    );
}

#[test]
fn test_mock_os_adapter_capture_inject_flush_and_kill_switch() {
    let region = RegionRect {
        x: 0.0,
        y: 0.0,
        width: 1280.0,
        height: 720.0,
        scale: 1.0,
    };
    let frame = CapturedFrame {
        width: 2,
        height: 2,
        rgba: vec![255; 2 * 2 * 4],
        region,
        sequence: 1,
    };
    let adapter = MockOsAdapter::with_frame(frame.clone());

    assert!(adapter.accessibility_tree().is_none());
    assert_eq!(adapter.capture_frame().unwrap(), frame);

    let click = UiAction::Click {
        coord: NormalizedCoord::new(500, 500).unwrap(),
        button: MouseButton::Left,
    };
    adapter.inject_action(&click).unwrap();
    adapter
        .inject_action(&UiAction::TypeText {
            text: "hello".into(),
        })
        .unwrap();
    assert_eq!(adapter.recorded_actions().len(), 2);
    assert_eq!(adapter.recorded_actions()[0], click);

    adapter.flush_pending_input().unwrap();
    assert_eq!(adapter.flush_count(), 1);

    let flag = adapter.kill_switch_flag();
    assert!(!flag.is_cancelled());
    flag.cancel();
    assert!(adapter.kill_switch_flag().is_cancelled());
}

#[test]
fn test_floating_island_kill_switch_cancels_shared_flag() {
    let flag = KillSwitchFlag::new();
    let island = FloatingIslandHandle::new(flag.clone(), "Palito Dive");
    assert!(island.is_visible());
    assert!(!flag.is_cancelled());

    island.on_kill_switch_clicked();
    assert!(flag.is_cancelled());
}

#[test]
fn test_wayland_input_tracker_flushes_held_buttons_and_keys() {
    let mut tracker = WaylandInputTracker::default();
    tracker.press_button(MouseButton::Left);
    tracker.press_key("Control_L");
    tracker.press_key("c");

    let releases = tracker.drain_releases();
    assert_eq!(releases.buttons, vec![MouseButton::Left]);
    assert_eq!(releases.keys, vec!["c".to_string(), "Control_L".to_string()]);
    assert!(tracker.is_empty());
}
