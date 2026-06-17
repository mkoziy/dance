from __future__ import annotations

from pathlib import Path

_STATIC = Path(__file__).parent.parent.parent / "src/dance_dataset_builder/review/static"
_APP_JS = _STATIC / "app.js"
_INDEX_HTML = _STATIC / "index.html"


def _js() -> str:
    return _APP_JS.read_text(encoding="utf-8")


def _html() -> str:
    return _INDEX_HTML.read_text(encoding="utf-8")


def test_state_has_view_mode_world_travel_default() -> None:
    src = _js()
    assert "viewMode: 'world_travel'" in src


def test_get_world_offset_function_exists() -> None:
    src = _js()
    assert "function getWorldOffset(" in src


def test_compute_trajectory_scale_function_exists() -> None:
    src = _js()
    assert "function computeTrajectoryScale(" in src


def test_get_world_offset_uses_trajectory_scale() -> None:
    src = _js()
    assert "const scale = computeTrajectoryScale(trajectory, poseCanvas);" in src
    assert "const center = computeTrajectoryCenter(trajectory);" in src
    assert "const viewport = computeWorldTravelViewport(pose, trajectory);" in src
    assert "dx: ((current[0] - center[0]) * scale) + viewport.dx" in src
    assert "dy: ((current[1] - center[1]) * scale) + viewport.dy" in src


def test_compute_trajectory_center_function_exists() -> None:
    src = _js()
    assert "function computeTrajectoryCenter(" in src


def test_compute_world_travel_viewport_function_exists() -> None:
    src = _js()
    assert "function computeWorldTravelViewport(" in src


def test_get_world_offset_returns_zero_when_trajectory_unavailable() -> None:
    src = _js()
    assert "trajectory?.available" in src
    assert "dx: 0, dy: 0" in src


def test_project_landmark_accepts_dx_dy_offset() -> None:
    src = _js()
    assert "function projectLandmark(lm, canvas, dx = 0, dy = 0)" in src
    assert "state.viewMode === 'world_travel' ? canvas.height * 0.45 : canvas.height * 0.7" in src


def test_draw_pose_frame_accepts_dx_dy_offset() -> None:
    src = _js()
    assert "function drawPoseFrame(ctx, frame, canvas, alpha, dx = 0, dy = 0)" in src


def test_depth_scale_applied_in_world_travel_mode() -> None:
    src = _js()
    assert "depthScale" in src
    assert "frame[idx][2]" in src


def test_render_pose_calls_get_world_offset() -> None:
    src = _js()
    assert "getWorldOffset(currentIndex)" in src
    assert "getWorldOffset(trailIndex)" in src
    assert "const viewport = computeWorldTravelViewport(pose, trajectory);" in src


def test_update_view_mode_ui_function_exists() -> None:
    src = _js()
    assert "function updateViewModeUI(" in src


def test_view_mode_toggle_event_listener_exists() -> None:
    src = _js()
    assert "viewModeToggle" in src
    assert "viewModeToggle.addEventListener" in src


def test_body_centered_mode_name_used() -> None:
    src = _js()
    assert "body_centered" in src


def test_degradation_label_when_no_trajectory() -> None:
    src = _js()
    assert "Body Centered (no trajectory)" in src
    assert "view-mode-label--degraded" in src


def test_update_view_mode_ui_called_on_segment_load() -> None:
    src = _js()
    assert "updateViewModeUI()" in src


def test_segment_detail_fetch_encodes_segment_id() -> None:
    src = _js()
    assert "encodeURIComponent(selected.record.segment_id)" in src


def test_segment_detail_fetch_handles_failed_response() -> None:
    src = _js()
    assert "if (!response.ok || !payload.record)" in src
    assert 'playbackStatusLabel.textContent = "Load Failed"' in src


def test_html_has_view_mode_toggle_checkbox() -> None:
    html = _html()
    assert 'id="view-mode-toggle"' in html
    assert 'type="checkbox"' in html


def test_html_has_view_mode_label() -> None:
    html = _html()
    assert 'id="view-mode-label"' in html


def test_html_view_mode_toggle_defaults_to_checked() -> None:
    html = _html()
    assert 'id="view-mode-toggle" type="checkbox" checked' in html
