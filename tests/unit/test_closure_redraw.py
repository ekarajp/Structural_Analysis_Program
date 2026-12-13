"""Activation timers can fire in the very event pump that finished a camera turn."""
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("vtk")

from structstudio.app.workspace import ViewportArea


class _Frames:
    def __init__(self, interacting=False, pending=False):
        self.interacting = interacting
        self.frame_pending = pending
        self.calls = []

    def request_render(self):
        self.frame_pending = True
        self.calls.append("request")

    def render(self):
        self.frame_pending = False
        self.calls.append("draw")


def test_activation_after_final_camera_frame_cannot_leave_a_new_pending_frame():
    vp = _Frames(interacting=True)
    area = SimpleNamespace(visible_viewports=lambda: [vp])
    ViewportArea.render_all(area)
    assert vp.calls == ["request"] and vp.frame_pending
    # End interaction flushes the shared frame, including restored labels.
    vp.interacting = False
    vp.render()
    # The delayed restore callback runs in the same Qt processEvents call.
    ViewportArea.render_all(area)
    assert not vp.frame_pending and vp.calls == ["request", "draw", "draw"]


def test_activation_mixed_windows_keep_outstanding_frames_coalesced():
    idle, active, pending = _Frames(), _Frames(True), _Frames(False, True)
    area = SimpleNamespace(visible_viewports=lambda: [idle, active, pending])
    ViewportArea.render_all(area)
    assert idle.calls == ["draw"] and not idle.frame_pending
    assert active.calls == pending.calls == ["request"]
    assert active.frame_pending and pending.frame_pending


def test_activation_during_shutdown_does_not_touch_native_windows():
    vp = _Frames()
    area = SimpleNamespace(visible_viewports=lambda: [vp], _closing=True)
    ViewportArea.render_all(area)
    assert vp.calls == []
    area._closing = False

    def gone():
        raise RuntimeError("Qt widget deleted")

    vp.render = gone
    ViewportArea.render_all(area)
    assert area._closing and vp.calls == []
