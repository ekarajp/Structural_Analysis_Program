"""Regression checks for result provenance, mesh preview and time-history input."""
from types import SimpleNamespace
import os
from unittest.mock import patch

import numpy as np
import pytest

from structstudio import Model


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_pg_reduced_graph_does_not_move_extrema_or_drop_the_final_sample():
    from structstudio.app.record_dialog import _plot_samples
    for n in (203, 301, 1283, 10001):
        t = np.arange(n, dtype=float) ** 1.1
        a = np.zeros(n)
        a[2], a[5], a[-2], a[-1] = -8., 7., -9., 18.
        x, y = _plot_samples(t, a, 19)
        assert x[0] == t[0] and x[-1] == t[-1] and np.all(np.diff(x) > 0)
        assert list(y[y != 0]) == [-8., 7., -9., 18.]
        assert np.array_equal(y, a[np.searchsorted(t, x)])


def test_pg_record_changed_during_peak_confirmation_must_be_reviewed_again(app, tmp_path):
    from structstudio.app.document import Document
    from structstudio.app.record_dialog import RecordDialog
    from PySide6.QtWidgets import QMessageBox
    path = tmp_path / "คลื่น ทดสอบ.txt"
    path.write_text("0 0\n0.01 0.01\n0.011 0.8\n0.012 0.01\n0.02 0\n0.03 0\n0.04 0\n0.05 0\n")
    doc = Document(Model("motion"))
    w = RecordDialog(doc)
    try:
        w.set_file(str(path))
        w.way.setCurrentIndex(1)
        assert w.view["before"]["pga"] == .8
        assert w.view["after"]["pga"] == pytest.approx(.01)

        def replace(*_):
            path.write_text("0 0\n0.01 0.2\n0.02 0\n")
            return QMessageBox.Yes

        with patch.object(QMessageBox, "question", side_effect=replace):
            w._add()
        assert not doc.model.functions and not doc.dirty
        assert "changed" in w.info.text() and w.view["before"]["npts"] == 3
        w._add()
        assert len(doc.model.functions) == 1
        assert max(next(iter(doc.model.functions.values())).values) == .2
    finally:
        w.reject()


def test_pg_comma_step_and_localized_preview(app, tmp_path):
    from structstudio.app.document import Document
    from structstudio.app.record_dialog import RecordDialog
    from structstudio.app import numbers
    old = numbers.mode()
    w = RecordDialog(Document(Model("motion")))
    try:
        numbers.set_mode("comma")
        f = tmp_path / "samples.txt"
        f.write_text("0\n0.02\n-0.02\n0\n0\n")
        w.dt.setText("0,01")
        w.set_file(str(f))
        assert w.step() == .01 and "error" not in w.view
        assert "0,02 g" in w.info.text()
        w._add()
        assert w.table.item(0, 3).text() == "0,02"
    finally:
        w.reject()
        numbers.set_mode(old)


def test_ph_preview_counts_actual_selected_mesh_preserving_world_and_precision(app):
    from structstudio.app.templates import build_model
    from structstudio.app.mesh_dialog import AreaMeshDialog
    from structstudio.app import numbers
    from structstudio.mesh.mesher import build_analysis_model
    old = numbers.mode()
    numbers.set_mode("comma")
    m = build_model(name="Site", structure="flat_slab", x_ordinates=(500000., 500005.25, 500011.5),
                    y_ordinates=(1530000., 1530004.75, 1530010.25), stories=[("S1", 3.5)])
    source = m.to_json()
    w = AreaMeshDialog("Slab", m, "manual", 0.3333333333333, lambda: None)
    try:
        assert w.values()["size"] == 0.3333333333333
        w.size.setText("0,35")
        selected = list(m.areas)[:1]
        w.preview_input = lambda: (m, selected)
        w.preview_button.click()
        assert source == m.to_json()
        ref = Model.from_json(source)
        ref.areas[selected[0]].max_mesh_size = .35
        ref.areas[selected[0]].auto_mesh = True
        am = build_analysis_model(ref)
        assert f"{len(am.shells)} shells" in w.preview_label.text()
        assert "1 selected" in w.preview_label.text()
        w.size.setText("bad")
        assert not w.preview_label.text()
        w.preview_button.click()
        assert "not available" in w.preview_label.text() and source == m.to_json()
    finally:
        w.reject()
        numbers.set_mode(old)


def test_pe_balance_table_keeps_tiny_signed_residuals_and_exact_values(app):
    from structstudio.app.equilibrium_ui import _table
    from PySide6.QtCore import Qt
    t = _table(["Label", "X", "Y", "Z"], [("<P>", -3e-14, 0., 10000.0000003)])
    assert t.item(0, 1).text().startswith("-") and t.item(0, 2).text() == "0"
    assert t.item(0, 3).data(Qt.UserRole) == 10000.0000003
    assert "10000" in t.item(0, 3).toolTip()


def test_pf_envelope_reports_the_correct_side_of_a_jump():
    from structstudio.results import Results
    from structstudio.results import FORCE_LABELS
    m = Model("jump")
    for case in ("A", "B"):
        m.add_load_pattern(case)
        m.add_linear_static_case(case)
    m.add_combination("E", {"A": 1., "B": 1.}, type="Envelope")
    x = np.array([0., 1., 1., 2.])
    values = {"A": [0., -3., 8., 1.], "B": [2., 5., -11., -3.], "E": [2., 5., -11., -3.]}

    def ff(name, case):
        f = np.zeros((4, len(FORCE_LABELS)))
        f[:, FORCE_LABELS.index("V2")] = values[case]
        return SimpleNamespace(station=x, forces=f, forces_min=None)

    values["A"][1] = -6.
    values["E"][1] = -6.
    result = object.__new__(Results)
    result.model = m
    result.two_valued = lambda key: True
    result._combo = lambda key: m.load_combinations[key]
    result.frame_forces = ff
    result._trace_kind = lambda *args: None
    trace = result.frame_trace("E", "V2", frames=["F"])
    assert trace["chain"] == ["E", "B"] and trace["value"] == -11.
    assert "2 of 2" in " ".join(trace["notes"])


def test_ph_extreme_preview_skips_allocation_without_changing_mesh_settings(app):
    from structstudio.app.mesh_dialog import AreaMeshDialog
    from structstudio.app.templates import build_model
    m = build_model(name="Site", structure="flat_slab", x_ordinates=(0., 5.),
                    y_ordinates=(0., 6.), stories=[("S1", 3.)])
    source = m.to_json()
    w = AreaMeshDialog("Floor", m, "manual", .000001, lambda: None)
    try:
        w.preview_input = lambda: (m, list(m.areas))
        with patch("structstudio.mesh.mesher.build_analysis_model") as build:
            w.preview_button.click()
        build.assert_not_called()
        assert "Large mesh estimate" in w.preview_label.text()
        assert w.values()["size"] == .000001 and m.to_json() == source
    finally:
        w.reject()
