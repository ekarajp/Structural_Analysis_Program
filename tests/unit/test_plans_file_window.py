"""Export changes while a file dialog is open, CAD identity and table invalidation."""
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtGui import QPixmap

from structstudio import Model, analyze
from structstudio.app import cadref, capture, ref_ui
from structstudio.app.document import Document
from structstudio.app.panels import ResultsPanel, export_rows
from structstudio.model import FIXED, FrameSection


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def solved():
    m = Model("beam", "kN m")
    m.add_material("Steel", E=200e6, nu=.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection.general("R", "Steel", A=.018, I33=.0002, I22=.0002, J=.0003))
    m.add_point(0, 0, 0, name="A", restraints=FIXED)
    m.add_point(3, 0, 0, name="B")
    m.add_frame("A", "B", "R", name="F", type="Beam")
    m.add_load_pattern("P", "Live")
    m.add_linear_static_case("P")
    m.add_point_load("B", "P", force=(0., 0., -10.))
    doc = Document(m)
    doc.set_results(analyze(m), lock=False)
    return doc


def panel_with_results(app):
    doc = solved()
    panel = ResultsPanel(doc)
    panel.show()
    panel._on_change("results")
    app.processEvents()
    assert panel._rows
    return panel


def test_pa_csv_companion_cannot_replace_an_open_document(app, tmp_path):
    panel = panel_with_results(app)
    out = tmp_path / "table.csv"
    companion = Path(str(out) + ".meta.json")
    companion.write_text(solved().model.to_json(), encoding="utf8")
    before = companion.read_bytes()
    try:
        with patch("structstudio.app.file_guard.open_projects", return_value=[str(companion)]), \
                patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(out), "")), \
                patch.object(QtWidgets.QMessageBox, "warning") as warned:
            panel.export_table()
        assert warned.called and not out.exists()
        assert companion.read_bytes() == before
    finally:
        panel.deleteLater()


def test_pd_hidden_results_panel_cannot_export_an_invalidated_table(app, tmp_path):
    panel = panel_with_results(app)
    panel.hide()
    panel.doc.edit(lambda m: m.add_point_load("B", "P", force=(0., 0., -2.)))
    assert panel.doc.results is None
    out = tmp_path / "old.csv"
    with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(out), "")) as ask:
        panel.export_table()
    assert not ask.called and not out.exists()
    assert not panel._rows and panel.model_rows.rowCount() == 0
    panel.deleteLater()


@pytest.mark.parametrize("action", ["edit", "another-project", "units"])
def test_pd_model_change_during_table_dialog_must_not_mislabel_export(action, app, tmp_path):
    panel = panel_with_results(app)
    target = tmp_path / "output.csv"
    target.write_bytes(b"previous")

    def choose(*args):
        if action == "edit":
            panel.doc.edit(lambda m: m.add_point_load("B", "P", force=(0., 0., -2.)))
        elif action == "another-project":
            panel.doc.set_new(Model("another"))
        else:
            panel.doc.change_units("kip in")
        return str(target), ""

    try:
        with patch.object(QtWidgets.QFileDialog, "getSaveFileName", choose), \
                patch.object(QtWidgets.QMessageBox, "warning") as warned:
            panel.export_table()
        assert warned.called and target.read_bytes() == b"previous"
        assert not Path(str(target) + ".meta.json").exists()
    finally:
        panel.deleteLater()


def test_pn_plot_and_metadata_publish_together_or_not_at_all(app, tmp_path):
    parent = QtWidgets.QWidget()
    parent.doc = solved()
    path = tmp_path / "beam.png"
    path.write_bytes(b"before")
    side = Path(str(path) + ".meta.json")
    side.write_bytes(b"before info")
    pm = QPixmap(24, 24)
    pm.fill()
    with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(path), "")), \
            patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel), \
            patch("structstudio.provenance.write_sidecar", side_effect=OSError("storage offline")):
        result = capture.save_picture(parent, pm, "Capture", "beam.png")
    parent.deleteLater()
    assert result is None and path.read_bytes() == b"before" and side.read_bytes() == b"before info"


def test_pn_unsupported_values_remain_distinct_in_csv_and_excel(tmp_path):
    import csv
    import openpyxl
    rows = [{"V": x} for x in (0, None, float("nan"), float("inf"), float("-inf"))]
    file = tmp_path / "loads.csv"
    export_rows(rows, str(file))
    with file.open(encoding="utf8", newline="") as f:
        assert [v["V"] for v in csv.DictReader(f)] == ["0", "", "n/a", "n/a", "n/a"]
    file = tmp_path / "loads.xlsx"
    export_rows(rows, str(file))
    wb = openpyxl.load_workbook(file)
    try:
        assert [r[0] for r in wb.active.values] == ["V", 0, None, "n/a", "n/a", "n/a"]
    finally:
        wb.close()


def drawing(folder, length):
    from test_references import dxf, line
    folder.mkdir(exist_ok=True)
    path = folder / "plan.dxf"
    path.write_text(dxf(line(0, 0, length, 0), insunits=4), encoding="ascii")
    return path


def test_pc_new_folder_for_identical_bytes_still_needs_confirmation(app, tmp_path):
    a, b = drawing(tmp_path / "A", 4000), drawing(tmp_path / "B", 4000)
    doc = Document()
    name = cadref.add_reference(doc, str(a))
    info = cadref.source_info(doc.model.references[name], doc.model)
    reading = cadref.relink_check(doc, name, str(b))
    with patch.object(QtWidgets.QMessageBox, "exec", return_value=0):
        assert not ref_ui.confirm_source(None, name, info, str(b), reading, "m")
    assert "scale 1" in cadref.source_text(info, "m")


def test_pc_relink_refuses_a_file_changed_during_confirmation(app, tmp_path):
    a, b = drawing(tmp_path / "A", 4000), drawing(tmp_path / "B", 14000)
    parent = QtWidgets.QWidget()
    parent.doc = Document()
    parent.references_redraw = lambda: None
    name = cadref.add_reference(parent.doc, str(a))
    dlg = ref_ui.ManageReferencesDialog(parent)
    before = parent.doc.model.to_json()

    def changed(*args):
        drawing(b.parent, 24000)
        return True

    with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(b), "")), \
            patch.object(ref_ui, "confirm_source", changed), patch.object(QtWidgets.QMessageBox, "warning") as warning:
        dlg._relink()
    assert warning.called and parent.doc.model.to_json() == before
    assert parent.doc.model.references[name].path == str(a)
    dlg.close()
    parent.deleteLater()


def test_pc_snap_display_identifies_cached_drawing_not_a_new_file_with_same_stamp(app, tmp_path):
    a = drawing(tmp_path / "A", 4000)
    parent = QtWidgets.QWidget()
    parent.doc = Document()
    name = cadref.add_reference(parent.doc, str(a))
    cadref.change_reference(parent.doc, name, "Snap off", snap=False)
    st = a.stat()
    before = hashlib.sha256(a.read_bytes()).hexdigest()[:12]
    drawing(a.parent, 9000)
    os.utime(a, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert a.stat().st_size == st.st_size
    after = hashlib.sha256(a.read_bytes()).hexdigest()[:12]
    dlg = ref_ui.ManageReferencesDialog(parent)
    info = cadref.source_info(parent.doc.model.references[name], parent.doc.model)
    text = cadref.source_text(info, "m")
    assert before in text and after in text and "4 x 0 m" in text
    with patch.object(QtWidgets.QMessageBox, "warning", return_value=QtWidgets.QMessageBox.Cancel):
        dlg.c_snap.click()
    assert not parent.doc.model.references[name].snap
    dlg.close()
    parent.deleteLater()


def test_pn_rebar_csv_does_not_replace_an_export_if_its_metadata_failed(tmp_path):
    from structstudio.app.reinforcement_dialogs import export_rebar_table
    path = tmp_path / "bars.csv"
    path.write_bytes(b"before")
    with patch("structstudio.provenance.write_sidecar", side_effect=OSError("offline")):
        with pytest.raises(OSError, match="offline"):
            export_rebar_table(Model("test"), str(path), {"project": "test"})
    assert path.read_bytes() == b"before"


def test_pn_rebar_about_keeps_project_name_and_error_labels_as_text(tmp_path):
    import openpyxl
    from structstudio.app.reinforcement_dialogs import export_rebar_table
    from structstudio.provenance import provenance
    path = tmp_path / "bars.xlsx"
    m = Model("=1+2")
    export_rebar_table(m, str(path), provenance(m, table="#N/A"))
    wb = openpyxl.load_workbook(path)
    try:
        items = {a.value: b for a, b in wb["About"].rows}
        assert items["model.name"].data_type == "s" and items["model.name"].value == "=1+2"
        assert items["table"].data_type == "s" and items["table"].value == "#N/A"
    finally:
        wb.close()


def test_pc_fingerprint_rejects_a_file_replaced_during_read(tmp_path):
    from contextlib import contextmanager

    old = drawing(tmp_path / "A", 4000)
    new = drawing(tmp_path / "B", 14000)
    op = open

    @contextmanager
    def switched(*args, **kwargs):
        with op(*args, **kwargs) as stream:
            yield stream
        os.replace(new, old)

    with patch.object(cadref, "open", switched, create=True):
        assert cadref.file_fingerprint(str(old)) == {}


def test_pc_review_finds_every_loss_without_accepting_the_import(app, tmp_path):
    from types import SimpleNamespace
    from structstudio.io.importers import ImportResult
    from structstudio.app.mainwindow import MainWindow
    model = Model("review")
    losses = [f"Skipped frame {i}" for i in range(211)] + ["Rejected <Joint 44>"]
    model.import_issues = losses[:]
    report = ImportResult(model, "tables", warnings=["Read errors"], losses=losses,
                          report="First 200 entries only",
                          counts={"Frames": {"source": 212, "read": 1, "skipped": 211},
                                  "Joints": {"source": 2, "read": 1, "rejected": 1}})
    window = QtWidgets.QWidget()
    window.logger = SimpleNamespace(log=lambda txt: None)
    window._remember = lambda *args: None
    window._sync_grid_mode = lambda: None
    window.views = SimpleNamespace(viewports=())
    try:
        MainWindow._after_import(window, str(tmp_path / "example.xlsx"), report)
        box = window._import_box
        assert "212 item(s) not imported" in box.text()
        button = next(x for x in box.buttons() if "Review" in x.text())
        button.click()
        app.processEvents()
        dlg = window._import_review
        assert dlg.isVisible() and dlg.items.model().rowCount() == 212
        assert dlg.counts.item(1, 4).text() == "1"
        dlg.search.setText("joint 44")
        assert dlg.items.model().rowCount() == 1
        assert dlg.items.model().index(0, 0).data() == "Rejected <Joint 44>"
        dlg.close()
        assert model.import_issues == losses
    finally:
        window.deleteLater()
