"""Help, monitor-change handling and reproducible review evidence."""
import importlib.util
from pathlib import Path
import os

import pytest


def _evidence():
    path = Path(__file__).parents[2] / "scripts/review_evidence.py"
    spec = importlib.util.spec_from_file_location("review_evidence", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("skips,fail,result", [(0, 0, 0), (1, 0, 1), (0, 1, 1)])
def test_po_inventory_reports_no_approval_and_keeps_failures(tmp_path, skips, fail, result):
    import json
    mod = _evidence()
    src, dest = tmp_path / "result.xml", tmp_path / "inventory.json"
    tag = "<skipped/>" if skips else "<failure/>" if fail else ""
    src.write_text(f'<testsuite tests="1" skipped="{skips}" failures="{fail}"><testcase>{tag}</testcase></testsuite>')
    args = ["--junit", str(src), "--out", str(dest)]
    assert mod.main(args) == result
    out = json.loads(dest.read_text(encoding="utf8"))
    assert out["junit"]["failures"] == fail and out["junit"]["skipped"] == skips
    assert out["direct_dependencies"]["numpy"]["review"] == "Pending"
    assert len(out["catalog_sha256"]["rebar.csv"]) == 64 and out["pending_review"]
    with pytest.raises(FileExistsError):
        mod.main(args)


def test_po_inconsistent_junit_is_refused(tmp_path):
    mod = _evidence()
    f = tmp_path / "bad.xml"
    for xml in ('<testsuite tests="0"/>', '<testsuite tests="1"><testcase><error/></testcase></testsuite>'):
        f.write_text(xml)
        with pytest.raises(ValueError):
            mod.results(f)


def test_pm_limitations_can_be_found_by_shortcut():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMainWindow
    from structstudio.app.feature_status import FeatureStatusDialog
    app = QApplication.instance() or QApplication([])
    win = QMainWindow()
    act = win.menuBar().addMenu("Tools").addAction("Action")
    act.setShortcut("Ctrl+J")
    w = FeatureStatusDialog(win)
    try:
        w.find.setText("ctrl+j")
        assert len(w.shown()) == 1
        assert "Membrane" in w.limits.toPlainText()
        assert "coupler" in w.limits.toPlainText() and "API" in w.limits.toPlainText()
        assert "1 / 1" in w.count_label.text()
    finally:
        w.close()
        win.close()
        app.processEvents()


def test_pj_refit_on_dpi_change_without_moving():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore as C, QtWidgets as W
    from structstudio.app import fit
    from unittest.mock import patch
    app = W.QApplication.instance() or W.QApplication([])
    w = W.QDialog()
    helper = fit.install(w, grow=False)
    w.resize(720, 530)
    w.show()
    app.processEvents()
    try:
        with patch.object(fit, "available_rect", return_value=C.QRect(0, 0, 500, 390)):
            helper.eventFilter(w, C.QEvent(C.QEvent.Type.DevicePixelRatioChange))
            app.processEvents()
            assert w.frameGeometry().width() <= 500 and w.frameGeometry().height() <= 390
    finally:
        w.reject()


def test_po_rejects_swapped_outcomes_and_wrong_wrapper_total(tmp_path):
    mod = _evidence()
    src = tmp_path / "two.xml"
    suites = ('<testsuite tests="1" failures="1"><testcase/></testsuite>'
              '<testsuite tests="1" failures="0"><testcase><failure/></testcase></testsuite>')
    for body in (f'<testsuites>{suites}</testsuites>',
                 '<testsuites tests="2"><testsuite tests="1"><testcase/></testsuite></testsuites>'):
        src.write_text(body)
        with pytest.raises(ValueError):
            mod.results(src)
