"""(2026-12-15) Project Settings > Seismic: one choice, as ACI 318-19 names the frames - None (no
seismic detailing, the default for a new project), Intermediate (18.4), Special (18.6, 18.7).  A
project saved with seismic detailing keeps it."""
import os

import pytest
from PySide6 import QtWidgets

from structstudio import Model
from structstudio.model.seismic import LEVELS, frame_kind, seismic_level, seismic_on, set_seismic_level


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_none_by_default_and_saved():
    m = Model("x")
    assert [k for k, _t in LEVELS] == ["none", "intermediate", "special"]
    assert seismic_level(m) == "none" and not seismic_on(m)
    set_seismic_level(m, "intermediate")
    assert seismic_on(m) and frame_kind(m) == "intermediate"
    m2 = Model.from_json(m.to_json())
    assert seismic_level(m2) == "intermediate"
    set_seismic_level(m, "none")
    assert seismic_level(m) == "none"


def test_a_project_saved_with_it_keeps_it():
    m = Model("x")
    d = m.to_dict()
    d["design"]["concrete_frame"]["seismic"] = True  # (as a project of 9-14 Dec 2026 is saved)
    d["design"]["concrete_frame"]["seismic_frame"] = "special"
    assert seismic_level(Model.from_dict(d)) == "special"


def test_the_choice_in_project_settings(app):
    from structstudio.app.document import Document
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    doc = Document(Model("x"))
    w = ProjectSettingsDialog(doc, page="Seismic")
    assert [w.frame.itemText(i) for i in range(w.frame.count())] == ["None", "Intermediate", "Special"]
    assert w.frame.currentData() == "none"
    w.frame.setCurrentIndex(w.frame.findData("special"))
    w.accept()
    assert seismic_level(doc.model) == "special"
    assert doc.undo() and seismic_level(doc.model) == "none"
    w = ProjectSettingsDialog(doc, page="Seismic")
    w.accept()  # (nothing changed: no undo step)
    assert not doc.undo()
