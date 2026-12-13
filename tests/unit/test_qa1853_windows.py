"""Regression checks for the diagnostics and localized inputs on Windows."""
import os
import sys
from pathlib import Path

import pytest

from structstudio.io.csi_import import CsiImporter
from structstudio.io.csi_tables import FieldKeys, ImportRefused, norm
from structstudio.model import Model

DATA = Path(__file__).parents[1] / "data" / "fix60" / "imports"
SOURCE = "JOINT LOADS - FORCE"
CANONICAL = "Joint Loads Assignments - Force"


@pytest.fixture
def keys():
    # Exercise both paths without relying on any particular edition being installed.
    mapping = FieldKeys()
    mapping.tables[norm(SOURCE)] = (CANONICAL, {})
    return mapping


def test_s2k_warning_keeps_file_table_after_alias_mapping(tmp_path, keys):
    p = tmp_path / "bad.s2k"
    text = (DATA / "control.s2k").read_text(encoding="utf-8")
    p.write_text(text.replace("F3=-1.5", "F3=-1..5"), encoding="utf-8")
    result = CsiImporter.read(str(p), field_keys=keys)
    assert result.tables.get(CANONICAL) is not None
    assert any(SOURCE in w and "F3" in w and "-1..5" in w for w in result.warnings)


def test_s2k_loss_names_source_and_preserves_internal_key(keys):
    result = CsiImporter.read(str(DATA / "orphan.s2k"), field_keys=keys)
    assert result.tables.get(CANONICAL) is not None
    assert len(result.losses) == 1
    assert all(word in result.losses[0] for word in (SOURCE, "Joint 12345", "pattern TIP"))


def test_xlsx_unit_refusal_names_table_in_workbook(keys):
    with pytest.raises(ImportRefused) as exc:
        CsiImporter.read(str(DATA / "XL-torque.xlsx"), field_keys=keys)
    assert all(word in str(exc.value) for word in (SOURCE, "F3", "kN-m"))


def test_s2k_mapping_does_not_change_load(keys):
    for mapping in (keys, FieldKeys()):
        result = CsiImporter.read(str(DATA / "control.s2k"), field_keys=mapping)
        assert not result.losses
        assert result.model.points["2"].loads[0].force == (0.0, 0.0, -1.5)


@pytest.mark.parametrize("locale_name", ["th_TH", "de_DE", "bn_BD"])
def test_spin_digits_and_decimal_separator(locale_name):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from PySide6 import QtCore
    from structstudio.app.forms import UnitSpin
    from structstudio.app.reinforcement_dialogs import LengthBox

    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    locale = QtCore.QLocale(locale_name)
    sep = locale.decimalPoint()
    box = LengthBox(Model("Lengths", "kN m"), 1.0, "m", 0.05, 0.40, 0.025)
    spin = UnitSpin(2)
    try:
        for field in (box, spin):
            field.setLocale(locale)
            field.setValue(0.15)
            assert field.cleanText() == f"0{sep}15"
            field.lineEdit().setText(f"0{sep}125" + field.suffix())
            field.interpretText()
            assert field.value() == pytest.approx(0.125)
            assert field.cleanText() == f"0{sep}125"
    finally:
        box.deleteLater()
        spin.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
