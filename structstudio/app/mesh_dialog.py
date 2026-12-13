"""Assign > Floor / Wall Auto Mesh Options.

One choice for the selected floors / walls:

* **Auto mesh** - the program's element size h (read-only "Default = max 0.5 m": the
  largest element of the automatic mesh, or the size set in Analyze > Automatic Mesh
  Settings);
* **Manual maximum mesh size** - the user's own largest element size for these areas;
* **Fine mesh** - the size found by **Find Fine Mesh** (h-convergence, Analyze > Check
  Mesh); possible only once it has been found.  Its allowed error (the deflection error
  limit, ``model.options.mesh_refine_tolerance``) is set here;
* **No mesh** - each area is one element; joints / lines inside are not connected.

"?" buttons explain auto mesh and fine mesh.
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6 import QtCore, QtWidgets

from ..model import Model
from .numbers import format_number, get_number, set_number

AUTO_MESH_HELP = (
    "<b>Auto mesh</b><br><br>"
    "Floors and walls are divided into shell elements for the analysis.  With auto mesh the "
    "program chooses the element size <b>h</b> from the geometry of each floor / wall: at least 8 "
    ""
    "elements: each span between columns, beams and walls is split into equal elements no larger "
    "than the default maximum (0.5 m, or the size of Analyze &gt; Automatic Mesh Settings).  Columns, beams, walls, point loads and openings inside the area are joined to the "
    "mesh (their joints become mesh nodes).  Quick, and accurate enough for most models.<br><br>"
    "<b>Membrane floors</b> (shell section type Membrane) in a <b>rigid diaphragm</b>: auto mesh means "
    "<b>no mesh</b>.  A membrane carries nothing out of its plane - its loads go two-way to the beams - "
    "and the diaphragm holds its plane, so it is no element at all (its mass goes to the joints under "
    "it).  In a semi-rigid diaphragm or without one it is meshed: its in-plane stiffness gives the "
    "beams their chord / collector forces.  Manual or fine mesh meshes it like a slab."
    "<br><br>"
    "<b>Manual maximum mesh size</b>: your own largest element size for these areas instead of the "
    "default.<br><br>"
    "<b>No mesh</b>: each area is one element as drawn.  Joints, columns or lines inside it are "
    "<i>not</i> connected to it - use it only for areas that are already divided as you want them.")

FINE_MESH_HELP = (
    "<b>Fine mesh</b><br><br>"
    "<b>Find Fine Mesh</b> looks for the mesh at which the results stop changing (h-convergence): "
    "it solves the linear static load cases on meshes of size 4h, 2h and h and, while the estimated "
    "error of the largest slab / wall deflection is above the allowed error (2 % by default, set "
    "in this dialog), halves the size - h/2, h/4 ... (at most 12,000 shell "
    "elements).  It takes longer than one analysis.  The size found is kept with the model and "
    "shown here.<br><br>"
    "<b>Fine mesh</b> (possible once it has been found): the selected floors / walls are meshed "
    "with that size (the auto size h x the factor found).  It is never coarser than the automatic "
    "mesh.  Areas in one plane share their mesh lines, so they all get the finest size among them.  After changing floors, walls, frames or supports, find it "
    "again (the analysis warns when the model changed since).<br><br>"
    "Slab results near columns and point loads converge slowly: the fine mesh matters most for "
    "punching, deflections and slab reinforcement.")


def fine_mesh_size_text(model: Model) -> str:
    """'0.25 m' / '0.125-0.25 m' in the model's length units; '' if not found yet."""
    o = model.options
    if not o.fine_mesh_factor:
        return ""
    lo, hi = o.fine_mesh_size_min, o.fine_mesh_size_max
    u = model.units.length
    if lo is None:
        return f"h x {o.fine_mesh_factor:g}"
    if hi is None or abs(hi - lo) <= 1e-9 * max(abs(hi), 1.0):
        return f"{lo:.3g} {u}"
    return f"{lo:.3g}-{hi:.3g} {u}"


def help_button(text: str, title: str, parent: QtWidgets.QWidget) -> QtWidgets.QToolButton:
    b = QtWidgets.QToolButton(parent)
    b.setText("?")
    b.setObjectName("helpButton")
    b.setToolTip(f"What is {title.lower()}?")
    b.setStyleSheet("QToolButton#helpButton { font-weight: 700; border: 1px solid palette(mid); border-radius: 9px;"
                    " min-width: 16px; max-width: 16px; min-height: 16px; max-height: 16px; padding: 0px; }")
    b.clicked.connect(lambda: QtWidgets.QMessageBox.information(parent, title, text))
    return b


MODES = ("auto", "manual", "fine", "none")


def default_max_size(model: Model, kind: str) -> float:
    """Largest element of the automatic mesh, in the model's length units: the size of
    Analyze > Automatic Mesh Settings for Floors / Walls if set, else 0.5 m."""
    o = model.options
    v = o.wall_mesh_max_size if kind == "Wall" else o.floor_mesh_max_size
    if v:
        return float(v)
    from ..mesh.area_mesh import DEFAULT_MAX_SIZE
    return DEFAULT_MAX_SIZE / model.units.factor("length")


def area_mode(area) -> str:
    if not area.auto_mesh:
        return "none"
    if getattr(area, "fine_mesh", False):
        return "fine"
    if area.max_mesh_size:
        return "manual"
    return "auto"


class AreaMeshDialog(QtWidgets.QDialog):
    """``kind``: "Floor" or "Wall"; ``mode`` one of :data:`MODES`.  ``find_fine_mesh()``
    starts Analyze > Check Mesh (in the background); call :meth:`refresh` when it has
    finished."""

    def __init__(self, kind: str, model: Model, mode: str, max_size: Optional[float],
                 find_fine_mesh: Callable[[], None], parent=None):
        super().__init__(parent)
        self.kind = kind
        self.model = model
        self.setWindowTitle(f"{kind} Auto Mesh Options")
        lay = QtWidgets.QVBoxLayout(self)
        u = model.units.length

        g = QtWidgets.QGroupBox(f"Mesh of the selected {kind.lower()}s (choose one)")
        gl = QtWidgets.QGridLayout(g)
        self.group = QtWidgets.QButtonGroup(self)
        self.auto = QtWidgets.QRadioButton("Auto mesh")
        self.manual = QtWidgets.QRadioButton("Manual maximum mesh size")
        self.fine = QtWidgets.QRadioButton("Fine mesh")
        self.none = QtWidgets.QRadioButton("No mesh (each area is one element)")
        for i, b in enumerate((self.auto, self.manual, self.fine, self.none)):
            self.group.addButton(b, i)
        # Auto mesh  [Default = max 0.5 m]  ?
        gl.addWidget(self.auto, 0, 0)
        self.default = QtWidgets.QLineEdit(f"Default = max {format_number(default_max_size(model, kind), '.4g')} {u}")
        self.default.setReadOnly(True)
        self.default.setFocusPolicy(QtCore.Qt.NoFocus)
        self.default.setToolTip("Largest element of the automatic mesh (Analyze > Automatic Mesh Settings); "
                                "a membrane floor in a rigid diaphragm is not meshed (see ?)")
        self.default.setStyleSheet("QLineEdit { background: palette(window); color: palette(text); }")
        gl.addWidget(self.default, 0, 1, 1, 2)
        gl.addWidget(help_button(AUTO_MESH_HELP, "Auto mesh", self), 0, 3)
        # Manual maximum mesh size  [ 0.5 ] m
        gl.addWidget(self.manual, 1, 0)
        self.size = QtWidgets.QLineEdit()
        if max_size is not None:
            set_number(self.size, max_size, ".12g")
        self.size.setPlaceholderText("maximum size")
        gl.addWidget(self.size, 1, 1)
        gl.addWidget(QtWidgets.QLabel(u), 1, 2)
        # Fine mesh  [Find Fine Mesh...]  ?
        gl.addWidget(self.fine, 2, 0)
        self.find = QtWidgets.QPushButton("Find Fine Mesh...")
        self.find.setToolTip("Solves the model on finer and finer meshes (slower than one analysis) "
                             "and keeps the size found")
        self.find.clicked.connect(self._find)
        self._find_fn = find_fine_mesh
        gl.addWidget(self.find, 2, 1, 1, 2)
        gl.addWidget(help_button(FINE_MESH_HELP, "Fine mesh", self), 2, 3)
        self.found = QtWidgets.QLabel()
        self.found.setWordWrap(True)
        self.found.setTextFormat(QtCore.Qt.RichText)
        gl.addWidget(self.found, 3, 0, 1, 4)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Fine mesh: allowed deflection error <"))
        self.tol = QtWidgets.QDoubleSpinBox()
        self.tol.setRange(0.1, 50.0)
        self.tol.setDecimals(1)
        self.tol.setSingleStep(0.5)
        self.tol.setSuffix(" %")
        self.tol.setValue(100.0 * float(getattr(model.options, "mesh_refine_tolerance", 0.02) or 0.02))
        self.tol.setToolTip("An error limit, not a size: Find Fine Mesh refines until the estimated error of "
                            "the largest slab / wall deflection is below this. The size it finds is shown "
                            f"above in {u}")
        row.addWidget(self.tol)
        row.addStretch(1)
        gl.addLayout(row, 4, 0, 1, 4)
        gl.addWidget(self.none, 5, 0, 1, 4)
        self.preview_input = None
        self.preview_button = QtWidgets.QPushButton("Preview counts")
        self.preview_button.setAutoDefault(False)
        self.preview_button.setToolTip("Build the proposed mesh on a copy without solving or changing this model")
        self.preview_label = QtWidgets.QLabel()
        self.preview_label.setWordWrap(True)
        self.preview_label.setTextFormat(QtCore.Qt.PlainText)
        self.preview_label.setAccessibleName("Proposed mesh counts")
        self.preview_button.clicked.connect(self._preview)
        self.size.textChanged.connect(self._clear_preview)
        self.group.idToggled.connect(self._clear_preview)
        gl.addWidget(self.preview_button, 6, 0)
        gl.addWidget(self.preview_label, 7, 0, 1, 4)
        fm = self.preview_label.fontMetrics()
        self.preview_label.setMinimumHeight(4 * fm.lineSpacing() + 6)
        self.preview_label.setMinimumWidth(fm.horizontalAdvance("0" * 48))
        self.preview_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        gl.setColumnStretch(1, 1)
        lay.addWidget(g)

        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        {"auto": self.auto, "manual": self.manual, "fine": self.fine}.get(mode, self.none).setChecked(True)
        self.group.idToggled.connect(lambda *_: self._enable())
        self.refresh()

    @staticmethod
    def _check_preview_cost(draft):
        """Bound synchronous previews only. Never change the submitted mesh or solver."""
        import math
        from ..mesh.area_mesh import DEFAULT_MAX_SIZE
        total = 0
        for a in draft.areas.values():
            if a.is_opening or not a.auto_mesh:
                continue
            if a.mesh_divisions is not None and len(a.points) == 4:
                total += math.prod(a.mesh_divisions)
            else:
                kind = "Wall" if a.type == "Wall" else "Floor"
                size = a.max_mesh_size or default_max_size(draft, kind)
                if a.fine_mesh and draft.options.fine_mesh_factor:
                    size = min(size, DEFAULT_MAX_SIZE / draft.units.factor("length")) * min(
                        draft.options.fine_mesh_factor, 1.)
                if not math.isfinite(size) or size <= 0:
                    raise ValueError("Invalid element size for preview.")
                points = [draft.points[p] for p in a.points]
                spans = []
                for axis in "xyz":
                    coords = [getattr(p, axis) for p in points]
                    spans.append(max(1, math.ceil((max(coords) - min(coords)) / size)))
                total += math.prod(sorted(spans)[-2:])
            if total > 12000:
                raise ValueError("Large mesh estimate (bounding boxes over 12,000 cells). "
                                 "Use a coarser size for preview. The analysis settings are unchanged.")

    def _preview(self):
        from copy import deepcopy
        from ..mesh.mesher import build_analysis_model
        app = QtWidgets.QApplication
        app.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            values = self.values()
            source, names = self.preview_input() if self.preview_input else (self.model, [])
            names = list(names)
            if not names:
                raise ValueError("Select areas of this type first.")
            draft = deepcopy(source)
            if draft.options.use_fine_mesh:
                for area in draft.areas.values():
                    if area.auto_mesh and not area.max_mesh_size:
                        area.fine_mesh = True
                draft.options.use_fine_mesh = False
            for name in names:
                area = draft.areas[name]
                area.auto_mesh = values["auto"]
                area.max_mesh_size = values["size"]
                area.fine_mesh = values["fine"]
            self._check_preview_cost(draft)
            am = build_analysis_model(draft)
            self.preview_label.setText(
                f"Preview · {len(names)} selected. Whole model: {len(am.nodes)} nodes, "
                f"{len(am.frames)} frames, {len(am.shells)} shells. Recheck after a change.")
        except Exception as exc:
            self.preview_label.setText(f"Preview not available: {exc}")
        finally:
            self.preview_label.setToolTip(self.preview_label.text())
            app.restoreOverrideCursor()

    def _clear_preview(self, *_):
        self.preview_label.clear()
        self.preview_label.setToolTip("")

    def _find(self):
        self.apply_tolerance()  # Find uses the allowed error shown
        self.find.setEnabled(False)
        self._find_fn()

    # set by the command that shows the form: writes the allowed error as one undo step that
    # keeps the analysis results (they do not depend on it: it is the limit of Find Fine Mesh)
    set_tolerance = None

    def apply_tolerance(self):
        o = self.model.options
        t = round(self.tol.value() / 100.0, 6)
        if abs(float(getattr(o, "mesh_refine_tolerance", 0.02) or 0.02) - t) > 1e-9:
            if callable(self.set_tolerance):
                self.set_tolerance(t)
            else:
                o.mesh_refine_tolerance = t
            return True
        return False

    def _enable(self):
        self.size.setEnabled(self.manual.isChecked())
        if self.manual.isChecked() and not self.size.text().strip():
            self.size.setFocus()

    def refresh(self, *_):
        """After Find Fine Mesh: the size found; Fine mesh can be chosen."""
        self._clear_preview()
        o = self.model.options
        have = bool(o.fine_mesh_factor)
        self.find.setEnabled(True)
        self.find.setText("Find Again..." if have else "Find Fine Mesh...")
        self.fine.setEnabled(have)
        if not have:
            if self.fine.isChecked():
                self.auto.setChecked(True)
            self.fine.setText("Fine mesh")
            last = o.fine_mesh_report if o.fine_mesh_status in ("failed", "not_applicable") else ""
            import html
            self.found.setText(f"Fine mesh: none. {html.escape(last)}" if last
                               else "Fine mesh: not found yet - press Find Fine Mesh first.")
        else:
            size = fine_mesh_size_text(self.model)
            self.fine.setText(f"Fine mesh ({size})")
            from ..api import mesh_signature
            stale = bool(o.fine_mesh_signature) and o.fine_mesh_signature != mesh_signature(self.model)
            self.found.setText(f"Fine mesh found: element size {size}." + (
                "  <b>The allowed error was not reached.</b>" if o.fine_mesh_status == "not_reached" else "") + (
                "  <b>The model has changed since - find it again to be sure.</b>" if stale else ""))
        self._enable()

    def mode(self) -> str:
        return MODES[max(self.group.checkedId(), 0)]

    def values(self) -> dict:
        mode = self.mode()
        size = None
        if mode == "manual":
            t = self.size.text().strip()
            import math
            try:
                size = get_number(self.size)
            except ValueError:
                raise ValueError(f"Manual maximum mesh size: enter a positive number, not {t!r}") from None
            if not math.isfinite(size) or size <= 0:
                raise ValueError(f"Manual maximum mesh size must be a positive number, not {t!r}")
        return {"mode": mode, "auto": mode != "none", "size": size, "fine": mode == "fine",
                "tolerance": round(self.tol.value() / 100.0, 6)}

    def accept(self):
        try:
            self.values()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        super().accept()
