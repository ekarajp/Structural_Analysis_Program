"""Define > Functions > Time History: the ground-motion records of the model, and the screen
on which a record file is checked before it is taken (P-G).

What the file holds is shown before anything is done to it - how it was read (time and
acceleration, or accelerations alone), points, time step, duration, peak - with its graph;
where the file could be read in two ways, or its time step is not constant, the way is chosen
here and the numbers after the choice are shown beside those before.  Nothing is added to the
model until Add Function."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..seismic.records import RecordError, inspect_record, read_peer_at2
from . import fit
from .numbers import format_number, parse_number

UNITS = ("g", "m/s2", "cm/s2", "gal")
COLUMNS = (("Auto", None), ("Time, acceleration", "time-acceleration"), ("Acceleration only", "acceleration"))
WAYS = (("Finest step", "finest"), ("Median step", "median"))


def _n(v):
    return format_number(v, ".6g")


def _line(s: dict) -> str:
    lo, hi = s["dt_min"], s["dt_max"]
    step = f"{_n(lo)} s" if abs(hi - lo) <= 1e-6 * max(hi, 1e-30) else f"{_n(lo)} to {_n(hi)} s"
    return f"{s['npts']} points, step {step}, {_n(s['duration'])} s, peak {_n(s['pga'])} g"


def _plot_samples(t, a, width):
    """Keep real time coordinates of both extrema, endpoints and any partial final block."""
    if len(t) <= 4 * max(width, 1):
        return t, a
    n = len(t) // (2 * max(width, 1)) + 1
    k = len(t) // n * n
    blocks = a[:k].reshape(-1, n)
    start = np.arange(0, k, n)
    take = [0, len(t) - 1]
    if k < len(t):
        take.extend((k + int(a[k:].argmin()), k + int(a[k:].argmax())))
    indices = np.unique(np.concatenate((start + blocks.argmin(1), start + blocks.argmax(1), take)))
    return t[indices], a[indices]


def record_view(path: str, units: str = "g", columns: Optional[str] = None, dt: Optional[float] = None,
                skip: int = 0, resample: str = "finest") -> dict:
    """What the screen shows for a record file read in this way: ``error`` (the reason, when
    it cannot be read so), else ``format``, ``regular``, ``before`` / ``after`` (npts, dt_min,
    dt_max, duration, pga [g]), ``change`` of the peak (a fraction), ``text`` (the lines
    shown), ``raw`` and ``used`` = (times, acc_g): the file's own points and those that go
    into the model."""
    try:
        if path.lower().endswith(".at2"):
            rec = read_peer_at2(path)
            t, a = np.asarray(rec.times, float), np.asarray(rec.acc_g, float)
            s = {"npts": len(a), "dt_min": rec.dt, "dt_max": rec.dt, "duration": float(t[-1] - t[0]) if len(t) else 0.0,
                 "pga": float(np.abs(a).max()) if len(a) else 0.0}
            out = {"format": "PEER AT2", "regular": True, "before": s, "after": s, "raw": (t, a), "used": (t, a)}
        else:
            info = inspect_record(path, dt, units, skip, columns)
            raw = (info["times"], info["acc_g"])
            out = {"format": {"time-acceleration": "time, acceleration", "acceleration": "acceleration only"}[info["format"]],
                   "regular": info["regular"], "before": info["before"], "raw": raw}
            if info["regular"]:
                out["after"], out["used"] = info["before"], raw
            else:
                out["after"], out["used"] = info["after"][resample], info["resampled"][resample]
    except (RecordError, OSError, ValueError) as e:
        return {"error": str(e)}
    b, a = out["before"], out["after"]
    out["change"] = (a["pga"] - b["pga"]) / b["pga"] if b["pga"] > 0 else 0.0
    lines = [f"Read as: {out['format']}", f"In the file: {_line(b)}"]
    if out["regular"]:
        lines.append("Time step constant: used as it is")
    else:
        lines.append(f"Resampled ({resample} step): {_line(a)}")
        lines.append("Peak change: " + format_number(round(100 * out["change"], 2) + 0., "+.2f") + " %")  # (never "-0.00")
    out["text"] = lines
    return out


class RecordPlot(QtWidgets.QWidget):
    """Acceleration [g] against time [s]: the file's points (grey) and those used (blue)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.raw = self.used = None
        self.setMinimumSize(300, 170)

    def set_series(self, raw, used):
        self.raw, self.used = raw, used
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        fg = self.palette().color(QtGui.QPalette.WindowText)
        W, H = self.width(), self.height()
        L, R, T, B = 52, 10, 8, 22
        p.setPen(QtGui.QPen(fg, 1))
        p.drawLine(L, T, L, H - B)
        if self.raw is None or len(self.raw[0]) < 2:
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "No record")
            return
        t0, t1 = float(self.raw[0][0]), float(self.raw[0][-1])
        peak = max(float(np.abs(self.raw[1]).max()), float(np.abs(self.used[1]).max()), 1e-12)
        mid = T + (H - T - B) / 2

        def pts(series):
            t, a = np.asarray(series[0], float), np.asarray(series[1], float)
            t, a = _plot_samples(t, a, W - L - R)
            x = L + (W - L - R) * (t - t0) / max(t1 - t0, 1e-30)
            y = mid - (H - T - B) / 2 * a / peak
            return QtGui.QPolygonF([QtCore.QPointF(float(u), float(v)) for u, v in zip(x, y)])
        p.drawLine(L, int(mid), W - R, int(mid))
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        p.drawText(2, T + 10, f"{format_number(peak, '.3g')} g")
        p.drawText(2, H - B, f"-{format_number(peak, '.3g')}")
        p.drawText(L, H - 6, f"{format_number(t0, '.3g')}")
        p.drawText(W - R - 60, H - 6, f"{format_number(t1, '.4g')} s")
        p.setPen(QtGui.QPen(QtGui.QColor("#9a9a9a"), 1))
        p.drawPolyline(pts(self.raw))
        if self.used is not self.raw:
            p.setPen(QtGui.QPen(QtGui.QColor("#1f6fb2"), 1))
            p.drawPolyline(pts(self.used))
            p.drawText(W - R - 44, T + 24, "used")  # (which line is which: said in words too)
            p.setPen(QtGui.QPen(QtGui.QColor("#7a7a7a"), 1))
            p.drawText(W - R - 44, T + 10, "file")


class RecordDialog(QtWidgets.QDialog):
    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.path = ""
        self.view: Optional[dict] = None
        self.setWindowTitle("Time History Functions")
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Function", "Points", "Duration [s]", "Peak [g]"])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setTabKeyNavigation(False)  # (read only: Tab goes on to the next field, the arrows move in it)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)  # (all four in sight)
        self.table.setMaximumHeight(110)
        lay.addWidget(self.table)
        row = QtWidgets.QHBoxLayout()
        self.read_btn = QtWidgets.QPushButton("Read File...")
        self.delete_btn = QtWidgets.QPushButton("Delete")
        self.file_label = QtWidgets.QLabel("No file")
        self.file_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        # Show the file name even for deep paths. Keep the full path in the tooltip.
        self.file_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        row.addWidget(self.read_btn)
        row.addWidget(self.delete_btn)
        row.addWidget(self.file_label, 1)
        lay.addLayout(row)
        form = QtWidgets.QFormLayout()
        self.units = QtWidgets.QComboBox()
        self.units.addItems(UNITS)
        self.columns = QtWidgets.QComboBox()
        self.columns.addItems([c[0] for c in COLUMNS])
        self.dt = QtWidgets.QLineEdit()
        self.dt.setPlaceholderText("from the file")
        self.skip = QtWidgets.QSpinBox()
        self.skip.setRange(0, 100000)
        self.way = QtWidgets.QComboBox()
        self.way.addItems([w[0] for w in WAYS])
        self.name = QtWidgets.QLineEdit()
        for label, w in (("Units", self.units), ("Columns", self.columns), ("Time step [s]", self.dt),
                         ("Header lines", self.skip), ("Uneven step", self.way), ("Name", self.name)):
            form.addRow(label, w)
        lay.addLayout(form)
        self.info = QtWidgets.QLabel("")
        self.info.setTextFormat(QtCore.Qt.PlainText)
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lay.addWidget(self.info)
        self.plot = RecordPlot()
        lay.addWidget(self.plot, 1)
        outer = QtWidgets.QVBoxLayout(self)
        outer.addWidget(fit.scroll_page(page, horizontal=False), 1)  # (lines wrap; no sideways scrolling)
        row = QtWidgets.QHBoxLayout()
        self.add_btn = QtWidgets.QPushButton("Add Function")
        self.add_btn.setEnabled(False)
        close = QtWidgets.QPushButton("Close")
        row.addStretch(1)
        row.addWidget(self.add_btn)
        row.addWidget(close)
        outer.addLayout(row)
        close.clicked.connect(self.reject)
        self.read_btn.clicked.connect(self._choose)
        self.delete_btn.clicked.connect(self._delete)
        self.add_btn.clicked.connect(self._add)
        for w in (self.units, self.columns, self.way):
            w.currentIndexChanged.connect(self.refresh)
        self.dt.editingFinished.connect(self.refresh)
        self.skip.valueChanged.connect(self.refresh)
        self._fill()
        self.resize(680, 660)  # (room for the four columns, the lines of the check and the graph)
        fit.install(self, grow=False)

    # ------------------------------------------------------------ the model's functions
    def functions(self):
        return {n: f for n, f in self.doc.model.functions.items() if hasattr(f, "times")}

    def _fill(self):
        fns = self.functions()
        self.table.setRowCount(len(fns))
        for r, (n, f) in enumerate(fns.items()):
            v = np.asarray(f.values, float)
            cells = (n, str(len(f.values)), _n((f.times[-1] - f.times[0]) if f.times else 0.0),
                     _n(float(np.abs(v).max()) if len(v) else 0.0))
            for c, text in enumerate(cells):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(text))

    def _delete(self):
        row = self.table.currentRow()
        if row < 0:
            return
        name = self.table.item(row, 0).text()
        used = [c.name for c in self.doc.model.load_cases.values()
                if any(getattr(ld, "function", None) == name for ld in getattr(c, "loads", []) or []
                       if not isinstance(ld, str))]
        if used:
            QtWidgets.QMessageBox.warning(self, "Time History Functions",
                                          f"{name} is used by {', '.join(used)}: not deleted.")
            return
        self.doc.edit(lambda m: m.functions.pop(name, None), "Delete Function")
        self._fill()

    # ------------------------------------------------------------ a record file
    def _choose(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Record File", "",
                                                        "Records (*.txt *.csv *.dat *.acc *.at2);;All files (*)")
        if path:
            self.set_file(path)

    def set_file(self, path: str):
        self.path = path
        self.file_label.setTextFormat(QtCore.Qt.PlainText)
        self.file_label.setText(os.path.basename(path))
        self.file_label.setAccessibleDescription(path)
        self.file_label.setToolTip(path)
        self.name.setText(self._free_name(os.path.splitext(os.path.basename(path))[0]))
        self.refresh()

    def _free_name(self, base: str) -> str:
        name, k = base or "Record", 1
        while name in self.doc.model.functions:
            k += 1
            name = f"{base}-{k}"
        return name

    def step(self) -> Optional[float]:
        text = self.dt.text().strip()
        if not text:
            return None
        try:
            return parse_number(text)
        except ValueError:
            return float("nan")

    def refresh(self):
        if not self.path:
            return
        peer = self.path.lower().endswith(".at2")
        for w in (self.units, self.columns, self.dt, self.skip):
            w.setEnabled(not peer)
        self.view = v = record_view(self.path, self.units.currentText(), COLUMNS[self.columns.currentIndex()][1],
                                    self.step(), self.skip.value(), WAYS[self.way.currentIndex()][1])
        ok = "error" not in v
        self.way.setEnabled(ok and not v["regular"])
        self.add_btn.setEnabled(ok)
        if ok:
            self.info.setText("\n".join(v["text"]))
            self.plot.set_series(v["raw"], v["used"])
        else:
            self.info.setText(v["error"])
            self.plot.set_series(None, None)

    def _add(self):
        v, name = self.view, self.name.text().strip()
        if not v or "error" in v:
            return
        if not name or name in self.doc.model.functions:
            QtWidgets.QMessageBox.warning(self, "Time History Functions",
                                          "Give a name that is not in use." if name else "Give a name.")
            return
        if abs(v["change"]) > 0.05:
            choice = QtWidgets.QMessageBox.question(
                self, "Review peak acceleration",
                "\n".join(v["text"]) + "\nAdd this resampled record despite the peak change?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if choice != QtWidgets.QMessageBox.Yes:
                return
        # A file or a control may have changed while the confirmation was open.
        # Never commit bytes for a different preview (even when the peaks agree).
        self.refresh()
        current = self.view
        if ("error" in current or current["format"] != v["format"]
                or any(not np.array_equal(a, b) for key in ("raw", "used")
                       for a, b in zip(v[key], current[key]))):
            self.info.setText("Record changed. Review the new preview before adding.\n" + self.info.text())
            return
        if name != self.name.text().strip() or name in self.doc.model.functions:
            self.info.setText("Function name changed or is already used. Check it before adding.")
            return
        t, a = v["used"]
        t0 = float(t[0]) if len(t) else 0.0
        self.doc.edit(lambda m: m.add_time_history_function(name, [float(x) - t0 for x in t], [float(x) for x in a]),
                      "Add Function")
        self._fill()
        self.name.setText(self._free_name(name))
