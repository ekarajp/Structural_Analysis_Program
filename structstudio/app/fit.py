"""Dialogs that fit the screen they are on.

A dialog's minimum size is the sum of the minimums of everything in it - every
tab, every page of a stacked widget, even the ones not shown.  On a small or
scaled screen (1366x768, 1920x1080 at 150 %) that can be taller or wider than
the screen, and OK / Cancel end up off screen.

* :func:`scroll_page` puts a page's content in a scroll area: the page can get
  smaller than its content (it scrolls) while the buttons, kept outside it,
  stay visible.
* :func:`fit_to_screen` makes a dialog no larger than the available area of the
  screen it is on (taskbar excluded) and moves it fully onto that screen.
"""
from __future__ import annotations

from typing import Optional

from PySide6 import QtCore, QtGui, QtWidgets

MARGIN = 16  # kept free around a dialog fitted to the screen (window frame, shadow)


class _PageScroll(QtWidgets.QScrollArea):
    """Asks for the whole content (Qt caps a scroll area's wish at a fraction of the screen,
    which would make a dialog scroll with room to spare); the minimum stays small."""

    def sizeHint(self):
        w = self.widget()
        if w is None:
            return super().sizeHint()
        h = w.sizeHint().expandedTo(w.minimumSizeHint())
        m = self.contentsMargins()
        bar = self.style().pixelMetric(QtWidgets.QStyle.PM_ScrollBarExtent, None, self)
        # room for the vertical scroll bar, so a page that only scrolls up/down never also scrolls sideways
        return QtCore.QSize(h.width() + m.left() + m.right() + bar, h.height() + m.top() + m.bottom())

    def minimumSizeHint(self):
        return QtCore.QSize(120, 80)


def scroll_page(content: QtWidgets.QWidget, horizontal: bool = True) -> QtWidgets.QScrollArea:
    """``content`` in a frameless scroll area that takes the size it is given."""
    area = _PageScroll()
    area.setFrameShape(QtWidgets.QFrame.NoFrame)
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded if horizontal else QtCore.Qt.ScrollBarAlwaysOff)
    area.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
    area.setWidget(content)
    return area


class WholeHeaders(QtCore.QObject):
    """(23 Dec 2026, Codex P2-01) The columns of a small table share its width, each at least as wide as its header and what is
    chosen in it; where that is more than there is, the table itself scrolls sideways.  (Stretched alone they were made equal
    and "Scale [m/s2]" was cut on a small screen.)  Each header says itself when pointed at."""

    def __init__(self, table: QtWidgets.QTableWidget):
        super().__init__(table)
        self.table = table
        hh = table.horizontalHeader()
        hh.setStretchLastSection(False)
        hh.setSectionResizeMode(QtWidgets.QHeaderView.Fixed)
        table.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        table.viewport().installEventFilter(self)
        self._soon = QtCore.QTimer(self)  # (once what a new row holds is in it)
        self._soon.setSingleShot(True)
        self._soon.timeout.connect(self.fit)
        table.model().rowsInserted.connect(lambda *_: self._soon.start(0))
        self._room = 0
        self.fit()

    def ask_room(self, most: int):
        """The table asks its form for the width its columns need, up to ``most`` (24 Dec 2026, Codex B8: "Angle [deg]" was
        beyond the edge until scrolled to)."""
        self._room = most
        self.fit()

    def needed(self) -> list:
        t, hh = self.table, self.table.horizontalHeader()
        fm, out = hh.fontMetrics(), []
        for c in range(t.columnCount()):
            if t.isColumnHidden(c):
                out.append(0)
                continue
            it = t.horizontalHeaderItem(c)
            text = it.text() if it is not None else ""
            if it is not None and not it.toolTip():
                it.setToolTip(text)
            w = max([fm.horizontalAdvance(x) for x in text.split("\n")] + [0]) + 16
            for r in range(min(t.rowCount(), 20)):
                cell = t.cellWidget(r, c)
                if cell is not None:
                    w = max(w, min(cell.sizeHint().width(), 180))
            out.append(w)
        return out

    def fit(self):
        need = self.needed()
        if self._room:
            self.table.setMinimumWidth(min(sum(need) + 2 * self.table.frameWidth(), self._room))
        extra = max(self.table.viewport().width() - sum(need), 0)
        seen = [c for c in range(len(need)) if not self.table.isColumnHidden(c)]  # (a hidden one takes no part)
        for c in seen:
            self.table.setColumnWidth(c, need[c] + extra // len(seen) + (extra % len(seen) if c == seen[-1] else 0))

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt)
        if ev.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Show, QtCore.QEvent.FontChange):
            self.fit()
        return False


def screen_of(widget: QtWidgets.QWidget) -> Optional[QtGui.QScreen]:
    parent = widget.parentWidget()
    for w in (widget, parent.window() if parent is not None else None):
        if w is None:
            continue
        s = w.screen() if hasattr(w, "screen") else None
        if s is not None:
            return s
    return QtGui.QGuiApplication.primaryScreen()


def available_rect(widget: QtWidgets.QWidget) -> QtCore.QRect:
    s = screen_of(widget)
    r = s.availableGeometry() if s is not None else QtCore.QRect(0, 0, 1280, 720)
    return r.adjusted(MARGIN, MARGIN, -MARGIN, -MARGIN)


def fit_to_screen(dialog: QtWidgets.QWidget, grow: bool = False, move: bool = True) -> None:
    """No larger than the screen's free area, and fully on it.  ``grow`` (first show): as large
    as its content wants, within that area (Qt opens a window at most 2/3 of the screen,
    which would make it scroll with room to spare).  ``move`` False: only its size (a dialog
    not yet placed: Qt centres it on its parent when it is shown - moved here first, it would
    stay in the screen's corner)."""
    avail = available_rect(dialog)
    # the native window frame (title bar, borders) around the client area: known once the
    # window has been shown (the deferred second fit); the frame, not only the client
    # area, has to fit the screen
    fg, cg = dialog.frameGeometry(), dialog.geometry()
    extra_w = max(fg.width() - cg.width(), 0)
    extra_h = max(fg.height() - cg.height(), 0)
    w, h = dialog.width(), dialog.height()
    if grow:
        hint = dialog.sizeHint()
        w, h = max(w, hint.width()), max(h, hint.height())
    w = min(w, avail.width() - extra_w)
    h = min(h, avail.height() - extra_h)
    if (w, h) != (dialog.width(), dialog.height()):
        dialog.resize(w, h)
    # the frame after the resize (frameGeometry may not be updated before the next event)
    fw = max(dialog.width(), w) + extra_w
    fh = max(dialog.height(), h) + extra_h
    gx, gy = fg.x(), fg.y()
    if not move:
        return
    x = min(max(gx, avail.left()), avail.right() - fw + 1)
    y = min(max(gy, avail.top()), avail.bottom() - fh + 1)
    if (x, y) != (gx, gy):
        dialog.move(max(x, avail.left()), max(y, avail.top()))


class FitToScreen(QtCore.QObject):
    """Event filter: fit ``dialog`` to its screen when it is shown or moved to another screen."""

    def __init__(self, dialog: QtWidgets.QWidget, grow: bool = True):
        super().__init__(dialog)
        self.dialog = dialog
        self.grow = grow  # (False: a window that sets its own size keeps it, only made to fit)
        # keep the Python object alive with the dialog: dropped, Qt would call eventFilter on
        # a bare wrapper without these attributes ("'FitToScreen' object has no attribute 'dialog'")
        dialog._fit_to_screen = self
        dialog.installEventFilter(self)
        self._screen = None
        self._shown = False

    def eventFilter(self, obj, ev):
        if getattr(self, "dialog", None) is None:  # (never expected; an event must not raise)
            return False
        if obj is self.dialog:
            t = ev.type()
            if t == QtCore.QEvent.Show:
                # before it is drawn: its size - and its place only where it was given one (a
                # dialog shown for the first time is centred on its parent by Qt after this)
                self._fit(move=self.dialog.testAttribute(QtCore.Qt.WA_Moved))
                QtCore.QTimer.singleShot(0, self._fit)  # ... and again once the frame is known
            elif t in (QtCore.QEvent.Type.DevicePixelRatioChange, QtCore.QEvent.Type.ScreenChangeInternal):
                # Windows can rescale a stationary window after a monitor or
                # display-setting change. Wait for the new frame margins.
                if self._shown and self.dialog.isVisible():
                    QtCore.QTimer.singleShot(0, self._fit)
            elif t == QtCore.QEvent.Move:
                s = screen_of(self.dialog)
                if s is not self._screen and self._screen is not None:
                    QtCore.QTimer.singleShot(0, self._fit)
        return False

    def _fit(self, move: bool = True):
        try:
            self._screen = screen_of(self.dialog)
            fit_to_screen(self.dialog, grow=self.grow and not self._shown, move=move)
            self._shown = True
        except RuntimeError:  # the dialog was deleted meanwhile
            pass


def install(dialog: QtWidgets.QWidget, grow: bool = True) -> FitToScreen:
    return FitToScreen(dialog, grow)


class ScreenGuard(QtCore.QObject):
    """(23 Dec 2026, Codex P2-01: Load Cases, 820 x 520 on a screen with 911 x 485) An application-wide event filter: every
    window of the program opens no larger than the free area of its screen, its frame counted, and fully on it - its content
    scrolling, its buttons in sight, where it needs more; again when it comes to a screen of another scale.  Windows that
    see to it themselves (FitsScreen, FitToScreen), messages and file dialogs are left alone but for their place."""

    LEAVE = (QtWidgets.QMessageBox, QtWidgets.QFileDialog, QtWidgets.QProgressDialog)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._left = {}  # (how a window was left by who used it, by its kind, while the program runs)

    @staticmethod
    def _kind(dialog) -> str:
        c = type(dialog)
        return dialog.windowTitle() if c in (QtWidgets.QDialog, QtWidgets.QWidget) else f"{c.__module__}.{c.__qualname__}"

    def _memory(self, obj, t):
        """A window opens as large and where it was left, once somebody has moved or sized it (then made to fit the screen)."""
        if t == QtCore.QEvent.Show:
            was = self._left.get(self._kind(obj))
            if was is not None and not getattr(obj, "_opened_at", None):
                obj.resize(was.size())
                obj.move(was.topLeft())
            QtCore.QTimer.singleShot(0, lambda: self._opened(obj))
        else:
            at = getattr(obj, "_opened_at", None)
            now = QtCore.QRect(obj.pos(), obj.size())
            if at is not None and now != at and not obj.isMaximized() and not obj.isFullScreen():
                self._left[self._kind(obj)] = now

    @staticmethod
    def _opened(dialog):
        def note():
            try:
                dialog._opened_at = QtCore.QRect(dialog.pos(), dialog.size())
            except RuntimeError:  # (deleted meanwhile)
                pass
        QtCore.QTimer.singleShot(0, note)  # (after it was made to fit)

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt)
        if not isinstance(obj, QtWidgets.QDialog):  # (first: this sees every event of the program)
            return False
        t = ev.type()
        if t in (QtCore.QEvent.Show, QtCore.QEvent.Hide) and not isinstance(obj, self.LEAVE) and obj.isWindow() and not ev.spontaneous():
            self._memory(obj, t)
        if t not in (QtCore.QEvent.Show, QtCore.QEvent.Type.DevicePixelRatioChange, QtCore.QEvent.Type.ScreenChangeInternal):
            return False
        if isinstance(obj, self.LEAVE) or not obj.isWindow() \
                or getattr(obj, "_fit_to_screen", None) is not None:
            return False
        if t == QtCore.QEvent.Show and not isinstance(obj, FitsScreen):
            room, need = available_rect(obj), obj.minimumSizeHint().expandedTo(obj.minimumSize())
            if max(obj.width(), need.width()) > room.width() or max(obj.height(), need.height()) > room.height():
                if obj.minimumWidth() > room.width() or obj.minimumHeight() > room.height():
                    obj.setMinimumSize(0, 0)
                fit_content(obj, obj.width(), obj.height())
        QtCore.QTimer.singleShot(0, lambda: self._place(obj))  # (its frame and its place are known then)
        return False

    @staticmethod
    def _place(dialog):
        try:
            if dialog.isVisible() and not dialog.isMaximized() and not dialog.isFullScreen():
                fit_to_screen(dialog)
        except RuntimeError:  # (deleted meanwhile)
            pass


def install_guard(app: QtWidgets.QApplication) -> ScreenGuard:
    """Once on ``app`` (kept on it)."""
    guard = getattr(app, "_screen_guard", None)
    if guard is None:
        guard = app._screen_guard = ScreenGuard(app)
        app.installEventFilter(guard)
    return guard


# ------------------------------------------------------------------ windows made to their content
class FitsScreen:
    """A dialog (first base class, before QDialog) that opens as large as it needs where the screen has the room and,
    where it has not, scrolls inside with its buttons (its last QDialogButtonBox) kept in sight (22 Dec 2026, Codex
    P2-01: 1366 x 768 at 150 % leaves 910 x 480)."""

    _scroll_area = None

    def setVisible(self, on):  # noqa: N802 (Qt; exec() and show() come here)
        if on and not self.isVisible():
            fit_content(self, self.width(), self.height())
        super().setVisible(on)


def fit_content(dialog: QtWidgets.QDialog, w: int, h: int) -> None:
    """``dialog`` ``w`` x ``h``, no less than its content and no more than the screen's free area - its content in a scroll
    area once it does not fit."""
    if dialog.layout() is not None:
        dialog.layout().activate()
    avail = available_rect(dialog)
    area = getattr(dialog, "_scroll_area", None)
    if area is None:
        need = dialog.minimumSizeHint()
        if need.width() <= avail.width() and need.height() <= avail.height():
            dialog.resize(min(max(w, need.width()), avail.width()), min(max(h, need.height()), avail.height()))
            return
        area = _wrap(dialog)
        if area is None:
            dialog.resize(min(w, avail.width()), min(h, avail.height()))
            return
    need = area.widget().minimumSizeHint()  # (as without the scroll area, and the bar it needs)
    bar = area.style().pixelMetric(QtWidgets.QStyle.PM_ScrollBarExtent, None, area)
    foot = dialog.layout().sizeHint().height() - area.sizeHint().height()
    wide, tall = need.width() > avail.width(), need.height() + foot > avail.height()
    dialog.resize(min(max(w, need.width() + (bar if tall else 0)), avail.width()),
                  min(max(h, need.height() + foot + (bar if wide else 0)), avail.height()))


def _wrap(dialog: QtWidgets.QDialog) -> Optional[QtWidgets.QScrollArea]:
    """The dialog's whole layout moved into a scroll area, its button box under it."""
    old = dialog.layout()
    if old is None:
        return None
    boxes = [b for b in dialog.findChildren(QtWidgets.QDialogButtonBox) if b.window() is dialog]
    body = QtWidgets.QWidget()
    body.setLayout(old)  # (Qt moves the layout with all it holds)
    outer = QtWidgets.QVBoxLayout(dialog)
    m = old.contentsMargins()
    outer.setContentsMargins(0, 0, 0, m.bottom())
    area = scroll_page(body)
    outer.addWidget(area, 1)
    if boxes:
        foot = QtWidgets.QHBoxLayout()
        foot.setContentsMargins(m.left(), 0, m.right(), 0)
        foot.addWidget(boxes[-1])
        outer.addLayout(foot)
    dialog.setMinimumSize(0, 0)
    dialog._scroll_area = area
    return area
