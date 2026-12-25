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

import weakref
from typing import Optional

import shiboken6
from PySide6 import QtCore, QtGui, QtWidgets

MARGIN = 16  # kept free around a dialog fitted to the screen (its shadow; the frame is counted apart: frame_of)
SMALL, SMALL_MARGIN = 640, 6  # (on a screen with less height than SMALL: every point counts)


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


class Said(QtWidgets.QScrollArea):
    """``label`` (word-wrapped: what is wrong with what was typed) as tall as its text, up to ``lines`` lines - then it
    scrolls, so twenty warnings do not push the buttons off the screen."""

    def __init__(self, label: QtWidgets.QLabel, lines: int = 5):
        super().__init__()
        self.label, self.lines = label, lines
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        label.setWordWrap(True)
        label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.setWidget(label)
        for w in (self, self.viewport(), label):  # (the window's own background behind it)
            w.setAutoFillBackground(False)
        self.refit()

    def refit(self):
        text = self.label.text()
        most = self.lines * self.label.fontMetrics().lineSpacing() + 4
        h = self.label.heightForWidth(max(self.viewport().width(), 120)) if text else 0
        self.setFixedHeight(min(max(h, 0), most))
        self.setVisible(bool(text))
        self.verticalScrollBar().setValue(0)

    def minimumSizeHint(self):
        return QtCore.QSize(120, self.minimumHeight())

    def sizeHint(self):
        return QtCore.QSize(240, self.minimumHeight())

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if ev.size().width() != ev.oldSize().width() and self.label.text():
            h, most = self.label.heightForWidth(self.viewport().width()), self.lines * self.label.fontMetrics().lineSpacing() + 4
            if min(h, most) != self.height():
                later(0, self, Said._again)

    def _again(self):
        try:
            self.refit()
        except RuntimeError:  # (deleted meanwhile)
            pass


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
    """The screen a window is on; of one not shown yet: the screen of the window it is opened from."""
    parent = widget.parentWidget()
    own, over = widget, parent.window() if parent is not None else None
    for w in ((own, over) if widget.isVisible() or widget.testAttribute(QtCore.Qt.WA_Moved) else (over, own)):
        if w is None:
            continue
        s = w.screen() if hasattr(w, "screen") else None
        if s is not None:
            return s
    return QtGui.QGuiApplication.primaryScreen()


def later(ms: int, obj: QtCore.QObject, do) -> None:
    """``do(obj)`` after ``ms`` - if there still is one then.  The wait does not hold it (25 Dec 2026, P1-01: a window closed and
    deleted by Qt within the 250 ms its place was still to be looked at stayed in Python that long, with all it holds; what of
    that had no parent stayed on in Qt)."""
    ref = weakref.ref(obj)

    def run():
        o = ref()
        if o is not None and shiboken6.isValid(o):
            do(o)
    QtCore.QTimer.singleShot(ms, run)


def _size(w: QtWidgets.QWidget) -> QtCore.QSize:
    """(a window may have a field of its own called ``size``)"""
    return QtWidgets.QWidget.size(w)


def _same(a: Optional[QtGui.QScreen], b: Optional[QtGui.QScreen]) -> bool:
    return a is not None and b is not None and a.name() == b.name() and a.geometry() == b.geometry()


def available_rect(widget: QtWidgets.QWidget) -> QtCore.QRect:
    s = screen_of(widget)
    r = s.availableGeometry() if s is not None else QtCore.QRect(0, 0, 1280, 720)
    m = MARGIN if r.height() >= SMALL else SMALL_MARGIN
    return r.adjusted(m, m, -m, -m)


_frames: dict = {}  # (scale of the screen -> the frame Windows puts around a window there, as last seen)


def frame_of(window: QtWidgets.QWidget) -> QtCore.QMargins:
    """The title bar and borders around ``window``.  Known once it is shown; before that as the program's other windows on a
    screen of that scale have them (24 Dec 2026, SPR-UI-01: a form that just fitted without its title bar opened 3 points
    beyond the taskbar, and could not be made smaller any more)."""
    s = screen_of(window)
    scale = round(s.devicePixelRatio(), 3) if s is not None else 1.0
    if window.windowFlags() & QtCore.Qt.FramelessWindowHint:
        return QtCore.QMargins()
    h = window.windowHandle()
    if h is not None and window.isVisible():
        m = h.frameMargins()
        fg, cg = window.frameGeometry(), window.geometry()  # (the two may disagree while a window comes up: the larger)
        m = QtCore.QMargins(max(m.left(), cg.x() - fg.x()), max(m.top(), cg.y() - fg.y()),
                            max(m.right(), fg.right() - cg.right()), max(m.bottom(), fg.bottom() - cg.bottom()))
        if not m.isNull():
            _frames[scale] = m
        return m
    if scale not in _frames:
        for w in QtWidgets.QApplication.topLevelWidgets():
            if w is not window and w.isVisible() and w.windowHandle() is not None and w.windowType() in (
                    QtCore.Qt.Window, QtCore.Qt.Dialog) and _same(w.screen(), s):
                m = w.windowHandle().frameMargins()
                if m.top() > 0:
                    _frames[scale] = m
                    break
    return _frames.get(scale, QtCore.QMargins())


def client_room(window: QtWidgets.QWidget) -> QtCore.QSize:
    """The largest ``window`` may be on its screen, its frame counted."""
    r, m = available_rect(window), frame_of(window)
    return QtCore.QSize(max(r.width() - m.left() - m.right(), 80), max(r.height() - m.top() - m.bottom(), 60))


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
    if not extra_w and not extra_h:  # (before it is shown: as the program's other windows have it)
        m = frame_of(dialog)
        extra_w, extra_h = m.left() + m.right(), m.top() + m.bottom()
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
                later(0, self, FitToScreen._fit)  # ... and again once the frame is known
                for ms in (60, 250):
                    later(ms, self, FitToScreen._late)
            elif t in (QtCore.QEvent.Type.DevicePixelRatioChange, QtCore.QEvent.Type.ScreenChangeInternal):
                # Windows can rescale a stationary window after a monitor or
                # display-setting change. Wait for the new frame margins.
                if self._shown and self.dialog.isVisible():
                    later(0, self, FitToScreen._fit)
            elif t == QtCore.QEvent.Move:
                s = screen_of(self.dialog)
                if s is not self._screen and self._screen is not None:
                    later(0, self, FitToScreen._fit)
        return False

    def _late(self):
        try:
            if self.dialog.isVisible() and not self.dialog.isMaximized() and \
                    not available_rect(self.dialog).contains(self.dialog.frameGeometry()):
                self._fit()
        except RuntimeError:  # the dialog was deleted meanwhile
            pass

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
        if c in (QtWidgets.QDialog, QtWidgets.QWidget):
            return dialog.windowTitle()
        # (one class makes the small forms of many commands: each is a window of its own)
        return f"{c.__module__}.{c.__qualname__}" + (f": {dialog.windowTitle()}" if c.__name__.endswith("FormDialog") else "")

    def _memory(self, obj, t):
        """A window opens as large and where it was left, once somebody has moved or sized it (then made to fit the screen)."""
        if t == QtCore.QEvent.Show:
            was = self._left.get(self._kind(obj))
            if was is not None and not getattr(obj, "_opened_at", None):
                obj.resize(was.size())
                over = obj.parentWidget().window().screen() if obj.parentWidget() is not None else None
                on = QtGui.QGuiApplication.screenAt(was.center())
                if on is not None and (over is None or _same(on, over)):  # (its monitor taken away, or the program is on
                    obj.move(was.topLeft())                          # another one now: over the window it is opened from)
            later(0, obj, lambda o: later(0, o, self._opened))  # (after it was made to fit)
        else:
            at = getattr(obj, "_opened_at", None)
            now = QtCore.QRect(obj.pos(), _size(obj))
            if at is not None and now != at and not obj.isMaximized() and not obj.isFullScreen():
                self._left[self._kind(obj)] = now

    @staticmethod
    def _opened(dialog):
        dialog._opened_at = QtCore.QRect(dialog.pos(), _size(dialog))

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt)
        if not isinstance(obj, QtWidgets.QDialog):  # (first: this sees every event of the program)
            return False
        t = ev.type()
        if t in (QtCore.QEvent.Show, QtCore.QEvent.Hide) and not isinstance(obj, self.LEAVE) and obj.isWindow() and not ev.spontaneous():
            self._memory(obj, t)
        if t == QtCore.QEvent.LayoutRequest:
            self._grown(obj)
            return False
        if t not in (QtCore.QEvent.Show, QtCore.QEvent.Type.DevicePixelRatioChange, QtCore.QEvent.Type.ScreenChangeInternal):
            return False
        if isinstance(obj, self.LEAVE) or not obj.isWindow() \
                or getattr(obj, "_fit_to_screen", None) is not None:
            return False
        if t == QtCore.QEvent.Show and not isinstance(obj, FitsScreen):
            room, need = client_room(obj), obj.minimumSizeHint().expandedTo(obj.minimumSize())
            if max(obj.width(), need.width()) > room.width() or max(obj.height(), need.height()) > room.height():
                if obj.minimumWidth() > room.width() or obj.minimumHeight() > room.height():
                    obj.setMinimumSize(0, 0)
                fit_content(obj, obj.width(), obj.height())
        moved = t != QtCore.QEvent.Show
        later(0, obj, lambda o: self._place(o, moved))  # (its frame and its place are known then)
        if not moved and not ev.spontaneous():
            for ms in (60, 250):  # (... or a little later: again if the frame was not there the first time)
                later(ms, obj, self._late)
        return False

    def _grown(self, dialog):
        """What a window shows became longer (a message, other fields): its layout may make it larger than the screen."""
        if isinstance(dialog, self.LEAVE) or not dialog.isVisible() or not dialog.isWindow() or getattr(dialog, "_grown", False):
            return
        dialog._grown = True
        later(0, dialog, self._look)

    def _look(self, dialog):
        dialog._grown = False
        if not dialog.isVisible() or dialog.isMaximized() or dialog.isFullScreen():
            return
        room, need = client_room(dialog), dialog.minimumSizeHint()
        if need.width() > room.width() or need.height() > room.height() or \
                _size(dialog) != getattr(dialog, "_placed_as", _size(dialog)):  # (only dragged: left where it is)
            self._place(dialog)
        area = getattr(dialog, "_scroll_area", None)
        if area is not None and area.horizontalScrollBar().maximum() > 0 and dialog.width() < client_room(dialog).width():
            fit_content(dialog, dialog.width(), dialog.height())  # (what it shows grew wider: no scrolling sideways with room to spare)
            fit_to_screen(dialog)
            dialog._placed_as = _size(dialog)

    def _late(self, dialog):
        try:
            if dialog.isVisible() and (getattr(dialog, "_framed", None) != frame_of(dialog)
                                       or not available_rect(dialog).contains(dialog.frameGeometry())):
                self._place(dialog)
        except RuntimeError:  # (deleted meanwhile)
            pass

    @staticmethod
    def _place(dialog, moved: bool = False):
        """``dialog``, shown, on its screen as a whole.  ``moved``: it came to another screen, or its screen was changed."""
        try:
            if not dialog.isVisible() or dialog.isMaximized() or dialog.isFullScreen():
                return
            dialog._framed = frame_of(dialog)
            at = getattr(dialog, "_opened_at", None)
            untouched = at is not None and at == QtCore.QRect(dialog.pos(), _size(dialog))
            if getattr(dialog, "_fit_to_screen", None) is None:
                room, need = client_room(dialog), dialog.minimumSizeHint().expandedTo(dialog.minimumSize())
                if need.width() > room.width() or need.height() > room.height():
                    if dialog.minimumWidth() > room.width() or dialog.minimumHeight() > room.height():
                        dialog.setMinimumSize(0, 0)
                    fit_content(dialog, dialog.width(), dialog.height())
                elif moved and getattr(dialog, "_scroll_area", None) is not None:
                    fit_content(dialog, dialog.width(), dialog.height())  # (a larger screen: no longer scrolled)
            fit_to_screen(dialog)
            dialog._placed_as = _size(dialog)
            if untouched:  # (moved by us, not by who uses it: nothing to remember)
                dialog._opened_at = QtCore.QRect(dialog.pos(), _size(dialog))
        except RuntimeError:  # (deleted meanwhile)
            pass

    # ---- the screens themselves
    def watch_screens(self, app):
        """Another resolution or scale, a taskbar moved, a monitor taken away: the windows that are open are looked at again."""
        self._soon = QtCore.QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.setInterval(120)  # (Windows says it several times, and moves windows itself meanwhile)
        self._soon.timeout.connect(self.screens_changed)
        app.screenAdded.connect(self._watch)
        app.screenRemoved.connect(lambda *_: self._soon.start())
        app.primaryScreenChanged.connect(lambda *_: self._soon.start())
        app.focusChanged.connect(in_sight)
        for s in app.screens():
            self._watch(s)

    def _watch(self, screen):
        for sig in (screen.availableGeometryChanged, screen.geometryChanged, screen.logicalDotsPerInchChanged):
            sig.connect(self._screen_says)
        self._soon.start()

    def _screen_says(self, *_):
        self._soon.start()

    def screens_changed(self):
        _frames.clear()
        for w in QtWidgets.QApplication.topLevelWidgets():
            if isinstance(w, QtWidgets.QDialog) and not isinstance(w, self.LEAVE) and w.isVisible():
                self._place(w, True)


def in_sight(_was, now) -> None:
    """The field the keyboard comes to is scrolled into sight as a whole - also from the buttons under the scroll area, which
    Qt's own Tab handling leaves out (it looks after ours: so once more when it is done)."""
    if now is not None and isinstance(now.window(), QtWidgets.QDialog):
        _bring(now)
        later(0, now, _bring)


def _bring(now) -> None:
    try:
        w = now.parentWidget()
        while w is not None and not w.isWindow():
            if isinstance(w, QtWidgets.QScrollArea) and w.widget() is not None and w.widget().isAncestorOf(now):
                at = QtCore.QRect(now.mapTo(w.viewport(), QtCore.QPoint(0, 0)), now.size())
                see = w.viewport().rect()
                if not see.contains(at):  # (ensureWidgetVisible looks after the cursor of a text field, not all of it)
                    for bar, a, b, size in ((w.horizontalScrollBar(), at.left(), at.right(), see.width()),
                                            (w.verticalScrollBar(), at.top(), at.bottom(), see.height())):
                        if a < 0 or b - a + 1 > size:
                            bar.setValue(bar.value() + a - 6)
                        elif b >= size:
                            bar.setValue(bar.value() + b - size + 7)
            w = w.parentWidget()
    except RuntimeError:  # (deleted meanwhile)
        pass


def install_guard(app: QtWidgets.QApplication) -> ScreenGuard:
    """Once on ``app`` (kept on it)."""
    guard = getattr(app, "_screen_guard", None)
    if guard is None:
        guard = app._screen_guard = ScreenGuard(app)
        app.installEventFilter(guard)
        guard.watch_screens(app)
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
    """``dialog`` ``w`` x ``h``, no less than its content and no more than the screen's free area, its frame counted.  Where
    the content does not fit it is first set closer (a dialog's ``closer_together(room)``, if it has one), then in a scroll area."""
    if dialog.layout() is not None:
        dialog.layout().activate()
    avail = client_room(dialog)
    area = getattr(dialog, "_scroll_area", None)
    if area is None:
        need = dialog.minimumSizeHint()
        if (need.width() > avail.width() or need.height() > avail.height()) and hasattr(dialog, "closer_together"):
            w, h = max(w, need.width()), max(h, need.height())  # (all the room there is, for what it wanted)
            dialog.closer_together(avail)
            dialog.layout().activate()
            need = dialog.minimumSizeHint()
        if need.width() <= avail.width() and need.height() <= avail.height():
            dialog.resize(min(max(w, need.width()), avail.width()), min(max(h, need.height()), avail.height()))
            return
        area = _wrap(dialog)
        if area is None:
            dialog.resize(min(w, avail.width()), min(h, avail.height()))
            return
    if area.widget().layout() is not None:
        area.widget().layout().activate()  # (25 Dec 2026: between two layouts it says less than it needs - a window of 121 points)
    need = area.widget().minimumSizeHint()  # (as without the scroll area, and the bar it needs)
    bar = area.style().pixelMetric(QtWidgets.QStyle.PM_ScrollBarExtent, None, area)
    foot = dialog.layout().sizeHint().height() - area.sizeHint().height()
    wide = need.width() > avail.width()
    # (room for the vertical bar always: text that wraps can make the page scroll after this, and the bar then took its width from the
    # page, which scrolled sideways by those few points as well - 25 Dec 2026)
    dialog.resize(min(max(w, need.width() + bar), avail.width()),
                  min(max(h, need.height() + foot + (bar if wide else 0)), avail.height()))


def _wrap(dialog: QtWidgets.QDialog) -> Optional[QtWidgets.QScrollArea]:
    """The dialog's whole layout moved into a scroll area; under it its button box and what it wants in sight always (its
    ``always_seen``: the line that says what is wrong)."""
    old = dialog.layout()
    if old is None:
        return None
    focus = dialog.focusWidget()
    boxes = [b for b in dialog.findChildren(QtWidgets.QDialogButtonBox) if b.window() is dialog]
    seen = list(getattr(dialog, "always_seen", ()))
    shown = [not x.isHidden() for x in seen]
    body = QtWidgets.QWidget()
    body.setLayout(old)  # (Qt moves the layout with all it holds)
    # (25 Dec 2026) moved, a part no longer counts as shown on purpose: the next setVisible(True) of one in sight showed it - and all
    # in it - once more, and a number being typed was written over at its first figure (0.75 came to 0)
    for w in body.findChildren(QtWidgets.QWidget, options=QtCore.Qt.FindDirectChildrenOnly):
        if not w.isHidden():
            w.setVisible(True)
    outer = QtWidgets.QVBoxLayout(dialog)
    m = old.contentsMargins()
    outer.setContentsMargins(0, 0, 0, m.bottom())
    area = scroll_page(body)
    area.setFocusPolicy(QtCore.Qt.NoFocus)  # (Tab goes from field to field, not to the area around them)
    outer.addWidget(area, 1)
    under = [*seen, *boxes[-1:]]
    if under:
        foot = QtWidgets.QVBoxLayout()
        foot.setContentsMargins(m.left(), 0, m.right(), 0)
        for x in under:
            foot.addWidget(x)
        outer.addLayout(foot)
        if boxes and boxes[-1].orientation() == QtCore.Qt.Vertical:  # (a column of buttons would take the height)
            boxes[-1].setOrientation(QtCore.Qt.Horizontal)
    for x, on in zip(seen, shown):
        x.setVisible(on)
    dialog.setMinimumSize(0, 0)
    dialog._scroll_area = area
    if focus is not None and dialog.isVisible():
        focus.setFocus()
    return area
