"""Entry point: ``python -m structstudio.app [model.ssj.json | model.e2k]``.

Windows: double-click ``Start Structural Studio.cmd`` (installs the UI libraries on the
first run).  Errors are shown in a message box and written to
``%LOCALAPPDATA%\\StructuralStudio\\structstudio.log`` (``~/.structstudio/`` elsewhere).
"""
from __future__ import annotations

import datetime
import os
import sys
import traceback


def log_path() -> str:
    base = os.environ.get("LOCALAPPDATA")
    folder = os.path.join(base, "StructuralStudio") if base else os.path.join(os.path.expanduser("~"), ".structstudio")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "structstudio.log")


def _log(text: str) -> None:
    try:
        with open(log_path(), "a", encoding="utf-8") as fh:
            fh.write(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")
    except OSError:
        pass


def _vtk_messages_to_file() -> None:
    """VTK warnings / errors go to a log file next to structstudio.log, never to the
    "vtkOutputWindow" pop-up (on Windows it opens on the first message and can fill up)."""
    try:
        from . import vtk_lite as vtk
        out = vtk.vtkFileOutputWindow()
        out.SetFileName(os.path.join(os.path.dirname(log_path()), "vtk-messages.log"))
        out.SetFlush(True)
        out.SetAppend(False)
        vtk.vtkOutputWindow.SetInstance(out)
    except Exception:
        pass


HANG_SECONDS = 15.0


def _start_hang_watchdog(app):
    """When the program stops answering (the event loop has not run for HANG_SECONDS),
    write where every thread is - the Python stacks - to ``hang-<time>.txt`` next to
    structstudio.log and to the error output (the launcher's app-stderr.log), once per
    hang.  Long analyses run in their own thread and do not count; dialogs keep the loop
    running."""
    import faulthandler
    import threading
    import time
    from PySide6 import QtCore

    beat = [time.monotonic()]
    timer = QtCore.QTimer(app)
    timer.setTimerType(QtCore.Qt.PreciseTimer)  # (a coarse one comes last on Windows: a program busy with windows was "not answering")
    timer.timeout.connect(lambda: beat.__setitem__(0, time.monotonic()))
    timer.start(500)
    app._hang_timer = timer  # (kept alive)

    def dump(stale: float):
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        head = f"[{stamp}] Structural Studio has not answered for {stale:.0f} s - thread stacks:\n"
        targets = []
        try:
            targets.append(open(os.path.join(os.path.dirname(log_path()), f"hang-{stamp}.txt"), "w",
                                encoding="utf-8"))
        except OSError:
            pass
        err = sys.__stderr__
        try:
            if err is not None and err.fileno() >= 0:
                targets.append(err)
        except (OSError, ValueError, AttributeError):
            pass
        for fh in targets:
            try:
                fh.write(head)
                fh.flush()
                faulthandler.dump_traceback(fh, all_threads=True)
                fh.flush()
            except Exception:
                pass
        for fh in targets[:1]:
            try:
                fh.close()
            except Exception:
                pass
        _log(f"not answering for {stale:.0f} s: stacks in hang-{stamp}.txt")

    stop = threading.Event()

    def watch():
        dumped = False
        while not stop.wait(1.0):
            stale = time.monotonic() - beat[0]
            if stale >= HANG_SECONDS and not dumped:
                dump(stale)
                dumped = True
            elif stale < 2.0:
                dumped = False

    stop.thread = threading.Thread(target=watch, name="hang-watchdog", daemon=True)
    stop.thread.start()
    return stop  # .set() ends the watchdog


def _install_excepthook():
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        _log(text)
        try:
            _log(version_line())  # (an error before the window: the build is not in the log yet)
        except Exception:
            pass
        try:
            from PySide6 import QtWidgets
            if QtWidgets.QApplication.instance() is not None:
                QtWidgets.QMessageBox.critical(None, "Structural Studio - error",
                                               f"{exc_type.__name__}: {exc}\n\nDetails: {log_path()}")
        except Exception:
            pass
        sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = hook


def _warm_new_model(settings):
    """In the background, right after the window opens: the region's catalog steel
    sections (their properties take a moment to work out), so New Model opens at once.  -> the event that ends it."""
    import json
    import threading
    stop = threading.Event()
    try:
        d = json.loads(settings.value("new_model/defaults", "") or "{}")
    except (TypeError, ValueError):
        d = {}

    def work():
        try:  # (here, not before the window: every file of the program is read for it - 4 s of one start on Windows)
            _log(version_line())
        except Exception as exc:
            _log(f"build number: {exc!r}")
        if stop.is_set():
            return
        try:
            from .templates import warm_region_properties
            warm_region_properties(d.get("region") or "thailand", d.get("steel_db"), stop)
        except Exception as exc:  # only a head start: New Model works them out itself otherwise
            _log(f"New Model warm-up skipped: {exc!r}")
    stop.thread = threading.Thread(target=work, name="new-model-warm-up", daemon=True)
    stop.thread.start()
    return stop


def version_line() -> str:
    """"Structural Studio 0.1.0 build <hash> [tag] - <the folder it runs from>": the same build
    as Help > About and the exported files give (P-K: which program an entry point starts)."""
    from ..provenance import build_text
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return f"Structural Studio {build_text()} - {root}"


QT_VALUES = {"platform", "style", "stylesheet", "geometry", "platformpluginpath", "platformtheme", "plugin", "qwindowgeometry",
             "qwindowicon", "qwindowtitle", "session", "display"}  # (Qt's own options, each with a value after it)


def file_asked(argv) -> str:
    """The model to open of a command line ("" for none): the first word that is no option.  (24 Dec 2026, Codex P1-04:
    ``--no-wizard`` alone was opened as a file - "Import failed", after every reader had been loaded.)  After ``--``
    whatever follows is a file."""
    words = iter(argv[1:])
    for w in words:
        if w == "--":
            return next(words, "")
        if not w.startswith("-") or len(w) == 1:
            return w
        if w.lstrip("-") in QT_VALUES:
            next(words, None)
    return ""


def start_look() -> None:
    """Before the first window: 0-9 digits and '.' decimals whatever the Windows region (e.g. Thai), and the Fusion style -
    what every window of the program is laid out for (the tests start with it too)."""
    from PySide6 import QtWidgets

    from .mainwindow import use_english_numbers
    use_english_numbers()
    QtWidgets.QApplication.setStyle("Fusion")


def main(argv=None) -> int:
    import time
    begin = time.perf_counter()
    argv = list(sys.argv if argv is None else argv)
    if "--version" in argv[1:]:  # (no window: what a launcher or a check asks first)
        print(version_line())
        return 0
    if "--check" in argv[1:]:  # (no window: is this copy whole on this machine? - P-L)
        from .. import selfcheck
        return selfcheck.main()
    _install_excepthook()
    _vtk_messages_to_file()
    from PySide6 import QtCore, QtWidgets

    from .document import Document
    from .mainwindow import MainWindow
    loaded = time.perf_counter()

    argv = list(sys.argv if argv is None else argv)
    start_look()
    # the VTK views are native windows; keep their neighbours (window headers, combos)
    # ordinary Qt widgets, so their drop-down lists open where they are
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_DontCreateNativeWidgetSiblings, True)
    app = QtWidgets.QApplication(argv)
    app.setApplicationName("Structural Studio")
    from . import enter_guard, fit
    fit.install_guard(app)  # (every window on its screen, its buttons in sight)
    enter_guard.install(app)  # (Enter finishes a field; it never presses a window's OK)
    _log(f"start {' '.join(argv)}")
    background = [_start_hang_watchdog(app)]
    doc = Document()
    settings = QtCore.QSettings("StructuralStudio", "StructuralStudio")
    before = time.perf_counter()
    win = MainWindow(doc, settings)
    made = time.perf_counter()
    win.show()
    shown = time.perf_counter()
    each = list(win.views.made_in)
    # (where the start's time goes on this machine, for a slow one)
    QtCore.QTimer.singleShot(0, lambda: _log(
        f"start took {time.perf_counter() - begin:.1f} s: program files {loaded - begin:.1f}, model windows "
        f"{' + '.join(f'{t:.1f}' for t in each)}, rest of the window {made - before - sum(each):.1f}, shown "
        f"{shown - made:.1f}, first answer {time.perf_counter() - shown:.1f}"))
    background.append(_warm_new_model(settings))
    QtCore.QTimer.singleShot(0, win.offer_recovery)  # (work a crash left: shown before anything else)
    path = file_asked(argv)
    if path:
        win._open(path)
    elif "--no-wizard" not in argv:
        # the start page (New Model / Browse / Import / recent models), unless switched off
        from .start_page import StartDialog
        if StartDialog.show_at_startup(settings):
            QtCore.QTimer.singleShot(0, win.show_start_page)
    rc = app.exec()
    del doc
    windows = [win]
    del win
    shut_down(app, windows, background)
    return rc


def shut_down(app, windows: list, background=()) -> None:
    """(23 Dec 2026, Codex P1-04) The windows go before the application, while Python runs and its event loop is there: left to
    the interpreter's own end they went in no set order - forms after the application they were made in.  ``windows``: the
    caller's list, emptied here.  ``background``: the events that end the threads started with the program, waited for (24 Dec
    2026: closed within its first second, Python was cut off with the New Model warm-up still at work - exit code 120, "an
    integer is required", one time in ten)."""
    for stop in background:
        stop.set()
    for stop in background:
        stop.thread.join(10.0)
    import gc

    from PySide6 import QtCore, QtWidgets

    from . import dialog_release
    for name in ("_enter_guard", "_screen_guard"):
        guard = getattr(app, name, None)
        if guard is not None:
            app.removeEventFilter(guard)
    dialog_release._pending.clear()
    for w in QtWidgets.QApplication.topLevelWidgets():
        if w.parent() is None:
            w.hide()
            w.deleteLater()
    windows.clear()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    app.processEvents()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    gc.collect()


if __name__ == "__main__":
    sys.exit(main())
