"""Test session setup.

The desktop tests set QT_QPA_PLATFORM=offscreen when nothing is set (Linux CI: no
display, xvfb for the VTK windows).  On Windows the offscreen platform gives VTK no
OpenGL context: creating a 3-D view there ends in an access violation.  A Windows
session always has a desktop, so the native platform is used (the test windows open
and close by themselves)."""
import os
import sys

if sys.platform == "win32" and not os.environ.get("QT_QPA_PLATFORM"):
    os.environ["QT_QPA_PLATFORM"] = "windows"

import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _start_as_the_program():
    """(22 Dec 2026, Codex on a Thai Windows) The windows are tested as the program shows them: its number format and its
    style, set before the first window (without them spin boxes had Thai digits and Windows' own wider controls)."""
    try:
        from structstudio.app.main import start_look
    except ImportError:  # (no Qt here)
        yield
        return
    start_look()
    yield


@pytest.fixture(autouse=True)
def _delete_closed_windows():
    """A window test closes its window with ``deleteLater()``; ``processEvents()`` does
    not run those deletions (Qt keeps them for the event loop that posted them), so the
    closed windows of every earlier test - thousands of widgets - stayed alive and were
    all deleted inside the first ``QTest.qWait`` of a later test, using up its wait
    (the wheel-zoom label test: 4 s of deletions in a 150 ms wait).  Each test now
    deletes what it closed."""
    yield
    QtCore = sys.modules.get("PySide6.QtCore")
    if QtCore is None or QtCore.QCoreApplication.instance() is None:
        return
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.fixture(scope="module", autouse=True)
def _units_shown_are_no_earlier_files():
    """(25 Dec 2026) The main window puts the units shown where every form reads them (app.forms.DISPLAY).  A file whose test had made one
    left its units to the files after it: six tests of hinge values and exports failed or passed by the order the files were run in."""
    forms = sys.modules.get("structstudio.app.forms")
    if forms is not None:
        forms.DISPLAY["units"] = None  # (as when the program starts)
    yield


@pytest.fixture(scope="session", autouse=True)
def _finish_windows_gui_session():
    """Release Qt widgets while Python and the graphics backend are alive.  (25 Dec 2026: on Linux as well.  PySide's own clean-up at the
    interpreter's end crashes on windows without a parent that a test left; the timers of the window guard had held them past it by
    chance.  The program itself ends with main.shut_down, which does the same: test_program_closes_20261223.)"""
    yield
    widgets = sys.modules.get("PySide6.QtWidgets")
    core = sys.modules.get("PySide6.QtCore")
    if not widgets or not core:
        return
    app = widgets.QApplication.instance()
    if not isinstance(app, widgets.QApplication):
        return
    import gc
    gc.collect()
    for widget in app.topLevelWidgets():
        if widget.parent() is None:
            widget.deleteLater()
    core.QCoreApplication.sendPostedEvents(None, core.QEvent.DeferredDelete)
    gc.collect()


@pytest.fixture
def etabs02_complete_tables(tmp_path):
    """Complete only the test input from its same-model text export.

    The archived TABLES file has the six case references but omits Load
    Pattern Definitions. Never guess their self weights or change a reference
    result. The unmodified file must remain blocked in the ordinary importer.
    """
    from pathlib import Path
    import re
    from structstudio.io import import_model

    data = Path(__file__).parent / "verification" / "data" / "etabs"
    path = data / "tables" / "Example 02.ETABS.tables.txt"
    assert import_model(str(path)).model.import_issues
    text = path.read_text(encoding="utf-8-sig")
    source = (data / "Example02.e2k").read_text(encoding="cp1252")
    assert '"Load Pattern Definitions"' not in text
    model = re.search(r'PROJECTINFO\s+MODELNAME\s+"([^"]+)"', source)[1]
    version = re.search(r'PROGRAM\s+"ETABS"\s+VERSION\s+"([^"]+)"', source)[1]
    units = re.search(r'UNITS\s+"(\w+)"\s+"(\w+)"\s+"(\w+)"', source).groups()
    assert f"ModelName={model} " in text and f"Version={version} " in text
    assert "currunits=" + "_".join(units).lower() in text.lower()
    refs = re.findall(r'Name=(\S+).*?LoadType=Load\s+LoadName=(\S+)\s+LoadSF=(\S+)', text)
    cases = re.findall(r'LOADCASE\s+"([^"]+)"\s+LOADPAT\s+"([^"]+)"\s+SF\s+(\S+)', source)
    assert refs and sorted(refs) == sorted(cases)
    defs = re.findall(r'LOADPATTERN\s+"(\w+)"\s+TYPE\s+"(\w+)"\s+SELFWEIGHT\s+(\S+)', source)
    assert sorted(k for k, _, _ in defs) == sorted({k for _, k, _ in refs})
    rows = ['TABLE:  "Load Pattern Definitions"']
    for name, kind, mult in defs:
        rows.append(f"   Name={name}   Type={kind}   SelfWtMult={float(mult)}")
    assert text.count("END TABLE DATA") == 1
    folder = tmp_path / "complete"
    folder.mkdir()
    out = folder / path.name
    out.write_text(text.replace("END TABLE DATA", "\n".join(rows) + "\n\nEND TABLE DATA"), encoding="utf8")
    imported = import_model(str(out))
    assert imported.losses == []
    completed = imported.model
    # Check the public validation result and actual definitions, not the presence
    # of an optional internal list. Missing validators/fields must fail the test.
    assert completed.validate() == []
    assert set(completed.load_patterns) == {name for name, _, _ in defs}
    for name, kind, multiplier in defs:
        pattern = completed.load_patterns[name]
        assert pattern.type == kind
        assert pattern.self_weight_multiplier == float(multiplier)
    for case, pattern, factor in refs:
        assert completed.load_cases[case].loads == {pattern: float(factor)}
    return out
