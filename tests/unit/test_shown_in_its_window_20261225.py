"""(25 Dec 2026, Codex P0-01) No part of a window is shown before it is in it.  A widget made without a parent and shown is a window of
its own until a layout takes it: a flicker, and on Windows it takes the keyboard from the field being typed in.  The program's
source is read: ``x = SomeWidget("...")`` ... ``x.setVisible(<not False>)`` or ``x.show()`` before anything has taken ``x``."""
import ast
import os

import structstudio.app as APP

ROOT = os.path.dirname(APP.__file__)


def _name(n):
    """"x" / "self.x" of an expression, else ""."""
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
        return f"{n.value.id}.{n.attr}"
    return ""


def _widget(call):
    """The class of ``QtWidgets.QLabel(...)`` made with no parent (nothing that could be one among its arguments)."""
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
            and call.func.value.id in ("QtWidgets", "W") and call.func.attr.startswith("Q")):
        return ""
    if call.func.attr.endswith(("Layout", "Group", "Item", "Action", "Dialog", "Box", "Menu")) and call.func.attr not in (
            "QGroupBox", "QCheckBox", "QComboBox", "QSpinBox", "QDoubleSpinBox"):
        return ""
    if any(isinstance(a, ast.Name) for a in call.args) or any(k.arg == "parent" for k in call.keywords):
        return ""  # (a name: may be the parent)
    return call.func.attr


def shown_before(tree):
    """[(line, name)] of what is shown before it is taken, function by function in the order of the lines."""
    out = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        free = {}
        nodes = sorted((n for n in ast.walk(fn) if hasattr(n, "lineno")), key=lambda n: (n.lineno, n.col_offset))
        for n in nodes:
            if isinstance(n, ast.Assign) and _widget(n.value):
                for t in n.targets:
                    if _name(t):
                        free[_name(t)] = n.lineno
            elif isinstance(n, ast.Call):
                f = n.func
                who = _name(f.value) if isinstance(f, ast.Attribute) else ""
                if who in free and f.attr in ("setVisible", "show") and n.lineno > free[who]:
                    off = f.attr == "setVisible" and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value is False
                    if not off:
                        out.append((n.lineno, who))
                for a in ast.walk(n):  # (given to anything: a layout, a list, a function)
                    if a is not n and _name(a) in free and not (isinstance(f, ast.Attribute) and a is f.value) \
                            and not _inside(f, a) and isinstance(f, ast.Attribute) \
                            and f.attr in ("addWidget", "insertWidget", "addRow", "insertRow", "setWidget", "addButton", "setCentralWidget",
                                           "addTab", "setCellWidget", "setItemWidget", "addPermanentWidget", "setCornerWidget", "addToolBar"):
                        free.pop(_name(a), None)
                if who in free and f.attr == "setParent":
                    free.pop(who, None)
            elif isinstance(n, ast.For):
                for a in ast.walk(n.iter):  # (for w in (a, b): lay.addWidget(w))
                    if _name(a) in free and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                                                and c.func.attr in ("addWidget", "addRow", "insertWidget") for c in ast.walk(n)):
                        free.pop(_name(a), None)
    return out


def _inside(f, a):
    return any(x is a for x in ast.walk(f))


def test_nothing_is_shown_before_it_is_in_its_window():
    found = []
    for fn in sorted(os.listdir(ROOT)):
        if fn.endswith(".py"):
            with open(os.path.join(ROOT, fn), encoding="utf-8") as fh:
                found += [f"{fn}:{ln} {who}" for ln, who in shown_before(ast.parse(fh.read()))]
    assert found == []


def test_the_search_finds_one():
    src = '''
def f(self, on):
    self.a = QtWidgets.QCheckBox("Same")
    self.a.setVisible(on)
    lay.addWidget(self.a)
    self.b = QtWidgets.QCheckBox("Same")
    lay.addWidget(self.b)
    self.b.setVisible(on)
    self.c = QtWidgets.QCheckBox("Same", self)
    self.c.setVisible(on)
    self.d = QtWidgets.QLabel("")
    self.d.setVisible(False)
    e = QtWidgets.QWidget()
    e.show()
'''
    assert [w for _l, w in shown_before(ast.parse(src))] == ["self.a", "e"]
