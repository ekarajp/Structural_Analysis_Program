"""The models and windows _close_rounds.py works with: those of _close_program.py (left as it is)."""
from structstudio.api import analyze
from structstudio.app import hinge_dialogs as HG
from structstudio.app.document import Document


def _models():
    from test_hinge_windows_screens_20261222 import _windows
    from test_time_history_independent_20261223 import _frame, _motion
    from structstudio.model.nonlinear import TimeHistoryLoad
    from structstudio.design import hinge_limits as HL
    from test_auto_hinge_options_20261222 import _mixed
    m = _mixed()
    a, b, _n = HL.recommended(m, list(m.frames))
    HL.assign_recommended(m, a, b)
    for k in ("M3", "P", "V2", "P-M3", "M2-M3", "PARS", "PMM"):
        p = HG.default_hinge("U " + k, "user", "M3" if k == "PMM" else k, m.units)
        if k == "PMM":
            p.dof, p.fiber_from_member, p.table, p.yield_from_member = k, True, {}, False
        m.hinge_properties[p.name] = p
    t, top = _frame(1, 1)
    _motion(t, 20.0)
    t.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=200, dt=0.01, damping="None",
                            geometric_nonlinearity="None", monitor_points=[top])
    return Document(m), t, _windows


def ready():
    """(document with every kind of hinge, document with a time history's results, the windows to open)."""
    doc, t, windows = _models()
    d2 = Document(t)
    d2.results = analyze(t, ["TH"])
    return doc, d2, windows
