"""The subdivision count is an analysis property, not an output-station count."""
from types import SimpleNamespace

import pytest

from structstudio.app import commands as C
from structstudio.app.document import Document
from test_qa1853_workflow import twin


@pytest.mark.parametrize("unit", ["kN m", "N mm", "kip in"])
def test_frame_assignments_preserve_analysis_segments_separately_from_stations(unit):
    src = twin().convert_units(unit)
    f = src.frames["FA"]
    f.auto_mesh = True
    f.mesh_segments = 6
    f.min_stations = 13
    doc = Document(twin())
    C.paste_assigns(doc, C.copy_assigns(src, "frame", "FA"), ["FC"])
    got = doc.model.frames["FC"]
    assert got.mesh_segments == 6 and got.min_stations == 13
    assert doc.undo() and doc.model.frames["FC"].mesh_segments == 1
    assert doc.redo() and doc.model.frames["FC"].mesh_segments == 6


def test_frame_mesh_menu_round_trips_selected_count_and_keeps_stations():
    from structstudio.app.menu_commands import MenuCommandsMixin

    doc = Document(twin())
    f = doc.model.frames["FA"]
    f.mesh_segments = 9
    old_stations = f.min_stations
    captured = {}

    def show(key, title, kinds, apply, fields):
        captured.update(apply=apply, fields={row[0]: row[2] for row in fields(f)})

    MenuCommandsMixin.assign_frame_mesh(SimpleNamespace(doc=doc, assign_form=show))
    assert captured["fields"]["segments"] == 9
    captured["apply"](["FA"], dict(auto=True, inter=False, segments=7))
    assert doc.model.frames["FA"].mesh_segments == 7
    assert doc.model.frames["FA"].min_stations == old_stations
    assert doc.undo() and doc.model.frames["FA"].mesh_segments == 9
