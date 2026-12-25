"""Where the deck catalogs are read from (25 Dec 2026, Codex P2-02): several folders and their order, the office's catalogs beside the
program, a broken file, files of the same name, importing again.  Synthetic catalogs only."""
import copy
import hashlib
import json
import os
from pathlib import Path

import pytest
from _deck_catalogs import only
from test_deck_precast_20261216 import DECK_CAT, HC_CAT

from structstudio.model import deck as D


def _put(folder, name, base, company, **more):
    folder.mkdir(parents=True, exist_ok=True)
    c = copy.deepcopy(base)
    c["company"] = company
    c.update(more)
    (folder / name).write_text(json.dumps(c), encoding="utf-8")
    return folder / name


def _companies():
    return [c["company"] for _p, c in D.catalogs()]


def _files(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(folder).glob("*"))}


def test_every_folder_is_read_in_its_order(tmp_path, monkeypatch):
    """$STRUCTSTUDIO_DECK_CATALOGS first, as listed; then the office's beside the program; then the user's own.  In a folder by name."""
    a, b = tmp_path / "a", tmp_path / "b"
    office = only(monkeypatch, os.pathsep.join((str(b), str(a), str(b))), tmp_path)  # (b twice: read once)
    _put(a, "1.json", DECK_CAT, "A")
    _put(b, "2.json", HC_CAT, "B2")
    _put(b, "1.json", DECK_CAT, "B1")
    assert _companies() == ["B1", "B2", "A"]
    _put(office, "0.json", DECK_CAT, "Office")
    _put(Path(D.user_catalog_dir()), "0.json", HC_CAT, "User")
    assert D.catalog_dirs() == [str(b), str(a), str(office), D.user_catalog_dir()]
    assert _companies() == ["B1", "B2", "A", "Office", "User"]
    monkeypatch.setenv("STRUCTSTUDIO_DECK_CATALOGS", str(tmp_path / "not there") + os.pathsep)
    assert _companies() == ["Office", "User"]


def test_a_normal_start_reads_the_catalogs_installed_with_the_program(tmp_path, monkeypatch):
    office = only(monkeypatch, "", tmp_path)
    monkeypatch.delenv("STRUCTSTUDIO_DECK_CATALOGS")
    _put(office, "maker.json", DECK_CAT, "A maker")
    assert D.catalog_dirs() == [str(office), D.user_catalog_dir()] and _companies() == ["A maker"]


def test_the_programs_own_folder_is_the_one_beside_studio():
    """(The real one, which ``only`` keeps tests away from: <program>/catalogs/deck, beside <program>/studio - not read here.)"""
    studio = Path(D.__file__).resolve().parents[2]
    assert (studio / "structstudio" / "model" / "deck.py").is_file()
    assert os.path.normcase(str(studio.parent / "catalogs" / "deck")) in [os.path.normcase(p) for p in D.catalog_dirs()]


def test_a_broken_file_is_reported_and_the_others_are_read(tmp_path, monkeypatch):
    a = tmp_path / "a"
    office = only(monkeypatch, a, tmp_path)
    _put(a, "good.json", DECK_CAT, "Good")
    (a / "half.json").write_text('{"format": ', encoding="utf-8")
    (a / "notes.txt").write_text("not a catalog", encoding="utf-8")
    _put(office, "no_units.json", HC_CAT, "No units", units={})
    _put(office, "other.json", HC_CAT, "Other", format="something else")
    assert _companies() == ["Good"]
    said = D.catalog_problems()
    assert len(said) == 3
    for name, why in (("half.json", "not a readable JSON"), ("no_units.json", "'units' is missing"), ("other.json", "not a deck catalog")):
        assert [s for s in said if s.startswith(name + ":") and why in s], (name, said)
    with pytest.raises(D.CatalogError):
        D.import_catalog(str(a / "half.json"))
    assert not os.path.exists(D.user_catalog_dir()) or os.listdir(D.user_catalog_dir()) == []


def test_catalogs_of_the_same_name_are_all_kept_apart(tmp_path, monkeypatch):
    """The same file name, or the same company, in two folders: both are offered, each with its own path, the first folder's first."""
    a = tmp_path / "a"
    office = only(monkeypatch, a, tmp_path)
    p1, p2 = _put(a, "deck.json", DECK_CAT, "Maker", title="new"), _put(office, "deck.json", DECK_CAT, "Maker", title="old")
    assert [(p, c["title"]) for p, c in D.catalogs()] == [(str(p1), "new"), (str(p2), "old")]


def test_importing_again_writes_over_nothing(tmp_path, monkeypatch):
    a = tmp_path / "a"
    office = only(monkeypatch, a, tmp_path)
    src = _put(a, "deck.json", DECK_CAT, "First")
    _put(office, "deck.json", DECK_CAT, "Office")
    before = _files(a), _files(office)
    out = [D.import_catalog(str(src)) for _ in range(3)]
    assert [os.path.basename(p) for p in out] == ["deck.json", "deck (2).json", "deck (3).json"]
    assert {os.path.dirname(p) for p in out} == {D.user_catalog_dir()}
    held = _files(D.user_catalog_dir())
    _put(a, "deck.json", DECK_CAT, "Second")  # (another one of that name: the earlier copies stay as they are)
    new = D.import_catalog(str(src))
    now = _files(D.user_catalog_dir())
    assert os.path.basename(new) == "deck (4).json" and {k: now[k] for k in held} == held
    assert json.loads(Path(out[0]).read_text(encoding="utf-8"))["company"] == "First" and D.read_catalog(new)["company"] == "Second"
    assert _files(office) == before[1]
