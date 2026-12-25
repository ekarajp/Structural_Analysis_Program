"""The deck catalogs a test reads are its own (25 Dec 2026, Codex P2-02).

structstudio.model.deck.catalog_dirs reads three places: $STRUCTSTUDIO_DECK_CATALOGS, ``catalogs/deck`` beside the program's folder (the
office's own, installed with the program) and the user's folder.  A test that set the first and the last still read the second: on a
computer with the program installed it found the manufacturers' catalogs kept there.  Here the program's folder is one in the test's
temporary folder as well; the program's rule is what it always is, and the real files are neither read nor written."""
from pathlib import Path

from structstudio.model import deck as D


def only(monkeypatch, folder, tmp_path) -> Path:
    """Catalogs of ``folder`` (a path, or several joined with os.pathsep) and nothing else.  Returns the test's own ``catalogs/deck`` beside
    "the program", which is not made yet."""
    monkeypatch.setenv("STRUCTSTUDIO_DECK_CATALOGS", str(folder))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    root = tmp_path / "program"
    monkeypatch.setattr(D, "__file__", str(root / "studio" / "structstudio" / "model" / "deck.py"))
    office = root / "catalogs" / "deck"
    assert str(office) in D.catalog_dirs() and all(str(p).startswith(str(tmp_path)) for p in D.catalog_dirs())
    return office
