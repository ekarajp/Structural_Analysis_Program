"""Simultaneous CSV publications must never pair two different exports."""
from concurrent.futures import ThreadPoolExecutor
import errno
import hashlib
import json
import os
from pathlib import Path
import threading

import pytest

from structstudio.provenance import atomic_export, write_sidecar


def _publish(path, label, metadata=True):
    with atomic_export(path, csv_metadata=True) as temp:
        Path(temp).write_text(label, encoding="utf8")
        if metadata:
            write_sidecar(temp, {"label": label})


@pytest.mark.parametrize("second_metadata", [True, False])
@pytest.mark.parametrize("fail_first", [True, False])
def test_csv_export_competing_publish_and_rollback(tmp_path, monkeypatch, second_metadata, fail_first):
    dest = tmp_path / "same.csv"
    side = tmp_path / "same.csv.meta.json"
    _publish(dest, "old")
    first_renaming = threading.Event()
    second_arrived = threading.Event()
    original_open, original_replace = os.open, os.replace

    def competing_open(path, *args, **kwargs):
        try:
            return original_open(path, *args, **kwargs)
        except FileExistsError:
            if str(path).endswith(".publish.lock"):
                second_arrived.set()  # another writer is waiting for the first
            raise

    def rename(src, dst):
        if dst == str(dest) and Path(src).read_bytes() == b"first":
            # Metadata published, data not yet renamed. Before serialization,
            # the other writer could complete both renames in this window.
            first_renaming.set()
            assert second_arrived.wait(10)
            if fail_first:
                raise PermissionError("test locked destination")
        return original_replace(src, dst)

    monkeypatch.setattr(os, "open", competing_open)
    monkeypatch.setattr(os, "replace", rename)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(_publish, dest, "first")
        assert first_renaming.wait(10)
        try:
            _publish(dest, "second", second_metadata)
        finally:
            second_arrived.set()
        if fail_first:
            with pytest.raises(PermissionError, match="locked destination"):
                first.result(timeout=10)
        else:
            first.result(timeout=10)

    assert dest.read_bytes() == b"second"
    if second_metadata:
        data = json.loads(side.read_bytes())
        assert data["label"] == "second"
        assert data["file"]["sha256"] == hashlib.sha256(dest.read_bytes()).hexdigest()
    else:
        assert not side.exists()
    assert not list(tmp_path.glob("*.lock"))


def test_csv_export_never_removes_another_publishers_lock(tmp_path, monkeypatch):
    from structstudio.model import model

    dest = tmp_path / "same.csv"
    _publish(dest, "original")
    lock = tmp_path / "same.csv.publish.lock"
    lock.write_bytes(b"another publisher")
    os.utime(lock, (1, 1))  # age alone does not authorise removing this file
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(model, "LOCK_WAIT", 0)
    with pytest.raises(OSError) as error:
        _publish(dest, "blocked")
    assert error.value.errno == errno.EBUSY
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_csv_export_lock_permission_error_must_stop_before_publish(tmp_path, monkeypatch):
    dest = tmp_path / "same.csv"
    _publish(dest, "old")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    original_open = os.open

    def deny_lock(path, *args, **kwargs):
        if str(path).endswith(".publish.lock"):
            raise PermissionError("no publish lock")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny_lock)
    with pytest.raises(PermissionError, match="no publish lock"):
        _publish(dest, "blocked")
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
