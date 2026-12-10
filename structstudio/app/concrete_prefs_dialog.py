"""Design > Concrete Frame Design > View/Revise Preferences: since 2026-12-10 the project's
settings window (Define > Project Settings) opened on its Rebar page - the covers, the
development / lap lengths and hooks; its Seismic page the closer stirrups / ties at the
members' ends (model/seismic.py)."""
from __future__ import annotations

from .project_settings_dialog import ProjectSettingsDialog


class ConcretePrefsDialog(ProjectSettingsDialog):
    def __init__(self, doc, parent=None):
        super().__init__(doc, parent, page="Rebar")
