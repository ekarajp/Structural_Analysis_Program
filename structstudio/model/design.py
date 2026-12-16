"""Design preferences stored with the model (Design menu)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .base import q

from .reinforcement import BeamReinforcement, ColumnReinforcement

SLAB_COLUMN_CODES = ("ACI 318-19", "ACI 318-14")


@dataclass
class SlabColumnDriftPrefs:
    """Design > Concrete Slab Design > Slab-Column Drift Check (ACI 318 18.14.5).

    ``combos``: the load combinations giving the slab shear stress (318-19: vuv, the
    combinations with E; 318-14: vug, gravity) - empty = the default of the code edition.
    ``seismic_cases``: the earthquake cases whose drift is the design drift - empty = all."""

    code: str = "ACI 318-19"
    phi: float = 0.75  # strength reduction factor for shear (ACI 318 21.2.1)
    lam: float = 1.0  # lightweight concrete factor lambda
    combos: List[str] = field(default_factory=list)
    seismic_cases: List[str] = field(default_factory=list)


@dataclass
class SlabDesignModelPrefs:
    """Design > Concrete Slab Design > Slab Design Model: how a membrane floor is taken out
    of the building to design its slabs.  ``beams``: flexible | rigid; ``columns``: the
    far ends of the column / wall stubs, fixed | pinned; ``include_shell``: keep the shell
    slabs of the same level (the slab is continuous)."""

    beams: str = "flexible"
    columns: str = "fixed"
    include_shell: bool = True
    stories: List[str] = field(default_factory=list)


@dataclass
class ConcreteFramePrefs:
    """Design > Concrete Frame Design > View/Revise Preferences: the project's rebar defaults.
    ``beam_cover`` / ``column_cover``: clear cover to the stirrups / ties (None: 30 / 40 mm -
    :data:`~structstudio.model.rebar_defaults.DEFAULT_COVER`)."""

    beam_cover: Optional[float] = q("length", None)
    column_cover: Optional[float] = q("length", None)
    # (2026-12-10) a slab's cover to its bars' centre where the slab section gives none (None:
    # 30 mm) - the slab checks' effective depth
    slab_cover: Optional[float] = q("length", None)
    # (2026-12-09) seismic detailing: closer stirrups / ties at the members' ends at the spacing
    # ACI 318-19 allows for the frame (special | intermediate) - model/seismic.py
    # (2026-12-15) the project's choice: None (seismic off - the default), Intermediate or Special
    seismic: bool = False
    seismic_frame: str = "special"


def _project_settings():
    from .project_settings import ProjectSettings
    return ProjectSettings()


@dataclass
class DesignPreferences:
    concrete_frame: ConcreteFramePrefs = field(default_factory=ConcreteFramePrefs)
    # (2026-12-10) Define > Project Settings: the standards and the default materials
    project: "ProjectSettings" = field(default_factory=_project_settings)
    slab_column_drift: SlabColumnDriftPrefs = field(default_factory=SlabColumnDriftPrefs)
    slab_model: SlabDesignModelPrefs = field(default_factory=SlabDesignModelPrefs)
    # (2026-12-16) Deck / Precast Floor Check: the strength combinations (none: all the model's;
    # the model has none: ACI 318-19 5.3.1 (a)-(c) from the patterns' types)
    deck_combos: List[str] = field(default_factory=list)
    # reinforcement marks of the beam / column schedules (model.reinforcement); assigned to
    # the frames by Frame.reinforcement - a frame with a mark is checked with its bars
    beam_reinforcement: Dict[str, BeamReinforcement] = field(default_factory=dict)
    column_reinforcement: Dict[str, ColumnReinforcement] = field(default_factory=dict)
