# Release checklist and acceptance record

What has to be true of a build before it goes to a customer, what was checked and where, and
what is still open. This file records evidence; it is not a certificate. Nothing here replaces
the review of an independent engineer or the judgement of the engineer of record.

Status words: **Verified** - checked against an independent reference, by a test that anyone can
run again. **Limited** - works within stated limits, or checked only in part. **Unsupported** -
not in this build. **Pending** - needs a machine, a right or a person this project does not have yet.

## 1. Which program an entry point starts (P-K)

Every way in must start the same build, and say which:

| Where the build is shown | How |
|---|---|
| Without a window | `python -m structstudio.app --version` prints `Structural Studio <version> build <hash> [tag] - <folder>` |
| Help > About | version, build, the folder the program runs from |
| The program's log | the same line at every start (`structstudio.log`) |
| Exported results (JSON), tables (CSV / Excel), the rebar table | key `provenance` / sheet `About` / `<file>.meta.json`: version, build, model hash |

The build is the first 12 hex digits of a SHA-256 over the names and contents of the program's
`.py` files (line ends ignored). Two installations that show the same build run the same code.

State of the installation on the development PC (read 2026-12-12, not changed by this work):

| File in `G:\Structural Analysis Program` | Starts |
|---|---|
| `Start Structural Studio.cmd` | `studio\scripts\Start-StructuralStudio.ps1` - this program (`studio`) |
| Start-menu entries made by `launchers\Install-StartMenu-Shortcuts.cmd` | `launchers\structstudio_launch.pyw` - this program, or a candidate folder |
| `Launch Structural Studio.cmd` | `scripts\Start-Studio.ps1` - the earlier desktop program under `source\StructuralStudio`, **another program** |

Open (owner's decision, **Pending**): which of these a distribution keeps. Two files with nearly
the same name start two different programs. Nothing was renamed or removed: the earlier program
and its files are the owner's.

To check on the installed machine (**Pending** - cannot be run from the development session):

- [ ] each entry point (the `.cmd`, the Start-menu entry, a desktop icon) shows the same build in Help > About
- [ ] a `.ssj.json` file dropped on the `.cmd` opens; one with a Thai name and spaces in its folder opens
- [ ] double-click on a `.ssj.json` file (file association, if the distribution sets one) opens it in the same build
- [ ] work saved by an earlier version opens (the project tests cover the file format: `tests/unit/test_fix60_round2.py`, schema cases)

Tested here: the file with a Thai name through the same call the entry point makes
(`tests/unit/test_fix60_round5_window.py::test_pk_a_file_with_a_thai_name_and_spaces_opens_from_the_entry_argument`),
`--version` and About (`test_pk_*`).

## 2. Installing on a machine without the development environment (P-L) - Pending

Not done and not testable from the development session: there is no installer in the repository
(the program is started from its source folder with the project's Python) and no clean Windows
machine. To be done on one:

- [ ] a standard user account, no `G:` drive, no Python installed before, a path with Thai letters and spaces
- [ ] the runtime does not point at the developer's machine (search the installed tree for `G:\` and user names)
- [ ] the program starts with the network off after installation
- [ ] References > Place Drawing reads `runtime/control-1page.pdf` as 1 page
- [ ] with `pypdf` missing the program says so (the message names the package; DXF needs nothing) and a repair restores it
- [ ] the main solver and the fallback both run (`scipy` alone; `pypardiso` is optional)
- [ ] installing over an earlier version and uninstalling leave the customer's project files in place

What the program already does for this: a missing `pypdf` is reported with its name
(`structstudio/io/pdf_read.py`); the optional solver is optional in `pyproject.toml`.

## 3. Features: ready, by context, planned (P-M)

`docs/FEATURE-STATUS.md` (written by `scripts/feature_status.py` from the menus themselves) and
Help > Feature Status in the program. Planned commands say "(planned)" in their menu text. A class
"experimental" exists in the list as a heading only: no command has been put in it - **Pending**,
the publisher decides.

## 4. Acceptance per build (P-O)

Run from one build, on the machine named in the record:

```
python -m pytest -q tests/unit tests/verification tests/xcheck
python -m structstudio.app --version
```

Record with each run: the build line, the operating system, Python and library versions
(`docs/THIRD-PARTY.md`, `scripts/list_licenses.py`), the solver used, the counts passed / skipped /
failed and the names of the skipped tests.

| Area | Status | Evidence | Limits |
|---|---|---|---|
| Linear static, modal, response spectrum, combinations: frames and walls of the CSI verification examples | Verified | `tests/verification` (155 tests): item by item against results exported from the reference program with the same assumptions; differences in `docs/CONVENTIONS.md` | examples 3, 10-14 in part (see that table) |
| Cross-check of the engine against an open-source solver | Verified | `tests/xcheck` (15 tests) | small models; not a claim that one solver is better than the other |
| Equilibrium of every case (applied = reactions, three directions and three moments) | Verified | Analyze > Equilibrium Check, `tests/unit/test_fix60_round2.py` | statics only |
| Mesh and results independent of the place of the model (survey coordinates) | Verified | `tests/unit/test_fix60_round5.py::test_ph_*`: 72 cases | mesh-size convergence is not a part of this check |
| Rebar detailing geometry (bars inside the concrete, laps, mechanical splices) | Limited | `tests/unit/test_fix60_round5.py` (CD01, CD02, RD02-RD04), earlier rounds | detailing checks of ACI 318-19 named in the program; no strength design, no bar schedule for fabrication |
| Imports of text and table model files | Limited | `tests/unit/test_fix60_round3.py` | what a file holds and the program does not take is listed and blocks the analysis until accepted |
| Nonlinear static, time history, IDA functions | Limited | `tests/unit/test_fix60_round4.py`, `tests/xcheck` | API only for record reading; no screen for it |
| Windows behaviour: file locking on a shared folder, crash recovery, display scaling on real monitors | Pending | - | tested on Linux and virtual screens only |
| Steel, cold-formed, wind and seismic load generation by code | Unsupported | `docs/FEATURE-STATUS.md` ("not used yet") | - |
| The 226 planned commands | Unsupported | `docs/FEATURE-STATUS.md` | - |

Independent review - **Pending**: no engineer outside the project has reviewed the method, the
verification set or the results. Until one has, and has signed for what was reviewed, no statement
of fitness for design is made.

Rights - **Pending** review by the publisher:

- libraries: `docs/THIRD-PARTY.md` lists what the packages themselves declare; the licence texts of the shipped versions must be read (PySide6 in particular: LGPL / GPL / commercial)
- section and bar catalogs (`structstudio/catalog/data`): the source and the right to redistribute each table are not recorded in the repository
- standards: the program names clauses of standards; it ships no text of a standard. Values taken from a standard must be traceable to the page read
- reference results exported from a commercial program are used for tests; whether they may be redistributed with the product is not established
