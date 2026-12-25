# Acceptance record

Written by `scripts/acceptance_record.py`. It records what was run on the machine named below; it is not a certificate and makes no statement of fitness for design.

## Build and machine

- Build: Structural Studio 0.1.0, build `14f79d1931b7`
- Recorded: 2026-12-26T02:06:17+07:00
- System: Linux 6.18.44-fc-v5705 (x86_64)
- Python: 3.13.18
- Solver: SciPy SuperLU (single thread)

## Installation check (`python -m structstudio.app --check`)

```
OK     Python: 3.13.18 (/usr/local/bin/python)
OK     numpy: 2.5.3
OK     scipy: 1.18.1
OK     PySide6: 6.12.1
OK     vtk: 9.7.2
OK     openpyxl: 3.1.5
OK     pypdf: 6.17.0
note   pypardiso: not installed (ModuleNotFoundError): the faster solver; without it the SciPy solver is used
note   pyodbc: not installed (ModuleNotFoundError): Access databases; other files need nothing
OK     Program: Structural Studio 0.1.0, build 14f79d1931b7 - /home/claude/studio/structstudio
OK     Program files: whole
OK     Program folder: all of the program is read from its own folder
note   Kind of copy: a source folder under version control (a development copy)
OK     Recovery folder: can be written: /root/.structstudio/recovery
OK     Temporary folder: can be written: /tmp
OK     Solver (default): SciPy SuperLU (single thread): cantilever within 0.0e+00 of PL/EA and PL^3/3EI
OK     Solver (fallback, SciPy): SciPy SuperLU (single thread): cantilever within 0.0e+00 of PL/EA and PL^3/3EI
OK     PDF sheets: control sheet read: 1 page, 4 lines, 155.222 mm
Nothing failed on this machine
This checks this machine; it is not the test of a clean installation.
```

## Tests

From `full127.xml`: 6303 passed, 1 failed, 581 skipped (6885 in all, 77.2 min of test time).

| Folder | Passed | Failed | Skipped |
|---|---|---|---|
| `(a file not collected)` | 0 | 0 | 1 |
| `tests/unit` | 6136 | 1 | 575 |
| `tests/verification` | 152 | 0 | 5 |
| `tests/xcheck` | 15 | 0 | 0 |

Verification and cross-check sets, by file:

| File | What it compares | Result |
|---|---|---|
| `tests/verification/test_csi_examples.py` | Acceptance tests against the CSI ETABS verification manual. | 6 passed, 0 failed, 0 skipped |
| `tests/verification/test_csi_tables_examples.py` | Real CSI files converted by the installed programs (scripts/Export-CsiSamples.cmd): | 102 passed, 0 failed, 0 skipped |
| `tests/verification/test_drop_location_20261225.py` | (25 Dec 2026, Codex P3-01 / A3) The peak of a frame whose hinges lose strength does not hang on the number of steps by more than the share of the drop (analysis.DROP_NEAR) a hinge may be past it when it is told. | 2 passed, 0 failed, 0 skipped |
| `tests/verification/test_etabs_e2k_examples.py` | CSI ETABS verification suite (Analysis Examples 2, 5, 6, 7, 8, 9, 15) run from the ETABS text model files exported by scripts/Export-VerificationModels.cmd. | 42 passed, 0 failed, 5 skipped |
| `tests/xcheck/test_nonlinear_xcheck.py` | Nonlinear cross-checks against OpenSees (skipped without openseespy). | 14 passed, 0 failed, 0 skipped |
| `tests/xcheck/test_opensees_xcheck.py` | Cross-check against OpenSeesPy on random structures (skipped without openseespy). | 1 passed, 0 failed, 0 skipped |

Skipped, by reason:

- 452 x runs in the child interpreter (test_gui_in_subprocess)
- 56 x desktop test: run in the child interpreter
- 14 x runs in the child interpreter (test_nav_render_in_subprocess)
- 13 x runs in the child interpreter (test_sections_in_subprocess)
- 11 x runs in the child interpreter (test_window_cases_in_subprocess)
- 11 x runs in the child interpreter (test_on_a_working_area)
- 7 x runs in the child interpreter (test_wizard_in_subprocess)
- 4 x could not import 'pypardiso': No module named 'pypardiso'
- 2 x no mass along the track: no mode
- 2 x runs in the child interpreter (test_two_monitors)
- 1 x collection skipped
- 1 x MKL PARDISO not available
- 1 x a Qt application exists in this process
- 1 x could not import 'ezdxf': No module named 'ezdxf'
- 1 x reference file not in this copy: Example15d2.base_reactions.csv (export: scripts/Export-VerificationResults.cmd)
- 1 x reference file not in this copy: Example15e1.base_reactions.csv (export: scripts/Export-VerificationResults.cmd)
- 1 x reference file not in this copy: Example15e2.base_reactions.csv (export: scripts/Export-VerificationResults.cmd)
- 1 x reference file not in this copy: Example15f1.base_reactions.csv (export: scripts/Export-VerificationResults.cmd)
- 1 x reference file not in this copy: Example15f2.base_reactions.csv (export: scripts/Export-VerificationResults.cmd)

Failed:

- `tests.unit.test_nav_render::test_nav_render_in_subprocess`

## What the build does and does not do

`docs/FEATURE-STATUS.md` (from the program's own menus): available, by context and planned commands.
Experimental parts (1): Keyword text files of versions 6-7 (.s2k) - read by the beta reader: every model it gives carries the warning "imported with the beta reader - please check the model".

## Open - to be filled in by a person

| Item | Status |
|---|---|
| Review by an engineer outside the project (method, verification set, results) | **Pending** - not done; name, date and what was reviewed: ______ |
| Installation on a clean machine (standard user, no development tools) | **Pending** - this record is of the machine above only |
| Rights: libraries (`docs/THIRD-PARTY.md`), section and bar catalogs, reference results of other programs, standards | **Pending** - not reviewed |
| Statement of fitness for design | not made by this record; the engineer of record checks and signs |
