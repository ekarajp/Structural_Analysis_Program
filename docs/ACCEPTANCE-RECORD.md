# Acceptance record

Written by `scripts/acceptance_record.py`. It records what was run on the machine named below; it is not a certificate and makes no statement of fitness for design.

## Build and machine

- Build: Structural Studio 0.1.0, build `d17f6676a45f`
- Recorded: 2026-12-14T03:27:50+07:00
- System: Windows 10 (AMD64)
- Python: 3.12.10
- Solver: Intel MKL PARDISO (sparse Cholesky, 1 threads)

## Installation check (`python -m structstudio.app --check`)

```
OK     Python: 3.12.10 (G:\Structural Analysis Program\tools\python\Scripts\python.exe)
OK     numpy: 2.5.5
OK     scipy: 1.18.1
OK     PySide6: 6.12.0
OK     vtk: 9.7.2
OK     openpyxl: 3.1.5
OK     pypdf: 6.21.4
OK     pypardiso: 0.4.7
note   pyodbc: not installed (ModuleNotFoundError): Access databases; other files need nothing
OK     Program: Structural Studio 0.1.0, build d17f6676a45f - G:\Structural Analysis Program\QA-Reports\Codex-Followup-20261214\repo\structstudio
OK     Program files: whole
OK     Program folder: all of the program is read from its own folder
note   Kind of copy: a source folder under version control (a development copy)
OK     Recovery folder: can be written: G:\Structural Analysis Program\QA-Reports\Codex-Followup-20261214\acceptance\runtime\record\LOCALAPPDATA\StructuralStudio\recovery
OK     Temporary folder: can be written: G:\Structural Analysis Program\QA-Reports\Codex-Followup-20261214\acceptance\runtime\record\TEMP
OK     Solver (default): Intel MKL PARDISO (sparse Cholesky, 1 threads): cantilever within 3.3e-16 of PL/EA and PL^3/3EI
OK     Solver (fallback, SciPy): SciPy SuperLU (single thread): cantilever within 0.0e+00 of PL/EA and PL^3/3EI
OK     PDF sheets: control sheet read: 1 page, 4 lines, 155.222 mm
Nothing failed on this machine
This checks this machine; it is not the test of a clean installation.
```

## Tests

From `result.xml`: 3353 passed, 0 failed, 348 skipped (3701 in all, 25.9 min of test time).

| Folder | Passed | Failed | Skipped |
|---|---|---|---|
| `tests/unit` | 3183 | 0 | 348 |
| `tests/verification` | 155 | 0 | 0 |
| `tests/xcheck` | 15 | 0 | 0 |

Verification and cross-check sets, by file:

| File | What it compares | Result |
|---|---|---|
| `tests/verification/test_csi_examples.py` | Acceptance tests against the CSI ETABS verification manual. | 6 passed, 0 failed, 0 skipped |
| `tests/verification/test_csi_tables_examples.py` | Real CSI files converted by the installed programs (scripts/Export-CsiSamples.cmd): | 102 passed, 0 failed, 0 skipped |
| `tests/verification/test_etabs_e2k_examples.py` | CSI ETABS verification suite (Analysis Examples 2, 5, 6, 7, 8, 9, 15) run from the ETABS text model files exported by scripts/Export-VerificationModels.cmd. | 47 passed, 0 failed, 0 skipped |
| `tests/xcheck/test_nonlinear_xcheck.py` | Nonlinear cross-checks against OpenSees (skipped without openseespy). | 14 passed, 0 failed, 0 skipped |
| `tests/xcheck/test_opensees_xcheck.py` | Cross-check against OpenSeesPy on random structures (skipped without openseespy). | 1 passed, 0 failed, 0 skipped |

Skipped, by reason:

- 235 x runs in the child interpreter (test_gui_in_subprocess)
- 56 x desktop test: run in the child interpreter
- 14 x runs in the child interpreter (test_nav_render_in_subprocess)
- 13 x runs in the child interpreter (test_sections_in_subprocess)
- 11 x runs in the child interpreter (test_window_cases_in_subprocess)
- 7 x runs in the child interpreter (test_wizard_in_subprocess)
- 5 x needs a virtual screen (xvfb-run)
- 4 x needs a virtual screen of a given size (xvfb-run)
- 2 x no mass along the track: no mode
- 1 x a Qt application exists in this process

Failed:

- none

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
