# Windows launch and maintenance checks (P-K / P-L)

Use `scripts/windows_launcher.py` with a trusted, complete application folder and an already provisioned Python environment. It does not download packages, install a release, register an extension, change default apps or place anything on the desktop automatically. Only `--open` starts the GUI. Existing entry points stay unchanged.

## Identify and check the copy

Run from the selected application's root in PowerShell. Substitute the path of the reviewed Python if it is elsewhere. Verify the files against the release manifest first. Use the same interpreter for every command.

```powershell
$studio = (Get-Location).Path
$python = (Resolve-Path -LiteralPath '..\tools\python\Scripts\python.exe').Path
$entry = Join-Path $studio 'scripts\windows_launcher.py'
$common = @('-I', '-B', '-X', 'utf8', $entry, '--studio', $studio, '--python', $python)
Get-FileHash -Algorithm SHA256 -LiteralPath $entry
$plan = & $python @common --plan
if ($LASTEXITCODE -ne 0) { throw 'Cannot identify the installation' }
$record = ($plan -join "`n") | ConvertFrom-Json
$record.launcher
$build = $record.application.build
& $python @common --check --expected-build $build
if ($LASTEXITCODE -ne 0) { throw 'Repair and recheck before launching' }
```

Compare the printed build, target, source, working directory, icon and arguments with the approved release. Keep the JSON with the deployment log. The application build identifies Python source in `structstudio`. Hash the launcher, bundled resources, installer and dependency manifest separately. A matching build alone cannot prove file integrity.

If omitted, `--studio` defaults to the folder containing `scripts`. Without `--python`, the first executable found relative to the parent of that folder wins, in order of `runtime/python/python.exe`, `tools/python/Scripts/python.exe` and finally the running interpreter. Use this discovery only under a trusted installation root. Recreate the runtime and links after a move. A virtual environment can depend on its original base interpreter.

- The default action is `--check`. It imports the selected copy in isolated Python, checks dependencies and program files, tests writing recovery and temporary files, runs the solver checks and reads a built-in PDF of a rectangle. If `../runtime/control-1page.pdf` exists it is checked for a single page. Supply `--control-pdf <file>` to require a specific one-page PDF instead. Record missing optional capabilities such as Access support separately.
- Exit 0 indicates success for the chosen operation. Exit 1 indicates a failed self-check. Path, build, usage and link errors normally return 2. Treat any nonzero exit or missing results as a failure. Review every row and confirm the intended solver actually ran. `--open` returns the GUI process result.
- `--plan` skips self-checks. An optional model after `--` must be an existing `.ssj.json` or `.e2k`. This validates the path and extension only. Check model contents in the application on a copy.

## Stage a shortcut for inspection

Use a new filename in an existing private staging directory. To give the shortcut a reviewed icon, add `--icon <file.ico>`. Otherwise it uses the interpreter icon.

```powershell
& $python @common --shortcut '.\review\Structural Studio.lnk' --expected-build $build
if ($LASTEXITCODE -ne 0) { throw 'Shortcut not verified' }
```

The action requires successful checks and writes a new link only. It reloads the link using the [Windows Unicode shell interface](https://learn.microsoft.com/en-us/windows/win32/api/shobjidl_core/nn-shobjidl_core-ishelllinkw), verifies its fields, then compares the bytes after placement and reports SHA-256. An existing file is refused. The arguments pin the chosen paths and build. Recheck and stage a new link after an upgrade. Normally omit the model so the start page is available.

The `launcher.open_with` output is a proposed argument string for a separately reviewed **Open with** handler. Keep the quoted `"%1"` as one filename argument after `--`. Never pipe it into a command shell. Do not claim all `.json` files, overwrite a user's current default, or associate `.e2k` without opt-in. Use the application file picker where compound extensions cannot be handled safely.

## Acceptance on a separate Windows machine

1. **First launch and offline use.** Prepare a clean standard-user account with networking disabled. Use an approved signed bundle or a reviewed local wheel set with pinned versions, hashes and required native libraries. Run checks from a path containing Thai text and spaces. Confirm both required solvers, control PDF, writable recovery and temporary directories. Confirm no dependency download. Test with restricted write access to the application folder.
2. **Smoke test.** Start the staged link and compare Help > About and the log to the recorded build. Open copies with Thai filenames and spaces through the application and any approved Open with handler. Compare title, contents and units, analyze a known model, review results, generate an export, save under a new name and reopen it. Verify the original hash. Record paths, screenshots and failures.
3. **Repair.** Close all sessions. Preserve projects, references, settings, logs and recovery data. Compare against the manifest. Restore reviewed files or provision another private runtime in a new directory. Recheck the solvers, PDF and UI before switching links. Leave unrelated Python environments untouched.
4. **Upgrade and rollback.** Keep the previous installation, hashes and launch information. Stage the new version side by side. Repeat checks and the smoke test on copies before changing approved links. If a check fails, keep the previous entry point and recover from the preserved copies. Avoid saving over files required by older versions.
5. **Uninstall.** Close the application. Inventory the exact files and shortcuts owned by this installation. Use its reviewed uninstaller and verify removal of only those items. Preserve user data and shared dependencies. Restore prior handlers only when ownership and previous settings are confirmed.

A developer-machine check and a staged link do not establish clean-machine, installer, offline, desktop, association or upgrade acceptance. Record untested cases explicitly in the release checklist.
