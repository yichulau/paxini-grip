/*
 * Paxini Grip native Windows x64 launcher stub.
 *
 * Compiled twice from the same auditable C source:
 *   1. PaxiniGrip.exe    (-DPAXINI_GUI_LAUNCHER, /SUBSYSTEM:WINDOWS)
 *      Double-click Desktop / Start Menu entrypoint. Launches bundled
 *      runtime\pythonw.exe -I -B resources\launcher\paxini_app_launcher.py
 *      with CREATE_NO_WINDOW so ZERO terminal console window ever pops up.
 *   2. PaxiniGripCLI.exe (/SUBSYSTEM:CONSOLE)
 *      Console entrypoint for administrators and automated verification
 *      (--version, --dry-run, --print-effective-config, worker-status,
 *      voice-check, set-default-language, provision-worker). Launches bundled
 *      runtime\python.exe -I -B resources\launcher\paxini_app_launcher.py
 *      inheriting stdout/stderr and returning the exact child exit code.
 *
 * Security & isolation guarantees:
 *   - Scrubs host Python environment variables (PYTHONPATH, PYTHONHOME,
 *     VIRTUAL_ENV, CONDA_*, PYENV_*, PIP_*, PAXINI_REPO_ROOT).
 *   - Enforces isolated Python flags (-I -B), PYTHONNOUSERSITE=1,
 *     PYTHONDONTWRITEBYTECODE=1, PYTHONUTF8=1.
 *   - Enforces Collection-Only Pilot locks unconditionally:
 *     PAXINI_PILOT_COLLECTION_ONLY=1, PAXINI_DISABLE_ONLINE_LEARNING=1,
 *     PAXINI_ALLOW_AUTO_PROMOTE=0.
 *   - Zero external dependencies beyond Win32 kernel32/user32/shell32.
 */

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <shellapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

#define MAX_CMD_LEN 32768
#define MAX_PATH_BUF 4096

static void report_fatal(const wchar_t *msg) {
#ifdef PAXINI_GUI_LAUNCHER
    MessageBoxW(NULL, msg, L"Paxini Grip", MB_OK | MB_ICONERROR);
#else
    fwprintf(stderr, L"[Paxini Grip] FATAL: %ls\n", msg);
#endif
}

static int file_exists(const wchar_t *path) {
    DWORD attrs = GetFileAttributesW(path);
    return (attrs != INVALID_FILE_ATTRIBUTES) && ((attrs & FILE_ATTRIBUTE_DIRECTORY) == 0);
}

static int append_str(wchar_t *dst, size_t cap, size_t *pos, const wchar_t *src) {
    while (*src) {
        if (*pos + 1 >= cap) return 0;
        dst[(*pos)++] = *src++;
    }
    dst[*pos] = L'\0';
    return 1;
}

/* Quote a single argv token following Microsoft CommandLineToArgvW escaping rules. */
static int append_quoted_arg(wchar_t *dst, size_t cap, size_t *pos, const wchar_t *arg) {
    int needs_quotes = (*arg == L'\0');
    for (const wchar_t *p = arg; *p; ++p) {
        if (*p == L' ' || *p == L'\t' || *p == L'"') {
            needs_quotes = 1;
            break;
        }
    }
    if (!needs_quotes) {
        return append_str(dst, cap, pos, arg);
    }
    if (!append_str(dst, cap, pos, L"\"")) return 0;
    size_t backslashes = 0;
    for (const wchar_t *p = arg; *p; ++p) {
        if (*p == L'\\') {
            backslashes++;
        } else if (*p == L'"') {
            for (size_t i = 0; i < backslashes * 2 + 1; ++i) {
                if (!append_str(dst, cap, pos, L"\\")) return 0;
            }
            if (!append_str(dst, cap, pos, L"\"")) return 0;
            backslashes = 0;
        } else {
            for (size_t i = 0; i < backslashes; ++i) {
                if (!append_str(dst, cap, pos, L"\\")) return 0;
            }
            backslashes = 0;
            if (*pos + 1 >= cap) return 0;
            dst[(*pos)++] = *p;
            dst[*pos] = L'\0';
        }
    }
    for (size_t i = 0; i < backslashes * 2; ++i) {
        if (!append_str(dst, cap, pos, L"\\")) return 0;
    }
    return append_str(dst, cap, pos, L"\"");
}

static int launch_bundled_python(int argc, wchar_t **argv) {
    wchar_t exe_path[MAX_PATH_BUF];
    DWORD len = GetModuleFileNameW(NULL, exe_path, MAX_PATH_BUF);
    if (len == 0 || len >= MAX_PATH_BUF) {
        report_fatal(L"Could not resolve Paxini Grip installation directory.");
        return 70;
    }

    /* Strip executable filename to obtain <install_dir>. */
    wchar_t *last_sep = wcsrchr(exe_path, L'\\');
    if (!last_sep) {
        report_fatal(L"Unexpected executable path layout.");
        return 70;
    }
    *last_sep = L'\0';

    wchar_t python_exe[MAX_PATH_BUF];
    wchar_t script_path[MAX_PATH_BUF];
    wchar_t runtime_dir[MAX_PATH_BUF];
    wchar_t scripts_dir[MAX_PATH_BUF];
    wchar_t rerun_cli_dir[MAX_PATH_BUF];

#ifdef PAXINI_GUI_LAUNCHER
    swprintf(python_exe, MAX_PATH_BUF, L"%ls\\runtime\\pythonw.exe", exe_path);
#else
    swprintf(python_exe, MAX_PATH_BUF, L"%ls\\runtime\\python.exe", exe_path);
#endif
    swprintf(script_path, MAX_PATH_BUF, L"%ls\\resources\\launcher\\paxini_app_launcher.py", exe_path);
    swprintf(runtime_dir, MAX_PATH_BUF, L"%ls\\runtime", exe_path);
    swprintf(scripts_dir, MAX_PATH_BUF, L"%ls\\runtime\\Scripts", exe_path);
    swprintf(rerun_cli_dir, MAX_PATH_BUF, L"%ls\\runtime\\Lib\\site-packages\\rerun_cli", exe_path);

    if (!file_exists(python_exe)) {
        report_fatal(L"Bundled Python runtime is missing (runtime\\python[w].exe). Please reinstall Paxini Grip.");
        return 70;
    }
    if (!file_exists(script_path)) {
        report_fatal(L"Bundled launcher script is missing (resources\\launcher\\paxini_app_launcher.py). Please reinstall Paxini Grip.");
        return 70;
    }

    /* Scrub host Python / Conda / venv / repo variables so nothing leaks into the runtime. */
    const wchar_t *scrub[] = {
        L"PYTHONHOME",
        L"PYTHONPATH",
        L"PYTHONSTARTUP",
        L"PYTHONEXECUTABLE",
        L"PYTHONUSERBASE",
        L"VIRTUAL_ENV",
        L"CONDA_PREFIX",
        L"CONDA_DEFAULT_ENV",
        L"CONDA_PYTHON_EXE",
        L"CONDA_SHLVL",
        L"CONDA_EXE",
        L"PYENV",
        L"PYENV_ROOT",
        L"PYENV_VERSION",
        L"PIP_PREFIX",
        L"PIP_TARGET",
        L"__PYVENV_LAUNCHER__",
        L"PAXINI_REPO_ROOT",
        NULL
    };
    for (int i = 0; scrub[i] != NULL; ++i) {
        SetEnvironmentVariableW(scrub[i], NULL);
    }

    /* Enforce isolated Python and Collection-Only Pilot defaults unconditionally. */
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
    SetEnvironmentVariableW(L"PYTHONDONTWRITEBYTECODE", L"1");
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    SetEnvironmentVariableW(L"PAXINI_APP_ROOT", exe_path);
    SetEnvironmentVariableW(L"PAXINI_PILOT_COLLECTION_ONLY", L"1");
    SetEnvironmentVariableW(L"PAXINI_DISABLE_ONLINE_LEARNING", L"1");
    SetEnvironmentVariableW(L"PAXINI_ALLOW_AUTO_PROMOTE", L"0");
#ifdef PAXINI_GUI_LAUNCHER
    SetEnvironmentVariableW(L"PAXINI_LAUNCHER_SUBSYSTEM", L"gui");
#else
    SetEnvironmentVariableW(L"PAXINI_LAUNCHER_SUBSYSTEM", L"cli");
#endif

    /* Build clean PATH: bundled runtime + Scripts + rerun_cli + essential Windows System32/PowerShell. */
    wchar_t sysroot[MAX_PATH_BUF];
    DWORD sr_len = GetEnvironmentVariableW(L"SystemRoot", sysroot, MAX_PATH_BUF);
    if (sr_len == 0 || sr_len >= MAX_PATH_BUF) {
        swprintf(sysroot, MAX_PATH_BUF, L"%ls", L"C:\\Windows");
    }
    wchar_t *path_env = (wchar_t *)calloc(MAX_CMD_LEN, sizeof(wchar_t));
    if (!path_env) {
        report_fatal(L"Out of memory constructing PATH environment.");
        return 70;
    }
    swprintf(
        path_env,
        MAX_CMD_LEN,
        L"%ls;%ls;%ls;%ls\\System32;%ls;%ls\\System32\\Wbem;%ls\\System32\\WindowsPowerShell\\v1.0",
        runtime_dir,
        scripts_dir,
        rerun_cli_dir,
        sysroot,
        sysroot,
        sysroot,
        sysroot
    );
    SetEnvironmentVariableW(L"PATH", path_env);
    free(path_env);

    /* Construct command line: "<python_exe>" -I -B "<script_path>" [args...] */
    wchar_t *cmdline = (wchar_t *)calloc(MAX_CMD_LEN, sizeof(wchar_t));
    if (!cmdline) {
        report_fatal(L"Out of memory constructing launcher command line.");
        return 70;
    }
    size_t pos = 0;
    int ok = 1;
    ok = ok && append_quoted_arg(cmdline, MAX_CMD_LEN, &pos, python_exe);
    ok = ok && append_str(cmdline, MAX_CMD_LEN, &pos, L" -I -B ");
    ok = ok && append_quoted_arg(cmdline, MAX_CMD_LEN, &pos, script_path);
    for (int i = 1; i < argc; ++i) {
        ok = ok && append_str(cmdline, MAX_CMD_LEN, &pos, L" ");
        ok = ok && append_quoted_arg(cmdline, MAX_CMD_LEN, &pos, argv[i]);
    }
    if (!ok) {
        free(cmdline);
        report_fatal(L"Command line exceeds maximum supported length.");
        return 70;
    }

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);

    DWORD creation_flags = 0;
    BOOL inherit_handles = TRUE;
#ifdef PAXINI_GUI_LAUNCHER
    creation_flags = CREATE_NO_WINDOW;
    inherit_handles = FALSE;
#endif

    BOOL created = CreateProcessW(
        python_exe,
        cmdline,
        NULL,
        NULL,
        inherit_handles,
        creation_flags,
        NULL,
        NULL,
        &si,
        &pi
    );
    free(cmdline);

    if (!created) {
        report_fatal(L"Failed to start bundled Python runtime for Paxini Grip.");
        return 70;
    }

#ifdef PAXINI_GUI_LAUNCHER
    /* GUI launcher: let pythonw.exe run independently with zero console window. */
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
#else
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 0;
    if (!GetExitCodeProcess(pi.hProcess, &exit_code)) {
        exit_code = 1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int)exit_code;
#endif
}

#ifdef PAXINI_GUI_LAUNCHER
int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE hPrev, LPWSTR lpCmdLine, int nCmdShow) {
    (void)hInst;
    (void)hPrev;
    (void)lpCmdLine;
    (void)nCmdShow;
    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) {
        return launch_bundled_python(0, NULL);
    }
    int rc = launch_bundled_python(argc, argv);
    LocalFree(argv);
    return rc;
}
#else
int wmain(int argc, wchar_t **argv) {
    return launch_bundled_python(argc, argv);
}
#endif
