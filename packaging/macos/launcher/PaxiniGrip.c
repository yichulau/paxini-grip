/*
 * Paxini Grip.app native launcher (Contents/MacOS/PaxiniGrip).
 *
 * A tiny Mach-O stub so the app's main executable can be signed with the
 * hardened runtime and notarised. It resolves its own bundle location, builds
 * an isolated environment, enforces Collection-Only Pilot locks unconditionally
 * (PAXINI_PILOT_COLLECTION_ONLY=1, PAXINI_DISABLE_ONLINE_LEARNING=1,
 * PAXINI_ALLOW_AUTO_PROMOTE=0), and exec()s the bundled relocatable CPython
 * runtime:
 *
 *   Contents/Resources/runtime/bin/python3.12 -I -B \
 *       Contents/Resources/launcher/paxini_app_launcher.py [args...]
 *
 * No Git checkout, no system/Homebrew/Conda/pyenv Python, no user site-packages.
 * Never touches Gatekeeper or quarantine attributes.
 */
#include <errno.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void die(const char *msg) {
    fprintf(stderr, "[Paxini Grip] FATAL: %s (errno=%d)\n", msg, errno);
    exit(70);
}

int main(int argc, char *argv[]) {
    char raw[PATH_MAX];
    uint32_t size = sizeof(raw);
    if (_NSGetExecutablePath(raw, &size) != 0) die("executable path too long");

    char exe[PATH_MAX];
    if (realpath(raw, exe) == NULL) die("cannot resolve executable path");

    /* exe = .../Paxini Grip.app/Contents/MacOS/PaxiniGrip */
    char macos_dir[PATH_MAX], contents[PATH_MAX];
    strlcpy(macos_dir, dirname(exe), sizeof(macos_dir));
    strlcpy(contents, dirname(macos_dir), sizeof(contents));

    char python[PATH_MAX], script[PATH_MAX], runtime_bin[PATH_MAX], path_env[PATH_MAX * 2];
    snprintf(python, sizeof(python), "%s/Resources/runtime/bin/python3.12", contents);
    snprintf(script, sizeof(script), "%s/Resources/launcher/paxini_app_launcher.py", contents);
    snprintf(runtime_bin, sizeof(runtime_bin), "%s/Resources/runtime/bin", contents);
    snprintf(path_env, sizeof(path_env), "%s:/usr/bin:/bin:/usr/sbin:/sbin", runtime_bin);

    if (access(python, X_OK) != 0) die("bundled Python runtime missing (Contents/Resources/runtime)");
    if (access(script, R_OK) != 0) die("bundled launcher script missing (Contents/Resources/launcher)");

    /* Isolated runtime environment: nothing from the host Python world leaks in. */
    const char *scrub[] = {"PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONEXECUTABLE",
                           "PYTHONUSERBASE", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
                           "CONDA_PYTHON_EXE", "CONDA_SHLVL", "CONDA_EXE", "PYENV", "PYENV_ROOT",
                           "PYENV_VERSION", "PIP_PREFIX", "PIP_TARGET", "__PYVENV_LAUNCHER__",
                           "PAXINI_REPO_ROOT", NULL};
    for (int i = 0; scrub[i]; ++i) unsetenv(scrub[i]);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
    setenv("PYTHONUTF8", "1", 1);
    setenv("PATH", path_env, 1);
    setenv("PAXINI_APP_CONTENTS", contents, 1);
    /* Enforce Collection-Only Pilot locks unconditionally before Python starts. */
    setenv("PAXINI_PILOT_COLLECTION_ONLY", "1", 1);
    setenv("PAXINI_DISABLE_ONLINE_LEARNING", "1", 1);
    setenv("PAXINI_ALLOW_AUTO_PROMOTE", "0", 1);

    char **args = calloc((size_t)argc + 4, sizeof(char *));
    if (!args) die("out of memory");
    int n = 0;
    args[n++] = python;
    args[n++] = "-I"; /* isolated: ignore PYTHON* env, user site, script dir */
    args[n++] = "-B"; /* never write .pyc into the (signed) bundle */
    args[n++] = script;
    for (int i = 1; i < argc; ++i) args[n++] = argv[i];
    args[n] = NULL;

    execv(python, args);
    die("execv of bundled Python failed");
    return 70;
}
