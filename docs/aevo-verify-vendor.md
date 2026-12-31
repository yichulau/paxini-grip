# Vendored `aevo-verify` Provenance & Windows Symlink Patch

## Upstream Source
- **Repository**: `ribbon-finance/aevo-engineering`
- **Commit**: `32dd2a4c18fc3c5c7ef99d227f64456e263754f9` (`main`)
- **Upstream `scripts/aevo_verify_core.py` SHA-256**: `34700ee50ebae36385c7f1d9e043bd1fc0d4a3921a2c0856e057d84faab99610`
- **Upstream `scripts/validate_artifacts.py` SHA-256**: `65681892faa84c5820888210af66ef4cbe4872f9313f86906ff2320d3cb107b4` (vendored unmodified)

## Vendored Patched SHA-256 (Pinned in `scripts/verify_paxini_gates.py`)
- **`scripts/aevo-verify` SHA-256**: `3cf0a8ddea9d3acb578cf5ab75dd17a094132f78c7c466afb473ddde91f3c758`
- **`scripts/aevo_verify_core.py` SHA-256**: `3cf0a8ddea9d3acb578cf5ab75dd17a094132f78c7c466afb473ddde91f3c758` (byte-identical to `scripts/aevo-verify`)
- **`scripts/validate_artifacts.py` SHA-256**: `65681892faa84c5820888210af66ef4cbe4872f9313f86906ff2320d3cb107b4` (byte-identical to upstream)

## Why This 1-Line Patch Exists
`yichulau/paxini-grip` runs its `Aevo Verification` workflow on `windows-latest` so G3 (`feature_acceptance`) builds and clean-environment-verifies the real Windows x64 standalone `.exe` installer.

When Git for Windows checks out the git symlink `.claude/skills` (mode `120000`, git blob `../.agents/skills`) with `core.symlinks = true`, it creates a real NTFS directory symlink whose target string uses Windows backslashes (`..\.agents\skills`). Python's `os.readlink(Path(".claude/skills"))` on Windows therefore returns `'..\\.agents\\skills'` (while `Path(".claude/skills").exists()` is `True`).

Upstream `aevo_verify_core.py:820` compared `os.readlink(claude_skills) != "../.agents/skills"` without normalizing path separators, causing G0 to fail on `windows-latest` with `.claude/skills symlink target invalid: ..\.agents\skills`. Normalizing `\` to `/` preserves every invariant: `.claude/skills` must still be a real symlink, its normalized target must be exactly `../.agents/skills` (rejecting wrong targets, absolute paths, and regular directories), and the target must exist.

## Exact Diff Against Upstream (`32dd2a4c18fc3c5c7ef99d227f64456e263754f9`)
```diff
--- a/scripts/aevo_verify_core.py
+++ b/scripts/aevo_verify_core.py
@@ -817,7 +817,7 @@ def check_symlinks(repo_dir: Path) -> List[str]:
             issues.append("Forbidden .agents/skills.json detected; use flat .agents/skills/aevo-*")
         if not claude_skills.is_symlink():
             issues.append(".claude/skills must be a git symlink pointing to ../.agents/skills")
-        elif os.readlink(claude_skills) != "../.agents/skills" or not claude_skills.exists():
+        elif os.readlink(claude_skills).replace("\\", "/") != "../.agents/skills" or not claude_skills.exists():
             issues.append(f".claude/skills symlink target invalid: {os.readlink(claude_skills)}")
 
     return issues
```
