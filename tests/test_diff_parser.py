"""Unit tests for diff_parser and config ignore pattern filtering."""

from __future__ import annotations

from pathlib import Path

from git_guard.config import DEFAULT_IGNORE_PATTERNS, load_config
from git_guard.diff_parser import filter_diffs, matches_ignore_pattern, parse_diff

SAMPLE_MULTI_FILE_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1234567..89abcdef 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,4 +1,6 @@
 def greet(name: str) -> str:
-    return "Hi " + name
+    cleaned = name.strip()
+    return f"Hello, {cleaned}!"
+
diff --git a/package-lock.json b/package-lock.json
index 1111111..2222222 100644
--- a/package-lock.json
+++ b/package-lock.json
@@ -1,2 +1,3 @@
 {
+  "lockfileVersion": 3
 }
diff --git a/dist/bundle.js b/dist/bundle.js
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/dist/bundle.js
@@ -0,0 +1,2 @@
+console.log("compiled");
+export {};
diff --git a/assets/logo.png b/assets/logo.png
new file mode 100644
index 0000000..4444444
Binary files /dev/null and b/assets/logo.png differ
"""


def test_parse_empty_diff() -> None:
    assert parse_diff("") == []
    assert parse_diff("   \n\t\n") == []


def test_parse_multi_file_diff_counts_and_statuses() -> None:
    files = parse_diff(SAMPLE_MULTI_FILE_DIFF)
    assert len(files) == 4

    app_py = files[0]
    assert app_py.path == "src/app.py"
    assert app_py.status == "modified"
    assert app_py.additions == 3
    assert app_py.deletions == 1
    assert app_py.is_binary is False

    lock_file = files[1]
    assert lock_file.path == "package-lock.json"
    assert lock_file.additions == 1
    assert lock_file.deletions == 0

    dist_file = files[2]
    assert dist_file.path == "dist/bundle.js"
    assert dist_file.status == "added"
    assert dist_file.additions == 2
    assert dist_file.deletions == 0

    binary_file = files[3]
    assert binary_file.path == "assets/logo.png"
    assert binary_file.status == "added"
    assert binary_file.is_binary is True
    assert binary_file.additions == 0
    assert binary_file.deletions == 0


def test_parse_deleted_and_renamed_files() -> None:
    raw = """\
diff --git a/old_name.py b/new_name.py
similarity index 90%
rename from old_name.py
rename to new_name.py
index 1111111..2222222 100644
--- a/old_name.py
+++ b/new_name.py
@@ -1,2 +1,2 @@
-x = 1
+x = 2
diff --git a/obsolete.py b/obsolete.py
deleted file mode 100644
index 1111111..0000000
--- a/obsolete.py
+++ /dev/null
@@ -1,2 +0,0 @@
-def dead():
-    pass
"""
    files = parse_diff(raw)
    assert len(files) == 2

    renamed = files[0]
    assert renamed.status == "renamed"
    assert renamed.old_path == "old_name.py"
    assert renamed.path == "new_name.py"
    assert renamed.additions == 1
    assert renamed.deletions == 1

    deleted = files[1]
    assert deleted.status == "deleted"
    assert deleted.path == "obsolete.py"
    assert deleted.additions == 0
    assert deleted.deletions == 2


def test_parse_git_binary_patch() -> None:
    raw = """\
diff --git a/data/archive.zip b/data/archive.zip
new file mode 100644
index 0000000..abcdef1
GIT binary patch
literal 12
TcmZQzU|<0R000000000000000
"""
    files = parse_diff(raw)
    assert len(files) == 1
    assert files[0].is_binary is True
    assert files[0].path == "data/archive.zip"


def test_filter_diffs_excludes_noise_and_binary() -> None:
    files = parse_diff(SAMPLE_MULTI_FILE_DIFF)
    result = filter_diffs(files, DEFAULT_IGNORE_PATTERNS)

    assert [f.path for f in result.included] == ["src/app.py"]
    excluded_map = {item.path: item.reason for item in result.excluded}
    assert excluded_map["assets/logo.png"] == "binary"
    assert excluded_map["package-lock.json"].startswith("ignored")
    assert excluded_map["dist/bundle.js"].startswith("ignored")


def test_matches_ignore_pattern_nested_dirs_and_custom_globs() -> None:
    assert matches_ignore_pattern("frontend/package-lock.json", "package-lock.json")
    assert matches_ignore_pattern("web/dist/chunk.js", "dist/*")
    assert matches_ignore_pattern("pkg/node_modules/lib/index.js", "node_modules/*")
    assert matches_ignore_pattern("src/git_guard/__pycache__/cli.cpython-313.pyc", "__pycache__/*")
    assert matches_ignore_pattern("static/vendor/app.min.js", "*.min.js")
    assert matches_ignore_pattern("docs/generated/api.md", "docs/generated/*")
    assert not matches_ignore_pattern("src/distribution.py", "dist/*")
    assert not matches_ignore_pattern("src/app.py", "*.min.js")


def test_load_config_merges_custom_ignore_patterns(tmp_path: Path) -> None:
    config_file = tmp_path / ".gitguard.yaml"
    config_file.write_text(
        'provider: gemini\nignore_patterns:\n  - "generated/*"\n  - "*.snap"\n',
        encoding="utf-8",
    )
    cfg = load_config(repo_root=tmp_path)
    effective = cfg.get_effective_ignore_patterns()
    assert "generated/*" in effective
    assert "*.snap" in effective
    # Built-in defaults remain active
    assert "package-lock.json" in effective
    assert "dist/*" in effective

