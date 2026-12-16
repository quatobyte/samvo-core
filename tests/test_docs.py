import ast
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_local_document_links_resolve():
    for directory in [ROOT, DOCS, DOCS / "wiki", ROOT / "prompts"]:
        for source in directory.glob("*.md"):
            for target in re.findall(r"\]\(([^)#]+)", source.read_text(encoding="utf-8")):
                if "://" not in target:
                    assert (directory / target).exists(), (source.name, target)


def test_wiki_sync(tmp_path):
    repo = "https://github.com/example/project"
    source = tmp_path / "docs/wiki"
    source.mkdir(parents=True)
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Notes.md").write_text("Личная заметка", encoding="utf-8")
    (tmp_path / "docs/SDK.md").touch()
    home = source / "README.md"
    home.write_text(
        "# Ядро\n[Шаг](RUNS.md#шаг) [SDK](../SDK.md#api) [Сайт](https://example.org)\n"
        "```md\n[Пример](RUNS.md)\n```\n",
        encoding="utf-8",
    )
    runs = source / "RUNS.md"
    runs.write_text("# Запуск\n[Назад](README.md)\n", encoding="utf-8")
    command = [sys.executable, ROOT / "tools/sync_wiki.py", wiki, repo]
    subprocess.run(command, cwd=tmp_path, check=True)

    result = (wiki / "Home.md").read_text(encoding="utf-8")
    assert f"[Шаг]({repo}/wiki/RUNS#шаг)" in result
    assert f"[SDK]({repo}/blob/main/docs/SDK.md#api)" in result
    assert "[Сайт](https://example.org)" in result
    assert "[Пример](RUNS.md)" in result
    assert f"[Назад]({repo}/wiki/Home)" in (wiki / "RUNS.md").read_text(encoding="utf-8")
    sidebar = wiki / "_Sidebar.md"
    assert f"[Запуск]({repo}/wiki/RUNS)" in sidebar.read_text(encoding="utf-8")

    runs.unlink()
    home.write_text("# Ядро\n", encoding="utf-8")
    subprocess.run(command, cwd=tmp_path, check=True)
    assert not (wiki / "RUNS.md").exists()
    assert "RUNS" not in sidebar.read_text(encoding="utf-8")
    assert (wiki / "Notes.md").read_text(encoding="utf-8") == "Личная заметка"


def test_decision_numbers():
    source = (DOCS / "DECISIONS.md").read_text(encoding="utf-8")
    ids = re.findall(r"^\| (\d{2}) \|", source, re.MULTILINE)
    assert [int(item) for item in ids] == list(range(1, 36))


def test_sdk_examples_have_valid_syntax():
    source = (DOCS / "SDK.md").read_text(encoding="utf-8")
    for language, code in re.findall(r"```(python|yaml)\n(.*?)```", source, re.DOTALL):
        if language == "python":
            ast.parse(code)
        else:
            assert isinstance(yaml.safe_load(code), dict)
