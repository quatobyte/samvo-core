import ast
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_local_document_links_resolve():
    for directory in [ROOT, DOCS, ROOT / "prompts"]:
        for source in directory.glob("*.md"):
            for target in re.findall(r"\]\(([^)#]+)", source.read_text(encoding="utf-8")):
                if "://" not in target:
                    assert (directory / target).exists(), (source.name, target)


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
