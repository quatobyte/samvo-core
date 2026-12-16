"""Подготовить страницы в локальной копии GitHub Wiki из docs/wiki."""

import posixpath
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

SOURCE = Path("docs/wiki")
MARKER = "<!-- Generated from docs/wiki by tools/sync_wiki.py -->\n"


def render(text: str, pages: dict[str, str], repo: str) -> str:
    def replace(match: re.Match[str]) -> str:
        target = match[1]
        if not target:
            return match[0]
        link = urlsplit(target)
        if link.scheme or not link.path or target.startswith("/"):
            return match[0]
        path = posixpath.normpath(f"docs/wiki/{link.path}")
        if path in pages:
            url = f"{repo}/wiki/{pages[path]}"
        else:
            if not Path(path).is_file():
                raise ValueError(f"Не найден файл по ссылке: {target}")
            url = f"{repo}/blob/main/{path}"
        return f"]({url}{target[len(link.path) :]})"

    # Ссылки в примерах кода должны остаться буквальными.
    return re.sub(r"^```.*?^```|`[^`\n]*`|\]\(([^)\s]+)\)", replace, text, flags=re.M | re.S)


def sync(wiki: Path, repo: str) -> None:
    home = SOURCE / "README.md"
    sources = [home, *sorted(path for path in SOURCE.glob("*.md") if path != home)]
    pages = {path.as_posix(): "Home" if path == home else path.stem for path in sources}
    names = {name.casefold() for name in pages.values()}
    if len(names) != len(pages) or "_sidebar" in names:
        raise ValueError("Имена страниц должны быть уникальны. Home и _Sidebar зарезервированы.")

    output = {}
    sidebar = []
    for path in sources:
        name = pages[path.as_posix()]
        text = path.read_text(encoding="utf-8")
        title = text.partition("\n")[0].removeprefix("# ")
        sidebar.append(f"- [{title}]({repo}/wiki/{name})\n")
        output[f"{name}.md"] = render(text, pages, repo)
    output["_Sidebar.md"] = "".join(sidebar)

    # Удаляем только страницы, которые ранее публиковал этот скрипт.
    for path in wiki.glob("*.md"):
        if path.is_symlink():
            raise ValueError(f"Символическая ссылка в Wiki: {path.name}")
        if path.name not in output:
            with path.open("rb") as stream:
                generated = stream.readline(len(MARKER)) == MARKER.encode()
            if generated:
                path.unlink()
    for filename, body in output.items():
        (wiki / filename).write_text(MARKER + body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sync(Path(sys.argv[1]), sys.argv[2])
