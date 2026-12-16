"""Проверка собранного сайта: внутренние ссылки, якоря и изображения должны существовать.

Запуск после сборки: uv run python -m src.check_site
"""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

SITE_DIR = Path("docs/_site")


class PageParser(HTMLParser):
    """Собирает со страницы адреса ссылок и файлов и все якоря (id)."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name == "id" and value:
                self.ids.add(value)
            elif name in ("href", "src") and value:
                self.links.append(value)


def parse(path: Path) -> PageParser:
    parser = PageParser()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser


def find_broken(site: Path) -> tuple[int, list[str]]:
    """Возвращает число проверенных внутренних ссылок и список нерабочих."""
    site = site.resolve()
    pages = {path: parse(path) for path in site.rglob("*.html")}
    checked, broken = 0, []
    for page, parser in pages.items():
        for link in parser.links:
            url = urlsplit(link)
            if url.scheme or url.netloc or link == "#":
                continue  # внешние адреса и кнопки
            checked += 1
            target = (page.parent / unquote(url.path)).resolve() if url.path else page
            if target.is_dir():
                target /= "index.html"
            anchor = unquote(url.fragment)
            if not target.is_relative_to(site) or not target.is_file():
                broken.append(f"{page.relative_to(site)}: нет файла {link}")
            elif anchor and target in pages and anchor not in pages[target].ids:
                broken.append(f"{page.relative_to(site)}: нет якоря {link}")
    return checked, broken


def main() -> None:
    if not (SITE_DIR / "index.html").is_file():
        raise SystemExit("Сайт не собран: выполните uv run --group docs quarto render docs")
    checked, broken = find_broken(SITE_DIR)
    if broken:
        raise SystemExit("Нерабочие ссылки:\n  " + "\n  ".join(broken))
    print(f"Проверено внутренних ссылок и файлов: {checked}, все работают")


if __name__ == "__main__":
    main()
