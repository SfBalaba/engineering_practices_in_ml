"""Тест проверки сайта: рабочие ссылки проходят, нерабочие находятся."""

from src.check_site import find_broken


def test_find_broken_links(tmp_path):
    (tmp_path / "index.html").write_text(
        '<a href="./about.html#данные">да</a> <a href="https://example.com/x">внешняя</a>'
        '<a href="about.html#нет">нет якоря</a> <img src="chart.svg">',
        encoding="utf-8",
    )
    (tmp_path / "about.html").write_text('<h2 id="данные">Данные</h2>', encoding="utf-8")

    checked, broken = find_broken(tmp_path)

    assert checked == 3
    assert broken == [
        "index.html: нет якоря about.html#нет",
        "index.html: нет файла chart.svg",
    ]
