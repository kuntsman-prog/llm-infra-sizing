"""Правила оформления текстов репозитория (см. «Правила работы» в CLAUDE.md)."""
import subprocess

from sizing.catalog import ROOT

EM_DASH = chr(0x2014)  # длинное тире; литералом не пишем, иначе тест найдёт сам себя
TEXT_SUFFIXES = {".py", ".js", ".html", ".yaml", ".md"}
EXCLUDED = {"CLAUDE.md"}  # в правилах сам символ приведён как пример


def _text_files():
    """Файлы под контролем git, чтобы не проверять .venv, кэши и прочие чужие файлы."""
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, text=True, check=True, encoding="utf-8").stdout
    return [ROOT / f for f in out.splitlines()
            if (ROOT / f).suffix in TEXT_SUFFIXES and f not in EXCLUDED and (ROOT / f).is_file()]


def test_text_files_found():
    names = {p.name for p in _text_files()}
    assert {"cli.py", "index.html", "README.ru.md", "gpus.yaml", "web_engine.js"} <= names


def test_no_em_dash():
    found = [f"{p.relative_to(ROOT)}:{i}" for p in _text_files()
             for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if EM_DASH in line]
    assert not found, "длинное тире в строках: " + ", ".join(found)
