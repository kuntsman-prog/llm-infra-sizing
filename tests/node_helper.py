"""Поиск Node.js для тестов веб-версии (test_web_parity.py, test_validation.py).

Без Node.js тесты страницы пропускаются, чтобы весь набор можно было запустить на машине без него.
В CI пропуск означал бы, что паритет не проверен, а прогон зелёный. Поэтому при REQUIRE_NODE=1
отсутствие Node.js даёт ошибку при сборе тестов, а не пропуск.
"""
import os
import shutil

import pytest


def find_node(env=os.environ, which=shutil.which) -> str | None:
    node = which("node")
    if node is None and env.get("REQUIRE_NODE") == "1":
        raise RuntimeError("Node.js не найден в PATH, а REQUIRE_NODE=1 требует его: "
                           "тесты веб-версии не должны пропускаться")
    return node


NODE = find_node()
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js не установлен")
