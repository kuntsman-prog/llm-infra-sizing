"""Тесты страницы пропускаются без Node.js, но падают, если REQUIRE_NODE=1 (так запускает CI)."""
import pytest

from tests.node_helper import find_node


def test_found_node_is_returned():
    assert find_node(env={}, which=lambda _: "/usr/bin/node") == "/usr/bin/node"
    assert find_node(env={"REQUIRE_NODE": "1"}, which=lambda _: "/usr/bin/node") == "/usr/bin/node"


def test_missing_node_skips_by_default():
    assert find_node(env={}, which=lambda _: None) is None
    assert find_node(env={"REQUIRE_NODE": "0"}, which=lambda _: None) is None


def test_missing_node_fails_when_required():
    with pytest.raises(RuntimeError, match="REQUIRE_NODE=1"):
        find_node(env={"REQUIRE_NODE": "1"}, which=lambda _: None)
