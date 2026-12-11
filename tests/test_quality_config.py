"""CHANGELOG / README / pyproject 품질 규약 정합성 테스트 (torch 불필요).

문서와 설정이 서로 어긋나지 않도록 다음을 검증합니다.

- ``CHANGELOG.md`` 가 Keep a Changelog 형식을 따르고 현재 릴리스 기록을 포함하는지
- ``README.md`` / ``docs/usage.md`` 에 테스트·문법·커버리지·린트·포맷 명령이 문서화되어 있는지
- ``pyproject.toml`` 에 품질 도구 설정(``ruff`` / ``coverage`` / ``pytest`` / dev extras)이 있는지
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.9/3.10 환경
    tomllib = None  # type: ignore[assignment]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


