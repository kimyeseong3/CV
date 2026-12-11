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


class ChangelogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.content = _read("CHANGELOG.md")

    def test_follows_keep_a_changelog_conventions(self) -> None:
        self.assertIn("Keep a Changelog", self.content)
        self.assertIn("Semantic Versioning", self.content)
        for heading in ("### Added", "### Changed", "### Fixed"):
            with self.subTest(heading=heading):
                self.assertIn(heading, self.content)

    def test_has_dated_unreleased_section(self) -> None:
        self.assertRegex(
            self.content, r"^## \[Unreleased\] - \d{4}-\d{2}-\d{2}$", flags=re.MULTILINE
        )

    def test_records_refactor_validation_tests_and_docs(self) -> None:
        required = (
            "clip_pytorch/common/",
            "ensure_positive_int",
            "tests/test_common.py",
            "tests/test_quality_config.py",
            "README.md",
            "docs/usage.md",
        )
        for needle in required:
            with self.subTest(needle=needle):
                self.assertIn(needle, self.content)

    def test_release_sections_are_ordered_and_match_package_version(self) -> None:
        versions = re.findall(r"^## \[(\d+\.\d+\.\d+)\]", self.content, flags=re.MULTILINE)
        self.assertGreaterEqual(len(versions), 2)
        parsed = [tuple(int(part) for part in version.split(".")) for version in versions]
        self.assertEqual(parsed, sorted(parsed, reverse=True))
        if tomllib is not None:
            pyproject: Any = tomllib.loads(_read("pyproject.toml"))
            self.assertEqual(versions[0], pyproject["project"]["version"])


class QualityCommandDocumentationTests(unittest.TestCase):
    def test_readme_documents_test_commands(self) -> None:
        content = _read("README.md")
        for command in (
            "python -m unittest discover -s tests",
            "python -m unittest discover -s tests/unit",
            "pytest",
            "pytest tests/unit",
        ):
            with self.subTest(command=command):
                self.assertIn(command, content)

    def test_readme_documents_quality_commands(self) -> None:
        content = _read("README.md")
        for command in (
            "python -m compileall",
            "python -m coverage run",
            "python -m coverage report",
            "python -m ruff check",
            "python -m ruff format --check",
        ):
            with self.subTest(command=command):
                self.assertIn(command, content)

    def test_readme_references_quality_test_module_and_changelog(self) -> None:
        content = _read("README.md")
        self.assertIn("test_quality_config.py", content)
        self.assertIn("CHANGELOG.md", content)

    def test_usage_doc_documents_same_quality_commands(self) -> None:
        content = _read("docs/usage.md")
        for command in (
            "python -m compileall",
            "python -m coverage run",
            "python -m ruff check",
            "python -m ruff format --check",
            "test_quality_config.py",
        ):
            with self.subTest(command=command):
                self.assertIn(command, content)


class ToolConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = _read("pyproject.toml")
        cls.data = tomllib.loads(cls.raw) if tomllib is not None else None

    def test_dev_extras_include_quality_tools(self) -> None:
        if self.data is None:
            self.skipTest("tomllib 이 없어 pyproject 구조 검증을 건너뜁니다.")
        dev = self.data["project"]["optional-dependencies"]["dev"]
        joined = "\n".join(dev)
        for package in ("pytest", "coverage", "ruff"):
            with self.subTest(package=package):
                self.assertIn(package, joined)

    def test_ruff_configuration_present(self) -> None:
        self.assertIn("[tool.ruff]", self.raw)
        self.assertIn("[tool.ruff.lint]", self.raw)
        self.assertRegex(self.raw, r"line-length\s*=\s*\d+")
        self.assertRegex(self.raw, r'target-version\s*=\s*"py3\d+"')

    def test_coverage_configuration_present(self) -> None:
        self.assertIn("[tool.coverage.run]", self.raw)
        self.assertIn("[tool.coverage.report]", self.raw)
        self.assertRegex(self.raw, r'source\s*=\s*\[\s*"src/clip_pytorch"\s*\]')

    def test_pytest_configuration_targets_tests_and_src(self) -> None:
        self.assertIn("[tool.pytest.ini_options]", self.raw)
        self.assertRegex(self.raw, r'testpaths\s*=\s*\["tests"\]')
        self.assertRegex(self.raw, r'pythonpath\s*=\s*\["src"\]')


if __name__ == "__main__":
    unittest.main()
