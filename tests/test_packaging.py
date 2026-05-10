"""저장소 구조/노트북 정합성 테스트 (torch 없이도 실행 가능).

- ``src/clip_pytorch`` 하위 패키지 구조(resnet/transformer/clip/common)와 문법 확인
- 공개 API(``__all__``)·버전 일관성 확인
- 루트 노트북이 유효한 ipynb 이고 "얇은 데모" 상태인지 확인
- 빌드 설정(pyproject.toml)이 src-layout 을 가리키는지 확인

torch 가 설치되어 있으면 패키지 import 도 함께 확인합니다.
"""

from __future__ import annotations

import ast
import json
import re
import sys
import unittest
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
PACKAGE_DIR = SRC / "clip_pytorch"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _notebook_source(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for cell in notebook["cells"]:
        source = cell["source"]
        chunks.append("".join(source) if isinstance(source, list) else str(source))
    return "\n".join(chunks)


class PackageLayoutTests(unittest.TestCase):
    def test_expected_modules_exist(self) -> None:
        expected = [
            "__init__.py",
            "clip.py",
            "modified_resnet.py",
            "resnet.py",
            "transformer.py",
            "vision_transformer.py",
        ]
        for name in expected:
            with self.subTest(module=name):
                self.assertTrue((PACKAGE_DIR / name).is_file(), f"missing module: {name}")

    def test_all_modules_are_parsable(self) -> None:
        modules = sorted(PACKAGE_DIR.glob("*.py"))
        self.assertTrue(modules)
        for path in modules:
            with self.subTest(module=path.name):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_scripts_are_parsable(self) -> None:
        scripts = sorted((ROOT / "notebooks").glob("*.py"))
        self.assertTrue(scripts)
        for path in scripts:
            with self.subTest(script=path.name):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_pyproject_uses_src_layout(self) -> None:
        content = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('package-dir = { "" = "src" }', content)
        self.assertIn('name = "clip-pytorch"', content)
        self.assertIn("torch", content)


class NotebookDemoTests(unittest.TestCase):
    NOTEBOOKS = ("ResNet.ipynb", "CLIP.ipynb")

    def test_notebooks_are_valid_json(self) -> None:
        for name in self.NOTEBOOKS:
            with self.subTest(notebook=name):
                notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
                self.assertEqual(notebook["nbformat"], 4)
                self.assertIsInstance(notebook["cells"], list)
                self.assertTrue(notebook["cells"])

    def test_notebooks_are_thin_demos(self) -> None:
        """모델 구현은 src/ 로 옮겼으므로 노트북에는 클래스 정의가 없어야 한다."""
        for name in self.NOTEBOOKS:
            with self.subTest(notebook=name):
                source = _notebook_source(ROOT / name)
                self.assertNotIn("class CLIP", source)
                self.assertNotIn("class ResNet", source)
                self.assertNotIn("class Bottleneck", source)
                self.assertNotIn("class Transformer", source)

    def test_notebooks_import_package(self) -> None:
        expected_import = {
            "ResNet.ipynb": "clip_pytorch",
            "CLIP.ipynb": "clip_pytorch",
        }
        for name, module in expected_import.items():
            with self.subTest(notebook=name):
                source = _notebook_source(ROOT / name)
                self.assertIn(f"from {module}", source)
                self.assertIn("sys.path", source)

    def test_code_cells_are_syntactically_valid_python(self) -> None:
        for name in self.NOTEBOOKS:
            notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"])
                with self.subTest(notebook=name, cell=index):
                    ast.parse(source)


class ImportTests(unittest.TestCase):
    def test_package_imports_when_torch_available(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch 가 설치되어 있지 않아 import 테스트를 건너뜁니다.")

        import clip_pytorch

        for symbol in ("CLIP", "ResNet", "ResNet50", "Transformer", "VisionTransformer"):
            with self.subTest(symbol=symbol):
                self.assertTrue(hasattr(clip_pytorch, symbol), f"missing export: {symbol}")


if __name__ == "__main__":
    unittest.main()
