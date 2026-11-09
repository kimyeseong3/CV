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

LAYOUT: Dict[str, List[str]] = {
    "": ["__init__.py", "cli.py"],
    "common": [
        "__init__.py",
        "errors.py",
        "validation.py",
        "config.py",
        "seed.py",
        "checkpoint.py",
        "io.py",
        "tensor_checks.py",
        "masking.py",
        "similarity.py",
    ],
    "resnet": ["__init__.py", "blocks.py", "model.py", "factory.py"],
    "transformer": ["__init__.py", "layers.py", "block.py", "model.py"],
    "clip": [
        "__init__.py",
        "attention_pool.py",
        "modified_resnet.py",
        "vision_transformer.py",
        "model.py",
    ],
}

LEGACY_FLAT_MODULES = (
    "clip.py",
    "modified_resnet.py",
    "resnet.py",
    "transformer.py",
    "vision_transformer.py",
)

SUBPACKAGE_EXPORTS: Dict[str, set] = {
    "resnet": {
        "BasicBlock",
        "Block",
        "Bottleneck",
        "ResNet",
        "ResNet18",
        "ResNet34",
        "ResNet50",
        "ResNet101",
        "ResNet152",
        "resnet18",
        "resnet34",
        "resnet50",
        "resnet101",
        "resnet152",
    },
    "transformer": {"LayerNorm", "QuickGELU", "ResidualAttentionBlock", "Transformer"},
    "clip": {"AttentionPool2d", "CLIP", "ModifiedResNet", "VisionTransformer"},
    "common": {
        "build_causal_mask",
        "cosine_similarity_matrix",
        "normalize_l2",
        "ensure_bool",
        "ensure_checkpoint_path",
        "ensure_choice",
        "ensure_divisible",
        "ensure_floating_tensor",
        "ensure_ndim",
        "ensure_positive_even",
        "ensure_positive_int",
        "ensure_real_number",
        "ensure_same_device",
        "ensure_seed",
        "ensure_stage_sizes",
        "ensure_tensor",
        "ensure_token_tensor",
        "normalize_device_spec",
        "resolve_device",
        "seed_worker",
        "set_seed",
        "CheckpointError",
        "CheckpointLoadResult",
        "ConfigError",
        "InputError",
        "RunConfig",
        "load_checkpoint",
        "load_checkpoint_payload",
        "load_model_state",
        "load_state_dict",
        "save_checkpoint",
        "save_state_dict",
    },
}

ROOT_EXPORTS = {
    symbol for symbols in SUBPACKAGE_EXPORTS.values() for symbol in symbols
} | {"__version__"}


def _module_all(path: Path) -> List[str]:
    """모듈 AST 에서 ``__all__`` 문자열 목록을 추출한다."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    return [
                        elt.value
                        for elt in node.value.elts  # type: ignore[union-attr]
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    ]
    raise AssertionError(f"__all__ 이 정의되어 있지 않습니다: {path}")


def _module_version(path: Path) -> str:
    """모듈 AST 에서 ``__version__`` 문자열을 추출한다."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__version__":
                    value = node.value
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        return value.value
    raise AssertionError(f"__version__ 이 정의되어 있지 않습니다: {path}")


def _notebook_source(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for cell in notebook["cells"]:
        source = cell["source"]
        chunks.append("".join(source) if isinstance(source, list) else str(source))
    return "\n".join(chunks)


class PackageLayoutTests(unittest.TestCase):
    def test_expected_modules_exist(self) -> None:
        for subpackage, files in LAYOUT.items():
            base = PACKAGE_DIR / subpackage if subpackage else PACKAGE_DIR
            for name in files:
                rel = f"{subpackage}/{name}" if subpackage else name
                with self.subTest(module=rel):
                    self.assertTrue((base / name).is_file(), f"missing module: {rel}")

    def test_legacy_flat_modules_removed(self) -> None:
        """기존 최상위 단일 모듈은 하위 패키지로 옮겨졌다."""
        for name in LEGACY_FLAT_MODULES:
            with self.subTest(module=name):
                self.assertFalse(
                    (PACKAGE_DIR / name).exists(), f"legacy flat module still exists: {name}"
                )

    def test_all_modules_are_parsable(self) -> None:
        modules = sorted(PACKAGE_DIR.rglob("*.py"))
        self.assertTrue(modules)
        for path in modules:
            with self.subTest(module=str(path.relative_to(PACKAGE_DIR))):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_subpackage_exports(self) -> None:
        for subpackage, expected in SUBPACKAGE_EXPORTS.items():
            with self.subTest(subpackage=subpackage):
                exported = set(_module_all(PACKAGE_DIR / subpackage / "__init__.py"))
                missing = expected - exported
                self.assertFalse(missing, f"{subpackage} missing exports: {sorted(missing)}")

    def test_root_exports_cover_all_subpackages(self) -> None:
        exported = set(_module_all(PACKAGE_DIR / "__init__.py"))
        missing = ROOT_EXPORTS - exported
        self.assertFalse(missing, f"root missing exports: {sorted(missing)}")

    def test_version_is_consistent(self) -> None:
        version = _module_version(PACKAGE_DIR / "__init__.py")
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, flags=re.MULTILINE)
        self.assertIsNotNone(match, "pyproject.toml 에 version 이 없습니다.")
        assert match is not None
        self.assertEqual(version, match.group(1))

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

    def test_pyproject_exposes_cli_console_script(self) -> None:
        content = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("[project.scripts]", content)
        self.assertIn('clip-pytorch = "clip_pytorch.cli:main"', content)


class SharedEntryPointTests(unittest.TestCase):
    """노트북/CLI 가 함께 쓰는 스크립트 진입점 검증."""

    def test_scripts_directory_is_parsable(self) -> None:
        scripts = sorted((ROOT / "scripts").glob("*.py"))
        self.assertTrue(scripts, "scripts/ 에 실행 스크립트가 없습니다.")
        names = {path.name for path in scripts}
        self.assertIn("run_experiments.py", names)
        for path in scripts:
            with self.subTest(script=path.name):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_scripts_bootstrap_src_path(self) -> None:
        sources = {
            path.name: path.read_text(encoding="utf-8")
            for path in (
                ROOT / "scripts" / "run_experiments.py",
                ROOT / "notebooks" / "run_smoke_demo.py",
            )
        }
        for name, source in sources.items():
            with self.subTest(script=name):
                self.assertIn("sys.path", source)
                self.assertIn("clip_pytorch", source)

    def test_common_config_seed_io_modules_exist(self) -> None:
        for name in ("config.py", "seed.py", "io.py"):
            with self.subTest(module=name):
                self.assertTrue((PACKAGE_DIR / "common" / name).is_file())
        self.assertTrue((PACKAGE_DIR / "cli.py").is_file())

    def test_common_exports_config_seed_io_symbols(self) -> None:
        exported = set(_module_all(PACKAGE_DIR / "common" / "__init__.py"))
        expected = {
            "RunConfig",
            "ensure_seed",
            "normalize_device_spec",
            "set_seed",
            "seed_worker",
            "CheckpointLoadResult",
            "load_checkpoint",
            "save_checkpoint",
        }
        self.assertFalse(expected - exported, f"missing exports: {sorted(expected - exported)}")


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

    def test_notebooks_reference_new_module_paths(self) -> None:
        """노트북 설명/import 는 하위 패키지 구조를 따라야 한다."""
        for name in self.NOTEBOOKS:
            with self.subTest(notebook=name):
                source = _notebook_source(ROOT / name)
                self.assertNotIn("clip_pytorch/resnet.py", source)
                self.assertNotIn("clip_pytorch/transformer.py", source)
                self.assertNotIn("clip_pytorch/clip.py", source)
                self.assertNotIn("clip_pytorch/modified_resnet.py", source)
                self.assertNotIn("clip_pytorch/vision_transformer.py", source)

    def test_code_cells_are_syntactically_valid_python(self) -> None:
        for name in self.NOTEBOOKS:
            notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"])
                with self.subTest(notebook=name, cell=index):
                    ast.parse(source)


class DocumentationTests(unittest.TestCase):
    """README/컴포넌트 문서의 존재, 경로, 링크 일관성 검증."""

    DOCS = (
        "README.md",
        "docs/usage.md",
        "ResNet_README.md",
        "Transformer_README.md",
        "notebooks/README.md",
    )
    LEGACY_PATHS = (
        "clip_pytorch/resnet.py",
        "clip_pytorch/transformer.py",
        "clip_pytorch/clip.py",
        "clip_pytorch/modified_resnet.py",
        "clip_pytorch/vision_transformer.py",
    )

    def test_docs_exist_and_are_not_empty(self) -> None:
        for name in self.DOCS:
            with self.subTest(document=name):
                path = ROOT / name
                self.assertTrue(path.is_file(), f"문서가 없습니다: {name}")
                self.assertTrue(
                    path.read_text(encoding="utf-8").strip(), f"문서가 비어 있습니다: {name}"
                )

    def test_readme_covers_core_sections(self) -> None:
        content = (ROOT / "README.md").read_text(encoding="utf-8")
        for heading in ("저장소 구조", "설치", "빠른 시작", "CLI 사용법", "Notebook", "에러 처리", "테스트"):
            with self.subTest(heading=heading):
                self.assertIn(heading, content, f"README 에 '{heading}' 안내가 없습니다.")

    def test_component_docs_reference_new_module_paths(self) -> None:
        expected = {
            "ResNet_README.md": "src/clip_pytorch/resnet/blocks.py",
            "Transformer_README.md": "src/clip_pytorch/transformer/block.py",
            "docs/usage.md": "clip_pytorch.common",
        }
        for name, needle in expected.items():
            with self.subTest(document=name):
                content = (ROOT / name).read_text(encoding="utf-8")
                self.assertIn(needle, content)
                for legacy in self.LEGACY_PATHS:
                    self.assertNotIn(legacy, content, f"{name} 에 레거시 경로가 남아 있습니다: {legacy}")

    def test_markdown_relative_links_resolve(self) -> None:
        pattern = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
        for name in self.DOCS:
            content = (ROOT / name).read_text(encoding="utf-8")
            base = (ROOT / name).parent
            for raw_target in pattern.findall(content):
                target = raw_target.strip().split("#", 1)[0]
                if not target or target.startswith(("http://", "https://", "mailto:")):
                    continue
                with self.subTest(document=name, link=raw_target):
                    self.assertTrue(
                        (base / target).exists(),
                        f"{name} 의 링크 대상이 없습니다: {raw_target}",
                    )


class ImportTests(unittest.TestCase):
    def test_package_imports_when_torch_available(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch 가 설치되어 있지 않아 import 테스트를 건너뜁니다.")

        import clip_pytorch

        symbols = (
            "CLIP",
            "AttentionPool2d",
            "ModifiedResNet",
            "VisionTransformer",
            "ResNet",
            "ResNet50",
            "BasicBlock",
            "Block",
            "Bottleneck",
            "Transformer",
            "LayerNorm",
            "QuickGELU",
            "ResidualAttentionBlock",
            "build_causal_mask",
        )
        for symbol in symbols:
            with self.subTest(symbol=symbol):
                self.assertTrue(hasattr(clip_pytorch, symbol), f"missing export: {symbol}")


if __name__ == "__main__":
    unittest.main()
