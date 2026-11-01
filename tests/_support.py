"""테스트에서 ``clip_pytorch.common`` 의 순수 파이썬 모듈을 불러오기 위한 헬퍼.

``clip_pytorch`` 루트 패키지는 torch 를 import 하므로, 실제 패키지 이름과
충돌하지 않는 임시 패키지(``_clip_common_testpkg``)에 ``common`` 디렉터리를
바인딩해 공통 모듈을 그대로 로드합니다. 덕분에 torch 가 설치되지 않은
환경에서도 ``errors`` / ``validation`` / ``config`` / ``checkpoint`` /
``io`` / ``seed`` / ``tensor_checks`` 의 검증 로직을 테스트할 수 있고,
torch 가 설치된 환경의 다른 테스트가 실제 ``clip_pytorch`` 를 import 하는
것도 방해하지 않습니다.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
COMMON_DIR = SRC_DIR / "clip_pytorch" / "common"

_PACKAGE_NAME = "_clip_common_testpkg"


def _ensure_package() -> ModuleType:
    package = sys.modules.get(_PACKAGE_NAME)
    if package is None:
        package = ModuleType(_PACKAGE_NAME)
        package.__path__ = [str(COMMON_DIR)]
        package.__package__ = _PACKAGE_NAME
        package.__file__ = str(COMMON_DIR / "__init__.py")
        sys.modules[_PACKAGE_NAME] = package
    return package


def load_common(module_name: str) -> ModuleType:
    """``clip_pytorch/common/<module_name>.py`` 를 로드해 반환한다.

    같은 이름은 ``sys.modules`` 에 캐시되므로 여러 테스트 파일이 호출해도
    동일한 모듈 객체(예외 클래스 포함)를 공유합니다.
    """
    _ensure_package()
    full_name = f"{_PACKAGE_NAME}.{module_name}"
    existing = sys.modules.get(full_name)
    if existing is not None:
        return existing

    path = COMMON_DIR / f"{module_name}.py"
    if not path.is_file():
        raise ImportError(f"공통 모듈을 찾을 수 없습니다: {path}")
    spec = importlib.util.spec_from_file_location(full_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - 방어 코드
        raise ImportError(f"공통 모듈 spec 을 만들 수 없습니다: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module
