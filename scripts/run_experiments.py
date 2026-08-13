"""저장소에서 패키지 설치 없이 실행하는 통합 스크립트 진입점.

``src/`` 를 ``sys.path`` 에 추가한 뒤 :mod:`clip_pytorch.cli` 로 인자를 그대로 넘깁니다.
노트북/CLI 어느 쪽에서도 같은 명령을 쓸 수 있습니다.

Usage
-----
    python scripts/run_experiments.py info
    python scripts/run_experiments.py smoke
    python scripts/run_experiments.py smoke --model clip --vision vit --seed 0
    python scripts/run_experiments.py train --epochs 2 --batch-size 4 --output-dir outputs/tiny
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clip_pytorch.cli import main  # noqa: E402  (sys.path 설정 이후 import)

__all__ = ["main", "ROOT", "SRC"]


if __name__ == "__main__":
    raise SystemExit(main())
