from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def teacher_source(monkeypatch):
    from src.direction_01.baseline import resolve_teacher

    teacher = resolve_teacher(ROOT)
    if teacher is None:
        pytest.skip("配置 PANORAMA_LAB002 后可运行 LAB 002 原版对照测试")
    monkeypatch.syspath_prepend(str(teacher / "python"))
    return teacher

