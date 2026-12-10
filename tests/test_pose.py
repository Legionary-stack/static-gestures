"""Контроль геометрических правил на заданных конфигурациях кисти."""

import pytest

from static_gestures import pose
from static_gestures.pose import Gesture, Point, PoseRecognizer

WIDTH = 640
HEIGHT = 480


def _hand(
    folded: tuple[bool, bool, bool, bool], *, pinch: bool = False
) -> tuple[Point, ...]:
    """Построить точки, у которых углы сгиба и щипок заданы явно."""
    points: list[Point] = [(320.0, 380.0)] * 21
    for base, x, is_folded in zip(
        (5, 9, 13, 17), (275.0, 305.0, 335.0, 365.0), folded
    ):
        points[base] = (x, 290.0)
        points[base + 1] = (x, 250.0)
        points[base + 2] = (x + 6, 265.0) if is_folded else (x, 220.0)
        points[base + 3] = (x + 6, 280.0) if is_folded else (x, 195.0)

    points[4] = (points[8][0] + 3, points[8][1]) if pinch else (225.0, 280.0)
    return tuple((x / WIDTH, y / HEIGHT) for x, y in points)


@pytest.mark.parametrize(
    ("folded", "pinch", "expected"),
    [
        ((False, False, False, False), False, Gesture.OPEN_PALM),
        ((True, True, True, True), False, Gesture.FIST),
        ((True, True, True, True), True, Gesture.FIST),
        ((False, True, True, True), False, Gesture.POINT),
        ((False, False, False, False), True, Gesture.PINCH),
        ((False, False, True, True), False, Gesture.UNKNOWN),
    ],
)
def test_pose_rules(
    folded: tuple[bool, bool, bool, bool], pinch: bool, expected: Gesture
) -> None:
    """Проверить все позы, неоднозначную позу и приоритет кулака."""
    result = PoseRecognizer().recognize(
        _hand(folded, pinch=pinch), WIDTH, HEIGHT
    )
    assert result is expected


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (120.0, Gesture.FIST),
        (155.0, Gesture.OPEN_PALM),
    ],
)
def test_finger_angle_thresholds(
    angle: float, expected: Gesture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Проверить сравнение с порогами без погрешности расчёта угла."""
    monkeypatch.setattr(pose, "_joint_angle", lambda *_points: angle)
    points = _hand((False, False, False, False))
    assert PoseRecognizer().recognize(points, WIDTH, HEIGHT) is expected


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [
        (0.25, Gesture.PINCH),
        (0.50, Gesture.OPEN_PALM),
    ],
)
def test_thumb_distance_thresholds(ratio: float, expected: Gesture) -> None:
    """Изменить расстояние между кончиками пальцев при прямой кисти."""
    points = list(_hand((False, False, False, False)))
    palm_width = points[17][0] - points[5][0]
    index_x, index_y = points[8]
    points[4] = (index_x - ratio * palm_width, index_y)
    assert PoseRecognizer().recognize(points, WIDTH, HEIGHT) is expected


def test_minimum_palm_width() -> None:
    """Распознать открытую ладонь при ширине ровно 10 пикселей."""
    points = list(_hand((False, False, False, False)))
    little_finger_x = points[5][0] + 10 / WIDTH
    points[17:21] = [(little_finger_x, y) for _, y in points[17:21]]
    assert (
        PoseRecognizer().recognize(points, WIDTH, HEIGHT) is Gesture.OPEN_PALM
    )


def test_translation_and_scale() -> None:
    """Проверить щипок после изменения позиции и масштаба кисти."""
    points = _hand((False, False, False, False), pinch=True)
    moved = [(x * 0.6 + 0.2, y * 0.6 + 0.12) for x, y in points]
    assert PoseRecognizer().recognize(moved, WIDTH, HEIGHT) is Gesture.PINCH


@pytest.mark.parametrize(
    ("points", "expected"),
    [
        (None, Gesture.NO_HAND),
        ([(0.0, 0.0)], Gesture.UNKNOWN),
        ([(0.5, 0.5)] * 21, Gesture.UNKNOWN),
        ([(float("nan"), 0.5)] * 21, Gesture.UNKNOWN),
    ],
)
def test_missing_or_invalid_points(
    points: list[Point] | None, expected: Gesture
) -> None:
    """Различать отсутствие кисти и непригодные координаты."""
    assert PoseRecognizer().recognize(points, WIDTH, HEIGHT) is expected
