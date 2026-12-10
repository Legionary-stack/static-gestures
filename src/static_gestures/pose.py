"""Пороговые правила распознавания позы по одному кадру."""

from collections.abc import Sequence
from enum import StrEnum
from math import atan2, degrees, dist, hypot, isfinite

Point = tuple[float, float]
LANDMARK_COUNT = 21
_PIP_TRIPLETS = ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19))


class Gesture(StrEnum):
    """Результат распознавания одного кадра."""

    OPEN_PALM = "open_palm"
    FIST = "fist"
    POINT = "point"
    PINCH = "pinch"
    UNKNOWN = "unknown"
    NO_HAND = "no_hand"


def _joint_angle(start: Point, joint: Point, end: Point) -> float | None:
    """Вернуть угол сгиба в градусах или None для вырожденных точек."""
    ux, uy = start[0] - joint[0], start[1] - joint[1]
    vx, vy = end[0] - joint[0], end[1] - joint[1]
    if min(hypot(ux, uy), hypot(vx, vy)) < 1e-9:
        return None
    return degrees(atan2(abs(ux * vy - uy * vx), ux * vx + uy * vy))


class PoseRecognizer:
    """Классифицировать позу по углам пальцев и отношению расстояний."""

    def recognize(
        self,
        landmarks: Sequence[Point] | None,
        width: int,
        height: int,
    ) -> Gesture:
        """Вернуть позу по нормализованным координатам x, y и размеру кадра."""
        if landmarks is None:
            return Gesture.NO_HAND
        if len(landmarks) != LANDMARK_COUNT or min(width, height) <= 0:
            return Gesture.UNKNOWN

        points = tuple((x * width, y * height) for x, y in landmarks)
        if not all(isfinite(value) for point in points for value in point):
            return Gesture.UNKNOWN
        palm_width = dist(points[5], points[17])
        if palm_width < 10:
            return Gesture.UNKNOWN

        angles = []
        for start, joint, end in _PIP_TRIPLETS:
            angle = _joint_angle(points[start], points[joint], points[end])
            if angle is None:
                return Gesture.UNKNOWN
            angles.append(angle)

        straight = [angle >= 155 for angle in angles]
        folded = [angle <= 120 for angle in angles]
        pinch_ratio = dist(points[4], points[8]) / palm_width

        if all(folded):
            return Gesture.FIST
        if pinch_ratio <= 0.25 and not all(folded[1:]):
            return Gesture.PINCH
        if pinch_ratio >= 0.50:
            if all(straight):
                return Gesture.OPEN_PALM
            if straight[0] and all(folded[1:]):
                return Gesture.POINT
        return Gesture.UNKNOWN
