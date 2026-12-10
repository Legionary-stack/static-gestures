"""Проверки загрузки модели и подготовки предпросмотра без веб-камеры."""

from pathlib import Path

import cv2
import numpy as np

import static_gestures
from static_gestures.camera import HandDetector, _make_preview


def test_detector_loads_packaged_model() -> None:
    """Проверить обработку пустого кадра настоящим детектором."""
    folder = Path(static_gestures.__file__).resolve().parent
    detector = HandDetector(folder / "assets" / "hand_landmarker.task")
    try:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        assert detector.detect(frame) is None
        assert detector.detect(frame) is None
    finally:
        detector.close()


def test_preview_is_png() -> None:
    """Проверить формат кадра, который получает окно Tk."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    assert _make_preview(frame, None).startswith(b"\x89PNG\r\n\x1a\n")


def test_preview_fits_small_viewport() -> None:
    """Уменьшить кадр до границ области с сохранением пропорций."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    png = _make_preview(frame, None, (350, 200))
    preview = cv2.imdecode(
        np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert preview.shape == (200, 267, 3)


def test_hidden_video_keeps_landmarks_without_camera_pixels() -> None:
    """Сохранить точки и исключить пиксели камеры из скрытого видео."""
    frame = np.full((48, 64, 3), 255, dtype=np.uint8)
    points = ((0.5, 0.5),) * 21
    shown = _make_preview(frame.copy(), points, show_video=True)
    hidden = _make_preview(frame, points, show_video=False)
    shown_image = cv2.imdecode(
        np.frombuffer(shown, np.uint8), cv2.IMREAD_COLOR
    )
    hidden_image = cv2.imdecode(
        np.frombuffer(hidden, np.uint8), cv2.IMREAD_COLOR
    )

    assert np.all(shown_image[0, 0] == 255)
    assert tuple(hidden_image[0, 0]) == (40, 35, 29)
    assert np.array_equal(hidden_image[24, 32], shown_image[24, 32])
    assert not np.array_equal(hidden_image[24, 32], hidden_image[0, 0])
    assert np.all(frame == 255)
