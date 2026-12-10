"""Захват видео и извлечение точек кисти в отдельном потоке."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, monotonic_ns
from typing import cast

import cv2
import mediapipe as mp
import numpy as np
from numpy.typing import NDArray

from .pose import LANDMARK_COUNT, Gesture, Point, PoseRecognizer

BACKENDS = {
    "auto": cv2.CAP_ANY,
    "msmf": cv2.CAP_MSMF,
    "dshow": cv2.CAP_DSHOW,
    "avfoundation": cv2.CAP_AVFOUNDATION,
}
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
Frame = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class Preview:
    """Кадр для интерфейса и результат его распознавания."""

    png: bytes
    gesture: Gesture
    show_video: bool = True


class HandDetector:
    """Извлекать координаты одной кисти с помощью MediaPipe Tasks."""

    def __init__(self, model_path: Path) -> None:
        """Загрузить модель детектора и подготовить обработку видеопотока."""
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(
            options
        )
        self._last_timestamp = -1

    def detect(self, frame: Frame) -> tuple[Point, ...] | None:
        """Вернуть координаты x, y в долях размера кадра."""
        timestamp = max(monotonic_ns() // 1_000_000, self._last_timestamp + 1)
        self._last_timestamp = timestamp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp)
        if not result.hand_landmarks:
            return None
        return tuple(
            (float(point.x), float(point.y))
            for point in result.hand_landmarks[0]
        )

    def close(self) -> None:
        """Освободить ресурсы модели после обработки."""
        self._landmarker.close()


class CameraWorker:
    """Передавать интерфейсу только последнее наблюдение или ошибку."""

    def __init__(
        self,
        index: int,
        backend: int,
        model_path: Path,
        *,
        show_video: bool = True,
    ) -> None:
        """Запустить чтение выбранной камеры в фоновом потоке."""
        self._index = index
        self._backend = backend
        self._model_path = model_path
        self._stop = Event()
        self._lock = Lock()
        self._latest: Preview | str | None = None
        self._preview_size = (PREVIEW_WIDTH, PREVIEW_HEIGHT)
        self._show_video = show_video
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def running(self) -> bool:
        """Сообщить, работает ли фоновый поток."""
        return self._thread.is_alive()

    def stop(self) -> None:
        """Запросить остановку после текущего чтения кадра."""
        self._stop.set()

    def set_preview_size(self, width: int, height: int) -> None:
        """Ограничить следующие изображения размером области просмотра."""
        with self._lock:
            self._preview_size = (
                max(1, min(width, PREVIEW_WIDTH)),
                max(1, min(height, PREVIEW_HEIGHT)),
            )

    def set_video_visible(self, visible: bool) -> None:
        """Задать, использовать ли изображение камеры как фон разметки."""
        with self._lock:
            self._show_video = visible

    def take(self) -> Preview | str | None:
        """Получить последнее сообщение один раз."""
        with self._lock:
            message = self._latest
            self._latest = None
            if (
                isinstance(message, Preview)
                and message.show_video != self._show_video
            ):
                return None
            return message

    def _publish(self, message: Preview | str) -> None:
        """Заменить предыдущее сообщение более свежим."""
        with self._lock:
            self._latest = message

    def _run(self) -> None:
        """Открыть камеру и освободить её при остановке или ошибке."""
        try:
            capture = cv2.VideoCapture(self._index, self._backend)
            try:
                if not capture.isOpened():
                    raise RuntimeError(
                        f"Не удалось открыть камеру {self._index}. "
                        "Проверьте индекс камеры и разрешения."
                    )
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, PREVIEW_WIDTH)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, PREVIEW_HEIGHT)
                detector = HandDetector(self._model_path)
                try:
                    self._read_frames(capture, detector)
                finally:
                    detector.close()
            finally:
                capture.release()
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            if not self._stop.is_set():
                self._publish(str(error))

    def _read_frames(
        self, capture: cv2.VideoCapture, detector: HandDetector
    ) -> None:
        """Распознавать кадры и обрабатывать кратковременные пропуски."""
        recognizer = PoseRecognizer()
        last_frame = monotonic()
        timeout = 10.0
        while not self._stop.is_set():
            success, image = capture.read()
            if not success or image is None or image.size == 0:
                if monotonic() - last_frame > timeout:
                    raise RuntimeError(
                        f"Камера {self._index} не передаёт кадры."
                    )
                self._stop.wait(0.03)
                continue

            last_frame = monotonic()
            timeout = 5.0
            frame = cast(Frame, cv2.flip(image, 1))
            height, width = frame.shape[:2]
            points = detector.detect(frame)
            gesture = recognizer.recognize(points, width, height)
            with self._lock:
                preview_size = self._preview_size
                show_video = self._show_video
            png = _make_preview(
                frame, points, preview_size, show_video=show_video
            )
            self._publish(Preview(png, gesture, show_video))


def _make_preview(
    frame: Frame,
    points: tuple[Point, ...] | None,
    size: tuple[int, int] = (PREVIEW_WIDTH, PREVIEW_HEIGHT),
    *,
    show_video: bool = True,
) -> bytes:
    """Закодировать уменьшенное изображение с точками кисти для Tk."""
    height, width = frame.shape[:2]
    target_width, target_height = size
    scale = min(1.0, target_width / width, target_height / height)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    if not show_video:
        frame = np.full((height, width, 3), (40, 35, 29), dtype=np.uint8)
    elif scale < 1:
        frame = cast(
            Frame,
            cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA),
        )
    if (
        points is not None
        and len(points) == LANDMARK_COUNT
        and all(isfinite(x) and isfinite(y) for x, y in points)
    ):
        pixels = [(round(x * width), round(y * height)) for x, y in points]
        connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
        for edge in connections:
            cv2.line(
                frame,
                pixels[edge.start],
                pixels[edge.end],
                (171, 218, 93),
                2,
                cv2.LINE_AA,
            )
        for pixel in pixels:
            cv2.circle(frame, pixel, 4, (22, 18, 14), -1, cv2.LINE_AA)
            cv2.circle(frame, pixel, 2, (242, 248, 238), -1, cv2.LINE_AA)
    success, png = cv2.imencode(
        ".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 0]
    )
    if not success:
        raise RuntimeError("Не удалось подготовить изображение камеры.")
    return png.tobytes()
