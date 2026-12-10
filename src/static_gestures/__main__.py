"""Запустить демонстрацию распознавания статических жестов."""

import argparse
from pathlib import Path

from .app import run
from .camera import BACKENDS

_MODEL = Path(__file__).with_name("assets") / "hand_landmarker.task"


def main() -> None:
    """Разобрать параметры камеры и запустить окно."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera", type=int, default=0, help="номер устройства OpenCV"
    )
    parser.add_argument(
        "--backend",
        choices=tuple(BACKENDS),
        default="auto",
        help="интерфейс захвата камеры",
    )
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("номер камеры должен быть от 0")
    run(args.camera, BACKENDS[args.backend], _MODEL)


if __name__ == "__main__":
    main()
