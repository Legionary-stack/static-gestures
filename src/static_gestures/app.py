"""Окно демонстрации статических жестов."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from time import monotonic
from tkinter import font, ttk

from .camera import PREVIEW_HEIGHT, PREVIEW_WIDTH, CameraWorker, Preview
from .pose import Gesture

_SURFACE = "#181c20"
_TEXT = "#edf1f3"
_MUTED = "#a9b5bd"
_STAGE = "#0e1216"
_BORDER = "#3b474f"
_IDLE_HINT = "Выберите камеру и нажмите «Открыть»"

_LABELS = {
    Gesture.OPEN_PALM: "Открытая ладонь",
    Gesture.FIST: "Кулак",
    Gesture.POINT: "Указание пальцем",
    Gesture.PINCH: "Щипок",
    Gesture.UNKNOWN: "Поза не распознана",
    Gesture.NO_HAND: "Кисть не найдена",
}


def _configure_styles(root: tk.Tk) -> None:
    """Настроить палитру и шрифт элементов окна."""
    style = ttk.Style(root)
    style.theme_use("clam")
    family = font.nametofont("TkDefaultFont", root=root).actual("family")
    style.configure("Camera.TFrame", background=_SURFACE)
    style.configure("Camera.TLabel", background=_SURFACE, foreground=_MUTED)
    style.configure(
        "Camera.TCheckbutton",
        background=_SURFACE,
        foreground=_TEXT,
        focuscolor="#83d1be",
    )
    style.configure("Title.Camera.TLabel", foreground=_TEXT, font=(family, 22))
    style.configure("Pose.Camera.TLabel", foreground=_TEXT, font=(family, 18))
    style.configure(
        "Camera.TCombobox",
        background="#293239",
        fieldbackground="#21292f",
        foreground=_TEXT,
        arrowcolor=_TEXT,
        bordercolor=_BORDER,
        padding=4,
    )
    style.map(
        "Camera.TCombobox",
        foreground=[("disabled", _MUTED)],
        fieldbackground=[("disabled", "#20272c")],
        bordercolor=[("focus", "#83d1be")],
    )
    style.configure(
        "Camera.TButton",
        background="#252e34",
        foreground=_TEXT,
        bordercolor=_BORDER,
        lightcolor="#252e34",
        darkcolor="#252e34",
        focuscolor="#83d1be",
        padding=(12, 8),
    )
    style.map(
        "Camera.TButton",
        background=[("pressed", "#20282d"), ("active", "#343f46")],
        foreground=[("disabled", _MUTED)],
    )
    style.configure(
        "Open.Camera.TButton", background="#19665e", foreground="#ffffff"
    )
    style.map(
        "Open.Camera.TButton",
        background=[
            ("disabled", "#252e34"),
            ("pressed", "#15584f"),
            ("active", "#20766c"),
        ],
        foreground=[("disabled", _MUTED)],
    )


class GestureApp:
    """Отобразить камеру и метку последнего обработанного кадра."""

    def __init__(
        self, root: tk.Tk, camera_index: int, backend: int, model: Path
    ) -> None:
        """Подготовить окно, выбор камеры и управление захватом."""
        self._root = root
        self._backend = backend
        self._model = model
        self._worker: CameraWorker | None = None
        self._image: tk.PhotoImage | None = None
        self._show_video = tk.BooleanVar(root, value=True)
        self._stopping = False
        self._capture_failed = False
        self._shutdown_at: float | None = None
        self._last_preview: float | None = None

        root.title("Статические жесты кисти")
        root.minsize(560, 430)
        _configure_styles(root)
        body = ttk.Frame(root, padding=20, style="Camera.TFrame")
        body.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)

        header = ttk.Frame(body, style="Camera.TFrame")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ttk.Label(
            header, text="Статические жесты кисти", style="Title.Camera.TLabel"
        ).pack(side="left")
        self._status = ttk.Label(
            header, text="Камера выключена", style="Camera.TLabel"
        )
        self._status.pack(side="right", padx=(12, 0))

        controls = ttk.Frame(body, style="Camera.TFrame")
        controls.grid(row=1, column=0, sticky="ew")
        ttk.Label(controls, text="Камера", style="Camera.TLabel").pack(
            side="left", padx=(0, 8)
        )
        self._camera = ttk.Combobox(
            controls,
            values=("0", "1", "2", "3"),
            width=5,
            style="Camera.TCombobox",
        )
        self._camera.set(str(camera_index))
        self._camera.pack(side="left", padx=(0, 12))
        self._start_button = ttk.Button(
            controls,
            text="Открыть",
            command=self._start,
            style="Open.Camera.TButton",
        )
        self._start_button.pack(side="left", padx=(0, 8))
        self._stop_button = ttk.Button(
            controls,
            text="Остановить",
            command=self._stop,
            style="Camera.TButton",
        )
        self._stop_button.pack(side="left")
        self._stop_button.state(["disabled"])

        self._stage = tk.Frame(
            body,
            background=_STAGE,
            width=PREVIEW_WIDTH,
            height=PREVIEW_HEIGHT,
            highlightthickness=1,
            highlightbackground=_BORDER,
        )
        self._stage.grid(row=2, column=0, sticky="nsew", pady=(16, 12))
        self._preview = tk.Label(
            self._stage,
            background=_STAGE,
            foreground=_MUTED,
            text=_IDLE_HINT,
            wraplength=PREVIEW_WIDTH - 64,
            justify="center",
            borderwidth=0,
            padx=0,
            pady=0,
        )
        self._preview.place(relx=0.5, rely=0.5, anchor="center")
        self._stage.bind("<Configure>", self._resize_preview)

        result = ttk.Frame(body, style="Camera.TFrame")
        result.grid(row=3, column=0, sticky="ew")
        ttk.Label(
            result, text="Распознанная поза", style="Camera.TLabel"
        ).pack(side="left", padx=(0, 12))
        self._pose = ttk.Label(result, text="—", style="Pose.Camera.TLabel")
        self._pose.pack(side="left")
        ttk.Checkbutton(
            result,
            text="Показывать видео",
            variable=self._show_video,
            command=self._toggle_video,
            style="Camera.TCheckbutton",
        ).pack(side="right", padx=(12, 0))

        root.protocol("WM_DELETE_WINDOW", self._close)
        root.after(25, self._poll)

    def _resize_preview(self, event: tk.Event[tk.Frame]) -> None:
        """Подогнать следующий кадр и подсказки под размер области."""
        self._preview.configure(wraplength=max(1, event.width - 48))
        if self._worker is not None:
            self._worker.set_preview_size(event.width - 2, event.height - 2)

    def _toggle_video(self) -> None:
        """Сменить фон предпросмотра сразу после переключения режима."""
        if self._worker is not None:
            self._worker.set_video_visible(self._show_video.get())
        if self._image is not None:
            self._preview.configure(image="")
            self._image = None

    def _start(self) -> None:
        """Проверить номер устройства и начать получать кадры."""
        if self._worker is not None:
            return
        try:
            index = int(self._camera.get())
            if index < 0:
                raise ValueError
        except ValueError:
            self._show_empty_preview(
                "Укажите номер камеры от 0", "Неверный номер камеры"
            )
            self._camera.focus_set()
            return
        self._capture_failed = False
        self._worker = CameraWorker(
            index,
            self._backend,
            self._model,
            show_video=self._show_video.get(),
        )
        self._worker.set_preview_size(
            self._stage.winfo_width() - 2, self._stage.winfo_height() - 2
        )
        self._camera.state(["disabled"])
        self._start_button.state(["disabled"])
        self._stop_button.state(["!disabled"])
        self._show_empty_preview(
            f"Подключение к камере {index}…", "Подключение"
        )

    def _stop(self) -> None:
        """Остановить текущий захват, оставив окно открытым."""
        if self._worker is not None:
            self._stopping = True
            self._worker.stop()
            self._stop_button.state(["disabled"])
            self._show_empty_preview("Камера останавливается…", "Остановка")

    def _show_empty_preview(self, message: str, status: str) -> None:
        """Убрать кадр и оценку позы, когда актуального изображения нет."""
        self._preview.configure(image="", text=message)
        self._pose.configure(text="—")
        self._status.configure(text=status)
        self._image = None
        self._last_preview = None

    def _poll(self) -> None:
        """Обновить предпросмотр из основного потока Tk."""
        if self._shutdown_at is not None:
            worker_done = self._worker is None or not self._worker.running
            if worker_done or monotonic() >= self._shutdown_at:
                self._root.destroy()
                return
        elif self._worker is not None:
            self._show_latest(self._worker)
        self._root.after(25, self._poll)

    def _show_latest(self, worker: CameraWorker) -> None:
        """Показать свежий кадр и обработать завершение захвата."""
        running = worker.running
        message = worker.take()
        if not self._stopping:
            if isinstance(message, Preview):
                if self._last_preview is None:
                    self._status.configure(text="Камера работает")
                self._last_preview = monotonic()
                self._image = tk.PhotoImage(data=message.png, format="png")
                self._preview.configure(image=self._image, text="")
                self._pose.configure(text=_LABELS[message.gesture])
            elif isinstance(message, str):
                self._capture_failed = True
                self._show_empty_preview(message, "Ошибка камеры")
            elif (
                running
                and self._last_preview is not None
                and monotonic() - self._last_preview > 0.75
            ):
                self._show_empty_preview(
                    "Ожидаю кадры с камеры…", "Нет кадров"
                )

        if not running:
            if self._stopping or not self._capture_failed:
                self._show_empty_preview(_IDLE_HINT, "Камера выключена")
            self._worker = None
            self._stopping = False
            self._camera.state(["!disabled"])
            self._start_button.state(["!disabled"])
            self._stop_button.state(["disabled"])

    def _close(self) -> None:
        """Запросить остановку и закрыть окно после освобождения камеры."""
        self._stop()
        self._shutdown_at = monotonic() + 5


def run(camera_index: int, backend: int, model: Path) -> None:
    """Открыть локальное окно демонстрации."""
    root = tk.Tk()
    GestureApp(root, camera_index, backend, model)
    root.mainloop()
