import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2

from face_detector import FaceEyeDetector
from image_utils import (
    load_image,
    save_image,
    resize_image,
    display_image
)


PANEL_W = 560
PANEL_H = 420


class FaceDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Лабораторная работа №1 — поиск лиц и глаз")
        self.root.geometry("1220x700")
        self.root.minsize(1000, 600)

        try:
            self.detector = FaceEyeDetector()
        except Exception as ex:
            messagebox.showerror("Ошибка загрузки каскадов", str(ex))
            raise

        self.camera = None
        self.camera_running = False
        self.after_id = None
        self.image = None
        self.result = None
        self.last_time = None

        self.find_eyes = tk.BooleanVar(value=True)
        self.mirror = tk.BooleanVar(value=True)
        self.status = tk.StringVar(
            value="Загрузите изображение или включите камеру."
        )

        self.create_interface()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ================= ИНТЕРФЕЙС =================
    def create_interface(self):
        tk.Label(
            self.root,
            text="Распознавание лиц и глаз (каскады Хаара, OpenCV)",
            font=("Arial", 19, "bold")
        ).pack(pady=12)

        toolbar = tk.Frame(self.root)
        toolbar.pack(pady=6)

        buttons = [
            ("Загрузить изображение", self.load_from_file),
            ("Запустить камеру", self.start_camera),
            ("Остановить камеру", self.stop_camera),
            ("Сохранить результат", self.save_result),
        ]

        for text, command in buttons:
            tk.Button(
                toolbar, text=text, command=command,
                width=20, height=2
            ).pack(side=tk.LEFT, padx=4)

        settings = tk.Frame(self.root)
        settings.pack(pady=6)

        tk.Checkbutton(
            settings, text="Искать глаза",
            variable=self.find_eyes,
            command=self.refresh_static
        ).pack(side=tk.LEFT, padx=15)

        tk.Checkbutton(
            settings, text="Зеркальное отображение камеры",
            variable=self.mirror
        ).pack(side=tk.LEFT, padx=15)

        content = tk.Frame(self.root)
        content.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

        self.original_label = self._panel(
            content, "Исходное изображение"
        )
        self.result_label = self._panel(
            content, "Результат распознавания"
        )

        tk.Label(
            self.root, textvariable=self.status,
            anchor="w", font=("Arial", 12),
            relief=tk.SUNKEN, padx=10
        ).pack(side=tk.BOTTOM, fill=tk.X, pady=5)

    def _panel(self, parent, title):
        frame = tk.Frame(parent)
        frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        tk.Label(
            frame, text=title, font=("Arial", 12, "bold")
        ).pack(pady=5)

        box = tk.Frame(
            frame, width=PANEL_W, height=PANEL_H, bg="#dddddd"
        )
        box.pack()
        box.pack_propagate(False)

        label = tk.Label(box, text="Нет изображения", bg="#dddddd")
        label.pack(fill=tk.BOTH, expand=True)
        return label

    def show(self, original, result):
        display_image(original, self.original_label, PANEL_W, PANEL_H)
        display_image(result, self.result_label, PANEL_W, PANEL_H)

    # ================= ИЗОБРАЖЕНИЕ ИЗ ФАЙЛА =================
    def load_from_file(self):
        self.stop_camera()

        path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp"),
                ("Все файлы", "*.*")
            ]
        )

        if not path:
            return

        try:
            self.image = resize_image(load_image(path))
            self.process_static()
        except Exception as ex:
            messagebox.showerror("Ошибка", str(ex))

    def process_static(self):
        start = time.perf_counter()
        self.result, faces, eyes = self.detector.detect(
            self.image, self.find_eyes.get()
        )
        ms = (time.perf_counter() - start) * 1000

        self.show(self.image, self.result)
        self.status.set(
            f"Лиц найдено: {faces}   |   Глаз найдено: {eyes}   |   "
            f"Время обработки: {ms:.0f} мс"
        )

    def refresh_static(self):
        if not self.camera_running and self.image is not None:
            self.process_static()

    # ================= ВЕБ-КАМЕРА =================
    def start_camera(self):
        if self.camera_running:
            return

        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            messagebox.showerror(
                "Ошибка",
                "Не удалось открыть веб-камеру.\n\n"
                "На Mac: Системные настройки → Конфиденциальность "
                "и безопасность → Камера — разрешите доступ "
                "Терминалу или Visual Studio Code и перезапустите их."
            )
            return

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.camera_running = True
        self.last_time = time.perf_counter()
        self.status.set("Камера запущена...")
        self.update_camera()

    def update_camera(self):
        if not self.camera_running:
            return

        try:
            ok, frame = self.camera.read()

            if ok and frame is not None:
                if self.mirror.get():
                    frame = cv2.flip(frame, 1)

                frame = resize_image(frame, max_side=640)
                self.image = frame
                self.result, faces, eyes = self.detector.detect(
                    frame, self.find_eyes.get()
                )
                self.show(frame, self.result)

                now = time.perf_counter()
                fps = 1.0 / max(now - self.last_time, 1e-6)
                self.last_time = now

                self.status.set(
                    f"Камера   |   Лиц найдено: {faces}   |   "
                    f"Глаз найдено: {eyes}   |   {fps:.1f} кадр/с"
                )
        except Exception as ex:
            self.stop_camera()
            messagebox.showerror("Ошибка камеры", str(ex))
            return

        self.after_id = self.root.after(15, self.update_camera)

    def stop_camera(self):
        was_running = self.camera_running
        self.camera_running = False

        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        if self.camera is not None:
            self.camera.release()
            self.camera = None

        if was_running:
            self.status.set("Камера остановлена.")

    # ================= СОХРАНЕНИЕ =================
    def save_result(self):
        if self.result is None:
            messagebox.showwarning(
                "Внимание", "Сначала получите результат распознавания."
            )
            return

        path = filedialog.asksaveasfilename(
            title="Сохранить результат",
            defaultextension=".png",
            initialfile="result.png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")]
        )

        if path:
            try:
                save_image(path, self.result)
                self.status.set(f"Результат сохранён: {path}")
            except Exception as ex:
                messagebox.showerror("Ошибка", str(ex))

    def on_close(self):
        self.stop_camera()
        self.root.destroy()
