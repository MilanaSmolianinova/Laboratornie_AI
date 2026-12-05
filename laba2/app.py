
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2

from detector import SIFTDetector
from image_utils import (
    load_image,
    resize_image,
    display_image
)


class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Лабораторная работа №2 — SIFT")
        self.root.geometry("1250x780")
        self.root.minsize(950, 650)

        self.detector = SIFTDetector()

        self.scene = None
        self.camera = None
        self.camera_running = False
        self.after_id = None

        self.show_keypoints = tk.BooleanVar(value=True)
        self.show_matches = tk.BooleanVar(value=True)

        self.status = tk.StringVar(
            value="Загрузите изображение-образец."
        )

        self.create_interface()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.on_close
        )

    def create_interface(self):
        tk.Label(
            self.root,
            text="Поиск объектов с помощью алгоритма SIFT",
            font=("Arial", 19, "bold")
        ).pack(pady=12)

        toolbar = tk.Frame(self.root)
        toolbar.pack(pady=8)

        buttons = [
            ("Загрузить образец", self.load_sample),
            ("Загрузить сцену", self.load_scene),
            ("Найти объект", self.find_on_image),
            ("Запустить камеру", self.start_camera),
            ("Остановить камеру", self.stop_camera)
        ]

        for text, command in buttons:
            tk.Button(
                toolbar,
                text=text,
                command=command,
                width=19,
                height=2
            ).pack(side=tk.LEFT, padx=4)

        settings = tk.Frame(self.root)
        settings.pack(pady=8)

        tk.Checkbutton(
            settings,
            text="Показывать ключевые точки",
            variable=self.show_keypoints,
            command=self.refresh_static
        ).pack(side=tk.LEFT, padx=15)

        tk.Checkbutton(
            settings,
            text="Показывать линии совпадений",
            variable=self.show_matches,
            command=self.refresh_static
        ).pack(side=tk.LEFT, padx=15)

        content = tk.Frame(self.root)
        content.pack(
            fill=tk.BOTH,
            expand=True,
            padx=15,
            pady=5
        )

        left = tk.Frame(content)
        left.pack(
            side=tk.LEFT,
            fill=tk.BOTH,
            expand=True
        )

        right = tk.Frame(content)
        right.pack(
            side=tk.LEFT,
            fill=tk.BOTH,
            expand=True
        )

        tk.Label(
            left,
            text="Изображение-образец",
            font=("Arial", 12, "bold")
        ).pack(pady=5)

        self.sample_label = tk.Label(
            left,
            text="Загрузите образец",
            bg="#dddddd",
            width=40,
            height=22
        )

        self.sample_label.pack(
            fill=tk.BOTH,
            expand=True,
            padx=5
        )

        tk.Label(
            right,
            text="Сцена / результат распознавания",
            font=("Arial", 12, "bold")
        ).pack(pady=5)

        self.result_label = tk.Label(
            right,
            text="Загрузите сцену или включите камеру",
            bg="#dddddd",
            width=40,
            height=22
        )

        self.result_label.pack(
            fill=tk.BOTH,
            expand=True,
            padx=5
        )

        tk.Label(
            self.root,
            textvariable=self.status,
            anchor="w",
            font=("Arial", 11),
            relief=tk.SUNKEN,
            padx=10
        ).pack(
            side=tk.BOTTOM,
            fill=tk.X,
            pady=5
        )

    def choose_image(self, title):
        return filedialog.askopenfilename(
            title=title,
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp"),
                ("Все файлы", "*.*")
            ]
        )

    def load_sample(self):
        path = self.choose_image(
            "Выберите изображение-образец"
        )

        if not path:
            return

        try:
            image = resize_image(
                load_image(path)
            )

            count = self.detector.set_sample(image)

            display_image(
                image,
                self.sample_label
            )

            self.status.set(
                f"Образец загружен. "
                f"Ключевых точек: {count}"
            )

            if count < 4:
                messagebox.showwarning(
                    "Предупреждение",
                    "На образце слишком мало ключевых точек."
                )

            if self.scene is not None:
                self.refresh_static()

        except Exception as ex:
            messagebox.showerror(
                "Ошибка",
                str(ex)
            )

    def load_scene(self):
        self.stop_camera()

        path = self.choose_image(
            "Выберите изображение сцены"
        )

        if not path:
            return

        try:
            self.scene = resize_image(
                load_image(path)
            )

            display_image(
                self.scene,
                self.result_label
            )

            self.status.set(
                "Сцена загружена. Нажмите «Найти объект»."
            )

        except Exception as ex:
            messagebox.showerror(
                "Ошибка",
                str(ex)
            )

    def process_and_show(self, image):
        result, status = self.detector.process(
            image,
            show_keypoints=self.show_keypoints.get(),
            show_matches=self.show_matches.get()
        )

        display_image(
            result,
            self.result_label
        )

        self.status.set(status)

    def find_on_image(self):
        if self.detector.sample_des is None:
            messagebox.showwarning(
                "Внимание",
                "Сначала загрузите образец."
            )
            return

        if self.scene is None:
            messagebox.showwarning(
                "Внимание",
                "Сначала загрузите сцену."
            )
            return

        try:
            self.process_and_show(self.scene)

        except Exception as ex:
            messagebox.showerror(
                "Ошибка распознавания",
                str(ex)
            )

    def refresh_static(self):
        if self.camera_running:
            return

        if (
            self.scene is not None
            and self.detector.sample_des is not None
        ):
            self.find_on_image()

    def start_camera(self):
        if self.detector.sample_des is None:
            messagebox.showwarning(
                "Внимание",
                "Сначала загрузите образец."
            )
            return

        self.stop_camera()

        self.camera = cv2.VideoCapture(
            0
        )

        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None

            messagebox.showerror(
                "Ошибка",
                "Не удалось открыть веб-камеру."
            )
            return

        self.camera.set(
            cv2.CAP_PROP_FRAME_WIDTH, 640
        )
        self.camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT, 480
        )

        self.camera_running = True
        self.update_camera()

    def update_camera(self):
        if not self.camera_running:
            return

        try:
            ok, frame = self.camera.read()

            if ok and frame is not None:
                frame = resize_image(
                    frame,
                    max_side=640
                )

                self.process_and_show(frame)

        except Exception as ex:
            self.stop_camera()

            messagebox.showerror(
                "Ошибка камеры",
                str(ex)
            )
            return

        if self.camera_running:
            self.after_id = self.root.after(
                30,
                self.update_camera
            )

    def stop_camera(self):
        self.camera_running = False

        if self.after_id is not None:
            self.root.after_cancel(
                self.after_id
            )
            self.after_id = None

        if self.camera is not None:
            self.camera.release()
            self.camera = None

    def on_close(self):
        self.stop_camera()
        self.root.destroy()
