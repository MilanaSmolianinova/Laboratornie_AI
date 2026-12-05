
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from contour_analyzer import ContourAnalyzer
from image_utils import load_image, resize_image, show_image

from ocr_recognizer import OCRRecognizer



class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Лабораторная работа №3 — Контурный анализ")
        self.root.geometry("1250x800")
        self.root.minsize(950, 650)

        self.analyzer = ContourAnalyzer()
        self.ocr = OCRRecognizer()
        self.ocr_image = None
        self.ocr_language = tk.StringVar(value="rus")
        self.image = None
        self.stages = {}

        self.status = tk.StringVar(
            value="Загрузите изображение с печатным текстом."
        )

        self.create_interface()

    def create_interface(self):
        tk.Label(
            self.root,
            text="Контурный анализ и распознавание текста",
            font=("Arial", 19, "bold")
        ).pack(pady=12)

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(
            fill=tk.BOTH,
            expand=True,
            padx=12,
            pady=8
        )

        self.contour_tab = ttk.Frame(self.tabs)
        self.ocr_tab = ttk.Frame(self.tabs)

        self.tabs.add(
            self.contour_tab,
            text="Часть 1 — Контурный анализ"
        )

        self.tabs.add(
            self.ocr_tab,
            text="Часть 2 — Распознавание текста"
        )

        self.create_contour_tab()
        self.create_ocr_tab()

        tk.Label(
            self.root,
            textvariable=self.status,
            relief=tk.SUNKEN,
            anchor="w",
            font=("Arial", 10),
            padx=10
        ).pack(fill=tk.X, side=tk.BOTTOM)

    def create_contour_tab(self):
        toolbar = tk.Frame(self.contour_tab)
        toolbar.pack(pady=10)

        tk.Button(
            toolbar,
            text="Загрузить изображение",
            width=22,
            height=2,
            command=self.load_contour_image
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            toolbar,
            text="Обработать изображение",
            width=22,
            height=2,
            command=self.process_contours
        ).pack(side=tk.LEFT, padx=5)

        tk.Label(
            toolbar,
            text="Этап:"
        ).pack(side=tk.LEFT, padx=8)

        self.stage_combo = ttk.Combobox(
            toolbar,
            state="readonly",
            width=27
        )

        self.stage_combo.pack(side=tk.LEFT, padx=5)
        self.stage_combo.bind(
            "<<ComboboxSelected>>",
            self.show_selected_stage
        )

        content = tk.Frame(self.contour_tab)
        content.pack(
            fill=tk.BOTH,
            expand=True,
            padx=10,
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
            text="Исходное изображение",
            font=("Arial", 12, "bold")
        ).pack(pady=5)

        self.source_label = tk.Label(
            left,
            bg="#dddddd",
            text="Загрузите изображение"
        )

        self.source_label.pack(
            fill=tk.BOTH,
            expand=True,
            padx=5,
            pady=5
        )

        tk.Label(
            right,
            text="Выбранный этап обработки",
            font=("Arial", 12, "bold")
        ).pack(pady=5)

        self.result_label = tk.Label(
            right,
            bg="#dddddd",
            text="Результат появится здесь"
        )

        self.result_label.pack(
            fill=tk.BOTH,
            expand=True,
            padx=5,
            pady=5
        )


    def create_ocr_tab(self):
        toolbar = tk.Frame(self.ocr_tab)
        toolbar.pack(pady=12)

        tk.Button(
            toolbar,
            text="Загрузить изображение",
            width=22,
            height=2,
            command=self.load_ocr_image
        ).pack(side=tk.LEFT, padx=5)

        tk.Label(
            toolbar,
            text="Язык распознавания:"
        ).pack(side=tk.LEFT, padx=10)

        language_combo = ttk.Combobox(
            toolbar,
            textvariable=self.ocr_language,
            values=["rus", "eng", "rus+eng"],
            state="readonly",
            width=12
        )
        language_combo.pack(side=tk.LEFT, padx=5)

        tk.Button(
            toolbar,
            text="Распознать текст",
            width=22,
            height=2,
            command=self.recognize_text
        ).pack(side=tk.LEFT, padx=5)

        tk.Label(
            self.ocr_tab,
            text="Исходное изображение и результат OCR",
            font=("Arial", 12, "bold")
        ).pack(pady=8)

        self.ocr_result_label = tk.Label(
            self.ocr_tab,
            bg="#dddddd",
            text="Загрузите изображение с печатным текстом"
        )
        self.ocr_result_label.pack(
            fill=tk.BOTH,
            expand=True,
            padx=15,
            pady=5
        )

        tk.Label(
            self.ocr_tab,
            text="Распознанный текст:",
            font=("Arial", 11, "bold")
        ).pack(anchor="w", padx=15, pady=5)

        self.ocr_text = tk.Text(
            self.ocr_tab,
            height=7,
            font=("Arial", 11),
            wrap=tk.WORD
        )
        self.ocr_text.pack(
            fill=tk.X,
            padx=15,
            pady=(0, 10)
        )


    def load_contour_image(self):
        path = filedialog.askopenfilename(
            title="Выберите изображение с текстом",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp"),
                ("Все файлы", "*.*")
            ]
        )

        if not path:
            return

        try:
            self.image = resize_image(
                load_image(path)
            )

            self.stages = {}
            self.stage_combo["values"] = []
            self.stage_combo.set("")

            self.result_label.configure(
                image="",
                text="Нажмите «Обработать изображение»"
            )
            self.result_label.image = None

            show_image(
                self.image,
                self.source_label
            )

            self.status.set(
                "Изображение загружено. "
                "Нажмите «Обработать изображение»."
            )

        except Exception as ex:
            messagebox.showerror(
                "Ошибка",
                str(ex)
            )

    def process_contours(self):
        if self.image is None:
            messagebox.showwarning(
                "Внимание",
                "Сначала загрузите изображение."
            )
            return

        try:
            self.stages, stats = self.analyzer.process(
                self.image
            )

            names = list(self.stages.keys())

            self.stage_combo["values"] = names
            self.stage_combo.current(len(names) - 1)

            self.show_selected_stage()

            self.status.set(
                f"Найдено контуров: {stats['all']}. "
                f"После фильтрации: {stats['filtered']}. "
                f"Точек при уравнивании: {stats['points']}."
            )

        except Exception as ex:
            messagebox.showerror(
                "Ошибка обработки",
                str(ex)
            )

    def show_selected_stage(self, event=None):
        name = self.stage_combo.get()

        if name in self.stages:
            show_image(
                self.stages[name],
                self.result_label
            )
    
    def load_ocr_image(self):
        path = filedialog.askopenfilename(
            title="Выберите изображение с текстом",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp"),
                ("Все файлы", "*.*")
            ]
        )

        if not path:
            return

        try:
            self.ocr_image = resize_image(
                load_image(path)
            )

            show_image(
                self.ocr_image,
                self.ocr_result_label
            )

            self.ocr_text.delete("1.0", tk.END)

            self.status.set(
                "Изображение загружено. Выберите язык и "
                "нажмите «Распознать текст»."
            )

        except Exception as ex:
            messagebox.showerror("Ошибка", str(ex))

    def recognize_text(self):
        if self.ocr_image is None:
            messagebox.showwarning(
                "Внимание",
                "Сначала загрузите изображение."
            )
            return

        try:
            text, result = self.ocr.recognize(
                self.ocr_image,
                language=self.ocr_language.get()
            )

            show_image(
                result,
                self.ocr_result_label
            )

            self.ocr_text.delete("1.0", tk.END)
            self.ocr_text.insert(
                tk.END,
                text if text else "Текст не найден"
            )

            self.status.set(
                f"OCR завершён. Язык: "
                f"{self.ocr_language.get()}. "
                f"Символов распознано: {len(text)}."
            )

        except Exception as ex:
            messagebox.showerror(
                "Ошибка распознавания",
                str(ex)
            )

