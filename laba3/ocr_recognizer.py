
import os
import shutil

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont


class OCRRecognizer:
    def __init__(self):
        # Путь к Tesseract: работает и в Windows, и в macOS
        candidates = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            "/opt/homebrew/bin/tesseract",   # macOS (Apple Silicon)
            "/usr/local/bin/tesseract",      # macOS (Intel)
            shutil.which("tesseract"),
        ]
        for path in candidates:
            if path and os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                break

    def recognize(self, image, language="rus"):
        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        # Подготавливаем изображение для OCR
        processed = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]

        # Распознаём печатный текст
        text = pytesseract.image_to_string(
            processed,
            lang=language,
            config="--psm 3"
        ).strip()

        print("\n" + "=" * 50)
        print("Язык:", language)
        print("Распознанный текст:")
        print(text if text else "(текст не найден)")
        print("=" * 50)

        # Формируем изображение: оригинал + текст справа
        h, w = image.shape[:2]
        panel_width = max(500, w)

        canvas = Image.new(
            "RGB",
            (w + panel_width, max(h, 450)),
            "white"
        )

        original = Image.fromarray(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        )

        canvas.paste(original, (0, 0))

        draw = ImageDraw.Draw(canvas)

        # Шрифт с кириллицей: Windows или macOS
        font_paths = [
            r"C:\Windows\Fonts\arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ]
        font = title_font = None
        for font_path in font_paths:
            try:
                font = ImageFont.truetype(font_path, 22)
                title_font = ImageFont.truetype(font_path, 25)
                break
            except OSError:
                continue
        if font is None:
            font = ImageFont.load_default()
            title_font = font

        x = w + 20
        y = 20

        draw.text(
            (x, y),
            "Распознанный текст:",
            font=title_font,
            fill="black"
        )

        y += 45

        for paragraph in (text or "Текст не найден").splitlines():
            words = paragraph.split()
            line = ""

            if not words:
                y += 28
                continue

            for word in words:
                candidate = (line + " " + word).strip()

                if (
                    draw.textbbox(
                        (0, 0), candidate, font=font
                    )[2] > panel_width - 40
                    and line
                ):
                    draw.text(
                        (x, y), line,
                        font=font, fill="black"
                    )
                    y += 30
                    line = word
                else:
                    line = candidate

            if line:
                draw.text(
                    (x, y), line,
                    font=font, fill="black"
                )
                y += 30

        result = cv2.cvtColor(
            np.array(canvas),
            cv2.COLOR_RGB2BGR
        )

        return text, result
