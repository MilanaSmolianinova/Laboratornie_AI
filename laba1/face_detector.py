import os

import cv2


CASCADES_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "cascades"
)


class FaceEyeDetector:
    """Поиск лиц и глаз с помощью каскадов Хаара."""

    def __init__(self):
        self.face_cascade = self._load(
            "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = self._load(
            "haarcascade_eye.xml"
        )

    @staticmethod
    def _load(file_name):
        path = os.path.join(CASCADES_DIR, file_name)

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Не найден файл каскада: {path}"
            )

        cascade = cv2.CascadeClassifier(path)

        if cascade.empty():
            raise ValueError(
                f"Не удалось загрузить каскад: {file_name}"
            )

        return cascade

    def detect(self, image, find_eyes=True):
        """
        Находит лица и глаза на изображении.
        Возвращает изображение с рамками,
        число лиц и число глаз.
        """
        result = image.copy()

        # 1. Перевод в оттенки серого и выравнивание яркости
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        # 2. Поиск лиц на всём изображении
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        eyes_count = 0

        for (x, y, w, h) in faces:
            # лицо — зелёная рамка
            cv2.rectangle(
                result, (x, y), (x + w, y + h),
                (0, 200, 0), 3
            )

            if not find_eyes:
                continue

            # 3. Глаза ищем только в верхней половине лица
            roi = gray[y:y + h // 2 + h // 10, x:x + w]

            eyes = self.eye_cascade.detectMultiScale(
                roi,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(max(15, w // 10), max(15, w // 10))
            )

            # оставляем не больше двух самых крупных
            eyes = sorted(
                eyes, key=lambda e: e[2] * e[3], reverse=True
            )[:2]

            for (ex, ey, ew, eh) in eyes:
                # координаты глаза переводим из области лица в кадр
                cv2.rectangle(
                    result,
                    (x + ex, y + ey),
                    (x + ex + ew, y + ey + eh),
                    (255, 120, 0), 2
                )
                eyes_count += 1

        return result, len(faces), eyes_count
