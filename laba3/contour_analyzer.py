
import cv2
import numpy as np


class ContourAnalyzer:
    def __init__(self, min_area=25, points_count=64):
        self.min_area = min_area
        self.points_count = points_count

    @staticmethod
    def equalize_contour(contour, count=64):
        """
        Уравнивание контура: равномерное распределение
        заданного числа точек по его периметру.
        """
        points = contour.reshape(-1, 2).astype(np.float32)

        if len(points) < 2:
            return contour.copy()

        # Замыкаем контур.
        closed = np.vstack([points, points[0]])

        segments = np.linalg.norm(
            np.diff(closed, axis=0),
            axis=1
        )

        distances = np.concatenate([
            [0],
            np.cumsum(segments)
        ])

        perimeter = distances[-1]

        if perimeter < 1e-6:
            return contour.copy()

        target = np.linspace(
            0, perimeter, count, endpoint=False
        )

        x = np.interp(target, distances, closed[:, 0])
        y = np.interp(target, distances, closed[:, 1])

        equalized = np.column_stack([x, y])

        return np.round(equalized).astype(
            np.int32
        ).reshape(-1, 1, 2)

    def process(self, image):
        stages = {}

        stages["1. Исходное изображение"] = image.copy()

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )
        stages["2. Оттенки серого"] = cv2.cvtColor(
            gray, cv2.COLOR_GRAY2BGR
        )

        # Тёмный текст становится белым на чёрном фоне.
        binary = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )[1]

        stages["3. Бинаризация"] = cv2.cvtColor(
            binary, cv2.COLOR_GRAY2BGR
        )

        # Удаляем мелкий шум морфологическим открытием.
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (2, 2)
        )

        cleaned = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, kernel
        )

        stages["4. Удаление шумов"] = cv2.cvtColor(
            cleaned, cv2.COLOR_GRAY2BGR
        )

        contours, _ = cv2.findContours(
            cleaned,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        all_contours = image.copy()

        cv2.drawContours(
            all_contours,
            contours,
            -1,
            (255, 0, 0),
            1
        )

        stages["5. Все контуры"] = all_contours

        h, w = image.shape[:2]
        image_area = h * w

        filtered = []

        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, cw, ch = cv2.boundingRect(contour)

            if area < self.min_area:
                continue

            if area > image_area * 0.8:
                continue

            if cw < 3 or ch < 5:
                continue

            filtered.append(contour)

        filtered_image = image.copy()

        cv2.drawContours(
            filtered_image,
            filtered,
            -1,
            (0, 180, 255),
            2
        )

        stages["6. Фильтрация контуров"] = filtered_image

        equalized_image = image.copy()

        for contour in filtered:
            equalized = self.equalize_contour(
                contour,
                self.points_count
            )

            cv2.drawContours(
                equalized_image,
                [equalized],
                -1,
                (255, 0, 255),
                1
            )

            for point in equalized.reshape(-1, 2)[::4]:
                cv2.circle(
                    equalized_image,
                    tuple(point),
                    2,
                    (0, 255, 255),
                    -1
                )

        stages["7. Уравнивание контуров"] = equalized_image

        result = image.copy()

        for contour in filtered:
            x, y, cw, ch = cv2.boundingRect(contour)

            cv2.rectangle(
                result,
                (x, y),
                (x + cw, y + ch),
                (0, 255, 0),
                2
            )

        stages["8. Результат с рамками"] = result

        statistics = {
            "all": len(contours),
            "filtered": len(filtered),
            "points": self.points_count
        }

        return stages, statistics
