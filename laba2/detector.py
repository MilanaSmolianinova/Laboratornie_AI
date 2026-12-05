
import cv2
import numpy as np


class SIFTDetector:
    def __init__(self):
        self.sift = cv2.SIFT_create(nfeatures=1500)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

        self.sample = None
        self.sample_gray = None
        self.sample_kp = None
        self.sample_des = None

    def set_sample(self, image):
        self.sample = image.copy()

        self.sample_gray = cv2.cvtColor(
            self.sample, cv2.COLOR_BGR2GRAY
        )

        self.sample_kp, self.sample_des = (
            self.sift.detectAndCompute(
                self.sample_gray, None
            )
        )

        return len(self.sample_kp)

    def process(
        self,
        scene,
        show_keypoints=False,
        show_matches=False
    ):
        result = scene.copy()

        if self.sample_des is None:
            return result, "Сначала загрузите образец"

        gray = cv2.cvtColor(
            scene, cv2.COLOR_BGR2GRAY
        )

        scene_kp, scene_des = (
            self.sift.detectAndCompute(gray, None)
        )

        if show_keypoints:
            result = cv2.drawKeypoints(
                scene,
                scene_kp,
                None,
                color=(255, 0, 0),
                flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT
            )

        if scene_des is None or len(scene_des) < 2:
            return result, "Недостаточно ключевых точек"

        pairs = self.matcher.knnMatch(
            self.sample_des,
            scene_des,
            k=2
        )

        good = []

        for pair in pairs:
            if len(pair) == 2:
                m, n = pair

                if m.distance < 0.75 * n.distance:
                    good.append(m)

        if len(good) < 10:
            return result, (
                f"Объект не найден. Совпадений: {len(good)}"
            )

        src_points = np.float32([
            self.sample_kp[m.queryIdx].pt
            for m in good
        ]).reshape(-1, 1, 2)

        dst_points = np.float32([
            scene_kp[m.trainIdx].pt
            for m in good
        ]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(
            src_points,
            dst_points,
            cv2.RANSAC,
            5.0
        )

        if H is None or mask is None:
            return result, "Положение объекта не определено"

        inlier_mask = mask.ravel().astype(bool)
        inliers = int(np.count_nonzero(inlier_mask))

        if inliers < 6:
            return result, (
                f"Недостаточно подтверждений: {inliers}"
            )

        h, w = self.sample_gray.shape

        corners = np.float32([
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1]
        ]).reshape(-1, 1, 2)

        projected = cv2.perspectiveTransform(
            corners, H
        )

        if not np.isfinite(projected).all():
            return result, "Некорректное положение объекта"

        polygon = projected.reshape(4, 2).astype(
            np.float32
        )

        area = abs(cv2.contourArea(polygon))
        scene_area = scene.shape[0] * scene.shape[1]

        if (
            area < 10
            or area > scene_area * 0.95
            or not cv2.isContourConvex(polygon)
        ):
            return result, "Геометрия объекта не подтверждена"

        cv2.polylines(
            result,
            [np.int32(np.round(projected))],
            True,
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )

        status = (
            f"Объект найден! "
            f"Совпадений: {len(good)}, "
            f"подтверждено: {inliers}"
        )

        if show_matches:
            confirmed = [
                m for m, valid in zip(good, inlier_mask)
                if valid
            ]

            # Слева образец, справа сцена.
            # Линии связывают подтверждённые точки.
            result = cv2.drawMatches(
                self.sample,
                self.sample_kp,
                result,
                scene_kp,
                confirmed[:80],
                None,
                matchColor=(100, 180, 255),
                singlePointColor=(255, 0, 0),
                flags=(
                    cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS
                )
            )

        return result, status
