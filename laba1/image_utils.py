import cv2
import numpy as np
from PIL import Image, ImageTk


def load_image(path):
    """Загрузка изображения, включая пути с русскими буквами."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Не удалось загрузить изображение.")

    return image


def save_image(path, image):
    """Сохранение изображения, включая пути с русскими буквами."""
    ext = "." + path.rsplit(".", 1)[-1] if "." in path else ".png"
    ok, buffer = cv2.imencode(ext, image)

    if not ok:
        raise ValueError("Не удалось сохранить изображение.")

    buffer.tofile(path)


def resize_image(image, max_side=900):
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))

    if scale < 1.0:
        return cv2.resize(
            image, None, fx=scale, fy=scale,
            interpolation=cv2.INTER_AREA
        )

    return image.copy()


def display_image(image, label, width, height):
    """Вывод изображения OpenCV в Label Tkinter."""
    if image is None:
        return

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    pil.thumbnail((width, height))

    photo = ImageTk.PhotoImage(pil)
    label.configure(image=photo, text="")
    label.image = photo
