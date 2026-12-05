# Лабораторная работа №1 — поиск лиц и глаз (Python + OpenCV)

## Запуск на Mac в Visual Studio Code
1. Откройте папку проекта: File → Open Folder… → FaceDetectionLR1.
2. Установите расширение «Python» (Microsoft), если его нет.
3. Терминал → New Terminal и выполните:
   python3 -m pip install -r requirements.txt
4. Нажмите F5 (или Run → Start Debugging).

## Запуск из Терминала
    cd путь/к/FaceDetectionLR1
    python3 -m pip install -r requirements.txt
    python3 main.py

## Структура
- main.py — точка входа
- app.py — интерфейс (Tkinter), загрузка изображений, веб-камера
- face_detector.py — поиск лиц и глаз каскадами Хаара
- image_utils.py — загрузка, сохранение и вывод изображений
- cascades/ — обученные каскады Хаара (XML)
