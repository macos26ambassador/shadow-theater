import cv2
import mediapipe as mp
import numpy as np
import math
import time
import random
from tf_keras.models import load_model
from config import *


handsDetector = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1, min_detection_confidence=MIN_DETECTION_CONF, min_tracking_confidence=MIN_DETECTION_CONF) # создаём основной детектор для рук, максимальное число в кадре - 2

model = load_model("keras_Model.h5", compile=False) # подгружаем модельку-классификатор
play_class = random.sample(CLASS_NAMES, NUM_CLASSES) # выбираем случайный набор из 9 классов
current_class = 0 # индекс текущего элемента в списке play_class
current_state = 0 # статус игры: 0 - идёт, 1 - победа, 2 - поражение

cap = cv2.VideoCapture(CAMERA) # снимаем видеопоток
cap.set(cv2.CAP_PROP_FRAME_WIDTH, X_SCREEN)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Y_SCREEN) # задаём размеры окна

connections = list(mp.solutions.hands.HAND_CONNECTIONS) # встроенные в mediapipe пары точек руки, которые нужно соединить линиями
connections.extend(NEW_CONNECTIONS) # мои пары точек, которые нужно соединить линиями


def preprocess(mask): # подготовить изображение для keras, эта функция написана Claude
    h, w = mask.shape
    s = min(h, w)
    x0 = (w - s) // 2
    crop = mask[:, x0:x0 + s]
    img = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = img.astype(np.float32) / 127.5 - 1.0
    return img[np.newaxis]


time_start = time.time() # засекаем время старта игры
while cap.isOpened():
    ret, frame = cap.read()
    if cv2.waitKey(1) & 0xFF == ord('q') or not ret: # завершаем по клафише q
        break

    flipped = cv2.flip(frame, 1) # отзеркаливаем кадр
    h, w = flipped.shape[:2] # получаем размеры изображения

    rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB) # преобразуем в RGB
    results = handsDetector.process(rgb) # обрабатываем и находим руки

    result = np.full((h, w), 255, dtype=np.uint8) # создаём полностью белую маску

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            points = []
            for lm in hand_landmarks.landmark:
                points.append([int(lm.x * w), int(lm.y * h), int(lm.z * w)]) # создаём массив из относительных координат каждой из точек

            dx = points[5][0] - points[0][0]
            dy = points[5][1] - points[0][1]
            dz = points[5][2] - points[0][2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz) # вычисляем 3д расстояние между запястьем и основанием указательного пальца
            thikness = max(MIN_THICKNESS, int((dist / h) * THICKNESS_KEF)) # рассчитываем толщину линий (пальцев)

            for start, end in connections:
                cv2.line(result, (points[start][0], points[start][1]),(points[end][0], points[end][1]), 0, thickness=thikness) # проводим нужные линии

            polygon_points = []
            for i in PTS:
                polygon_points.append([points[i][0], points[i][1]]) # формируем точки для многоугольника ладони
            cv2.fillPoly(result, [np.array(polygon_points, dtype=np.int32)], 0)

            for p in points:
                cv2.circle(result, (p[0], p[1]), thikness//2, 0, -1) # рисуем окружности на месте точек

        if current_state == 0: # отслеживаем игровой статус
            prediction = model(preprocess(result), training=False).numpy()[0] # модель предсказывает класс текущей фигуры
            index = int(np.argmax(prediction)) # находим индекс наиболее вероятного класса для текущей фигуры
            if CLASS_NAMES[index] == play_class[current_class] and prediction[index] >= MIN_CONF: # проверяем соответствие класса и прохождение порога уверенности
                current_class += 1 # переходим к следующему эелементу списка play_class
                time_start = time.time() # сбрасываем время
                if current_class == NUM_CLASSES:
                    current_state = 1 # если дошли до конца списка, то меняем статус на победу


    if current_state == 0: # отслеживаем игровой статус
        cur_image = cv2.imread(f"{play_class[current_class]}.png") # загружаем изображение с примером нужной фигуры
        cur_image = cv2.cvtColor(cur_image, cv2.COLOR_BGR2GRAY) # преобразуем в одноканальное изобраение
        h_cur, w_cur = cur_image.shape
        y_offset = h - h_cur
        x_offset = w - w_cur
        result[y_offset:h, x_offset:w] = cur_image # вставляем в правый нижний угол
        cv2.putText(result, "Example of the figure", TEXT3, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 3) # пишем текст

        left = TIME_LIMIT - int(time.time() - time_start) # считаем оставшееся время
        if left <= 0:
            current_state = 2 # если время закончилось, меняем статус на победу
        else:
            cv2.putText(result, f"Show a {play_class[current_class]} with your hands",TEXT1, cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2) # печатаем инчтрукцию на экране
            cv2.putText(result, f"Time left: {left}",TEXT2, cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2) # пишем оставшееся время
    elif current_state == 1:
        cv2.putText(result, "You win!", TEXT1, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3) # поздравляем в случае победы
    elif current_state == 2:
        cv2.putText(result, "You lose!", TEXT1, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3) # сообщаем в случае ничьи

    cv2.imshow("Shadow theatre", result) # показываем результат на экране


handsDetector.close() # освобождаем ресурсы и закрываем программу
cap.release()
cv2.destroyAllWindows()