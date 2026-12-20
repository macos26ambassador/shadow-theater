import cv2
import mediapipe as mp
import numpy as np
import math
import time
import random
from tf_keras.models import load_model
from config import *
from playsound3 import playsound


handsDetector = mp.solutions.hands.Hands(max_num_hands=4, model_complexity=1, min_detection_confidence=MIN_DETECTION_CONF, min_tracking_confidence=MIN_DETECTION_CONF) # создаём основной детектор для рук, максимальное число в кадре - 2

model = load_model("keras_Model.h5", compile=False) # подгружаем модельку-классификатор
play_list = random.sample(CLASS_NAMES, NUM_CLASSES) # формируем список фигур, которые нужно показать обоим игрокам
play_class = [play_list, play_list] # список для отслеживания положения каждого из игроков в списке фигур
current_class = [0, 0] # индекс текущего элемента в списке play_class
current_state = -1 # -1: экран правил, 0: идет игра, 1: победил 1-й, 2: победил 2-й
final_time = 0 # устанавливаем значение времени финиша нулём, чтобы пересчитывать в конце только в случае если его значение всё ещё 0

cap = cv2.VideoCapture(CAMERA) # снимаем видеопоток
cap.set(cv2.CAP_PROP_FRAME_WIDTH, X_SCREEN)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Y_SCREEN) # задаём размеры окна

connections = list(mp.solutions.hands.HAND_CONNECTIONS) # встроенные в mediapipe пары точек руки, которые нужно соединить линиями
connections.extend(NEW_CONNECTIONS) # мои пары точек, которые нужно соединить линиями

def PVP(all_hands):
    hands_pvp = [[], []]
    for hand in all_hands:
        if hand.landmark[0].x <= 0.5:
            hands_pvp[0].append(hand)
        else:
            hands_pvp[1].append(hand)
    return hands_pvp



def preprocess(mask): # подготовить изображение для keras
    h, w = mask.shape
    s = min(h, w)
    x0 = (w - s) // 2
    crop = mask[:, x0:x0 + s]
    img = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = img.astype(np.float32) / 127.5 - 1.0
    return img[np.newaxis]


match_start = time.time() # засекаем время старта игры
sound = playsound("No_batidao.mp3", block=False) # запускаем музыку игры
while cap.isOpened():
    ret, frame = cap.read()
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord(' ') and current_state == -1:  # старт игры на пробел
        current_state = 0
        match_start = time.time()  # запускаем таймер ровно в момент старта
    if key == ord('r') and current_state in [1, 2]:  # рестарт на R после победы
        sound.stop() # останавливаем музыку победы
        sound = playsound("No_batidao.mp3", block=False) # запускаем музыку игры
        play_list = random.sample(CLASS_NAMES, NUM_CLASSES)
        play_class = [play_list, play_list]
        current_class = [0, 0]
        current_state = 0
        match_start = time.time()
        final_time = 0

    flipped = cv2.flip(frame, 1) # отзеркаливаем кадр
    h, w = flipped.shape[:2] # получаем размеры изображения

    rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB) # преобразуем в RGB
    results = handsDetector.process(rgb) # обрабатываем и находим руки

    result = [np.full((h, w // 2), 255, dtype=np.uint8), np.full((h, w // 2), 255, dtype=np.uint8)] # создаём две полностью белых маски
    if results.multi_hand_landmarks:
        hands_pvp = PVP(results.multi_hand_landmarks)
    else:
        hands_pvp = [[],[]]
    for num in range(2):
        for hand_landmarks in hands_pvp[num]:
            points = []
            for lm in hand_landmarks.landmark:
                points.append([int(lm.x * w) - num * (w // 2), int(lm.y * h), int(lm.z * w)]) # создаём массив из относительных координат каждой из точек

            dx = points[5][0] - points[0][0]
            dy = points[5][1] - points[0][1]
            dz = points[5][2] - points[0][2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz) # вычисляем 3D расстояние между запястьем и основанием указательного пальца
            thikness = max(MIN_THICKNESS, int((dist / h) * THICKNESS_KEF)) # рассчитываем толщину линий (пальцев)

            for start, end in connections:
                cv2.line(result[num], (points[start][0], points[start][1]),(points[end][0], points[end][1]), 0, thickness=thikness) # проводим нужные линии

            polygon_points = []
            for i in PTS:
                polygon_points.append([points[i][0], points[i][1]]) # формируем точки для многоугольника ладони
            cv2.fillPoly(result[num], [np.array(polygon_points, dtype=np.int32)], 0)

            for p in points:
                cv2.circle(result[num], (p[0], p[1]), thikness//2, 0, -1) # рисуем окружности на месте точек

        if current_state == 0: # отслеживаем игровой статус
            prediction = model(preprocess(result[num]), training=False).numpy()[0] # модель предсказывает класс текущей фигуры
            index = int(np.argmax(prediction)) # находим индекс наиболее вероятного класса для текущей фигуры
            if CLASS_NAMES[index] == play_class[num][current_class[num]] and prediction[index] >= MIN_CONF: # проверяем соответствие класса и прохождение порога уверенности
                current_class[num] += 1 # переходим к следующему эелементу списка play_class
                if current_class[num] == NUM_CLASSES:
                    current_state = num +1 # если дошли до конца списка, то меняем статус на победу
                    sound.stop() # останавливаем музыку игры
                    sound = playsound("Champions.mp3", block=False) # запускаем музыку победы
        if current_state == 0: # отслеживаем игровой статус, он мог поменяться
            play_time = time.time() - match_start
            cur_image = cv2.imread(f"{play_class[num][current_class[num]]}.png") # загружаем изображение с примером нужной фигуры
            cur_image = cv2.cvtColor(cur_image, cv2.COLOR_BGR2GRAY) # преобразуем в одноканальное изображение
            h_cur, w_cur = cur_image.shape
            y_offset = h - h_cur
            x_offset = w//2 - w_cur
            result[num][y_offset:h, x_offset:(w // 2)] = cur_image # вставляем в правый нижний угол
            cv2.putText(result[num], "Example of the figure", TEXT3, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 3) # пишем текст
            cv2.putText(result[num], f"Show a {play_class[num][current_class[num]]} with your hands",TEXT1, cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2) # печатаем инчтрукцию на экране
            cv2.putText(result[num], f"Time: {play_time:.1f}s",TEXT2, cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2) # пишем оставшееся время
    full_screen = np.hstack((result[0], result[1]))  # склеиваем левый и правый холсты по горизонтали
    cv2.line(full_screen, (w // 2, 0), (w // 2, h), 0, 3)  # рисуем черную разделительную линию по центру

    if current_state == -1:
        full_screen[:] = 255
        cv2.rectangle(full_screen, (30, 30), (w - 30, h - 30), 0, 4)  # внешняя рамка
        cv2.putText(full_screen, "SHADOW THEATRE: PVP DUEL", (w // 2 - 280, h // 4), cv2.FONT_HERSHEY_SIMPLEX,
                    1.3, 0, 3)
        cv2.putText(full_screen, "1. Left player uses left side, Right player uses right side.",
                    (w // 2 - 420, h // 2 - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        cv2.putText(full_screen, "2. Show the target shadow figure with your hands.",
                    (w // 2 - 420, h // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        cv2.putText(full_screen, "3. First to complete all figures wins!", (w // 2 - 420, h // 2 + 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        cv2.putText(full_screen, "[ PRESS SPACE TO START ]", (w // 2 - 220, h - 100), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, 0, 3)
    elif current_state in [1, 2]:
        if not final_time:
            final_time = time.time() - match_start
        full_screen[:] = 255
        cv2.rectangle(full_screen, (30, 30), (w - 30, h - 30), 0, 6)
        winner_text = f"PLAYER {current_state} WINS!"
        cv2.putText(full_screen, winner_text, (w // 2 - 250, h // 2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 0, 4)
        cv2.putText(full_screen, f"Total time: {final_time:.1f}s", (w // 2 - 150, h // 2 + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
        cv2.putText(full_screen, "Press 'R' to play again or 'Q' to quit", (w // 2 - 280, h - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)


    cv2.imshow("Shadow theatre", full_screen)  # выводим общий кадр

handsDetector.close() # освобождаем ресурсы и закрываем программу
cap.release()
cv2.destroyAllWindows()
sound.stop()