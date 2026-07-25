import cv2
import cvzone
import numpy as np
import random
import math
from cvzone.HandTrackingModule import HandDetector

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

detector = HandDetector(detectionCon=0.8, maxHands=1)


class SnakeGameClass:

    def __init__(self, pathFood):

        self.points = []
        self.lengths = []
        self.currentLength = 0
        self.allowedLength = 150
        self.previousHead = (0, 0)

        self.imgFood = cv2.imread(pathFood, cv2.IMREAD_UNCHANGED)
        self.hFood, self.wFood, _ = self.imgFood.shape

        self.foodPoint = (0, 0)
        self.randomFoodLocation()

        self.score = 0
        self.gameOver = False

    def randomFoodLocation(self):
        self.foodPoint = (
            random.randint(100, 1000),
            random.randint(100, 600)
        )

    def update(self, imgMain, currentHead):

        if self.gameOver:

            cvzone.putTextRect(
                imgMain,
                "Game Over",
                [300, 400],
                scale=4,
                thickness=4,
                offset=20
            )

            cvzone.putTextRect(
                imgMain,
                f"Score : {self.score}",
                [420, 500],
                scale=3,
                thickness=3,
                offset=15
            )

            return imgMain

        px, py = self.previousHead
        cx, cy = currentHead

        self.points.append([cx, cy])

        distance = math.hypot(cx - px, cy - py)
        self.lengths.append(distance)
        self.currentLength += distance
        self.previousHead = (cx, cy)

        # Reduce snake length
        if self.currentLength > self.allowedLength:

            for i, length in enumerate(self.lengths):

                self.currentLength -= length
                self.lengths.pop(i)
                self.points.pop(i)

                if self.currentLength < self.allowedLength:
                    break

        rx, ry = self.foodPoint

        # Eat food
        if (rx - self.wFood // 2 < cx < rx + self.wFood // 2 and
                ry - self.hFood // 2 < cy < ry + self.hFood // 2):

            self.randomFoodLocation()
            self.allowedLength += 50
            self.score += 1

        # Draw snake
        if len(self.points) > 1:

            for i in range(1, len(self.points)):
                cv2.line(
                    imgMain,
                    tuple(self.points[i - 1]),
                    tuple(self.points[i]),
                    (0, 0, 255),
                    20
                )

        if len(self.points) > 0:
            cv2.circle(
                imgMain,
                tuple(self.points[-1]),
                20,
                (200, 0, 200),
                cv2.FILLED
            )

        # Draw food
        imgMain = cvzone.overlayPNG(
            imgMain,
            self.imgFood,
            (rx - self.wFood // 2, ry - self.hFood // 2)
        )

        cvzone.putTextRect(
            imgMain,
            f"Score : {self.score}",
            [50, 80],
            scale=2,
            thickness=2,
            offset=10
        )

        # Collision detection
        if len(self.points) > 4:

            pts = np.array(self.points[:-2], np.int32)
            pts = pts.reshape((-1, 1, 2))

            cv2.polylines(imgMain, [pts], False, (0, 255, 0), 3)

            minDist = cv2.pointPolygonTest(
                pts,
                (float(cx), float(cy)),
                True
            )

            if -1 <= minDist <= 1:

                self.gameOver = True

                self.points = []
                self.lengths = []
                self.currentLength = 0
                self.allowedLength = 150
                self.previousHead = (0, 0)

        return imgMain


game = SnakeGameClass("Donut.png")

while True:

    success, img = cap.read()

    if not success:
        continue

    img = cv2.flip(img, 1)

    hands, img = detector.findHands(img, flipType=False)

    if hands:

        lmList = hands[0]['lmList']

        pointIndex = lmList[8][0:2]

        img = game.update(img, pointIndex)

        cv2.circle(
            img,
            pointIndex,
            20,
            (255, 0, 255),
            cv2.FILLED
        )

    cv2.imshow("Snake Game", img)

    key = cv2.waitKey(1)

    if key == ord('r'):
        game = SnakeGameClass("Donut.png")

    if key == 27:   # ESC key
        break

cap.release()
cv2.destroyAllWindows()