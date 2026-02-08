import math
import random
import cvzone
import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# Open webcam (change index if needed)
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Hand detector
detector = HandDetector(detectionCon=0.8, maxHands=1)

class SnakeGame:
    def __init__(self, pathFood):
        self.points = []
        self.lengths = []
        self.currentLength = 0
        self.allowedLength = 150
        self.previousHead = 0, 0

        # Check if the image path is correct
        self.imgFood = cv2.imread(pathFood, cv2.IMREAD_UNCHANGED)
        if self.imgFood is None:
            raise ValueError(f"Food image {pathFood} not found.")
        
        self.hFood, self.wFood, _ = self.imgFood.shape
        self.foodPoint = 0, 0
        self.randomFoodLocation()

        self.score = 0
        self.gameOver = False

    def randomFoodLocation(self):
        self.foodPoint = random.randint(100, 1000), random.randint(100, 600)

    def update(self, img, currentHead):
        if self.gameOver:
            cvzone.putTextRect(img, "Game Over", [300, 400], scale=5, thickness=5, offset=20)
            cvzone.putTextRect(img, f'Score: {self.score}', [300, 550], scale=5, thickness=5, offset=20)
            return img

        # Check if player reached score 5
        if self.score >= 5:
            self.gameOver = True
            cvzone.putTextRect(img, "You Win!", [300, 450], scale=5, thickness=5, offset=20)
            return img

        cx, cy = currentHead
        px, py = self.previousHead

        self.points.append([cx, cy])
        distance = math.hypot(cx - px, cy - py)
        self.lengths.append(distance)
        self.currentLength += distance
        self.previousHead = cx, cy

        # Reduce snake length if needed
        while self.currentLength > self.allowedLength and self.points:
            self.currentLength -= self.lengths[0]
            self.lengths.pop(0)
            self.points.pop(0)

        # Check if snake ate food
        fx, fy = self.foodPoint
        if fx - self.wFood//2 < cx < fx + self.wFood//2 and fy - self.hFood//2 < cy < fy + self.hFood//2:
            self.randomFoodLocation()
            self.allowedLength += 50
            self.score += 1
            print("Score:", self.score)

        # Draw snake
        for i in range(1, len(self.points)):
            cv2.line(img, tuple(self.points[i-1]), tuple(self.points[i]), (0, 0, 255), 20)
        if self.points:
            cv2.circle(img, tuple(self.points[-1]), 20, (0, 255, 0), cv2.FILLED)

        # Draw food
        img = cvzone.overlayPNG(img, self.imgFood, (fx - self.wFood//2, fy - self.hFood//2))
        cvzone.putTextRect(img, f'Score: {self.score}', [50, 80], scale=3, thickness=3, offset=10)

        # Check collision
        if len(self.points) > 3:
            pts = np.array(self.points[:-2], np.int32).reshape((-1, 1, 2))
            minDist = cv2.pointPolygonTest(pts, (cx, cy), True)
            if -1 <= minDist <= 1:
                print("Hit!")
                self.gameOver = True
                # Reset snake
                self.points = []
                self.lengths = []
                self.currentLength = 0
                self.allowedLength = 150
                self.previousHead = 0, 0
                self.randomFoodLocation()

        return img

game = SnakeGame("Donuts.png")

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    hands, img = detector.findHands(img, flipType=False)
    if hands:
        lmList = hands[0]['lmList']
        pointIndex = lmList[8][0:2]  # index fingertip
        img = game.update(img, pointIndex)
    else:
        # Optionally, display a message if no hand detected
        cv2.putText(img, "No hand detected", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Snake Game", img)
    key = cv2.waitKey(1)
    if key == ord('r'):  # 'r' key to restart the game
        game = SnakeGame("Donuts.png")  # Reinitialize the game
    if key == 27:  # ESC key to quit the game
        break

cap.release()
cv2.destroyAllWindows()
