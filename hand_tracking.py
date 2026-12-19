import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from pathlib import Path
import time #to make time delays for ss


from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from datetime import datetime #for ss

# 1. Locate the hand tracking model
model_path = Path(__file__).resolve().parent / "hand_landmarker.task"

if not model_path.exists():
    raise FileNotFoundError(f" file not found: {model_path}")
        
base_options = python.BaseOptions(model_asset_path=str(model_path))#setup media pipe

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detect= vision.HandLandmarker.create_from_options(options)

#create a folder to save screenshots
screenshot_folder = Path(__file__).resolve().parent / "screenshots"
screenshot_folder.mkdir(exist_ok=True)
previous_fist = False
last_screenshot_time = 0
screenshot_delay = 1.0  # Minimum delay between screenshots in seconds

cap = cv2.VideoCapture(0) #open webcam

screen_width, screen_height = pyautogui.size()#define screen
margin=0.05
pyautogui.FAILSAFE = False #disable failsafe
#for pinch to click
previous_pinch = False
pinch_treshhold = 0.07

while cap.isOpened():
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)       
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb_frame)# Convert frame to MediaPipe image
    results = detect.detect(mp_image)#detect hands
    fist_detected = False   

        
    if results.hand_landmarks:# Process detected hands
        for hand_landmarks in results.hand_landmarks:
            index_finger_tip = hand_landmarks[8]
            x = int(index_finger_tip.x * w) #camera coordinates
            y = int(index_finger_tip.y * h)
               
            screen_x = int(index_finger_tip.x * screen_width) #Screen coordinates
            screen_y = int(index_finger_tip.y * screen_height)

            screen_x = max(0, min(screen_width - 1, screen_x)) # Keep coordinates within screen boundaries
            screen_y = max(0, min(screen_height - 1, screen_y))
            pyautogui.moveTo(screen_x, screen_y)# Move mouse
#block to take screenshot when fist is detected
            finger_tips = [8, 12, 16, 20]#specifywhat fist is
            finger_pips = [6, 10, 14, 18]
            folded_fingers = 0
            for tip, pip in zip(finger_tips, finger_pips):
                if hand_landmarks[tip].y > hand_landmarks[pip].y:
                    folded_fingers += 1
            if folded_fingers == 4:
                fist_detected = True
                print("Folded fingers:", folded_fingers)
                
            for landmark in hand_landmarks:# Draw hand landmarks(green dots for detection)
                px = int(landmark.x * w)
                py = int(landmark.y * h)
                cv2.circle(frame,(px, py),5,(0, 255, 0),-1)

            else:
                pinch = False


            # PINCH TO CLICK
            thumb_tip = hand_landmarks[4]
            index_tip = hand_landmarks[8]
            # Calculate distance between thumb and index finger
            distance = np.sqrt((thumb_tip.x - index_tip.x)**2 +(thumb_tip.y - index_tip.y)**2)
            pinch_detected = distance < 0.05
            previous_pinch = pinch_detected
            if pinch_detected and not previous_pinch:
                pyautogui.click()
            previous_pinch = pinch_detected
      
    cv2.imshow("Hand Tracking", frame)# Display webcam
    if cv2.waitKey(1) & 0xFF == ord('q'):#press q to exit
        break

#screenshot logic
    current_time = time.time()
    if fist_detected and not previous_fist and (current_time - last_screenshot_time) >= screenshot_delay:
        last_screenshot_time = current_time
        filename = datetime.now().strftime("screenshot_%Y-%m-%d_%H-%M-%S.png")
        screenshot_path = screenshot_folder / filename
        screenshot = pyautogui.screenshot()
        screenshot.save(str(screenshot_path))
        print("FIST DETECTED! Screenshot saved!")
    previous_fist = fist_detected
  

cap.release()#close webcam
cv2.destroyAllWindows()
detect.close()

   








