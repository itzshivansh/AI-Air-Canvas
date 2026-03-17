import cv2
import mediapipe as mp
import numpy as np
import time

cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1,
                      min_detection_confidence=0.8,
                      min_tracking_confidence=0.8)

mpDraw = mp.solutions.drawing_utils

success, frame = cap.read()
h, w, c = frame.shape

background = np.zeros((h,w,3),np.uint8)

for x in range(0,w,50):
    cv2.line(background,(x,0),(x,h),(40,40,40),1)

for y in range(0,h,50):
    cv2.line(background,(0,y),(w,y),(40,40,40),1)

canvas = np.zeros_like(background)

history = []

drawColor = (0,255,255)
tool = "brush"

brushSize = 6

xp,yp = 0,0


def fingers_up(lm):

    fingers=[]

    fingers.append(lm[8][1] < lm[6][1])
    fingers.append(lm[12][1] < lm[10][1])
    fingers.append(lm[16][1] < lm[14][1])
    fingers.append(lm[20][1] < lm[18][1])

    return fingers


def glow(img):

    blur=cv2.GaussianBlur(img,(21,21),0)
    return cv2.addWeighted(img,1,blur,1,0)


while True:

    success,frame=cap.read()
    frame=cv2.flip(frame,1)

    img=background.copy()

    imgRGB=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results=hands.process(imgRGB)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            lmList=[]

            for id,lm in enumerate(handLms.landmark):

                cx,cy=int(lm.x*w),int(lm.y*h)
                lmList.append((cx,cy))

            fingers=fingers_up(lmList)

            x1,y1=lmList[8]
            x2,y2=lmList[12]
            xt,yt=lmList[4]

            cv2.circle(img,(x1,y1),10,(0,255,255),2)

            # TOOL SELECTION
            if fingers[0] and fingers[1]:

                xp,yp=0,0

                if y1<90:

                    if x1<120:
                        drawColor=(255,0,0)

                    elif x1<240:
                        drawColor=(0,255,0)

                    elif x1<360:
                        drawColor=(0,0,255)

                    elif x1<480:
                        tool="rectangle"

                    elif x1<600:
                        tool="circle"

                    elif x1<720:
                        tool="line"

                    elif x1<840:
                        tool="eraser"

                    else:
                        tool="brush"

            # DRAW
            elif fingers[0]:

                if xp==0 and yp==0:
                    xp,yp=x1,y1

                history.append(canvas.copy())

                if tool=="brush":
                    cv2.line(canvas,(xp,yp),(x1,y1),drawColor,brushSize)

                elif tool=="line":
                    cv2.line(canvas,(xp,yp),(x1,y1),drawColor,3)

                elif tool=="rectangle":
                    cv2.rectangle(canvas,(xp,yp),(x1,y1),drawColor,3)

                elif tool=="circle":

                    r=int(((x1-xp)**2+(y1-yp)**2)**0.5)
                    cv2.circle(canvas,(xp,yp),r,drawColor,3)

                elif tool=="eraser":

                    cv2.circle(canvas,(x1,y1),30,(0,0,0),-1)

                xp,yp=x1,y1

            # BRUSH SIZE CONTROL (pinch)
            distance=((x1-xt)**2+(y1-yt)**2)**0.5

            brushSize=int(distance/10)

            if brushSize<3:
                brushSize=3
            if brushSize>50:
                brushSize=50

            # CLEAR
            if all(fingers):

                canvas=np.zeros_like(canvas)

            # UNDO (4 fingers)
            if fingers[0] and fingers[1] and fingers[2] and not fingers[3]:

                if history:
                    canvas=history.pop()

            # SAVE (thumb + pinky)
            if fingers[3] and not fingers[0] and not fingers[1]:

                filename=f"drawing_{int(time.time())}.png"
                cv2.imwrite(filename,canvas)

            mpDraw.draw_landmarks(img,handLms,mpHands.HAND_CONNECTIONS)

    canvasGlow=glow(canvas)

    img=cv2.addWeighted(img,1,canvasGlow,1,0)

    cv2.rectangle(img,(0,0),(120,90),(255,0,0),-1)
    cv2.rectangle(img,(120,0),(240,90),(0,255,0),-1)
    cv2.rectangle(img,(240,0),(360,90),(0,0,255),-1)

    cv2.putText(img,"RECT",(380,55),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    cv2.putText(img,"CIR",(500,55),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    cv2.putText(img,"LINE",(620,55),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    cv2.putText(img,"ERASE",(760,55),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    cv2.putText(img,"AI AIR CANVAS",(w//2-150,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)

    cv2.putText(img,f"Brush: {brushSize}",
                (20,h-20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,(0,255,255),2)

    cv2.putText(img,"Made by Shivansh",
                (w-260,h-20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,(0,255,255),2)

    cv2.imshow("AI Air Canvas",img)

    if cv2.waitKey(1)&0xFF==27:
        break

cap.release()
cv2.destroyAllWindows()