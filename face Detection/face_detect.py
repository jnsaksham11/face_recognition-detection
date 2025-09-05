import cv2 as cv

img = cv.imread('images/group 1.jpg')
cv.imshow("group",img)

gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
cv.imshow("gray group",gray)

#cv.CascadeClassifier is a class provided by OpenCV for object detection using Haar cascades
#creates a cascade classifier object named haar_cascade
haar_cascade = cv.CascadeClassifier('haar_cascades.xml')

#minneighbors --> Increasing this parameter reduces false positives but may also miss some faces. Decreasing it may increase false positives but may also detect smaller faces.
#scalefactor -->  A smaller scaleFactor leads to a slower but more accurate detection, while a larger scaleFactor leads to faster detection but may miss smaller faces.
faces_rect = haar_cascade.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=1) #minneighbors = 6 for group 2.jpg is correct
#command detects faces in the input grayscale image (gray) using the detectMultiScale method of the cascade classifier object (haar_cascade)
#returns a list of rectangles (faces_rect), each representing a detected face region. Each rectangle contains the coordinates (x, y) of the top-left corner and the width and height of the detected face region

print(f"number of faces = {len(faces_rect)}")

for (x,y,w,h) in faces_rect:
    cv.rectangle(img,(x,y),(x+w,y+h),(0,255,0), thickness=2)
cv.imshow("rect_face",img)


cv.waitKey(0)