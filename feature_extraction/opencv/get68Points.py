import dlib
import os
import cv2
from appdirs import unicode


predictor_path  = r"./shape_predictor_68_face_landmarks.dat"

current_path = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_path)
detector = dlib.get_frontal_face_detector()
#相撞

predicator = dlib.shape_predictor(predictor_path)
# win = dlib.image_window()
def video_process():
    video= cv2.VideoCapture(0)
    cv2.namedWindow("img", cv2.WINDOW_NORMAL)
    while True:
        _, frame = video.read()
        # print(frame)
        if frame is None:
            break
        row, col, _ = frame.shape
        img1 = cv2.resize(frame, (512, 512))

        dets = detector(img1, 1)
        print("Number of faces detected : {}".format(len(dets)))
        for k, d in enumerate(dets):
            # print("Detection {}  left:{}  Top: {} Right {}  Bottom {}".format(
            #     k, d.left(), d.top(), d.right(), d.bottom()
            # ))
            lanmarks = [[p.x, p.y] for p in predicator(img1, d).parts()]
            for idx, point in enumerate(lanmarks):
                point = (point[0], point[1])
                cv2.circle(img1, point, 1, color=(0, 0, 255))
                font = cv2.FONT_HERSHEY_COMPLEX_SMALL
                cv2.putText(img1, str(idx), point, font, 0.3, (0, 255, 0), 1, cv2.LINE_AA)
                # 对标记点进行递归；

            cv2.imshow("img", img1)
            cv2.waitKey(5)



def get_res(png_path):
    img1 = cv2.imread(png_path)

    img1 = cv2.resize(img1, (512, 512))

    dets = detector(img1,1)
    print("Number of faces detected : {}".format(len(dets)))
    for k,d in enumerate(dets):
        print("Detection {}  left:{}  Top: {} Right {}  Bottom {}".format(
            k,d.left(),d.top(),d.right(),d.bottom()
        ))
        lanmarks = [[p.x,p.y] for p in predicator(img1,d).parts()]
        for idx,point in enumerate(lanmarks):
            point = (point[0],point[1])
            cv2.circle(img1,point,1,color=(0,0,255))
            font = cv2.FONT_HERSHEY_COMPLEX_SMALL
            cv2.putText(img1,str(idx),point,font,0.3,(0,255,0),1,cv2.LINE_AA)
            #对标记点进行递归；
        cv2.namedWindow("img",cv2.WINDOW_NORMAL)
        cv2.imshow("img",img1)
        # cv2.waitKey(0)


        cv2.imwrite(f"./{os.path.basename(png_path).split('.')[0]}_68.png",img1)
        return lanmarks
    #
    # cv2.namedWindow("img",cv2.WINDOW_NORMAL)
    # cv2.imshow("img",img1)
    # cv2.waitKey(0)
if __name__ == '__main__':
    video_process()
    pass
