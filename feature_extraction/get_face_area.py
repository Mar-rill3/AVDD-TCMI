import os
import sys
dirname = os.path.dirname(__file__)
curPath = os.path.abspath(dirname)
r= os.path.split(curPath)
rootPath = r[0]
sys.path.append(rootPath)

import cv2

from faster_rcnn.predict import img_dir_main

target_area={

    'pie':[[0,36,41,40,39,31,2,1],[16,15,14,35,42,47,46,45]], #蔽
    'fan':[[3,31,48,4],[35,14,13,54]],
    'bi':[[4,48,59,58,5],[12,54,55,56,11]],
    'ji':[[5,6,7,58,59,48],[11,10,9,56,55,54]],
    'que':[[21,39,27,42,22]],
    'mingtang':[[]],
    'ting':[[0,17,18,19,20,21,22,23,24,25,26,16]],
}

from faceparsing.test import evaluate
from opencv.get68Points import get_res
import numpy as np
def detect(img_dir="",output=""):
    print(output)
    if not os.path.exists(output):
        os.mkdir(output)
    current_path = os.path.dirname(os.path.abspath(__file__))
    os.chdir(current_path+"/faster_rcnn")
    res= img_dir_main(img_dir,"")
    os.chdir(current_path)
    for key in  res.keys():
        print(os.path.join(output,str(key)+'.png'))
        cv2.imwrite(os.path.join(output,str(key)+'.png'),res[key])


def process_and_read(png_path,save_path):
    png_list=[]
    if os.path.isfile(png_path):
        png_list.append(png_path)
    else:
        png_dir_list= os.listdir(png_path)
        png_list=[os.path.join(png_path,png_p)  for png_p in png_dir_list]

    for png in png_list:
        png_path=png
        current_path = os.path.dirname(os.path.abspath(__file__))
        os.chdir(current_path+"./faceparsing")

        res=evaluate(dspth=png_path, cp='79999_iter.pth')
        os.chdir(current_path + "./opencv")

        res1= get_res(png_path)
        os.chdir(current_path)
        # print(res,res1)
        if res1 is None or res is None:
            continue
        process(png_path,res1,res,save_path)


def transform(x_,y_,width,height):
    x_ =(x_+1)/512*width
    y_=(y_+1)/512*height
    return x_,y_
def process(pic,point_res,area_res,save_path):
    pic_file_name =os.path.basename(pic).split(r".")[0]
    pic=cv2.imread(pic)

    pic = cv2.resize(pic, (512, 512))
    mask = np.zeros(pic.shape, np.uint8)
    # print("mask",mask.shape)
    mask_area = np.zeros((pic.shape[0],pic.shape[1],1), np.uint8)
    for key in target_area.keys():
        if key not in ['mingtang','ting']:
            point_array=[]
            mask = np.zeros(pic.shape, np.uint8)
            for point_list in  target_area[key]:
                point_temp_array=[]
                for i in point_list:
                    point_temp_array.append(point_res[i])
                point_array.append(point_temp_array)

            point_np_array =np.array(point_array)
            mask = cv2.polylines(mask, point_np_array, True, (255, 255, 255), 1)
            mask2 = cv2.fillPoly(mask.copy(), point_np_array, (255, 255, 255))
            ROI = cv2.bitwise_and(mask2, pic)

            index=np.where(area_res == 1)

            # x,y=transform(index[0],index[1],pic.shape[1],pic.shape[0])
            # print(x,y)
            x,y=index[0],index[1]
            for i in range(len(x)):
                mask_area[int(x[i]),int(y[i]),:]=255

        elif key in ['ting']:
            point_array = []
            mask = np.zeros(pic.shape, np.uint8)
            for point_list in target_area[key]:
                point_temp_array = []
                for i in point_list:
                    point_temp_array.append(point_res[i])
                point_temp_array.append([pic.shape[1], point_temp_array[-1][1]])
                point_temp_array.append([pic.shape[1],0])
                point_temp_array.append([0,0])
                point_temp_array.append([0, point_res[0][1]])
                point_array.append(point_temp_array)

            point_np_array = np.array(point_array)
            mask = cv2.polylines(mask, point_np_array, True, (255, 255, 255), 1)
            mask2 = cv2.fillPoly(mask.copy(), point_np_array, (255, 255, 255))
            ROI = cv2.bitwise_and(mask2, pic)

            index = np.where(area_res == 1)

            # x,y=transform(index[0],index[1],pic.shape[1],pic.shape[0])
            # print(x,y)
            x, y = index[0], index[1]
            for i in range(len(x)):
                mask_area[int(x[i]), int(y[i]), :] = 255

        if mask2 is not None:
            cv2.imwrite(f"{os.path.join(save_path, pic_file_name, key + '_mask2.jpg')}", mask2)

        if key  in ['que']:
            ROI_1 = ROI
        elif key in ['mingtang']:
            mask_area = np.zeros((pic.shape[0], pic.shape[1], 1), np.uint8)
            index = np.where(area_res == 10)

            # x,y=transform(index[0],index[1],pic.shape[1],pic.shape[0])
            # print(x,y)
            x, y = index[0], index[1]
            for i in range(len(x)):
                mask_area[int(x[i]), int(y[i]), :] = 255
            ROI_1 = cv2.bitwise_and(pic, pic,mask=mask_area)
            ROI=ROI_1
        else:
            ROI_1 = cv2.bitwise_and(ROI, ROI, mask=mask_area)
        if  not os.path.exists(os.path.join(save_path,pic_file_name)):
            os.makedirs(os.path.join(save_path,pic_file_name))

        print(f"file save {os.path.join(save_path,pic_file_name,key+'.jpg')}")
        cv2.imwrite(f"{os.path.join(save_path,pic_file_name,key+'.jpg')}",ROI_1)

def video_split(video_dir="",div_num=5,output_dir=""):
    video_list=[]
    if os.path.isdir( video_dir):
        video_list=[os.path.join(video_dir,i)  for  i in os.listdir(video_dir)]
    else:
        video_list.append(video_dir)
    for j,video in enumerate(video_list):
        cap= cv2.VideoCapture(video)
        if not cap.isOpened():
            continue
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_list=[total_frames//div_num*i  for i in range(div_num) ]

        for i,frame_num in enumerate(frame_list):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            import re
            if ret:
                # import re
                # cp= re.compile(r".+(op\d+).+")
                # cp = re.compile(r".?(hc\d+).+")
                rootPath=os.path.join(output_dir)
                if not os.path.exists(rootPath):
                    os.makedirs(rootPath)
                save_path= os.path.join(rootPath,os.path.basename(video).split(".")[0] +f'_{i}.jpg')
                print(save_path)
                cv2.imwrite(save_path,frame)
            print(f"finish  ({j}-{i}/{len(video_list)}- {len(frame_list)})")
def stage1(ap):

    import shutil
    try:
        shutil.rmtree(f"{ap.temp}/temp-1")
        shutil.rmtree(f"{ap.temp}/temp")
        shutil.rmtree(f"{ap.temp}/res")
    except FileNotFoundError as e:
        print(e)

    video_split(f"{ap.video}",output_dir=f"{ap.temp}/temp-1",div_num=3)


    # current_path = os.path.dirname(os.path.abspath(__file__))
    # print(current_path)

    #人脸检测
    detect(f"{ap.temp}/temp-1",f"{ap.temp}/temp")

    #分割+点
    process_and_read(f"{ap.temp}/temp",f"{ap.temp}/res")
    after_stage1(num=3,rootPath=f"{ap.temp}/res",save_path=f"{ap.output}")
def after_stage1(rootPath,save_path,num=5):
    import shutil
    path_dic={}
    path_dir= os.listdir(rootPath)
    for path in path_dir:
        if  path_dic.get(path.split('_')[0])  is None:
            path_dic[path.split('_')[0]]=[]
        path_dic[path.split('_')[0]].append(os.path.join(rootPath, path))
    print(path_dic)
    for key in path_dic.keys():
        if len(path_dic[key])==num:
            for p in path_dic[key]:
                shutil.copytree(p,os.path.join(save_path,key,p.split('_')[-1]))
                print(f"cp dir to {os.path.join(save_path,key,p.split('_')[-1])}")
if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--video", required=True)
    ap.add_argument("-o", "--output", default=r"./output")
    ap.add_argument("-t", "--temp", default="./temp") # Intermediate files output path
    ap=ap.parse_args()
    stage1(ap)