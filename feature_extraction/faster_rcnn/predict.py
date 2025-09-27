import glob
import os
import time
import json

import numpy
import torch
import torchvision
from PIL import Image
import matplotlib.pyplot as plt

from torchvision import transforms
from .network_files import FasterRCNN, FastRCNNPredictor, AnchorsGenerator
from .backbone import resnet50_fpn_backbone, MobileNetV2
from .draw_box_utils import draw_objs


def create_model(num_classes):
    # mobileNetv2+faster_RCNN
    # backbone = MobileNetV2().features
    # backbone.out_channels = 1280
    #
    # anchor_generator = AnchorsGenerator(sizes=((32, 64, 128, 256, 512),),
    #                                     aspect_ratios=((0.5, 1.0, 2.0),))
    #
    # roi_pooler = torchvision.ops.MultiScaleRoIAlign(featmap_names=['0'],
    #                                                 output_size=[7, 7],
    #                                                 sampling_ratio=2)
    #
    # model = FasterRCNN(backbone=backbone,
    #                    num_classes=num_classes,
    #                    rpn_anchor_generator=anchor_generator,
    #                    box_roi_pool=roi_pooler)

    # resNet50+fpn+faster_RCNN
    # 注意，这里的norm_layer要和训练脚本中保持一致
    backbone = resnet50_fpn_backbone(norm_layer=torch.nn.BatchNorm2d)
    model = FasterRCNN(backbone=backbone, num_classes=num_classes, rpn_score_thresh=0.5)

    return model


def time_synchronized():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time()
def img_dir_main(folder_path,save_path):
    import cv2
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    # create model
    model = create_model(num_classes=2)

    # load train weights
    weights_path = "./save_weights/resNetFpn-model-14.pth"
    assert os.path.exists(weights_path), "{} file dose not exist.".format(weights_path)
    weights_dict = torch.load(weights_path, map_location='cpu')
    weights_dict = weights_dict["model"] if "model" in weights_dict else weights_dict
    model.load_state_dict(weights_dict)
    model.to(device)

    # read class_indict
    label_json_path = './pascal_voc_classes.json'
    assert os.path.exists(label_json_path), "json file {} dose not exist.".format(label_json_path)
    with open(label_json_path, 'r') as f:
        class_dict = json.load(f)

    category_index = {str(v): str(k) for k, v in class_dict.items()}

    data_transform = transforms.Compose([transforms.ToTensor()])
    model.eval()  # 进入验证模式

    image_types = ['*.jpg', '*.png', '*.gif','*.bmp']
    image_dic={}
    images=[]
    for image_type in image_types:
        images.extend(glob.glob(os.path.join(folder_path, image_type)))
    for i,img_ in enumerate(images):
        original_img = Image.open(img_)
        img = data_transform(original_img)
        # expand batch dimension
        img = torch.unsqueeze(img, dim=0)
        with torch.no_grad():
            # init
            img_height, img_width = img.shape[-2:]
            init_img = torch.zeros((1, 3, img_height, img_width), device=device)
            model(init_img)

            t_start = time_synchronized()
            predictions = model(img.to(device))[0]
            t_end = time_synchronized()
            print("inference+NMS time: {}".format(t_end - t_start))

            predict_boxes = predictions["boxes"].to("cpu").numpy()
            predict_classes = predictions["labels"].to("cpu").numpy()
            predict_scores = predictions["scores"].to("cpu").numpy()

            if len(predict_boxes) > 0:
                left, top, right, bottom = [int(i) for i in predict_boxes[0]]
                seg_res = cv2.cvtColor(numpy.asarray(original_img), cv2.COLOR_RGB2BGR)[max(top-5,0):bottom, max(left-5,0):right, :]
                save_str=str(os.path.join(save_path, os.path.basename(img_))).replace("bmp",'jpg')
                image_dic[os.path.basename(img_).split(".")[0]]=seg_res
            print(f"finish:{i}/{len(images)}")
    return image_dic


                # cv2.imwrite(save_str,seg_res)
                # print(save_str)
                # print(f"finish:{i}/{len(images)}")
def video_main():
    import cv2
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    # create model
    model = create_model(num_classes=2)

    # load train weights
    weights_path = "./save_weights/resNetFpn-model-14.pth"
    assert os.path.exists(weights_path), "{} file dose not exist.".format(weights_path)
    weights_dict = torch.load(weights_path, map_location='cpu')
    weights_dict = weights_dict["model"] if "model" in weights_dict else weights_dict
    model.load_state_dict(weights_dict)
    model.to(device)

    # read class_indict
    label_json_path = './pascal_voc_classes.json'
    assert os.path.exists(label_json_path), "json file {} dose not exist.".format(label_json_path)
    with open(label_json_path, 'r') as f:
        class_dict = json.load(f)

    category_index = {str(v): str(k) for k, v in class_dict.items()}
    cap = cv2.VideoCapture(0)

    data_transform = transforms.Compose([transforms.ToTensor()])
    model.eval()  # 进入验证模式

    while True:
        # 如果正确读取帧，ret为True，cap.read() 方法从摄像头中读取一帧视频
        ret, frame = cap.read()
        if not ret:
            break

            # 显示帧视频

        img = data_transform(frame)
        img = torch.unsqueeze(img, dim=0)
        # 按 'q' 键退出程序
        if cv2.waitKey(1) == ord('q'):
            break

        with torch.no_grad():
            # init
            img_height, img_width = img.shape[-2:]
            init_img = torch.zeros((1, 3, img_height, img_width), device=device)
            model(init_img)

            t_start = time_synchronized()
            predictions = model(img.to(device))[0]
            t_end = time_synchronized()
            print("inference+NMS time: {}".format(t_end - t_start))

            predict_boxes = predictions["boxes"].to("cpu").numpy()
            predict_classes = predictions["labels"].to("cpu").numpy()
            predict_scores = predictions["scores"].to("cpu").numpy()
            frame = Image.fromarray(frame.astype('uint8')).convert("RGB")
            plot_img = draw_objs(frame,
                                 predict_boxes,
                                 predict_classes,
                                 predict_scores,
                                 category_index=category_index,
                                 box_thresh=0.5,
                                 line_thickness=3,
                                 font='arial.ttf',
                                 font_size=20)
            seg_res=numpy.array(frame)
            if len(predict_boxes)>0:
                left, top, right, bottom =[int(i) for i in predict_boxes[0]]
                seg_res=numpy.array(frame)[top:bottom,left:right,:]
            cv2.imshow("res",numpy.array(plot_img))
            cv2.imshow("seg",seg_res)
    # 释放摄像头并关闭所有窗口
    cap.release()
    cv2.destroyAllWindows()

def main():
    # get devices
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    # create model
    model = create_model(num_classes=2)

    # load train weights
    weights_path = "./save_weights/resNetFpn-model-14.pth"
    assert os.path.exists(weights_path), "{} file dose not exist.".format(weights_path)
    weights_dict = torch.load(weights_path, map_location='cpu')
    weights_dict = weights_dict["model"] if "model" in weights_dict else weights_dict
    model.load_state_dict(weights_dict)
    model.to(device)

    # read class_indict
    label_json_path = './pascal_voc_classes.json'
    assert os.path.exists(label_json_path), "json file {} dose not exist.".format(label_json_path)
    with open(label_json_path, 'r') as f:
        class_dict = json.load(f)

    category_index = {str(v): str(k) for k, v in class_dict.items()}

    # load image
    original_img = Image.open("./Snipaste_2024-01-29_13-54-07.png")

    # from pil image to tensor, do not normalize image
    data_transform = transforms.Compose([transforms.ToTensor()])
    img = data_transform(original_img)
    # expand batch dimension
    img = torch.unsqueeze(img, dim=0)

    model.eval()  # 进入验证模式
    with torch.no_grad():
        # init
        img_height, img_width = img.shape[-2:]
        init_img = torch.zeros((1, 3, img_height, img_width), device=device)
        model(init_img)

        t_start = time_synchronized()
        predictions = model(img.to(device))[0]
        t_end = time_synchronized()
        print("inference+NMS time: {}".format(t_end - t_start))

        predict_boxes = predictions["boxes"].to("cpu").numpy()
        predict_classes = predictions["labels"].to("cpu").numpy()
        predict_scores = predictions["scores"].to("cpu").numpy()

        if len(predict_boxes) == 0:
            print("没有检测到任何目标!")

        plot_img = draw_objs(original_img,
                             predict_boxes,
                             predict_classes,
                             predict_scores,
                             category_index=category_index,
                             box_thresh=0.5,
                             line_thickness=3,
                             font='arial.ttf',
                             font_size=20)
        plt.imshow(plot_img)
        plt.show()
        # 保存预测的图片结果
        plot_img.save("test_result.jpg")


if __name__ == '__main__':
    # video_main()
    res= img_dir_main(r"D:\F盘迁移文件\研究生\detect\deep-learning-for-image-processing\data_set\64_CASIA-FaceV5\JPEGImages - CP",r"D:\output")
    print(res)