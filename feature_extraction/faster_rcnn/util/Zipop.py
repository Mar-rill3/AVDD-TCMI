import os
import glob
import shutil
import zipfile
import  sys

def extract_zip(zip_path, extract_to):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # 提取所有文件到指定文件夹
        zip_ref.extractall(extract_to)
def getZipfileFromDir(path):
    # 获取当前目录

    # 使用 glob 模块匹配所有的 ZIP 文件
    zip_files = glob.glob(os.path.join(path, '*.zip'))

    # 打印所有找到的 ZIP 文件
    for zip_file in zip_files:
        print(zip_file)
    return  zip_files
def zipprocss():
    zipfiles= getZipfileFromDir(r"D:\F盘迁移文件\研究生\detect\deep-learning-for-image-processing\data_set\64_CASIA-FaceV5")
    for z_f in zipfiles:
        extract_zip(z_f,r"D:\F盘迁移文件\研究生\detect\deep-learning-for-image-processing\data_set\64_CASIA-FaceV5")
def move_file(source_path, destination_path):
    try:
        shutil.move(source_path, destination_path)
        print(f"文件 {source_path} 移动到 {destination_path} 成功")
    except Exception as e:
        print(f"移动文件时发生错误: {e}")
def find_images(directory):
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp']  # 可根据需要添加其他图片格式的扩展名
    images = []

    for ext in image_extensions:
        images.extend(glob.glob(os.path.join(directory, '**', ext), recursive=True))
    return images
if __name__ == '__main__':
    img_list= find_images(r"D:\F盘迁移文件\研究生\detect\deep-learning-for-image-processing\data_set\64_CASIA-FaceV5")
    img_file_name = [os.path.basename(i)for i in img_list ]
    img_save_path=r"D:\F盘迁移文件\研究生\detect\deep-learning-for-image-processing\data_set\img_save"
    if not os.path.exists(img_save_path):
        os.makedirs(img_save_path)
    for (img_full_path,img_file_name) in zip(img_list,img_file_name):
        move_file(img_full_path,os.path.join(img_save_path,img_file_name))
