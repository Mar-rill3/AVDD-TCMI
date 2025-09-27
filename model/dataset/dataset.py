import json
import os

import numpy
import pandas
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import transforms
import torch
class MyDataset(Dataset):
    @classmethod
    def get_max_len(cls, file_input_list: list):
        max_len = 0
        for file in file_input_list:
            if file.endswith('.npy'):
                data = numpy.load(file)
            else:
                data = pandas.read_csv(file)
            # print(data.shape)
            max_len = max(data.shape[0], max_len)
        return max_len

    @classmethod
    def get_type_max_len(cls, input_dirs: dict):
        max_len = 0
        for input_dir in input_dirs.keys():
            file_input_list = []
            print(input_dir,os.path.isdir(input_dir))
            if os.path.isdir(input_dir):
                file_list = os.listdir(input_dir)
                for file in file_list:
                    file_input_list.append(os.path.join(input_dir, file))
            else:
                file_input_list.append(input_dir)
            max_len = max(max_len, cls.get_max_len(file_input_list))
            return max_len

    def get_item_info(self, input_dirs: dict):
        file_input_list = []
        file_input_dic = {}
        for input_dir in input_dirs.keys():
            type = input_dirs[input_dir]
            if os.path.isdir(input_dir):
                file_list = os.listdir(input_dir)
                for file in file_list:
                    file_input_list.append(os.path.basename(os.path.join(input_dir, file)).split(".")[0])
                    file_input_dic[file_input_list[-1]] = type
            else:
                file_input_list.append(os.path.basename(input_dir).split(".")[0])
                file_input_dic[file_input_list[-1]] = type
        return file_input_list, file_input_dic
    def get_file_dic(self, input_dirs: dict):
        item_set=set(self.item_list)
        print(item_set)
        file_dic={}
        for input_dir in input_dirs.keys():

            if os.path.isdir(input_dir):
               for file in  os.listdir(input_dir):
                   if os.path.basename(file).split(".")[0] in item_set:
                       file_dic[os.path.basename(file).split(".")[0] ] = os.path.join(input_dir, file)
        return file_dic



    def __init__(self, video_root_dic, audio_root_dic, zhongyi_root_dic):
        self.video_root_dic = video_root_dic
        self.audio_root_dic = audio_root_dic
        self.zhongyi_root_dic = zhongyi_root_dic
        self.video_max_len = self.get_type_max_len(self.video_root_dic)
        self.audio_max_len = self.get_type_max_len(self.audio_root_dic)
        self.item_list_0, self.item_dic_0 = self.get_item_info(self.video_root_dic)
        self.item_list_1, self.item_dic_1 = self.get_item_info(self.audio_root_dic)
        self.item_list_2, self.item_dic_2 = self.get_item_info(self.zhongyi_root_dic)
        common_elems = set(self.item_list_0).intersection(self.item_list_1, self.item_list_2)
        self.item_list = [x for x in self.item_list_0 if x in common_elems]
        common_keys = set(self.item_dic_0).intersection(self.item_dic_1, self.item_dic_2)
        self.item_dic = {k: self.item_dic_0[k] for k in common_keys}

        self.audio_file_dic=self.get_file_dic(self.audio_root_dic)
        self.video_file_dic=self.get_file_dic(self.video_root_dic)
        self.zhongyi_file_dic=self.get_file_dic(self.zhongyi_root_dic)




    def __len__(self):
        return len(self.item_list)


    def __getitem__(self, item):
        global torch_data
        item_name = self.item_list[item]
        item_type = self.item_dic[item_name]
        video_data = numpy.load(self.video_file_dic[item_name])
        video_data = torch.tensor(video_data, dtype=torch.float)
        video_len=video_data.shape[0]
        if self.video_max_len > video_data.shape[0]:
            extra_zero_padding = torch.zeros((self.video_max_len  - video_data.shape[0], video_data.shape[1]), dtype=torch.float32)
            torch_data = torch.concatenate((video_data, extra_zero_padding), dim=0)
        elif self.video_max_len <= video_data.shape[0]:
            torch_data = video_data[0:self.video_max_len, :]
        video_data=torch_data

        audio_data = pandas.read_csv(self.audio_file_dic[item_name])
        audio_data=torch.tensor(audio_data.values,dtype=torch.float)
        audio_len = audio_data.shape[0]
        if self.audio_max_len > audio_data.shape[0]:
            extra_zero_padding = torch.zeros((self.audio_max_len  - audio_data.shape[0], audio_data.shape[1]), dtype=torch.float32)
            torch_data = torch.concatenate((audio_data, extra_zero_padding), dim=0)
        elif self.audio_max_len <= audio_data.shape[0]:
            torch_data = audio_data[0:self.audio_max_len, :]
        audio_data=torch_data




        transform = transforms.Compose([transforms.ToTensor()])
        if self.zhongyi_file_dic.get(item_name) is None:
            print(self.zhongyi_file_dic,item_name)
        zhongyi_root=self.zhongyi_file_dic[item_name]
        res_tensor = None
        for type_path in os.listdir(zhongyi_root):
            single_tensor = None
            for img_path in os.listdir(os.path.join(zhongyi_root, type_path)):
                img = Image.open(os.path.join(zhongyi_root, type_path, img_path))
                ts = transform(img)
                if single_tensor is None:
                    single_tensor = ts
                else:
                    single_tensor = torch.concatenate([single_tensor, ts], dim=0)
            # print(single_tensor.shape[0])
            if res_tensor is None:
                res_tensor=torch.unsqueeze(single_tensor, dim=0)
            else:
                if single_tensor.shape[0] !=21:
                    exit()
                res_tensor=torch.concatenate([res_tensor,torch.unsqueeze(single_tensor, dim=0)],dim=0)

        return (audio_data,
                torch.tensor(item_type).long(),
                torch.tensor(audio_len),
                video_data,
               torch.tensor(video_len),
                single_tensor)
def read_json(file_path):
    with open(file_path) as f:
        data = json.load(f)
    return data['audio_dir'],data['video_dir'],data["zhongyi_dir"]
if __name__ == '__main__':
    # video_dir={
    #
    #     r"conv1D_o\hc": 0,
    #     r"conv1D_o\mdd": 1,
    # }
    # audio_dir={
    #
    #     r"wave2vec2\hc": 0,
    #     r"wave2vec2\mdd": 1,
    #
    # }
    # zhongyi_dir= {
    #
    #     r"zhongyi\hc": 0,
    #     r"zhongyi\mdd": 1,
    # }
    audio_dir,video_dir,zhongyi_dir= read_json("../dataset_conf.json")
    print(audio_dir,video_dir,zhongyi_dir)
    # dataset= MyDataset(video_dir, audio_dir, zhongyi_dir)
    # print(len(dataset))

