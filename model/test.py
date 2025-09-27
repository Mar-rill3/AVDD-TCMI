
import numpy as np
import torch
from model.AVDD_TCMI import AVDD_TCMI
from model.dataset.dataset import MyDataset, read_json

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--weight", type=str)
    args = p.parse_args()


    audio_dir,video_dir,zhongyi_dir= read_json("../dataset_conf.json")
    full_dataset= MyDataset(video_dir, audio_dir, zhongyi_dir)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AVDD_TCMI().cuda().eval()
    model.load_state_dict(torch.load(args.weight))
    val_loader = torch.utils.data.DataLoader(full_dataset, batch_size=args.batch_size)
    for  res_x_tensor_audio, labels, res_seq_tensor_audio,res_x_tensor, res_seq_tensor,x_zhongyi in val_loader:
        res_x_tensor_audio = res_x_tensor_audio.float()
        res_x_tensor_audio, labels = res_x_tensor_audio.to(device), labels.to(device)
        res_x_tensor, res_seq_tensor = res_x_tensor.to(device), res_seq_tensor.to(device)
        x_zhongyi = x_zhongyi.to(device)
        if type(res)==type(None):
            res=torch.exp(model.forward(res_x_tensor_audio, res_x_tensor,x_zhongyi)).detach().cpu()
        else:
            res1=torch.exp(model.forward(res_x_tensor_audio, res_x_tensor,x_zhongyi)).detach().cpu()
            res=torch.concatenate([res,res1],dim=0)
    np.savetxt('./res.csv', res, fmt='%f')





