import csv
import json
import os

import numpy
import torch
from sklearn.metrics import confusion_matrix
from torch import optim
from dataset.dataset import read_json
from model.AVDD_TCMI import AVDD_TCMI
from dataset.dataset import MyDataset

THRSE=0.5
def validation(model, testloader, criterion, device='cpu'):
    accuracy = 0
    test_loss = 0
    matrix_sum=None
    ps_sum=None
    label_sum=None
    for res_x_tensor_audio, labels, res_seq_tensor_audio,res_x_tensor, res_seq_tensor,x_zhongyi in testloader:
        res_x_tensor_audio = res_x_tensor_audio.float()
        res_x_tensor_audio, labels = res_x_tensor_audio.to(device), labels.to(device)
        res_x_tensor, res_seq_tensor = res_x_tensor.to(device), res_seq_tensor.to(device)
        x_zhongyi = x_zhongyi.to(device)
        output = model.forward(res_x_tensor_audio, res_x_tensor,x_zhongyi)
        test_loss += criterion(output, labels).item()

        ## Calculating the accuracy
        # Model's output is log-softmax, take exponential to get the probabilities
        ps = torch.exp(output)
        ps= torch.where(ps[:,1]>THRSE,1,0)
        equality = (ps == labels.data)
        if type(ps_sum) ==type(None):
            ps_sum=ps
            label_sum=labels.data
        else:
            ps_sum=torch.cat((ps_sum,ps),0)
            label_sum=torch.cat((label_sum,labels.data),0)
        # Accuracy is number of correct predictions divided by all predictions, just take the mean
        accuracy += equality.type_as(torch.FloatTensor()).mean().item()
        matrix = confusion_matrix(labels.data.cpu(), ps.cpu(),labels=[0,1])
        if type( matrix_sum) ==type(None):
            matrix_sum=matrix
        else:
            matrix_sum=numpy.array(matrix)+numpy.array(matrix_sum)

    tn, fp, fn, tp = matrix_sum.ravel()
    TPR=tp/(tp+fn) #recall
    FPR=fp/(fp+tn)
    PR=tp/(tp+fp)
    F1=2*PR*TPR/(PR+TPR)

    return test_loss/len(testloader), accuracy/len(testloader),TPR,FPR,PR,F1
def save_state(epoch,model,optimizer,loss,path,res):
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'model_res':res
    }
    torch.save(state, path)


def train(model, trainloader, validloader, criterion, optimizer,
          epochs=10, print_every=10, device='cpu', run_name='model_mlstm_fcn',now=0):
    print("Training started on device: {}".format(device))
    res_data = []
    valid_loss_min = 10000 # track change in validation loss

    from sklearn.metrics import confusion_matrix
    best_data = None
    from tqdm import tqdm
    for e in  tqdm(range(epochs)):
        train_loss = 0.0
        valid_loss = 0.0

        model.train()
        train_accuracy = 0
        steps = 0
        for res_x_tensor_audio, labels, res_seq_tensor_audio,res_x_tensor, res_seq_tensor,x_zhongyi in trainloader:
            steps += 1
            res_x_tensor_audio = res_x_tensor_audio.float()
            res_x_tensor_audio, labels = res_x_tensor_audio.to(device), labels.to(device)
            res_x_tensor,res_seq_tensor=res_x_tensor.to(device),res_seq_tensor.to(device)
            x_zhongyi=x_zhongyi.to(device)
            # print(f"input{inputs} labels{labels}")


            output = model.forward(res_x_tensor_audio,res_x_tensor,x_zhongyi)
            loss = criterion(output, labels)
            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            train_loss += loss.item()

            # Model's output is log-softmax, take exponential to get the probabilities
            ps = torch.exp(output)
            ps = torch.where(ps[:, 1] > THRSE, 1, 0)
            equality = (ps == labels.data)
            train_accuracy += equality.type_as(torch.FloatTensor()).mean()


        model.eval()

        with torch.no_grad():
            valid_loss, accuracy, TPR, FPR,PR,F1 = validation(model, validloader, criterion, device)

        print("Epoch: {}/{}.. ".format(e + 1, epochs),
              "Training Loss: {:.6f}.. ".format(train_loss / len(trainloader)),
              "Training Accuracy: {:.2f}%".format(train_accuracy / len(trainloader) * 100),
              "Val Loss: {:.6f}.. ".format(valid_loss ),
              "Val Accuracy: {:.2f}%".format(accuracy* 100),
              "Val TPR(Recall):  {:.2f}%".format(TPR * 100),
              "Val FPR:  {:.2f}%".format(FPR * 100),
              "Val PR:  {:.2f}%".format(PR * 100),
              "Val F1:  {:.4f}".format(F1 ))

        res_data.append({"Epoch": e + 1,
                         "Train Loss": train_loss / len(trainloader),
                         "Train Accuracy": int(train_accuracy / len(trainloader) * 100),
                         "Val Loss": valid_loss,
                         "Val Accuracy": accuracy * 100,
                         "Val TPR": TPR * 100,
                         "Val FPR": FPR * 100,
                         "Val PR":PR*100,
                         "Val F1":F1
                         })

        # save model if validation loss has decreased
        if valid_loss <= valid_loss_min:
            print('loss  increased ({:.6f} --> {:.6f}).  Saving model ...'.format(
                valid_loss_min,
                valid_loss))
            if os.path.exists('weights/') == False:
                os.makedirs('weights/')
            torch.save(model.state_dict(), 'weights/' + run_name + '.pt')
            valid_loss_min = valid_loss
            best_data = res_data[-1]
        if os.path.exists('weights/') == False:
            os.makedirs('weights/')
        torch.save(model.state_dict(), 'weights/' + run_name + "_last" + '.pt')
        model.train()
    return res_data, best_data

def get_kf_avg( kf_res:list):
    res={}
    for key in dict(kf_res[0]).keys():
        res[key]=0

    for i in range(len(kf_res)):
        for key in dict(kf_res[i]).keys():
            res[key]+=kf_res[i][key]
    for key in dict(kf_res[0]).keys():
        res[key]/=len(kf_res)
    return res



def k_Fold_vail(n_split=3,args=None):


    audio_dir,video_dir,zhongyi_dir= read_json("../dataset_conf.json")
    full_dataset= MyDataset(video_dir, audio_dir, zhongyi_dir)
    y=torch.tensor(list(full_dataset.item_dic.values()),dtype=torch.int)
    from sklearn.model_selection import StratifiedKFold

    kf = StratifiedKFold(n_splits=n_split, shuffle=True, random_state=0)
    kf_res=[]
    i=0
    torch.backends.cudnn.benchmark=True
    torch.backends.cudnn.deterministic = False
    for train_index, val_index in kf.split(full_dataset,y):

        train_fold = torch.utils.data.dataset.Subset(full_dataset, train_index)
        val_fold = torch.utils.data.dataset.Subset(full_dataset, val_index)

        train_loader = torch.utils.data.DataLoader(train_fold, batch_size=args.batch_size,num_workers=8,shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_fold, batch_size=args.batch_size,num_workers=8,shuffle=True)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print("Device: {}".format(device))

        mlstm_fcn_model = AVDD_TCMI()
        mlstm_fcn_model.to(device)

        optimizer = optim.AdamW(mlstm_fcn_model.parameters(), lr=args.learning_rate,weight_decay=0.4)
        criterion = torch.nn.CrossEntropyLoss()

        res_data,best_data= train(mlstm_fcn_model, train_loader, val_loader,
              criterion, optimizer,
              epochs=args.epochs, print_every=5, device=device, run_name=args.name,now=i)
        if not os.path.exists(f"./res/k_fold_{n_split}"):
            os.makedirs(f"./res/k_fold_{n_split}")
        with open(f"./res/k_fold_{n_split}/K_fold_{i}.csv","w",newline='') as f:
            f_csv = csv.DictWriter(f,res_data[0].keys())
            f_csv.writeheader()
            f_csv.writerows(res_data)
        i+=1
        kf_res.append(best_data)
        print(best_data)
    kf_avg_res=get_kf_avg(kf_res)
    print("--------------------")
    print(kf_avg_res)
    with open(f'./res/k_fold_{n_split}/res.txt', 'w', encoding='utf-8') as f:
        # 将dic dumps json 格式进行写入
        f.write(json.dumps(kf_avg_res))

def nomorlTrain():
    audio_dir,video_dir,zhongyi_dir= read_json("../dataset_conf.json")
    full_dataset= MyDataset(video_dir, audio_dir, zhongyi_dir)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset,
                                                               [train_size, val_size])

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=8)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device: {}".format(device))

    model = AVDD_TCMI()
    model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=0.0001)
    # optimizer=optim.Adam(mlstm_fcn_model.parameters(),lr=0.005)
    criterion = torch.nn.CrossEntropyLoss()
    res_data, best_data = train(model, train_loader, val_loader,
                                criterion, optimizer,
                                epochs=70, print_every=5, device=device, run_name="DDD")

    if not os.path.exists(f"./res/"):
        os.makedirs(f"./res")
    with open(f"./res/res.csv", "w", newline='') as f:
        f_csv = csv.DictWriter(f, res_data[0].keys())
        f_csv.writeheader()
        f_csv.writerows(res_data)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=0.004)
    p.add_argument("--name", type=str, default="Model")
    p.add_argument("--dataset_config", type=str, default="dataset_config.json")
    args = p.parse_args()
    k_Fold_vail(5,args)




