import os
os.environ['TORCH_HOME'] = './pretrained_models'
import torch
import torch.nn as nn
import os
import wget
from torchvision import models
from mymodel import patch_concat, patch_concat_3
from DLinear import DModel
import timm
from timm.models.layers import to_2tuple,trunc_normal_


class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        # self.fc1=nn.Linear(channel, channel // reduction, bias=False)
        self.relu=nn.ReLU(False)
        # self.fc2 =nn.Linear(channel // reduction, channel, bias=False)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(False),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
        self.Sigmoid=nn.Sigmoid()

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        # y=self.Sigmoid(self.fc2(self.relu(self.fc1(y)))).reshape(b,c,1)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()

        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x

class ASTModel(nn.Module):
    """
    The AST model.
    :param label_dim: the label dimension, i.e., the number of total classes, it is 527 for AudioSet, 50 for ESC-50, and 35 for speechcommands v2-35
    :param fstride: the stride of patch spliting on the frequency dimension, for 16*16 patchs, fstride=16 means no overlap, fstride=10 means overlap of 6
    :param tstride: the stride of patch spliting on the time dimension, for 16*16 patchs, tstride=16 means no overlap, tstride=10 means overlap of 6
    :param input_fdim: the number of frequency bins of the input spectrogram
    :param input_tdim: the number of time frames of the input spectrogram
    :param imagenet_pretrain: if use ImageNet pretrained model
    :param audioset_pretrain: if use full AudioSet and ImageNet pretrained model
    :param model_size: the model size of AST, should be in [tiny224, small224, base224, base384], base224 and base 384 are same model, but are trained differently during ImageNet pretraining.
    """
    def __init__(self, label_dim=527, fstride=10, tstride=10, input_fdim=128, input_tdim=1024, imagenet_pretrain=True, audioset_pretrain=False, model_size='small224', verbose=True):

        super(ASTModel, self).__init__()
        assert timm.__version__ == '0.4.5', 'Please use timm == 0.4.5, the code might not be compatible with newer versions.'

        if verbose == True:
            print('---------------AST Model Summary---------------')
            print('ImageNet pretraining: {:s}, AudioSet pretraining: {:s}'.format(str(imagenet_pretrain),str(audioset_pretrain)))
        # override timm input shape restriction
        timm.models.vision_transformer.PatchEmbed = PatchEmbed

        # if AudioSet pretraining is not used (but ImageNet pretraining may still apply)
        if audioset_pretrain == False:
            if model_size == 'tiny224':
                self.v = timm.create_model('vit_deit_tiny_distilled_patch16_224', pretrained=imagenet_pretrain)
            elif model_size == 'small224':
                self.v = timm.create_model('vit_deit_small_distilled_patch16_224', pretrained=imagenet_pretrain)
            elif model_size == 'base224':
                self.v = timm.create_model('vit_deit_base_distilled_patch16_224', pretrained=imagenet_pretrain)
            elif model_size == 'base384':
                self.v = timm.create_model('vit_deit_base_distilled_patch16_384', pretrained=imagenet_pretrain)
            else:
                raise Exception('Model size must be one of tiny224, small224, base224, base384.')
            self.original_num_patches = self.v.patch_embed.num_patches
            self.oringal_hw = int(self.original_num_patches ** 0.5)
            self.original_embedding_dim = self.v.pos_embed.shape[2]
            self.mlp_head = nn.Sequential(nn.LayerNorm(self.original_embedding_dim), nn.Linear(self.original_embedding_dim, label_dim))

            # automatcially get the intermediate shape
            f_dim, t_dim = self.get_shape(fstride, tstride, input_fdim, input_tdim)
            num_patches = f_dim * t_dim
            self.v.patch_embed.num_patches = num_patches
            if verbose == True:
                print('frequncey stride={:d}, time stride={:d}'.format(fstride, tstride))
                print('number of patches={:d}'.format(num_patches))

            # the linear projection layer
            new_proj = torch.nn.Conv2d(1, self.original_embedding_dim, kernel_size=(16, 16), stride=(fstride, tstride))
            if imagenet_pretrain == True:
                new_proj.weight = torch.nn.Parameter(torch.sum(self.v.patch_embed.proj.weight, dim=1).unsqueeze(1))
                new_proj.bias = self.v.patch_embed.proj.bias
            self.v.patch_embed.proj = new_proj

            # the positional embedding
            if imagenet_pretrain == True:
                # (1,192,14,14) original_embedding_dim
                # get the positional embedding from deit model, skip the first two tokens (cls token and distillation token), reshape it to original 2D shape (24*24).
                new_pos_embed = self.v.pos_embed[:, 2:, :].detach().reshape(1, self.original_num_patches, self.original_embedding_dim).transpose(1, 2).reshape(1, self.original_embedding_dim, self.oringal_hw, self.oringal_hw)
                # cut (from middle) or interpolate the second dimension of the positional embedding
                if t_dim <= self.oringal_hw:
                    new_pos_embed = new_pos_embed[:, :, :, int(self.oringal_hw / 2) - int(t_dim / 2): int(self.oringal_hw / 2) - int(t_dim / 2) + t_dim]
                else:
                    new_pos_embed = torch.nn.functional.interpolate(new_pos_embed, size=(self.oringal_hw, t_dim), mode='bilinear')
                # cut (from middle) or interpolate the first dimension of the positional embedding
                if f_dim <= self.oringal_hw:
                    new_pos_embed = new_pos_embed[:, :, int(self.oringal_hw / 2) - int(f_dim / 2): int(self.oringal_hw / 2) - int(f_dim / 2) + f_dim, :]
                else:
                    new_pos_embed = torch.nn.functional.interpolate(new_pos_embed, size=(f_dim, t_dim), mode='bilinear')
                # flatten the positional embedding
                new_pos_embed = new_pos_embed.reshape(1, self.original_embedding_dim, num_patches).transpose(1,2)
                # concatenate the above positional embedding with the cls token and distillation token of the deit model.
                self.v.pos_embed = nn.Parameter(torch.cat([self.v.pos_embed[:, :2, :].detach(), new_pos_embed], dim=1))
            else:
                # if not use imagenet pretrained model, just randomly initialize a learnable positional embedding
                # TODO can use sinusoidal positional embedding instead
                new_pos_embed = nn.Parameter(torch.zeros(1, self.v.patch_embed.num_patches + 2, self.original_embedding_dim))
                self.v.pos_embed = new_pos_embed
                trunc_normal_(self.v.pos_embed, std=.02)

        # now load a model that is pretrained on both ImageNet and AudioSet
        elif audioset_pretrain == True:
            if audioset_pretrain == True and imagenet_pretrain == False:
                raise ValueError('currently model pretrained on only audioset is not supported, please set imagenet_pretrain = True to use audioset pretrained model.')
            if model_size != 'base384':
                raise ValueError('currently only has base384 AudioSet pretrained model.')
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if os.path.exists('./pretrained_models/audioset_10_10_0.4593.pth') == False:
                # this model performs 0.4593 mAP on the audioset eval set
                audioset_mdl_url = 'https://www.dropbox.com/s/cv4knew8mvbrnvq/audioset_0.4593.pth?dl=1'
                wget.download(audioset_mdl_url, out='../../pretrained_models/audioset_10_10_0.4593.pth')
            sd = torch.load('./pretrained_models/audioset_10_10_0.4593.pth', map_location=device)
            audio_model = ASTModel(label_dim=527, fstride=10, tstride=10, input_fdim=128, input_tdim=1024, imagenet_pretrain=False, audioset_pretrain=False, model_size='base384', verbose=False)
            audio_model = torch.nn.DataParallel(audio_model)
            audio_model.load_state_dict(sd, strict=False)
            self.v = audio_model.module.v
            self.original_embedding_dim = self.v.pos_embed.shape[2]
            self.mlp_head = nn.Sequential(nn.LayerNorm(self.original_embedding_dim), nn.Linear(self.original_embedding_dim, label_dim))

            f_dim, t_dim = self.get_shape(fstride, tstride, input_fdim, input_tdim)
            num_patches = f_dim * t_dim
            self.v.patch_embed.num_patches = num_patches
            if verbose == True:
                print('frequncey stride={:d}, time stride={:d}'.format(fstride, tstride))
                print('number of patches={:d}'.format(num_patches))

            new_pos_embed = self.v.pos_embed[:, 2:, :].detach().reshape(1, 1212, 768).transpose(1, 2).reshape(1, 768, 12, 101)
            # if the input sequence length is larger than the original audioset (10s), then cut the positional embedding
            if t_dim < 101:
                new_pos_embed = new_pos_embed[:, :, :, 50 - int(t_dim/2): 50 - int(t_dim/2) + t_dim]
            # otherwise interpolate
            else:
                new_pos_embed = torch.nn.functional.interpolate(new_pos_embed, size=(12, t_dim), mode='bilinear')
            if f_dim < 12:
                new_pos_embed = new_pos_embed[:, :, 6 - int(f_dim/2): 6 - int(f_dim/2) + f_dim, :]
            # otherwise interpolate
            elif f_dim > 12:
                new_pos_embed = torch.nn.functional.interpolate(new_pos_embed, size=(f_dim, t_dim), mode='bilinear')
            new_pos_embed = new_pos_embed.reshape(1, 768, num_patches).transpose(1, 2)
            self.v.pos_embed = nn.Parameter(torch.cat([self.v.pos_embed[:, :2, :].detach(), new_pos_embed], dim=1))

    def get_shape(self, fstride, tstride, input_fdim=128, input_tdim=1024):
        test_input = torch.randn(1, 1, input_fdim, input_tdim)
        test_proj = nn.Conv2d(1, self.original_embedding_dim, kernel_size=(16, 16), stride=(fstride, tstride))
        test_out = test_proj(test_input)
        f_dim = test_out.shape[2]
        t_dim = test_out.shape[3]
        return f_dim, t_dim

    # @autocast()
    def forward(self, x):
        """
        :param x: the input spectrogram, expected shape: (batch_size, time_frame_num, frequency_bins), e.g., (12, 1024, 128)
        :return: prediction
        """
        # expect input x = (batch_size, time_frame_num, frequency_bins), e.g., (12, 1024, 128)
        x = x.unsqueeze(1)
        x = x.transpose(2, 3)

        B = x.shape[0]
        x = self.v.patch_embed(x)
        cls_tokens = self.v.cls_token.expand(B, -1, -1)
        dist_token = self.v.dist_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, dist_token, x), dim=1)
        x = x + self.v.pos_embed
        x = self.v.pos_drop(x)
        for blk in self.v.blocks:
            x = blk(x)
        x = self.v.norm(x)
        x = (x[:, 0] + x[:, 1]) / 2

        x = self.mlp_head(x)
        return x
class AVDD_TCMI(nn.Module):
    def __init__(self,ast_feature_input_num=96,ast_kernel_size=2,ast_feature_out_num=8,MLSTMfcn_out=4,feature_num=2,zhongyi_out=6):
        super(AVDD_TCMI,self).__init__()
        self.astmodel = ASTModel(ast_feature_out_num, input_tdim=1193, input_fdim=ast_feature_input_num) #  TODO adjust to audio feature length
        self.Conv1d=nn.Conv1d(768,ast_feature_input_num,ast_kernel_size) # TODO adjust to audio feature number
        self.conv1d_asual=nn.Conv1d(537,64,2)
        self.layerNorma1_asual=nn.LayerNorm(64)
        self.mlstmfun=MLSTMfcn(num_classes=MLSTMfcn_out)
        self.FN=nn.Linear(MLSTMfcn_out+ast_feature_out_num+zhongyi_out+feature_num,(MLSTMfcn_out + ast_feature_out_num + zhongyi_out + feature_num)//2)
        self.sigmoid=nn.Sigmoid()
        self.FN1 = nn.Linear((MLSTMfcn_out + zhongyi_out+ast_feature_out_num+feature_num)//2, feature_num)
        self.layerNorma1 = nn.LayerNorm(ast_feature_input_num)
        self.layerNorma2 = nn.LayerNorm(MLSTMfcn_out + zhongyi_out+ast_feature_out_num+feature_num)
        """ TODO
           Modifying this part can be challenging as it requires dynamic adjustments based on the number and length of the input features. The most effective solution is to make changes in response to the error messages. For instance, when encountering an error like:
            > File "AVDD_TCMI.py", line 270, in forward
            >     y1, q1, q2, q3 = self.pc1(conv1, x_1_0, x_3)
            >     assert x.shape[1] == self.img_size[0] and x.shape[2] == self.img_size[
            > AssertionError: input size 1999*96 is not equal to img size 1192*96
            > 
            This indicates a mismatch between the model’s expected input dimensions and the actual input dimensions. To resolve this, you would need to adjust the corresponding parameter in the model. In this specific case, the pc1 parameter, which is currently set to [1192, 96], should be modified to [1999, 96] to match the new input size.
        """
        self.pc1=patch_concat_3([128,443],[1192,96],[512,512],32,ori_chanel3=21,chanel3=16)
        self.pc_cov1 = torch.nn.Conv2d(31, 31// 2, kernel_size=3, padding=1, stride=1)
        self.relu1=torch.nn.Sigmoid()
        self.pc2=patch_concat([64,439],[32,32],16,chanel2=31//2)
        self.pc_cov2 = torch.nn.Conv2d(21, 21// 2, kernel_size=3, padding=1,
                                       stride=1)
        self.relu2 = torch.nn.Sigmoid()
        self.pc3 = patch_concat([32, 437], [16,16],8,chanel2=21//2)
        self.pc_cov3 = torch.nn.Conv2d(23, 23// 2, kernel_size=3, padding=1,
                                       stride=1)
        self.relu3 = torch.nn.Sigmoid()
        self.pc_cov4 = torch.nn.Conv2d(23//2, 23, kernel_size=3, padding=1,
                                       stride=1)
        self.pc_cov5 = torch.nn.Conv2d(23, 23//2, kernel_size=3, padding=1,
                                       stride=1)
        self.pc_cov6 = torch.nn.Conv2d(23//2,
        32, kernel_size=3, padding=1,
                                       stride=1)
        self.relu4=torch.nn.Sigmoid()
        self.FN_pc = torch.nn.Linear(2048,512)
        self.FN_pc1 = torch.nn.Linear(512, 64)
        self.FN_pc2 = torch.nn.Linear(64, feature_num)
        self.CNNdropout=torch.nn.Dropout(0.4)


        self.resnet_model = models.resnet101(pretrained=False)

        in_features = self.resnet_model.fc.in_features
        self.resnet_model.fc = nn.Linear(in_features, zhongyi_out)
        self.resnet_model.conv1 = nn.Conv2d(21, 64, kernel_size=7, stride=2, padding=3, bias=False)




        self.sig1=nn.Sigmoid()
        self.Linaer=nn.Linear(ast_feature_input_num,ast_feature_out_num)
        self.sig2=nn.Sigmoid()
    def forward(self,x_1,x_2,x_3):
        x_1= torch.transpose(x_1.float(),1,2)
        x_1= self.Conv1d(x_1)
        x_1= torch.transpose(x_1, 1, 2)
        x_1_0=self.layerNorma1(x_1)
        x_1= self.astmodel(x_1_0)
        out_2,[conv1,conv2,conv3]=self.mlstmfun(x_2)
        y_zhongyi=self.resnet_model(x_3)


        y1,q1,q2,q3=self.pc1(conv1,x_1_0,x_3)
        y1_p=self.CNNdropout(self.relu1(self.pc_cov1(y1)))
        y2,q1,q2 =self.pc2(conv2, y1_p)
        y2_p =self.CNNdropout(self.relu2(self.pc_cov2(y2)))
        y3,q1,q2 = self.pc3(conv3, y2_p)
        y3_p =self.CNNdropout(self.relu3(self.pc_cov3(y3)))
        y4_p = self.relu4(self.pc_cov6(self.pc_cov5(self.pc_cov4(y3_p))))
        y3= torch.flatten(y4_p,1)
        y3=self.relu4(self.FN_pc(y3))
        y3=self.relu4(self.FN_pc1(y3))
        y3 = self.FN_pc2(y3)




        x_all = torch.cat((x_1, out_2), dim=1)
        x_all=torch.cat([x_all,y_zhongyi],dim=1)
        x_all=torch.cat([x_all,y3],dim=1)
        x_all= self.layerNorma2(x_all)
        x_all=self.sigmoid(self.FN(x_all))
        x_all=self.FN1(x_all)
        return nn.functional.log_softmax(x_all,dim=1)





class MLSTMfcn(nn.Module):
    def __init__(self, *, num_classes, num_features=128, # TODO adjust to video feature numbers
                 num_lstm_out=16, num_lstm_layers=3,
                 conv1_nf=128, conv2_nf=64, conv3_nf=32,
                 lstm_drop_p=0.7, fc_drop_p=0.7):
        super(MLSTMfcn, self).__init__()

        self.num_classes = num_classes
        self.num_features = num_features

        self.num_lstm_out = num_lstm_out
        self.num_lstm_layers = num_lstm_layers

        self.conv1_nf = conv1_nf
        self.conv2_nf = conv2_nf
        self.conv3_nf = conv3_nf

        self.lstm_drop_p = lstm_drop_p
        self.fc_drop_p = fc_drop_p
        class Configs:
            def __init__(self,enc_in):
                self.seq_len = 450 # TODO adjust to video feature length
                self.pred_len = 1
                self.enc_in = enc_in
                self.individual = True
        self.Dlinear=DModel(Configs(enc_in=self.num_features))
        self.lstm = nn.LSTM(input_size=self.num_features,
                            hidden_size=self.num_lstm_out,
                            num_layers=self.num_lstm_layers,
                            batch_first=True)
        self.Linear=nn.Linear(self.num_features,self.num_lstm_out)
        self.conv1 = nn.Conv1d(self.num_features, self.conv1_nf, 8)
        self.conv2 = nn.Conv1d(self.conv1_nf, self.conv2_nf, 5)
        self.conv3 = nn.Conv1d(self.conv2_nf, self.conv3_nf, 3)

        self.bn1 = nn.BatchNorm1d(self.conv1_nf)
        self.bn2 = nn.BatchNorm1d(self.conv2_nf)
        self.bn3 = nn.BatchNorm1d(self.conv3_nf)

        self.se1 = SELayer(self.conv1_nf)  # ex 128
        self.se2 = SELayer(self.conv2_nf)  # ex 256

        self.relu = nn.ReLU()
        self.lstmDrop = nn.Dropout(self.lstm_drop_p)
        self.convDrop = nn.Dropout(self.fc_drop_p)

        self.fc = nn.Linear(self.conv3_nf + self.num_lstm_out, self.num_classes)

    def forward(self, x):
        ''' input x should be in size [B,T,F], where
            B = Batch size
            T = Time samples
            F = features
        '''

        x1=self.Linear(self.Dlinear(x))

        x2 = x.transpose(2, 1)
        x2 = self.convDrop(self.relu(self.bn1(self.conv1(x2))))
        conv1 = self.se1(x2)
        x2 = self.convDrop(self.relu(self.bn2(self.conv2(conv1))))
        conv2 = self.se2(x2)
        conv3= self.convDrop(self.relu(self.bn3(self.conv3(conv2))))
        x2 = torch.mean(conv3, 2)

        x_all = torch.cat((x1, x2), dim=1)
        x_out = self.fc(x_all)

        return x_out,[conv1,conv2,conv3]
if __name__ == '__main__':
    mymodule=AVD_TCMI()
    audio_input=torch.randn((8,2000,768))
    video_input=torch.randn((8, 450, 128))
    zhongyi_input=torch.randn((8, 21, 512, 512))
    res=mymodule(audio_input,video_input,zhongyi_input)
    print(res.shape)