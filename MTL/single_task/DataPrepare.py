# -*- coding:utf-8 -*-

import os
# # Set the custom path where you want to save the pretrained models
#
# # Set the TORCH_HOME environment variable to the custom path
import sys
# output folder of the tensors (the same variable is read by the training scripts)
UKBB_ROOT = os.environ.get('FMMIC_UKBB', './UKBBRetinal/tensor_data_v1')
import argparse
import torch
from torch.backends import cudnn
# from Network import EffFTFoundClsNet
# from PIL import Image
from dataset import *

from utils_useless import *
# from Backbones.DINO.utils import neq_load_external_vit

import pandas as pd
from torchvision import datasets, transforms


torch.multiprocessing.set_sharing_strategy('file_system')

print(os.environ.get('HF_HOME'))

""" Path Config """

# CKDTask_IndexColumn_Dict = {'icd':4, 'egfr_value':5, 'uacr_value':6, 'ckd_binary':7, 'egfr_6stage':8, 'uacr_3stage':9, 'ckd_6stage':10, 'egfr_5stage':11, 'ckd_5stage':12}
# CKDTask_classes_Dict = {'icd':2, 'ckd_binary':2, 'egfr_6stage':6, 'uacr_3stage':3, 'ckd_6stage':7, 'egfr_5stage':5, 'ckd_5stage':6}
# CKDTask_labels_Dict = {'icd':['negative','positive'], 'ckd_binary':['negative','positive'], 'egfr_6stage':['G1','G2','G3a','G3b','G4','G5'], 'uacr_3stage':['A1','A2','A3'], 'ckd_6stage':['Normal','G1','G2','G3a','G3b','G4','G5'], 'egfr_5stage':['G1','G2','G3','G4','G5'], 'ckd_5stage':['Normal','G1','G2','G3','G4','G5']}

Task_List = ['Age', 'Sex', 'HbA1c', 'glucose', 'bmi','icd', 'ckd_binary', 'ckd_6stage', 'egfr_6stage','diabete','SBP']

Indice_Column_NumCls_Dict_SeparateFiles = {'Age':{'colum':4,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                             'Sex':{'colum':5,'num_cls':2,'label_names':['male','female'],'metric':'roc','task':'cls'},
                            'HbA1c':{'colum':6,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                            'glucose':{'colum':7,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                            'bmi':{'colum':8,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                            'icd':{'colum':4,'num_cls':2,'label_names':['negative','positive'],'metric':'roc','task':'cls'},
                            'ckd_binary':{'colum':7,'num_cls':2,'label_names':['negative','positive'],'metric':'roc','task':'cls'},
                            'ckd_6stage':{'colum':10,'num_cls':7,'label_names':['Normal','G1','G2','G3a','G3b','G4','G5'],'metric':'macro_f1','task':'cls'},
                            'egfr_6stage':{'colum':8,'num_cls':6,'label_names':['G1','G2','G3a','G3b','G4','G5'],'metric':'macro_f1','task':'cls'},
                            'diabete':{'colum':10,'num_cls':2,'label_names':['negative','positive'],'metric':'roc','task':'cls'}

                             }

Indice_Column_NumCls_Dict = {'Age':{'left_image_file_path':0,'right_image_file_path':6,'colum':1,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                             'Sex':{'left_image_file_path':0,'right_image_file_path':6,'colum':2,'num_cls':2,'label_names':['male','female'],'metric':'roc','task':'cls'},
                            'HbA1c':{'left_image_file_path':0,'right_image_file_path':6,'colum':3,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                            'glucose':{'left_image_file_path':0,'right_image_file_path':6,'colum':4,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                            'bmi':{'left_image_file_path':0,'right_image_file_path':6,'colum':5,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                            'icd':{'left_image_file_path':0,'right_image_file_path':6,'colum':13,'num_cls':2,'label_names':['negative','positive'],'metric':'roc','task':'cls'},
                            'ckd_binary':{'left_image_file_path':0,'right_image_file_path':6,'colum':14,'num_cls':2,'label_names':['negative','positive'],'metric':'roc','task':'cls'},
                            'egfr_6stage':{'left_image_file_path':0,'right_image_file_path':6,'colum':15,'num_cls':6,'label_names':['G1','G2','G3a','G3b','G4','G5'],'metric':'macro_f1','task':'cls'},
                            'ckd_6stage':{'left_image_file_path':0,'right_image_file_path':6,'colum':16,'num_cls':7,'label_names':['Normal','G1','G2','G3a','G3b','G4','G5'],'metric':'macro_f1','task':'cls'},
                            'diabete':{'left_image_file_path':0,'right_image_file_path':6,'colum':23,'num_cls':2,'label_names':['negative','positive'],'metric':'roc','task':'cls'},
                            'SBP':{'left_image_file_path':0,'right_image_file_path':6,'colum':25,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},

                             }


def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)


def index_map(x):
    y = x.split('/')[-1].split('_')
    return y[0] + '_' + y[2] + '_' + y[3]


def img_name(x):
    y = x.split('/')[-1].split('_')
    return y[0] + '_' + y[2] + '_' + y[3][:-4]

def reset_index_name(dataframe):
    names_list = dataframe.iloc[:,0].to_list()
    index_new = [index_map(name_new) for name_new in names_list]
    dataframe.index = index_new

    return dataframe


def training_validation(configs):
    # pretrain
    cur_path = os.path.abspath(os.curdir)
    #configs.pretrained_model = cur_path + '/' + 'DATA/pytorch-weight/resnet50_v1c.pth'
    # arguments: dataname,img_size,img_resize,train_num_per_cls, // backbone,backbone_update,bb_lr,feat_adaptor_depth,linear_clsfier_depth,num_heads,//  prob_type,global_w,total_Iter_Num,BatchSize,Optim,lr


    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])



    ## dataloader
    save_dir = os.path.join(UKBB_ROOT, '224') + '/'
    if 'dino2' in configs.backbone:
        configs.img_resize = 518
        save_dir = os.path.join(UKBB_ROOT, '518') + '/'
    elif configs.backbone == 'dinov3':
        configs.img_resize = 512
        save_dir = os.path.join(UKBB_ROOT, '512') + '/'

    # meta label
    UKBB_meta_datafile_path = configs.Excel_Path_meta
    meta_file_21015 = UKBB_meta_datafile_path + '/index_good_quality_2015.xlsx'
    meta_21015 = pd.read_excel(meta_file_21015, sheet_name='index_good_quality_2015')
    meta_file_21016 = UKBB_meta_datafile_path + '/index_good_quality_2016.xlsx'
    meta_21016 = pd.read_excel(meta_file_21016, sheet_name='index_good_quality_2016')

    meta_21015_select = meta_21015.iloc[:,[0,4,5,6,7,8]].dropna()
    meta_21015_select = reset_index_name(meta_21015_select)
    meta_21016_select = meta_21016.iloc[:, [0, 4, 5, 6, 7, 8]].dropna()
    meta_21016_select = reset_index_name(meta_21016_select)

    meta_join = pd.concat([meta_21015_select, meta_21016_select], axis=1, join='inner')

    # ckd label
    UKBB_ckd_datafile_path = configs.Excel_Path_ckd
    ckd_file_21015 = UKBB_ckd_datafile_path + '/index_ckd_stages_gq_21015.xlsx'
    ckd_21015 = pd.read_excel(ckd_file_21015, sheet_name='index_ckd_stages_gq_21015')
    ckd_file_21016 = UKBB_ckd_datafile_path + '/index_ckd_stages_gq_21016.xlsx'
    ckd_21016 = pd.read_excel(ckd_file_21016, sheet_name='index_ckd_stages_gq_21016')

    ckd_21015_select = ckd_21015.iloc[:, [0, 4, 7, 8, 10]].dropna()
    ckd_21015_select = reset_index_name(ckd_21015_select)
    ckd_21016_select = ckd_21016.iloc[:, [0, 4, 7, 8, 10]].dropna()
    ckd_21016_select = reset_index_name(ckd_21016_select)

    ckd_join = pd.concat([ckd_21015_select, ckd_21016_select], axis=1, join='inner')

    # diabete label
    UKBB_diabete_datafile_path = configs.Excel_Path_diabete
    diabete_file_21015 = UKBB_diabete_datafile_path + '/index_good_quality.xlsx'
    diabete_21015 = pd.read_excel(diabete_file_21015, sheet_name='index_good_quality')

    diabete_21015_select = diabete_21015.iloc[:, [0, 10]].dropna()
    diabete_21015_select = reset_index_name(diabete_21015_select)

    # SBP
    UKBB_SBP_datafile_path = configs.Excel_Path_SBP
    SBP_file_21015 = UKBB_SBP_datafile_path + '/index_all_quality.xlsx'
    SBP_21015 = pd.read_excel(SBP_file_21015, sheet_name='index_all_quality')

    SBP_21015_select = SBP_21015.iloc[:, [0, 3]].dropna()
    SBP_21015_select = reset_index_name(SBP_21015_select)



    # join data
    data_join_all_tasks = pd.concat([meta_join, ckd_join,diabete_21015_select,SBP_21015_select], axis=1, join='inner')

    task_info_ = Indice_Column_NumCls_Dict[configs.task_name]
    #data_join = data_join_all_tasks.iloc[:, [task_info_['left_image_file_path'], task_info_['right_image_file_path'], task_info_['colum']] ]


    # data split: train/vali/test = 6/1/3

    train_num = int(len(data_join_all_tasks) * 0.6)
    vali_num = int(len(data_join_all_tasks) * 0.1)

    train_list = data_join_all_tasks.iloc[:train_num, :]
    vali_list = data_join_all_tasks.iloc[train_num:train_num + vali_num, :]
    test_list = data_join_all_tasks.iloc[train_num + vali_num:, :]


    transform = transforms.Compose([transforms.Resize([configs.img_resize, configs.img_resize]),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean=mean, std=std),
                                    ])
    # train
    # left_imgs = []
    # right_imgs = []
    SAVE_DIR = save_dir + 'train/'
    if not os.path.exists(SAVE_DIR):
        # os.mkdir(SAVE_DIR)
        os.makedirs(SAVE_DIR)

    # train_save_dict = {'Age': [], 'Sex': [], 'HbA1c': [],
    #                    'glucose': [], 'bmi': [], 'icd': [], 'ckd_binary': [], 'ckd_6stage': [],
    #                    'egfr_6stage': [], 'diabete': [],'SBP':[]}
    for data_id in range(len(train_list)):
        train_save_dict_id = {'left_img': None, 'right_img': None,'Age': None, 'Sex': None, 'HbA1c': None,
                       'glucose': None, 'bmi': None, 'icd': None, 'ckd_binary': None, 'ckd_6stage': None,
                       'egfr_6stage': None, 'diabete': None,'SBP':None}
        left15_img = Image.open(train_list.iloc[data_id, 0])
        right15_img = Image.open(train_list.iloc[data_id, 6])
        left15_img = transform(left15_img)
        right15_img = transform(right15_img)

        # left_imgs.append(left15_img.unsqueeze(0))
        # right_imgs.append(right15_img.unsqueeze(0))
        train_save_dict_id['left_img'] = left15_img
        train_save_dict_id['right_img'] = right15_img

        for task_name in Task_List:

            train_save_dict_id[task_name]= train_list.iloc[data_id, Indice_Column_NumCls_Dict[task_name]['colum']]

        img_name_id = img_name(train_list.iloc[data_id, 0])
        torch.save(train_save_dict_id, SAVE_DIR + '{}.pth.tar'.format(img_name_id))

    # torch.save(train_save_dict, SAVE_DIR + 'lab.pth.tar')

    # vali
    SAVE_DIR = save_dir + 'vali/'
    if not os.path.exists(SAVE_DIR):
        # os.mkdir(SAVE_DIR)
        os.makedirs(SAVE_DIR)

    # vali_save_dict = {'Age': [], 'Sex': [], 'HbA1c': [],
    #                    'glucose': [], 'bmi': [], 'icd': [], 'ckd_binary': [], 'ckd_6stage': [],
    #                    'egfr_6stage': [], 'diabete': [],'SBP':[]}
    for data_id in range(len(vali_list)):
        vali_save_dict_id = {'left_img': None, 'right_img': None,'Age': None, 'Sex': None, 'HbA1c': None,
                       'glucose': None, 'bmi': None, 'icd': None, 'ckd_binary': None, 'ckd_6stage': None,
                       'egfr_6stage': None, 'diabete': None,'SBP':None}
        left15_img = Image.open(vali_list.iloc[data_id, 0])
        right15_img = Image.open(vali_list.iloc[data_id, 6])
        left15_img = transform(left15_img)
        right15_img = transform(right15_img)

        # left_imgs.append(left15_img.unsqueeze(0))
        # right_imgs.append(right15_img.unsqueeze(0))
        vali_save_dict_id['left_img'] = left15_img
        vali_save_dict_id['right_img'] = right15_img

        for task_name in Task_List:
            vali_save_dict_id[task_name]= vali_list.iloc[data_id, Indice_Column_NumCls_Dict[task_name]['colum']]

        img_name_id = img_name(vali_list.iloc[data_id, 0])

        torch.save(vali_save_dict_id, SAVE_DIR + '{}.pth.tar'.format(img_name_id))

    # torch.save(vali_save_dict, SAVE_DIR + 'lab.pth.tar')


    # test
    SAVE_DIR = save_dir + 'test/'
    if not os.path.exists(SAVE_DIR):
        # os.mkdir(SAVE_DIR)
        os.makedirs(SAVE_DIR)

    # test_save_dict = {'Age': [], 'Sex': [], 'HbA1c': [],
    #                    'glucose': [], 'bmi': [], 'icd': [], 'ckd_binary': [], 'ckd_6stage': [],
    #                    'egfr_6stage': [], 'diabete': [],'SBP':[]}
    for data_id in range(len(test_list)):
        test_save_dict_id = {'left_img': None, 'right_img': None,'Age': None, 'Sex': None, 'HbA1c': None,
                       'glucose': None, 'bmi': None, 'icd': None, 'ckd_binary': None, 'ckd_6stage': None,
                       'egfr_6stage': None, 'diabete': None,'SBP':None}
        left15_img = Image.open(test_list.iloc[data_id, 0])
        right15_img = Image.open(test_list.iloc[data_id, 6])
        left15_img = transform(left15_img)
        right15_img = transform(right15_img)

        # left_imgs.append(left15_img.unsqueeze(0))
        # right_imgs.append(right15_img.unsqueeze(0))
        test_save_dict_id['left_img'] = left15_img
        test_save_dict_id['right_img'] = right15_img

        for task_name in Task_List:
            test_save_dict_id[task_name] = test_list.iloc[data_id, Indice_Column_NumCls_Dict[task_name]['colum']]

        img_name_id = img_name(test_list.iloc[data_id, 0])

        torch.save(test_save_dict_id, SAVE_DIR + '{}.pth.tar'.format(img_name_id))

    # torch.save(test_save_dict, SAVE_DIR + 'lab.pth.tar')




def main(configs):


    training_validation(configs)


if __name__ == '__main__':


    ## set parameters
    parser = argparse.ArgumentParser()

    # network param
    parser.add_argument('--backbone', type=str, default='densenet121')
    # vgg16.tv_in1k, resnet18.a1_in1k, densenet121.ra_in1k, (for classification)
    # efficientnet_b4.ra2_in1k, (for classification)
    # vit_base_patch16_224.augreg2_in21k_ft_in1k,  (for classification)
    # vit_base_patch16_clip_224.laion2b_ft_in12k_in1k, (for classification)
    # vit_base_patch16_clip_224.openai_ft_in12k_in1k  (for classification) # new
    # vit_base_patch16_clip_224.openai (for feature extraction) # new
    # eva02_base_patch16_clip_224.merged2b_s8b_b131k, (for classification)
    # vit_base_patch16_224.dino, vit_small_patch16_224.dino, (for feature extraction)
    # vit_small_patch14_dinov2.lvd142m, vit_base_patch14_dinov2.lvd142m (for feature extraction) # new
    # samvit_base_patch16.sa1b, (for feature extraction)
    # vit_base_patch16_224.sam_in1k (for classification) # new


    # 'SAM_vit_b', 'SAM_vit_l', 'SAM_vit_h', 'MedSAM_vit_b','DINO_vit_small', 'DINO_vit_base', 'DINO_vit_large','dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14'
    # parser.add_argument('--patch_size', type=int, default=16)
    # parser.add_argument('--feat_adaptor_depth', type=int, default=3)
    # parser.add_argument('--num_heads', type=int, default=3)
    # parser.add_argument('--linear_clsfier_depth', type=int, default=1) #linear_clsfier_depth

    # parser.add_argument('--pretrained_decoder_path', type=str,
    # parser.add_argument('--pt_decoder_cp_file', type=str,





    # dataset param
    parser.add_argument('--Data_Path', type=str,
                        default='./UKBB/AutoMorph_segmentation/')
    parser.add_argument('--Excel_Path_meta', type=str,
                        default='./UKBB_Index')
    parser.add_argument('--Excel_Path_ckd', type=str,
                        default='./UKBB_Index/CKD')
    parser.add_argument('--Excel_Path_diabete', type=str,
                        default='./UKBB_Index/Diabete')
    parser.add_argument('--Excel_Path_SBP', type=str,
                        default='./UKBB_Index/SBP')
    parser.add_argument('--Train_Data', type=str, default='L')  # 'L', 'R', 'LR_Mix', 'LR_Combine'
    # parser.add_argument('--metric', type=str, default='roc')  # 'acc', 'err','macro_f1'
    # parser.add_argument('--label_names', nargs='+', type=str, default=['negative', 'positive']) # ['male','female']

    parser.add_argument('--job_array_id', type=int, default=-10)
    parser.add_argument('--task_name', type=str, default='Sex')  # 'OrganCMNIST', 'OrganSMNIST', 'PathMNIST'
    # parser.add_argument('--img_size', type=int, default=224) # 28, 62, 128, 224
    parser.add_argument('--img_resize', type=int, default=224)  # DINO: 224 ,  SAM:1024
    # parser.add_argument('--in_channels', type=int, default=3)
    parser.add_argument('--num_cls', type=int, default=3)

    parser.add_argument('--train_num_per_cls',type=int, default=10000) #

    parser.add_argument('--random_seeds', nargs='+', type=int, default=[0, 1, 2])



    # train param
    parser.add_argument('--BatchSize', type=int, default=128)
    parser.add_argument('--iter_per_epoch', type=int, default=100)
    parser.add_argument('--GPU_ID', type=str, default='0')  # 10  ****************** tunable ******************
    # parser.add_argument('--temperature', type=float, default=1.0)
    #parser.add_argument('--task2_iter_per_epoch', type=int, default=100)momentum

    parser.add_argument('--momentum', type=float, default=0.9)

    parser.add_argument('--Optim', type=str, default='AdamW')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lr_decay', type=float, default=0.9)
    parser.add_argument('--lr_decay_iters', type=int, default=200)

    parser.add_argument('--backbone_update', type=str, default='freeze') # 'freeze', 'finetune'
    parser.add_argument('--bb_lr', type=float, default=1e-6)




    parser.add_argument('--total_Iter_Num', type=int, default=15000) #150
    parser.add_argument('--total_epoch', type=int, default=100)  # 200 LR_IRER


    parser.add_argument('--TRAIN_USE_CHECKPOINT', type=bool, default=False)


    ## loss param
    # parser.add_argument('--edge_loss_type', type=str, default='BCE')  # 'L1Loss', balanced
    # parser.add_argument('--edge_loss_pos_w', type=float, default=-1) # 0.95, None
    # parser.add_argument('--threshold_list', nargs='+', type=float,
    #                     default=[0.5,])





    CONFIGs = parser.parse_args()
    # CONFIGs.label_names = Indice_Column_NumCls_Dict[CONFIGs.task_name]['label_names']
    # CONFIGs.metric = Indice_Column_NumCls_Dict[CONFIGs.task_name]['metric']


    #os.environ["CUDA_VISIBLE_DEVICES"] = CONFIGs.GPU_ID
    cudnn.benchmark = True



    main(CONFIGs)