# -*- coding:utf-8 -*-

import random, math
import glob
import numpy as np
import os
import torch
from torch.utils.data import Dataset

import torchvision.transforms.functional as TF
# import PIL
from PIL import Image
# import medmnist
# from medimeta import MedIMeta
# import math
# from Backbones.SAM.utils.transforms import ResizeLongestSide
# import pandas as pd

Indice_Column_NumCls_Dict_ = {'Age':[4,1],'Sex':[5,2]}
Task_List = ['Age', 'Sex', 'HbA1c', 'glucose', 'bmi','icd', 'ckd_binary', 'ckd_6stage', 'egfr_6stage','diabete','SBP']

class UKBBRetinal_Labels(Dataset):
    def __init__(self,data_file,task,task_info = None ,seed=None):
        # super(UKBBRetinal_Labels, self).__init__()
        # task1_labels ----  list:[0,1,2,3,4]
        # task2_labels ----  list:[5,6,7,8,9]  (data_file=train_file,task=configs.task_name, task_info = task_info_,seed=sample_random_seed,mode='train')

        self.data_file = data_file
        self.data_file_list = glob.glob(data_file+'/*pth.tar')

        self.num_cls = task_info['num_cls']
        self.task = task
        self.task_info = task_info

        self.seed  =seed

        self.num_per_cls = []

        # self.labels = torch.load(data_file+'/lab.pth.tar')[task] # list
        self.labels = None

        if task_info['task'] == 'cls':
            all_lab_file = data_file +'/lab.pth'
            if os.path.exists(all_lab_file):
                self.labels = torch.load(all_lab_file, weights_only=False)[task]
                for label_id in range(self.num_cls):
                    # select_id_all = self.labels[self.labels==label_id]
                    num_id = (np.array(self.labels)==label_id).sum()
                    print('class:',label_id,'---- num:',num_id)
                    self.num_per_cls.append(num_id)

            else:
                save_dict = {'img_name':[],'Age': [], 'Sex': [], 'HbA1c': [],'glucose': [], 'bmi': [], 'icd': [], 'ckd_binary': [], 'ckd_6stage': [],
                                   'egfr_6stage': [], 'diabete': [],'SBP':[]}

                for img_file in self.data_file_list:
                    img_info = torch.load(img_file, weights_only=False)
                    save_dict['img_name'].append(img_file.split('/')[-1][:-8])
                    for task_name in Task_List:
                        save_dict[task_name].append(img_info[task_name])

                torch.save(save_dict, data_file + '/lab.pth')

                for label_id in range(self.num_cls):
                    # select_id_all = self.labels[self.labels==label_id]
                    num_id = (np.array(save_dict[task])==label_id).sum()
                    print('class:',label_id,'---- num:',num_id)
                    self.num_per_cls.append(num_id)

        #
        #
        #     if sample_num_per_cls < 1001:
        #         np.random.seed(seed)
        #
        #         select_ids = []
        #         for label_id in range(self.num_cls):
        #             select_id_all = self.img_names_list[self.img_names_list.iloc[:,2]==label_id]
        #             select_id = select_id_all.iloc[:sample_num_per_cls,:]
        #             select_ids.append(select_id)
        #
        #             # indices = np.random.choice(self.imgs.shape[0], size=sample_num, replace=False)
        #         self.img_names_list = pd.concat(select_ids, axis=0, join='inner')
        #         # self.labels = self.labels[select_ids]



        # dims = len(self.imgs.shape)
        # if dims == 3:
        #     self.img_channel = 1
        #     self.imgs = np.expand_dims(self.imgs, axis= -1)
        # else:
        #     self.img_channel = self.imgs.shape[3]

        # self.sam_pixel_mean = torch.tensor([123.675, 116.28, 103.53]).view(-1,1,1)
        # self.sam_pixel_std = torch.tensor([58.395, 57.12, 57.375]).view(-1,1,1)






    def __len__(self):

        return len(self.data_file_list)

    def __getitem__(self, item):

        imgs = torch.load(self.data_file_list[item], weights_only=False)

        #### left eye
        left15_img = imgs['left_img']
        right16_img = imgs['right_img']
        label = imgs[self.task]


        if self.seed is not None:
            if random.random() > 0.5:
                rotate_degree = random.randint(1, 4) * 90
                left15_img = TF.rotate(left15_img, angle=rotate_degree)
                # left15_img = left15_img.rotate(rotate_degree, Image.BILINEAR, expand=0)
            if random.random() > 0.5:
                left15_img = TF.hflip(left15_img)
            if random.random() > 0.5:
                left15_img = TF.vflip(left15_img)


        #### right eye

            if random.random() > 0.5:
                rotate_degree = random.randint(1, 4) * 90
                right16_img = TF.rotate(right16_img, angle=rotate_degree)
            if random.random() > 0.5:
                right16_img = TF.hflip(right16_img)
            if random.random() > 0.5:
                right16_img = TF.vflip(right16_img)




        return left15_img, label, right16_img, label

# class UKBBRetinal_Labels(Dataset):
#     def __init__(self,data_file,task,task_info = None ,seed=None):
#         # super(UKBBRetinal_Labels, self).__init__()
#         # task1_labels ----  list:[0,1,2,3,4]
#         # task2_labels ----  list:[5,6,7,8,9]  (data_file=train_file,task=configs.task_name, task_info = task_info_,seed=sample_random_seed,mode='train')
#
#         self.data_file = data_file
#         # self.data_file_list = glob.glob(data_file+'/*pth.tar')
#
#         self.num_cls = task_info['num_cls']
#         self.task = task
#         self.task_info = task_info
#
#         self.seed  =seed
#
#         self.num_per_cls = []
#
#         self.labels = torch.load(data_file+'/lab.pth.tar')[task] # list
#
#         if task_info['task'] == 'cls':
#             for label_id in range(self.num_cls):
#                 # select_id_all = self.labels[self.labels==label_id]
#                 num_id = (np.array(self.labels)==label_id).sum()
#                 print('class:',label_id,'---- num:',num_id)
#                 self.num_per_cls.append(num_id)
#         #
#         #
#         #     if sample_num_per_cls < 1001:
#         #         np.random.seed(seed)
#         #
#         #         select_ids = []
#         #         for label_id in range(self.num_cls):
#         #             select_id_all = self.img_names_list[self.img_names_list.iloc[:,2]==label_id]
#         #             select_id = select_id_all.iloc[:sample_num_per_cls,:]
#         #             select_ids.append(select_id)
#         #
#         #             # indices = np.random.choice(self.imgs.shape[0], size=sample_num, replace=False)
#         #         self.img_names_list = pd.concat(select_ids, axis=0, join='inner')
#         #         # self.labels = self.labels[select_ids]
#
#
#
#         # dims = len(self.imgs.shape)
#         # if dims == 3:
#         #     self.img_channel = 1
#         #     self.imgs = np.expand_dims(self.imgs, axis= -1)
#         # else:
#         #     self.img_channel = self.imgs.shape[3]
#
#         # self.sam_pixel_mean = torch.tensor([123.675, 116.28, 103.53]).view(-1,1,1)
#         # self.sam_pixel_std = torch.tensor([58.395, 57.12, 57.375]).view(-1,1,1)
#
#
#
#
#
#
#     def __len__(self):
#
#         return len(self.labels)
#
#     def __getitem__(self, item):
#
#         imgs = torch.load(self.data_file+'/img{}.pth.tar'.format(item))
#
#         #### left eye
#         left15_img = imgs['left_img']
#         right16_img = imgs['right_img']
#         label = self.labels[item]
#
#
#         if self.seed is not None:
#             if random.random() > 0.5:
#                 rotate_degree = random.randint(1, 4) * 90
#                 left15_img = TF.rotate(left15_img, angle=rotate_degree)
#                 # left15_img = left15_img.rotate(rotate_degree, Image.BILINEAR, expand=0)
#             if random.random() > 0.5:
#                 left15_img = TF.hflip(left15_img)
#             if random.random() > 0.5:
#                 left15_img = TF.vflip(left15_img)
#
#
#         #### right eye
#
#             if random.random() > 0.5:
#                 rotate_degree = random.randint(1, 4) * 90
#                 right16_img = TF.rotate(right16_img, angle=rotate_degree)
#             if random.random() > 0.5:
#                 right16_img = TF.hflip(right16_img)
#             if random.random() > 0.5:
#                 right16_img = TF.vflip(right16_img)
#
#
#
#
#         return left15_img, label, right16_img, label

