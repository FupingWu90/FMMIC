# -*- coding:utf-8 -*-

import os
# import subprocess
# # Set the custom path where you want to save the pretrained models
#
# # Set the TORCH_HOME environment variable to the custom path
import sys
# retizero/, util/ and Backbones/ are shared with the multi-task code one folder up
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Folders are taken from environment variables (see ../README.md):
#   FMMIC_CKPT   pre-trained weights: TIMM/ (cache of the timm hub), RETFound/RETFound_cfp_weights.pth, RetiZero/RetiZero.pth,
#                DINOv3/dinov3 (clone of the DINOv3 repository) and DINOv3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
#   FMMIC_UKBB   pre-processed fundus images as tensors: <size>/train, <size>/vali, <size>/test with size 224 and 518
CKPT_ROOT = os.environ.get('FMMIC_CKPT', './FoundCheckpoints')
UKBB_ROOT = os.environ.get('FMMIC_UKBB', './UKBBRetinal/tensor_data_v1')
os.environ.setdefault('HF_HOME', os.path.join(CKPT_ROOT, 'TIMM'))
import argparse
import torch
from torch.backends import cudnn
# from Network import EffFTFoundClsNet
from Common_Trainer import Trainer
from dataset import *
import numpy as np
import datetime
from utils_useless import *
# from Backbones.DINO.utils import neq_load_external_vit
import models_vit
from util.pos_embed import interpolate_pos_embed
import timm
from timm.models.layers import trunc_normal_
import pandas as pd

from torch.utils.data.sampler import WeightedRandomSampler
import gc


from retizero.Finetuning import Model_Finetuing

#torch.multiprocessing.set_sharing_strategy('file_system')

# print(os.environ.get('HF_HOME'))

""" Path Config """

# CKDTask_IndexColumn_Dict = {'icd':4, 'egfr_value':5, 'uacr_value':6, 'ckd_binary':7, 'egfr_6stage':8, 'uacr_3stage':9, 'ckd_6stage':10, 'egfr_5stage':11, 'ckd_5stage':12}
# CKDTask_classes_Dict = {'icd':2, 'ckd_binary':2, 'egfr_6stage':6, 'uacr_3stage':3, 'ckd_6stage':7, 'egfr_5stage':5, 'ckd_5stage':6}
# CKDTask_labels_Dict = {'icd':['negative','positive'], 'ckd_binary':['negative','positive'], 'egfr_6stage':['G1','G2','G3a','G3b','G4','G5'], 'uacr_3stage':['A1','A2','A3'], 'ckd_6stage':['Normal','G1','G2','G3a','G3b','G4','G5'], 'egfr_5stage':['G1','G2','G3','G4','G5'], 'ckd_5stage':['Normal','G1','G2','G3','G4','G5']}

Task_List = ['Sex', 'Age', 'HbA1c', 'glucose', 'bmi','SBP'] # 'ckd_6stage', 'egfr_6stage','icd', 'ckd_binary','diabete',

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

Indice_Column_NumCls_Dict = {'Age':{'left_image_file_path':0,'right_image_file_path':6,'colum':0,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                             'Sex':{'left_image_file_path':0,'right_image_file_path':6,'colum':1,'num_cls':2,'label_names':['male','female'],'metric':'roc','task':'cls'},
                            'HbA1c':{'left_image_file_path':0,'right_image_file_path':6,'colum':2,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                            'glucose':{'left_image_file_path':0,'right_image_file_path':6,'colum':3,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                            'bmi':{'left_image_file_path':0,'right_image_file_path':6,'colum':4,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},
                            'icd':{'left_image_file_path':0,'right_image_file_path':6,'colum':5,'num_cls':2,'label_names':['negative','positive'],'metric':'roc','task':'cls'},
                            'ckd_binary':{'left_image_file_path':0,'right_image_file_path':6,'colum':6,'num_cls':2,'label_names':['negative','positive'],'metric':'roc','task':'cls'},
                            'egfr_6stage':{'left_image_file_path':0,'right_image_file_path':6,'colum':7,'num_cls':6,'label_names':['G1','G2','G3a','G3b','G4','G5'],'metric':'macro_f1','task':'cls'},
                            'ckd_6stage':{'left_image_file_path':0,'right_image_file_path':6,'colum':8,'num_cls':7,'label_names':['Normal','G1','G2','G3a','G3b','G4','G5'],'metric':'macro_f1','task':'cls'},
                            'diabete':{'left_image_file_path':0,'right_image_file_path':6,'colum':9,'num_cls':2,'label_names':['negative','positive'],'metric':'roc','task':'cls'},
                            'SBP':{'left_image_file_path':0,'right_image_file_path':6,'colum':10,'num_cls':1,'label_names':None,'metric':'mse','task':'regression'},

                             }

LR_List1 = [1e-3,1e-4,1e-5,1e-6]
LR_List2 = [1e-4,1e-5,1e-6,1e-7]

Backbon_Dict = {'vgg16':'vgg16.tv_in1k',
                'resnet18':'resnet18.a1_in1k',
                'densenet121':'densenet121.ra_in1k',
                'effi_b4':'efficientnet_b4.ra2_in1k',

                'Incept_v3':'inception_v3.tv_in1k', # classification

                'InceptResnet_v2':'inception_resnet_v2.tf_in1k', # classification
                #'Mobile_v3':'mobilenetv3_small_100.lamb_in1k',# classification


                'vit_b16':'vit_base_patch16_224.augreg2_in21k_ft_in1k',
                'clip_b16':'vit_base_patch16_clip_224.laion2b_ft_in12k_in1k',
                'eva_clip':  'eva02_base_patch14_224.mim_in22k', #'eva02_base_patch16_clip_224.merged2b_s8b_b131k',
                'clip_opai':'vit_base_patch16_clip_224.openai_ft_in12k_in1k',

                'clip_opaif':'vit_base_patch16_clip_quickgelu_224.openai',  # OpenAI weights were trained with QuickGELU
                'dino_base':'vit_base_patch16_224.dino',
                'dino_small':'vit_small_patch16_224.dino',
                'dino2_small':'vit_small_patch14_dinov2.lvd142m',
                'dino2_base':'vit_base_patch14_dinov2.lvd142m',
                'sam_base':'samvit_base_patch16.sa1b',
                'sam_cls':'vit_base_patch16_224.sam_in1k'}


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

def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)


def index_map(x):
    y = x.split('/')[-1].split('_')
    return y[0] + '_' + y[2] + '_' + y[3]

def reset_index_name(dataframe):
    names_list = dataframe.iloc[:,0].to_list()
    index_new = [index_map(name_new) for name_new in names_list]
    dataframe.index = index_new

    return dataframe


# def get_username_for_pid(pid):
#     try:
#         result = subprocess.run(
#             ["ps", "-o", "user=", "-p", str(pid)],
#             capture_output=True, text=True, check=True
#         )
#         return result.stdout.strip()
#     except subprocess.CalledProcessError:
#         return "N/A"
#
#
# def print_gpu_processes_with_users(file=sys.stdout):
#     print("=== GPU Debug Info with Users ===", file=file)
#
#     pid = os.getpid()
#     print(f"Current Python PID: {pid}", file=file)
#
#     cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "Not Set")
#     print(f"CUDA_VISIBLE_DEVICES: {cuda_visible_devices}\n", file=file)
#
#     try:
#         result = subprocess.run(
#             ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
#             capture_output=True, text=True, check=True
#         )
#
#         print(f"{'PID':>8} {'User':>10} {'Process Name':>20} {'Used Memory (MiB)':>20}", file=file)
#         print("-" * 60, file=file)
#         for line in result.stdout.strip().splitlines():
#             parts = [p.strip() for p in line.split(',')]
#             if len(parts) != 3:
#                 continue
#             proc_pid, proc_name, used_mem = parts
#             username = get_username_for_pid(proc_pid)
#             print(f"{proc_pid:>8} {username:>10} {proc_name:>20} {used_mem:>20}", file=file)
#     except subprocess.CalledProcessError as e:
#         print("Failed to run nvidia-smi:", e, file=file)
#
#     if torch.cuda.is_available():
#         for i in range(torch.cuda.device_count()):
#             print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}", file=file)
#             print(f"  Allocated memory: {torch.cuda.memory_allocated(i) / 1024 ** 2:.2f} MB", file=file)
#             print(f"  Reserved memory:  {torch.cuda.memory_reserved(i) / 1024 ** 2:.2f} MB", file=file)
#     else:
#         print("No CUDA device is available.", file=file)
#
#     print("=== End GPU Debug Info ===\n", file=file)





def training_validation(configs):
    # pretrain
    cur_path = os.path.abspath(os.curdir)
    #configs.pretrained_model = cur_path + '/' + 'DATA/pytorch-weight/resnet50_v1c.pth'
    # arguments: dataname,img_size,img_resize,train_num_per_cls, // backbone,backbone_update,bb_lr,feat_adaptor_depth,linear_clsfier_depth,num_heads,//  prob_type,global_w,total_Iter_Num,BatchSize,Optim,lr
    if configs.lossb in ['lb','cb']:
        SAVE_DIR_Prefix = cur_path + '/' + '{}/{}/'.format(configs.task_name,configs.Train_Data) \
                    + '{}_{}/'.format(configs.backbone_update,configs.bb_lr)+ '{}_Iter{}/'.format(configs.backbone,configs.total_Iter_Num)+ '{}_lr{}_{}_bs{}_{}/'.format(configs.Optim, configs.lr,configs.lr_decay,configs.BatchSize,configs.lossb)
    else:
        SAVE_DIR_Prefix = cur_path + '/' + '{}/{}/'.format(configs.task_name, configs.Train_Data) \
                          + '{}_{}/'.format(configs.backbone_update, configs.bb_lr) + '{}_Iter{}/'.format(
            configs.backbone, configs.total_Iter_Num) + '{}_lr{}_{}_bs{}/'.format(configs.Optim, configs.lr,
                                                                                     configs.lr_decay,
                                                                                     configs.BatchSize)
    if not os.path.exists(SAVE_DIR_Prefix):
        # os.mkdir(SAVE_DIR)
        os.makedirs(SAVE_DIR_Prefix)

    # Call at the start of your training script
    # with open(SAVE_DIR_Prefix+"gpu_debug_log.txt", "w") as f:
    #     # Redirect all prints inside this block to the file
    #     print_gpu_processes_with_users(file=f)



    for sample_random_seed in configs.random_seeds:
        save_result_file = SAVE_DIR_Prefix + 'seed{}/test_ndarray.npy'.format(sample_random_seed)
        if os.path.exists(save_result_file):
            continue
        if sample_random_seed < 100:

            control_seed(sample_random_seed)

            train_starttime = datetime.datetime.now()


            SAVE_DIR_Seed = SAVE_DIR_Prefix + 'seed{}/'.format(sample_random_seed)
            if not os.path.exists(SAVE_DIR_Seed):
                # os.mkdir(SAVE_DIR)
                os.makedirs(SAVE_DIR_Seed)

            ## model
            # with torch.no_grad():
            #     torch.cuda.empty_cache()
            #
            # gc.collect()

            out_ch = configs.num_cls
            if configs.num_cls == 2:
                out_ch = 1

            if configs.backbone == 'retfound':

                Model_Main = models_vit.__dict__['RETFound_mae'](
                    num_classes=out_ch,
                    drop_path_rate=0.2,
                    # global_pool=True,
                )

                # load RETFound weights
                if configs.backbone_update != 'scratch':
                    checkpoint = torch.load(
                        os.path.join(CKPT_ROOT, 'RETFound', 'RETFound_cfp_weights.pth'),
                        map_location='cpu', weights_only=False)
                    checkpoint_model = checkpoint['model']
                    state_dict = Model_Main.state_dict()
                    for k in ['head.weight', 'head.bias']:
                        if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                            print(f"Removing key {k} from pretrained checkpoint")
                            del checkpoint_model[k]

                    # interpolate position embedding
                    interpolate_pos_embed(Model_Main, checkpoint_model)

                    # load pre-trained model
                    msg = Model_Main.load_state_dict(checkpoint_model, strict=False)

                    # assert set(msg.missing_keys) == {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}

                # manually initialize fc layer
                trunc_normal_(Model_Main.head.weight, std=2e-5)
                mean,std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

            elif configs.backbone == 'retizero':
                weight_path = os.path.join(CKPT_ROOT, 'RetiZero', 'RetiZero.pth')
                Model_Main = Model_Finetuing(model_name="lora", class_num=out_ch, weight_path=weight_path)

                mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

            elif configs.backbone == 'dinov3':
                REPO_DIR = os.path.join(CKPT_ROOT, 'DINOv3', 'dinov3')
                weight_file = os.path.join(CKPT_ROOT, 'DINOv3', 'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth')
                if configs.backbone_update == 'scratch':
                    Model_Main = torch.hub.load(REPO_DIR, 'dinov3_vitb16', source='local', pretrained=False)
                else:
                    Model_Main = torch.hub.load(REPO_DIR, 'dinov3_vitb16', source='local', weights=weight_file)

                Model_Main.head = torch.nn.Linear(Model_Main.embed_dim, out_ch)
                # only the new head is initialised (init_weights() of the model would re-initialise the pre-trained backbone)
                torch.nn.init.trunc_normal_(Model_Main.head.weight, std=0.02); torch.nn.init.zeros_(Model_Main.head.bias)


            else:
                if configs.backbone_update == 'scratch':
                    Model_Main = timm.create_model(Backbon_Dict[configs.backbone], pretrained=False, num_classes=out_ch)
                else:

                    Model_Main = timm.create_model(Backbon_Dict[configs.backbone], pretrained=True, num_classes=out_ch)
                mean, std = Model_Main.default_cfg['mean'], Model_Main.default_cfg['std']


            ## dataloader
            train_file = os.path.join(UKBB_ROOT, '224', 'train')
            vali_file = os.path.join(UKBB_ROOT, '224', 'vali')
            test_file = os.path.join(UKBB_ROOT, '224', 'test')
            if 'dino2' in configs.backbone:
                configs.img_resize = 518
                train_file = os.path.join(UKBB_ROOT, '518', 'train')
                vali_file = os.path.join(UKBB_ROOT, '518', 'vali')
                test_file = os.path.join(UKBB_ROOT, '518', 'test')

            # if configs.backbone == 'dinov3':
            #     configs.img_resize = 512

            task_info_ = Indice_Column_NumCls_Dict[configs.task_name]



            train_dataset = UKBBRetinal_Labels(data_file=train_file,task=configs.task_name, task_info = task_info_,seed=sample_random_seed)
            val_dataset = UKBBRetinal_Labels(data_file=vali_file,task=configs.task_name,task_info = task_info_)
            test_dataset = UKBBRetinal_Labels(data_file=test_file,task=configs.task_name,task_info = task_info_)


            if len(train_dataset) < configs.BatchSize :
                configs.BatchSize =len(train_dataset)

            if configs.lossb == 'cb':
                shuffle_0 = None
                select_id_all = train_dataset.num_per_cls

                # Class sample counts
                class_counts = torch.tensor(select_id_all, dtype=torch.float)
                class_counts = class_counts + 1e-6
                # Inverse frequency
                weights = 1.0 / class_counts

                sample_weights = weights[np.array(train_dataset.labels)]
                sample_weights = torch.tensor(sample_weights, dtype=torch.float32)
                sampler_0 = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights),
                                                replacement=True)

            else:
                shuffle_0 =True
                sampler_0 = None


            train_loaders = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=configs.BatchSize,
                                                        shuffle=shuffle_0,sampler=sampler_0,
                                                        num_workers=int(os.environ.get('UKBB_WORKERS', max(1, min(8, len(os.sched_getaffinity(0)) - 1)))), drop_last=True)
            val_loaders = torch.utils.data.DataLoader(dataset=val_dataset, batch_size=64, num_workers=int(os.environ.get('UKBB_WORKERS', max(1, min(8, len(os.sched_getaffinity(0)) - 1)))))
            test_loaders = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=64, num_workers=int(os.environ.get('UKBB_WORKERS', max(1, min(8, len(os.sched_getaffinity(0)) - 1)))))

            configs.iter_per_epoch = len(train_loaders)
            configs.total_epoch = configs.total_Iter_Num // configs.iter_per_epoch + 1
            # if configs.total_epoch == 0:
            #     configs.total_epoch = 1







            # training
            checkpoint_file = SAVE_DIR_Seed + 'checkpoint.pth.tar'
            checkpoint = None
            if os.path.exists(checkpoint_file):
                checkpoint = torch.load(checkpoint_file, weights_only=False)

            trainer = Trainer(Model_Main,checkpoint,configs,Indice_Column_NumCls_Dict[configs.task_name],train_loaders,val_loaders, test_loaders,SAVE_DIR_Seed)
            trainer.train()

            train_endtime = datetime.datetime.now()
            print('train time:', (train_endtime - train_starttime).seconds)


    total_metrics = []#np.zeros((1, 2))
    for cv in range(1):
        SAVE_DIR_Seed = SAVE_DIR_Prefix + 'seed{}/'.format(cv)

        metric_ndarray = np.load(SAVE_DIR_Seed + 'test_ndarray.npy', allow_pickle=True)

        total_metrics.append(metric_ndarray)

        #total_metrics = np.concatenate((total_metrics, metric_ndarray), axis=0)

    total_metrics = np.concatenate(total_metrics, axis=0)

    average_accuracy = np.mean(total_metrics, axis=0)
    std_accuracy = np.std(total_metrics, axis=0)
    np.save(SAVE_DIR_Prefix + 'test_ndarray_mean_std.npy', np.stack((average_accuracy, average_accuracy)))


    with open("%s/fivef_testout_index.txt" % SAVE_DIR_Prefix, "a") as f:
        f.writelines(
            ["average_accuracy of acc,auc:", "", str(average_accuracy.tolist()), "\n\n", "std_accuracy:", "",
             str(std_accuracy.tolist())
             ])

    if Indice_Column_NumCls_Dict[configs.task_name]['metric'] == 'roc' or Indice_Column_NumCls_Dict[configs.task_name]['metric'] == 'macro_f1':
        total_conf_metrics_L = np.zeros((1, configs.num_cls, configs.num_cls))
        total_conf_metrics_R = np.zeros((1, configs.num_cls, configs.num_cls))
        for cv in range(1):
            SAVE_DIR_Seed = SAVE_DIR_Prefix + 'seed{}/'.format(cv)

            metric_ndarray_L = np.load(SAVE_DIR_Seed + 'test_L_confuse_ndarray.npy', allow_pickle=True)
            total_conf_metrics_L = np.concatenate((total_conf_metrics_L, metric_ndarray_L.astype(float)), axis=0)

            metric_ndarray_R = np.load(SAVE_DIR_Seed + 'test_R_confuse_ndarray.npy', allow_pickle=True)
            total_conf_metrics_R = np.concatenate((total_conf_metrics_R, metric_ndarray_R.astype(float)), axis=0)

        average_con_L = np.mean(total_conf_metrics_L[1:], axis=0)
        average_con_R = np.mean(total_conf_metrics_R[1:], axis=0)
        np.save(SAVE_DIR_Prefix + 'test_ndarray_mean_confuse.npy', np.stack((average_con_L, average_con_R)))

        with open("%s/fivef_testout_index.txt" % SAVE_DIR_Prefix, "a") as f:
            f.writelines(
                ["\n\n","average_conf left and right:", "\n", str(average_con_L.tolist()),  "", "\n\n",
                 str(average_con_R.tolist())
                 ])




def main(configs):


    training_validation(configs)


if __name__ == '__main__':


    ## set parameters
    parser = argparse.ArgumentParser()

    # network param
    parser.add_argument('--backbone', type=str, default='vgg16')



    # dataset param
    parser.add_argument('--Data_Path', type=str,
                        default='./UKBB/AutoMorph_segmentation/')
    parser.add_argument('--Excel_Path_meta', type=str,
                        default='./UKBB_Index')
    parser.add_argument('--Excel_Path_ckd', type=str,
                        default='./UKBB_Index/CKD')
    parser.add_argument('--Excel_Path_diabete', type=str,
                        default='./UKBB_Index/Diabete')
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

    parser.add_argument('--backbone_update', type=str, default='freeze') # 'freeze', 'finetune' lossb
    parser.add_argument('--bb_lr', type=float, default=1e-6)

    parser.add_argument('--lossb', type=str, default='None') # 'lb', 'None'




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

    if CONFIGs.job_array_id > -1:
        if CONFIGs.backbone_update == 'ft':
            task_id, lr_id = divmod(CONFIGs.job_array_id, 4)
            CONFIGs.task_name = Task_List[task_id]  # list(Indice_Column_NumCls_Dict.keys())[task_id]

            # CONFIGs.label_names = Indice_Column_NumCls_Dict[CONFIGs.task_name]['label_names']
            # CONFIGs.metric = Indice_Column_NumCls_Dict[CONFIGs.task_name]['metric']

            if CONFIGs.backbone in ['vgg16','resnet18','densenet121','effi_b4','Incept_v3','InceptResnet_v2']:
                CONFIGs.bb_lr = LR_List1[lr_id]
            else:
                CONFIGs.bb_lr = LR_List2[lr_id]

        elif CONFIGs.backbone_update in ['fz', 'scratch','lora']:
            CONFIGs.task_name = Task_List[CONFIGs.job_array_id]  # list(Indice_Column_NumCls_Dict.keys())[CONFIGs.job_array_id]

            # CONFIGs.label_names = Indice_Column_NumCls_Dict[CONFIGs.task_name]['label_names']
            # CONFIGs.metric = Indice_Column_NumCls_Dict[CONFIGs.task_name]['metric']

    CONFIGs.num_cls = Indice_Column_NumCls_Dict[CONFIGs.task_name]['num_cls']
    if CONFIGs.backbone == 'dino2_base' and CONFIGs.backbone_update == 'ft':
        CONFIGs.BatchSize = 32
    elif CONFIGs.backbone == 'dino2_base' and CONFIGs.backbone_update == 'scratch':
        CONFIGs.BatchSize = 32
    # elif CONFIGs.backbone == 'dinov3' and CONFIGs.backbone_update == 'ft':
    #     CONFIGs.BatchSize = 32
    # elif CONFIGs.backbone == 'dinov3' and CONFIGs.backbone_update == 'scratch':
    #     CONFIGs.BatchSize = 32
    else:
        CONFIGs.BatchSize = 64

    # CONFIGs.total_Iter_Num = 8000
    # CONFIGs.lr_decay_iters = 120

    #os.environ["CUDA_VISIBLE_DEVICES"] = '0' #CONFIGs.GPU_ID
    cudnn.benchmark = True





    main(CONFIGs)