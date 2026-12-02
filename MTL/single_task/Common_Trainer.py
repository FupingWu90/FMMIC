# -*- coding:utf-8 -*-

# import copy
import torch
from torch.utils import tensorboard
# import tensorboardX as tb
import logging, os
# from itertools import cycle
from  torch.optim.lr_scheduler import _LRScheduler, ExponentialLR, CosineAnnealingLR
from evaluation import Evaluate_UKBB_Index
import torch.nn.functional as F
import torch.nn as nn
# from torch.cuda.amp import autocast as autocast
# from torch.cuda.amp import GradScaler as GradScaler
import datetime
# from torch.distributions.uniform import Uniform
# from random_noise_utils import DiscreteBetaDistribution, ProtoFixLoss_Cls, ProtoFixLoss_Seg
import numpy as np
# import random
# import rampers
import matplotlib.pyplot as plt
from timm.scheduler import CosineLRScheduler
from torch.cuda.amp import GradScaler
from peft import LoraConfig, get_peft_model,inject_adapter_in_model, TaskType

# class consistency_weight(object):
#     """
#
#     ramp_types = ['sigmoid_rampup', 'linear_rampup', 'cosine_rampup', 'log_rampup', 'exp_rampup']
#
#     """
#
#     def __init__(self, final_w, iters_per_epoch, rampup_starts=0, rampup_ends=7, ramp_type='sigmoid_rampup'):
#         self.final_w = final_w
#
#         self.iters_per_epoch = iters_per_epoch
#
#         self.rampup_starts = rampup_starts * iters_per_epoch
#
#         self.rampup_ends = rampup_ends * iters_per_epoch
#
#         self.rampup_length = (self.rampup_ends - self.rampup_starts)
#
#         self.rampup_func = getattr(rampers, ramp_type)
#
#         self.current_rampup = 0
#
#     def __call__(self, epoch, curr_iter):
#         cur_total_iter = self.iters_per_epoch * epoch + curr_iter
#
#         if cur_total_iter < self.rampup_starts:
#             return 0
#
#         self.current_rampup = self.rampup_func(cur_total_iter - self.rampup_starts, self.rampup_length)
#
#         return self.final_w * self.current_rampup


class Trainer(object):
    def __init__(self,model,checkpoint,config,task_info,train_loaders,val_loaders, test_loaders,save_dir):
        if 'lora' in config.backbone_update:
            # LoRA configuration
            target_modules = None
            if config.backbone in ['dino2_base','retfound','dinov3']:
                target_modules = [
                    # "proj",  # Embedding layer, if you want to include it
                    "qkv",  # Transformer blocks in the encoder part
                    # "fc1",  # Layer normalization in the encoder part
                    # "fc2"
                ]
            elif config.backbone in ['densenet121']:
                target_modules = []
                for name, module in model.named_modules():
                    if isinstance(module, torch.nn.Conv2d) and 'features' in name and 'conv' in name:
                        target_modules.append(name)

            lora_config = LoraConfig(
                r=8,  # Rank of LoRA adaptation matrices (adjust this parameter)
                lora_alpha=16,  # Scaling factor
                lora_dropout=0.1,  # Dropout rate for LoRA
                bias="none",  # Whether to add bias
                task_type=TaskType.FEATURE_EXTRACTION, #"FEATURE_EXTRACTION",  # Classification task
                target_modules=target_modules
            )

            # Wrap the model with LoRA
            model = inject_adapter_in_model(lora_config,model)

        self.model = model.cuda()
        self.config = config
        self.task_info = task_info

        ##  optimizer
        if config.backbone_update in ['ft',]:
            if self.config.backbone == 'dinov3':
                classifier_params = list(self.model.head.parameters())
            else:
                classifier_params = list(self.model.get_classifier().parameters())
            # classifier_param_names = set(name for name, _ in self.model.get_classifier().named_parameters())
            # other_params = [p for name, p in self.model.named_parameters() if name not in classifier_param_names]
            classifier_param_ids = set(id(param) for param in classifier_params)

            other_params = []
            for name, param in self.model.named_parameters():
                if id(param) not in classifier_param_ids:
                    other_params.append(param)




            # for p in self.model.encoder.parameters():  # to freeze computation
            #     p.requires_grad = False

            if config.Optim == 'SGD':
                self.encoder_optimizer = torch.optim.SGD([{'params': other_params}], lr=config.bb_lr,
                                                         weight_decay=5e-4, momentum=config.momentum)
                self.decoder_optimizer = torch.optim.SGD([{'params': classifier_params}], lr=config.lr,
                                                         weight_decay=5e-4, momentum=config.momentum)

            elif config.Optim == 'Adam':
                self.encoder_optimizer = torch.optim.Adam([{'params': other_params}], lr=config.bb_lr,
                                                          weight_decay=5e-4)
                self.decoder_optimizer = torch.optim.Adam([{'params': classifier_params}], lr=config.lr,
                                                          weight_decay=5e-4)

            elif config.Optim == 'AdamW':
                self.encoder_optimizer = torch.optim.AdamW([{'params': other_params}], lr=config.bb_lr)
                self.decoder_optimizer = torch.optim.AdamW([{'params': classifier_params}], lr=config.lr,
                                                           weight_decay=1e-2)
                # print(model.get_nonbackbon_params())

        elif config.backbone_update == 'lora':
            optimizer_grouped_parameters = []
            for name, param in self.model.named_parameters():
                if 'lora' in name:
                    optimizer_grouped_parameters.append(param)
                else:
                    param.requires_grad = False
            if self.config.backbone == 'dinov3':
                for param in self.model.head.parameters():
                    param.requires_grad = True
                    optimizer_grouped_parameters.append(param)
            else:
                for param in self.model.get_classifier().parameters():
                    param.requires_grad = True
                    optimizer_grouped_parameters.append(param)

            self.optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=config.bb_lr, weight_decay=1e-2)

        elif config.backbone_update == 'fz':
            if self.config.backbone == 'dinov3':
                classifier_params = list(self.model.head.parameters())
            else:
                classifier_params = list(self.model.get_classifier().parameters())
            # classifier_param_names = set(name for name, _ in self.model.get_classifier().named_parameters())
            # other_params = [p for name, p in self.model.named_parameters() if name not in classifier_param_names]
            # classifier_param_ids = set(id(param) for param in classifier_params)
            #
            #
            # other_params = []
            #
            # for name, param in self.model.named_parameters():
            #
            #     if id(param) not in classifier_param_ids:
            #         other_params.append(param)
            #
            #
            #
            # # classifier_params = model.get_classifier().parameters()
            # for param in other_params:
            #     param.requires_grad = False
            # for param in classifier_params:
            #     param.requires_grad = True

            if config.Optim == 'SGD':
                self.optimizer = torch.optim.SGD([{'params': classifier_params}], lr=config.lr,
                                                 weight_decay=5e-4, momentum=config.momentum)

            elif config.Optim == 'Adam':
                self.optimizer = torch.optim.Adam([{'params': classifier_params}], lr=config.lr,
                                                  weight_decay=5e-4)
            elif config.Optim == 'AdamW':
                self.optimizer = torch.optim.AdamW([{'params': classifier_params}], lr=config.lr,
                                                   weight_decay=1e-2)

        else:
            self.optimizer = torch.optim.AdamW([{'params': self.model.parameters()}], lr=config.lr,
                                               weight_decay=1e-2)

        # ---- sanity log: number of parameters held by every optimizer
        try:
            _n = lambda opt: sum(p.numel() for g in opt.param_groups for p in g['params'])
            if hasattr(self, 'decoder_optimizer'):
                print('[optim] encoder optimizer params: %d | head optimizer params: %d' % (_n(self.encoder_optimizer), _n(self.decoder_optimizer)), flush=True)
                assert _n(self.decoder_optimizer) > 0, 'the head optimizer holds no parameters'
            if hasattr(self, 'optimizer'):
                print('[optim] optimizer params: %d | trainable params: %d' % (_n(self.optimizer), sum(p.numel() for p in self.model.parameters() if p.requires_grad)), flush=True)
        except AttributeError as _e:
            print('[optim] sanity log skipped:', _e, flush=True)



        self.start_epoch = 0
        self.best_epoch = 0
        if self.task_info['metric'] == 'roc' or self.task_info['metric'] == 'macro_f1':
            self.best_metric = 0.0
        else:
            self.best_metric = 1000.0
        self.iter_counter = 0
        self.scaler = GradScaler()
        if checkpoint is not None:
            self.start_epoch = checkpoint['epoch']
            self.best_metric = checkpoint['best_metric']
            self.best_epoch = checkpoint['best_epoch']
            self.iter_counter = checkpoint['iter_counter']

            if self.config.backbone_update in ['ft',]:
                self.encoder_optimizer.load_state_dict(checkpoint['encoder_optimizer'])
                self.decoder_optimizer.load_state_dict(checkpoint['decoder_optimizer'])

            elif self.config.backbone_update in ['fz','scratch','lora']:
                self.optimizer.load_state_dict(checkpoint['optimizer'])

            self.model.load_state_dict(checkpoint['state_dict'])

            if 'scaler_state_dict' in checkpoint.keys():
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        if self.config.backbone_update in ['ft',]:
            self.scheduler = ExponentialLR(optimizer=self.decoder_optimizer, gamma=config.lr_decay)

        elif self.config.backbone_update in ['fz','scratch','lora']:
            self.scheduler = ExponentialLR(optimizer=self.optimizer, gamma=config.lr_decay) #CosineLRScheduler(self.optimizer, t_initial=self.config.total_epoch, cycle_limit=1, t_in_epochs=True) #ExponentialLR(optimizer=self.optimizer, gamma=config.lr_decay)

        self.train_loaders = train_loaders
        self.val_loaders = val_loaders
        self.test_loaders = test_loaders


        #self.epochs = config.epochs
        self.save_dir = save_dir
        self.logger = self._create_logger(save_dir)
        self.writer = tensorboard.SummaryWriter(os.path.join(save_dir, 'tensorboard_writer'))
        self.wrt_step = 0

        # if self.config.dataname == 'ChestMNIST':
        #     self.main_type = "multi-label-binary-class"
        # else:
        if self.config.num_cls == 1:
            self.main_type = 'c_value'
        elif self.config.num_cls == 2:
            self.main_type = 'binary'
        else:
            self.main_type = 'multi_cls'

        #self.test_dataset_path = config.datapath_test
        self.weights = None

        if task_info['task'] == 'cls':
            select_id_all = self.train_loaders.dataset.num_per_cls
            self.logger.info(f'\n---- num per cls in training: {select_id_all}')

            if self.config.lossb == 'lb':
                if self.main_type == 'binary':
                    self.weights = torch.tensor(select_id_all[0] / select_id_all[1], dtype=torch.float)
                    self.weights = self.weights.cuda()
                else:
                    # Class sample counts
                    class_counts = torch.tensor(select_id_all, dtype=torch.float)
                    class_counts = class_counts + 1e-6
                    # Inverse frequency
                    weights = 1.0 / class_counts
                    self.weights = weights / weights.sum() * len(select_id_all)

                    self.weights = self.weights.cuda()


            select_id_all = self.val_loaders.dataset.num_per_cls
            self.logger.info(f'\n---- num per cls in vali: {select_id_all}')

            select_id_all = self.test_loaders.dataset.num_per_cls
            self.logger.info(f'\n---- num per cls in test: {select_id_all}')
        else:
            select_id_all = len(self.train_loaders.dataset)
            self.logger.info(f'\n---- num in training: {select_id_all}')

            select_id_all = len(self.val_loaders.dataset)
            self.logger.info(f'\n---- num in vali: {select_id_all}')

            select_id_all = len(self.test_loaders.dataset)
            self.logger.info(f'\n---- num in test: {select_id_all}')



    def train(self,):


        self.logger.info(f'\n-------------------------Start training: total {self.config.total_epoch} epoches, {self.config.iter_per_epoch} iterations per epoch  -------------------------- ')
        # train
        self.logger.info(
            f'\n-------------------------dataset info: train {len(self.train_loaders.dataset)}; vali {len(self.val_loaders.dataset)}; test: {len(self.test_loaders.dataset)}  -------------------------- ')

        loss_list = []
        loss_file = self.save_dir + '/loss_change.npy'
        if os.path.exists(loss_file):
            loss_list = np.load(loss_file, allow_pickle=True).tolist()

        # ii = 0
        if self.config.backbone_update == 'fz':
            for param in self.model.parameters():
                param.requires_grad = False

            if self.config.backbone == 'dinov3':
                for param in self.model.head.parameters():
                    param.requires_grad = True
            else:
                for param in self.model.get_classifier().parameters():
                    param.requires_grad = True


        for epoch in range(self.start_epoch,self.config.total_epoch):
            self.model.train()

            dataloader = iter(self.train_loaders)
            train_starttime = datetime.datetime.now()


            for batch_idx in range(self.config.iter_per_epoch):  # self.outer_iter_per_epoch
                main_task_lr = 0.0
                if self.config.backbone_update in ['ft',]:
                    main_task_lr = self.decoder_optimizer.param_groups[0]['lr']

                elif self.config.backbone_update in ['fz','scratch','lora']:
                    main_task_lr = self.optimizer.param_groups[0]['lr']

                img_L, label_L,img_R, label_R = next(dataloader)

                img = None
                label = None

                if self.config.Train_Data == 'L':
                    img = img_L
                    label = label_L
                elif self.config.Train_Data == 'R':
                    img = img_R
                    label = label_R
                elif self.config.Train_Data == 'LR_Mix':
                    img = torch.cat((img_L, img_R), dim=0)
                    label = torch.cat((label_L, label_R), dim=0)
                elif self.config.Train_Data == 'LR_Combine':
                    img = torch.cat((img_L, img_R), dim=0)
                    label = label_R

                img = img.cuda()
                if self.main_type in ['c_value','binary']:
                    gt = label.float().cuda()
                elif self.main_type == "multi-label-binary-class":
                    gt = label.float().cuda()
                else:
                    gt = label.long().cuda()

                # update params
                self.model.zero_grad()

                # with autocast():
                # with torch.cuda.amp.autocast():  # Enable mixed precision
                #     task_out = self.model(img)
                #     task_loss = self.model_fit(task_out, gt)
                #
                # # Scaler steps
                # self.scaler.scale(task_loss).backward()

                task_out = self.model(img)
                task_loss = self.model_fit(task_out, gt)
                #
                #
                loss_list.append(task_loss.item())
                task_loss.backward()

                # log
                if batch_idx % 10 == 0:
                    self.logger.info(
                        f'\n epoch:{epoch}, iter: {batch_idx}, main task lr: {main_task_lr},  task loss: {task_loss}')

                if self.config.backbone_update in ['ft',]:
                    self.encoder_optimizer.step()
                    self.decoder_optimizer.step()

                    # self.scaler.step(self.encoder_optimizer)
                    # self.scaler.step(self.decoder_optimizer)
                    # self.scaler.unscale_(self.encoder_optimizer)
                    # self.scaler.unscale_(self.decoder_optimizer)
                    # self.encoder_optimizer.step()
                    # self.decoder_optimizer.step()
                    #
                    # self.scaler.update()

                elif self.config.backbone_update in ['fz','scratch','lora']:
                    self.optimizer.step()

                    # self.scaler.step(self.optimizer)
                    # self.scaler.update()

                self.iter_counter += 1

                if self.iter_counter % self.config.lr_decay_iters == 0:
                    self.scheduler.step()

                # del img_L, label_L,img_R, label_R, img, gt, task_out, task_loss
                # torch.cuda.empty_cache()
            # self.scheduler.step(epoch=epoch)


            train_endtime = datetime.datetime.now()  #MedMNIST_TEST_Tasks
            self.logger.info(f'\n epoch: {epoch},  train time: {(train_endtime - train_starttime).seconds}')

            num_evl = 20
            if self.config.total_epoch <num_evl:
                num_evl = self.config.total_epoch

            if (epoch % (self.config.total_epoch//num_evl) ==0) or (epoch==self.config.total_epoch-1):
                metric_ = Evaluate_UKBB_Index(self.config,self.val_loaders, self.model, self.save_dir, self.task_info, 'val',self.config.Train_Data)

                # metric_, _ = metric_all
                if self.task_info['metric'] == 'roc' or self.task_info['metric'] == 'macro_f1':
                    if metric_ > self.best_metric:
                        self.best_metric = metric_
                        self.best_epoch = epoch + 1
                        # best_model_file = os.path.join(self.save_dir, 'model_param.pkl')
                        # if os.path.exists(best_model_file):
                        #     os.remove(os.path.join(self.save_dir, 'model_param.pkl'))
                        torch.save(self.model.state_dict(), os.path.join(self.save_dir, 'model_param.pkl'))
                else:
                    if metric_ < self.best_metric:
                        self.best_metric = metric_
                        self.best_epoch = epoch + 1
                        # best_model_file = os.path.join(self.save_dir, 'model_param.pkl')
                        # if os.path.exists(best_model_file):
                        #     os.remove(os.path.join(self.save_dir, 'model_param.pkl'))
                        torch.save(self.model.state_dict(), os.path.join(self.save_dir, 'model_param.pkl'))


            # check_file = self.save_dir+'/checkpoint.pth.tar'
            # if os.path.exists(check_file):
            #     os.remove(check_file)
            if self.config.backbone_update in ['ft',]:
                torch.save({'epoch': epoch + 1,
                            'state_dict': self.model.state_dict(),
                            'best_epoch': self.best_epoch,
                            'best_metric': self.best_metric,
                            'iter_counter': self.iter_counter,
                            'encoder_optimizer': self.encoder_optimizer.state_dict(),
                            'decoder_optimizer': self.decoder_optimizer.state_dict(),
                           # 'scaler_state_dict': self.scaler.state_dict()
                            },
                           self.save_dir + 'checkpoint.pth.tar.tmp'); os.replace(self.save_dir + 'checkpoint.pth.tar.tmp', self.save_dir + 'checkpoint.pth.tar') # 'scaler_state_dict': scaler.state_dict(),  # Save scaler state



            elif self.config.backbone_update in ['fz','scratch','lora']:
                torch.save({'epoch': epoch + 1,
                            'state_dict': self.model.state_dict(),
                            'best_epoch': self.best_epoch,
                            'best_metric': self.best_metric,
                            'iter_counter': self.iter_counter,
                            'optimizer': self.optimizer.state_dict(),
                            # 'scaler_state_dict': self.scaler.state_dict()
                            }, self.save_dir + 'checkpoint.pth.tar.tmp'); os.replace(self.save_dir + 'checkpoint.pth.tar.tmp', self.save_dir + 'checkpoint.pth.tar')

            np.save(self.save_dir + '/loss_change.npy', np.array(loss_list))

        self.logger.info(f'\n-------------------------End training -------------------------- ')

        # evaluate
        self.logger.info(f'\n-------------------------Start Testing -------------------------- ')

        self.model.load_state_dict(torch.load(os.path.join(self.save_dir, 'model_param.pkl'), weights_only=True))
        acc_metric = Evaluate_UKBB_Index(self.config,self.test_loaders, self.model,self.save_dir, self.task_info, 'test',self.config.Train_Data)

        if self.task_info['metric'] == 'roc' or self.task_info['metric'] == 'macro_f1':
            metric_all_list, confuse_L_list,confuse_R_list =  acc_metric
            np.save(self.save_dir + 'test_ndarray.npy', np.array([metric_all_list]))
            np.save(self.save_dir + 'test_L_confuse_ndarray.npy', np.array([confuse_L_list]))
            np.save(self.save_dir + 'test_R_confuse_ndarray.npy', np.array([confuse_R_list]))
        else:
            metric_all_list = acc_metric
            np.save(self.save_dir + 'test_ndarray.npy', np.array([metric_all_list]))

        # acc1, auc1 = acc_metric
        # np.save(self.save_dir + 'test_ndarray.npy', np.array([[acc1, auc1]]))
        # save model
        # torch.save(self.model.state_dict(), os.path.join(self.save_dir, 'model_param.pkl'))

        # save loss curve
        if len(loss_list) != 0:
            if len(loss_list) > 15000:
                loss_list = loss_list[:15000]

            # np.save(self.save_dir + '/loss_change.npy', np.array(loss_list))
            # %% plot loss
            loss_np = np.array(loss_list)
            cumsum_main = np.cumsum(loss_np)
            main_avg = cumsum_main / (np.arange(1, len(loss_list) + 1))

            plt.plot(main_avg)
            plt.title("Training Loss")
            plt.xlabel("Iteration")
            plt.ylabel("Loss")
            plt.savefig(self.save_dir + "/train_loss.png")
            plt.close()


        self.logger.info(f'\n-------------------------End Testing -------------------------- ')

        # torch.save({'best_epoch': self.best_epoch,
        #             'best_metric': self.best_metric,
        #             }, self.save_dir + 'checkpoint_finish.pth.tar')
        #
        # checkpoint_file = self.save_dir + 'checkpoint.pth.tar'
        # if os.path.exists(checkpoint_file):
        #     os.remove(checkpoint_file)

        for handler in self.logger.handlers:
            handler.close()  # Close each handler to release resources
            self.logger.removeHandler(handler)  # Remove the handler from the logger


    def _create_logger(self, save_dir):
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        logfile = os.path.join(save_dir, 'training.log')

        fh = logging.FileHandler(logfile, mode='a')
        fh.setLevel(logging.DEBUG)

        logger.addHandler(fh)

        return logger




    def model_fit(self, x_pred, x_output):
        if self.main_type == 'multi_cls':
            x_output = x_output.long().cuda()
            loss = F.cross_entropy(x_pred, x_output, weight=self.weights)
        elif self.main_type == 'binary':
            loss = F.binary_cross_entropy_with_logits(x_pred.squeeze(1), x_output.squeeze(),pos_weight= self.weights)
        elif self.main_type == 'c_value':
            loss = F.smooth_l1_loss(x_pred.squeeze(1), x_output.squeeze())

        elif self.main_type == 'multi-label-binary-class':
            loss = F.binary_cross_entropy_with_logits(x_pred, x_output,pos_weight= self.weights)

        return loss


        # if prob_type == 'multi_cls':
        #     # semantic loss: depth-wise cross entropy
        #     loss = F.cross_entropy(x_pred, x_output.squeeze(1), ignore_index=-1)
        #
        #
        #     return loss
        #
        # if prob_type == 'recon':
        #     # depth loss: l1 norm
        #     loss = F.mse_loss(x_pred, x_output)
        #     # Dice_loss = dice_loss(x_pred, x_output)
        #     return loss
        #
        # if prob_type == 'binary':
        #     # depth loss: l1 norm
        #     loss = F.binary_cross_entropy_with_logits(x_pred.squeeze(1), x_output.squeeze(1))
        #     # Dice_loss = dice_loss(x_pred, x_output)
        #     return loss





    def loss_cot(self,U_p1, U_p2):

        # the Jensen-Shannon divergence between p1(x) and p2(x)

        S = nn.Softmax(dim=1).cuda()

        LS = nn.LogSoftmax(dim=1).cuda()

        a1 = 0.5 * (S(U_p1) + S(U_p2))

        loss1 = a1 * torch.log(a1)

        loss1 = -torch.mean(loss1)

        loss2 = S(U_p1) * LS(U_p1)

        loss2 = -torch.mean(loss2)

        loss3 = S(U_p2) * LS(U_p2)

        loss3 = -torch.mean(loss3)

        return (loss1 - 0.5 * (loss2 + loss3))

    def loss_div(self, U_p1, U_p2):
        logp_hat = F.log_softmax(U_p1, dim=1)
        pred = F.softmax(U_p2, dim=1)
        lds = F.kl_div(logp_hat, pred, reduction='mean')

        return lds
