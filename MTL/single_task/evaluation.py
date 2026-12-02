# -*- coding:utf-8 -*-

import torch
from torch import nn
import numpy as np
from PIL import Image
from scipy import stats
from dataset import *
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score,confusion_matrix,r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def confusion_matrix_c(rater_a, rater_b, min_rating=None, max_rating=None):
    assert(len(rater_a) == len(rater_b))
    if min_rating is None:
        min_rating = min(rater_a + rater_b)
    if max_rating is None:
        max_rating = max(rater_a + rater_b)
    num_ratings = int(max_rating - min_rating + 1)
    conf_mat = [[0 for i in range(num_ratings)]
                for j in range(num_ratings)]
    for a, b in zip(rater_a, rater_b):
        conf_mat[a - min_rating][b - min_rating] += 1
    return conf_mat


def histogram(ratings, min_rating=None, max_rating=None):
    if min_rating is None:
        min_rating = min(ratings)
    if max_rating is None:
        max_rating = max(ratings)
    num_ratings = int(max_rating - min_rating + 1)
    hist_ratings = [0 for x in range(num_ratings)]
    for r in ratings:
        hist_ratings[r - min_rating] += 1
    return hist_ratings


def drawing_cm_map(cm,xticklabels,yticklabels,task_name,save_path):
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap='viridis',xticklabels=xticklabels, yticklabels=yticklabels)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.savefig(os.path.join(save_path, '{}.png').format(task_name))
    plt.close()


def drawing_pred_map(pred,target,task_name,save_path):
    # Fit the model
    model = LinearRegression()
    model.fit(pred.reshape(-1,1), target)

    # Make predictions
    y_pred = model.predict(pred.reshape(-1,1))

    # Scatter plot
    plt.scatter(target, pred, color='blue', label='Actual data')

    # Regression line
    plt.plot(y_pred, pred, color='red', label='Regression line')

    # Identity line (dotted)
    plt.plot([target.min()-1, target.max()+1], [target.min()-1, target.max()+1], color='green', linestyle='--', label='Identity line')

    # Enhancements
    plt.title('Scatter plot between Predicted and Target Values')
    plt.xlabel('True Values')
    plt.ylabel('Predictions')
    plt.legend()

    # Calculate R^2
    r2 = r2_score(target, y_pred)
    plt.text(target.min(), pred.max(), f'R²: {r2:.2f}', fontsize=12)  # x, y defines the position of the text

    plt.savefig(os.path.join(save_path, '{}.png').format(task_name))
    plt.close()


def Evaluate_UKBB_Index(config,Test_Loaders,model,save_dir,task_info,mode,Train_data):
    imagenet_mean = np.array([0.485, 0.456, 0.406])
    imagenet_std = np.array([0.229, 0.224, 0.225])
    #img_size = config.Img_Size
    model.eval()
    if mode == 'test':
        params_num = count_parameters(model)
    else:
        params_num = count_parameters(model)

    if task_info['metric'] == 'roc':

        soft_m = nn.Sigmoid()

        if mode != 'test':
            bi_correct = 0
            bi_prob_list = []
            bi_true_list = []

            bi_pred_left = []
            with torch.no_grad():  # operations inside don't track history
                #test_dataset = Test_Loaders

                for i, (img_L, label_L, img_R, label_R) in enumerate(Test_Loaders):

                    if Train_data == 'L':
                        img = img_L
                        label = label_L
                    elif Train_data == 'R':
                        img = img_R
                        label = label_R
                    elif Train_data == 'LR_Mix':
                        img = torch.cat((img_L, img_R), dim=0)
                        label = torch.cat((label_L, label_R), dim=0)
                    elif Train_data == 'LR_Combine':
                        img = torch.cat((img_L, img_R), dim=0)
                        label = label_R

                    img =img.cuda()

                    test_pred_i = model(img)
                    pred_prob_i = soft_m(test_pred_i).squeeze().cpu()
                    y_pred_i = (pred_prob_i > 0.5)*1

                    bi_pred_left += y_pred_i.numpy().tolist()

                    bi_prob_list += pred_prob_i.numpy().tolist()
                    bi_true_list += label.numpy().tolist()

                    bi_correct += y_pred_i.eq(label.data).sum().item()




            if Train_data == 'LR_Mix':
                total_num = len(Test_Loaders.dataset) *2
            else:
                total_num = len(Test_Loaders.dataset)

            acc = 100. * bi_correct / total_num
            roc = roc_auc_score(np.array(bi_true_list), np.array(bi_prob_list))
            f1_R_macro = f1_score(np.array(bi_true_list), np.array(bi_pred_left), average='macro')

            with open("%s/testout_index.txt" % (save_dir), "a") as f:
                f.writelines(
                    ["\n\n\n", mode, ":","\n","params: ", str(params_num), "test", ":", "Accuracy------", "correct number:" \
                        , str(bi_correct), ",total number: ", str(total_num), ",ratio: ",
                     str(acc), ",roc: ", str(roc), 'f1_macro:', str(f1_R_macro)
                     ])

            return f1_R_macro

        else: # mode test
            if Train_data != 'LR_Combine':
                bi_correct_left = []
                bi_correct_right = []

                bi_pred_left = []
                bi_pred_right = []

                bi_prob_list_R = []
                bi_prob_list_L = []
                label_all = []
                with torch.no_grad():  # operations inside don't track history
                    # test_dataset = Test_Loaders

                    for i, (img_L, label_L, img_R, label_R) in enumerate(Test_Loaders):

                        # left eye
                        img_L = img_L.cuda()

                        test_pred_i_L = model(img_L)
                        pred_prob_i_L = soft_m(test_pred_i_L).squeeze().cpu()
                        y_pred_i_L = (pred_prob_i_L > 0.5) * 1
                        bi_pred_left += y_pred_i_L.numpy().tolist()

                        bi_prob_list_L += pred_prob_i_L.numpy().tolist()

                        #bi_correct_left += y_pred_i_L.eq(label_L.data).sum().item()
                        true_index_L = (y_pred_i_L == label_L.data)*1
                        bi_correct_left += true_index_L.numpy().tolist()
                        label_all += label_L.numpy().tolist()

                        # right eye
                        img_R = img_R.cuda()

                        test_pred_i_R = model(img_R)
                        pred_prob_i_R = soft_m(test_pred_i_R).squeeze().cpu()
                        y_pred_i_R = (pred_prob_i_R > 0.5) * 1
                        bi_pred_right += y_pred_i_R.numpy().tolist()

                        bi_prob_list_R += pred_prob_i_R.numpy().tolist()

                        #bi_correct_right += y_pred_i_R.eq(label_R.data).sum().item()
                        true_index_R = (y_pred_i_R == label_R.data) * 1
                        bi_correct_right += true_index_R.numpy().tolist()

                            # acc left eye

                # save
                np.save(save_dir + 'predicted_prob_L.npy', np.array(bi_prob_list_L))
                np.save(save_dir + 'gt_L.npy', np.array(bi_correct_left))
                np.save(save_dir + 'predicted_prob_R.npy', np.array(bi_prob_list_R))
                np.save(save_dir + 'gt_R.npy', np.array(bi_correct_right))



                acc_L = 100. * sum(bi_correct_left)/len(bi_correct_left)
                roc_L = roc_auc_score(np.array(label_all), np.array(bi_prob_list_L))

                acc_L1 = accuracy_score(np.array(label_all), np.array(bi_pred_left))
                precision_L_macro = precision_score(np.array(label_all), np.array(bi_pred_left), average='macro')
                precision_L_micro = precision_score(np.array(label_all), np.array(bi_pred_left), average='micro')
                recall_L_macro = recall_score(np.array(label_all), np.array(bi_pred_left), average='macro')
                recall_L_micro = recall_score(np.array(label_all), np.array(bi_pred_left), average='micro')
                f1_L_macro = f1_score(np.array(label_all), np.array(bi_pred_left), average='macro')
                f1_L_micro = f1_score(np.array(label_all), np.array(bi_pred_left), average='micro')
                kappa_L = cohen_kappa_score(np.array(label_all), np.array(bi_pred_left))
                cm_L = confusion_matrix(np.array(label_all), np.array(bi_pred_left),labels=[0,1])
                drawing_cm_map(cm_L, task_info['label_names'], task_info['label_names'], 'cm_map_left', save_dir)

                # acc right eye
                acc_R = 100. * sum(bi_correct_right) / len(bi_correct_right)
                roc_R = roc_auc_score(np.array(label_all), np.array(bi_prob_list_R))

                acc_R1 = accuracy_score(np.array(label_all), np.array(bi_pred_right))
                precision_R_macro = precision_score(np.array(label_all), np.array(bi_pred_right), average='macro')
                precision_R_micro = precision_score(np.array(label_all), np.array(bi_pred_right), average='micro')
                recall_R_macro = recall_score(np.array(label_all), np.array(bi_pred_right), average='macro')
                recall_R_micro = recall_score(np.array(label_all), np.array(bi_pred_right), average='micro')
                f1_R_macro = f1_score(np.array(label_all), np.array(bi_pred_right), average='macro')
                f1_R_micro = f1_score(np.array(label_all), np.array(bi_pred_right), average='micro')
                kappa_R = cohen_kappa_score(np.array(label_all), np.array(bi_pred_right))
                cm_R = confusion_matrix(np.array(label_all), np.array(bi_pred_right), labels=[0, 1])
                drawing_cm_map(cm_R, task_info['label_names'], task_info['label_names'], 'cm_map_right', save_dir)


                # acc all
                acc_all = (acc_L+acc_R)/2
                roc_all = roc_auc_score(np.array(label_all + label_all),
                                        np.array(bi_prob_list_R + bi_prob_list_L))
                # statistics
                ratio_1 = 100. * sum(label_all)/len(label_all)
                ratio_0 = 100.0-ratio_1
                # statistic test
                roc_avg = roc_auc_score(np.array(label_all),
                                        0.5 * (np.array(bi_prob_list_R) + np.array(bi_prob_list_L)))

                with open("%s/testout_index.txt" % (save_dir), "a") as f:
                    f.writelines(
                        ["\n", mode, ":", "\n", "params: ", str(params_num), "test", ":", "Accuracy------",
                         "left:" \
                            , str(acc_L),"right:", str(acc_R),"overall:", str(acc_all), ",total number: ", str(len(label_all)), ",ratio of index 0-1: ",
                         str(ratio_0),", and ",str(ratio_1),"\n",
                     "ROC------","left:" \
                        , str(roc_L),"right:", str(roc_R),"overall:", str(roc_all),"avg:", str(roc_avg),"\n\n\n"
                        "Calculate with sklearn.metrics function:","\n",
                         "Accuracy left:",str(acc_L1)," right:",str(acc_R1),
                         "precision_macro left:", str(precision_L_macro), " right:", str(precision_R_macro),
                         "precision_micro left:", str(precision_L_micro), " right:", str(precision_R_micro),
                         "recall_macro left:", str(recall_L_macro), " right:", str(recall_R_macro),
                         "recall_micro left:", str(recall_L_micro), " right:", str(recall_R_micro),
                         "f1_macro left:", str(f1_L_macro), " right:", str(f1_R_macro),
                         "f1_micro left:", str(f1_L_micro), " right:", str(f1_R_micro),
                         "kappa left:", str(kappa_L), " right:", str(kappa_R),
                         "cm left:", str(cm_L.tolist()), " right:", str(cm_R.tolist()),
                         ])

                return [acc_L,acc_R,acc_all,roc_L,roc_R,roc_all,roc_avg,precision_L_macro,precision_R_macro,precision_L_micro,precision_R_micro,recall_L_macro,recall_R_macro,recall_L_micro,recall_R_micro,f1_L_macro,f1_R_macro,f1_L_micro,f1_R_micro,kappa_L,kappa_R],cm_L.tolist(),cm_R.tolist()

            else:  # 'LR_Combine'
                bi_correct = []
                bi_prob_list = []
                label_all = []
                with torch.no_grad():  # operations inside don't track history
                    # test_dataset = Test_Loaders

                    for i, (img_L, label_L, img_R, label_R) in enumerate(Test_Loaders):
                        img = torch.cat((img_L, img_R), dim=0)
                        img = img.cuda()

                        test_pred_i = model(img)
                        pred_prob_i = soft_m(test_pred_i).squeeze().cpu()
                        y_pred_i = (pred_prob_i > 0.5) * 1

                        bi_prob_list += pred_prob_i.numpy().tolist()

                        # bi_correct_left += y_pred_i_L.eq(label_L.data).sum().item()
                        true_index = (y_pred_i == label_L.data) * 1
                        bi_correct += true_index.numpy().tolist()
                        label_all += label_L.numpy().tolist()

                            # acc left eye
                acc = 100. * sum(bi_correct) / len(bi_correct)

                # statistics
                ratio_1 = 100. * sum(label_all) / len(label_all)
                ratio_0 = 100.0 - ratio_1
                # statistic test
                roc = roc_auc_score(np.array(label_all), np.array(bi_prob_list))

                with open("%s/testout_index.txt" % (save_dir), "a") as f:
                    f.writelines(
                        ["\n", mode, ":", "\n", "params: ", str(params_num), "test", ":", "Accuracy------","overall:", str(acc), ",total number: ",
                         str(len(label_all)), ",ratio of index 0-1: ",
                         str(ratio_0),", and ", str(ratio_1),"\n","ROC------", str(roc)
                         ])

                return acc

    elif task_info['metric'] == 'macro_f1':

        if mode != 'test':
            pred_all = []
            label_all = []
            with torch.no_grad():  # operations inside don't track history
                #test_dataset = Test_Loaders

                for i, (img_L, label_L, img_R, label_R) in enumerate(Test_Loaders):

                    if Train_data == 'L':
                        img = img_L
                        label = label_L
                    elif Train_data == 'R':
                        img = img_R
                        label = label_R
                    elif Train_data == 'LR_Mix':
                        img = torch.cat((img_L, img_R), dim=0)
                        label = torch.cat((label_L, label_R), dim=0)
                    elif Train_data == 'LR_Combine':
                        img = torch.cat((img_L, img_R), dim=0)
                        label = label_R

                    img =img.cuda()

                    test_pred_i = model(img)
                    _, truearg_ = torch.max(test_pred_i, 1, keepdim=False)
                    pred_i_ = np.squeeze(truearg_.detach().cpu().numpy())
                    pred_all += pred_i_.tolist()

                    label_all += label.numpy().tolist()

            acc_ = accuracy_score(np.array(label_all), np.array(pred_all))
            precision_macro = precision_score(np.array(label_all), np.array(pred_all), average='macro')
            precision_micro = precision_score(np.array(label_all), np.array(pred_all), average='micro')
            recall_macro = recall_score(np.array(label_all), np.array(pred_all), average='macro')
            recall_micro = recall_score(np.array(label_all), np.array(pred_all), average='micro')
            f1_macro = f1_score(np.array(label_all), np.array(pred_all), average='macro')
            f1_micro = f1_score(np.array(label_all), np.array(pred_all), average='micro')
            kappa_ = cohen_kappa_score(np.array(label_all), np.array(pred_all))
            cm_ = confusion_matrix(np.array(label_all), np.array(pred_all),
                                    labels=[i for i in range(len(task_info['label_names']))])


            # statistics
            num_samples_class = []
            for i in range(len(task_info['label_names'])):
                index_sample_class = (np.array(label_all) == i) * 1
                num_samples_class.append(index_sample_class.sum())

            ratios_class = [float(i) / len(label_all) for i in num_samples_class]

            with open("%s/testout_index.txt" % (save_dir), "a") as f:
                f.writelines(
                    ["\n", mode, ":", "\n", "params: ", str(params_num), "test", ":", "\n",
                     "sample nums per class: ", str(num_samples_class), "\n",
                     "sample ratio per class: ", str(ratios_class), "\n",
                     "accuracy :", str(acc_), "\n",
                     "precision_macro :", str(precision_macro), "\n",
                     "precision_micro :", str(precision_micro), "\n",
                     "recall_macro :", str(recall_macro), "\n",
                     "recall_micro :", str(recall_micro), "\n",
                     "f1_macro :", str(f1_macro), "\n",
                     "f1_micro :", str(f1_micro), "\n",
                     "kappa :", str(kappa_), "\n",
                     "cm :", str(cm_.tolist()), "\n",
                     ])

            return f1_macro

        else: # mode test
            if Train_data != 'LR_Combine':

                pred_left = []
                pred_right = []

                label_all = []
                with torch.no_grad():  # operations inside don't track history
                    # test_dataset = Test_Loaders

                    for i, (img_L, label_L, img_R, label_R) in enumerate(Test_Loaders):

                        # left eye
                        img_L = img_L.cuda()

                        test_pred_i_L = model(img_L)
                        _, truearg_L = torch.max(test_pred_i_L, 1, keepdim=False)
                        pred_i_L = np.squeeze(truearg_L.detach().cpu().numpy())
                        pred_left += pred_i_L.tolist()

                        label_all += label_L.numpy().tolist()

                        # right eye
                        img_R = img_R.cuda()

                        test_pred_i_R = model(img_R)
                        _, truearg_R = torch.max(test_pred_i_R, 1, keepdim=False)
                        pred_i_R = np.squeeze(truearg_R.detach().cpu().numpy())
                        pred_right += pred_i_R.tolist()

                        # acc left eye

                # save
                np.save(save_dir + 'predicted_prob_L.npy', np.array(pred_left))
                np.save(save_dir + 'gt_L.npy', np.array(label_all))
                np.save(save_dir + 'predicted_prob_R.npy', np.array(pred_right))
                np.save(save_dir + 'gt_R.npy', np.array(label_all))

                acc_L = accuracy_score(np.array(label_all), np.array(pred_left))
                precision_L_macro = precision_score(np.array(label_all), np.array(pred_left), average='macro')
                precision_L_micro = precision_score(np.array(label_all), np.array(pred_left), average='micro')
                recall_L_macro = recall_score(np.array(label_all), np.array(pred_left), average='macro')
                recall_L_micro = recall_score(np.array(label_all), np.array(pred_left), average='micro')
                f1_L_macro = f1_score(np.array(label_all), np.array(pred_left), average='macro')
                f1_L_micro = f1_score(np.array(label_all), np.array(pred_left), average='micro')
                kappa_L = cohen_kappa_score(np.array(label_all), np.array(pred_left))
                cm_L = confusion_matrix(np.array(label_all), np.array(pred_left),labels=[i for i in range(len(task_info['label_names']))])
                drawing_cm_map(cm_L, task_info['label_names'], task_info['label_names'], 'cm_map_left', save_dir)

                # acc right eye

                acc_R = accuracy_score(np.array(label_all), np.array(pred_right))
                precision_R_macro = precision_score(np.array(label_all), np.array(pred_right), average='macro')
                precision_R_micro = precision_score(np.array(label_all), np.array(pred_right), average='micro')
                recall_R_macro = recall_score(np.array(label_all), np.array(pred_right), average='macro')
                recall_R_micro = recall_score(np.array(label_all), np.array(pred_right), average='micro')
                f1_R_macro = f1_score(np.array(label_all), np.array(pred_right), average='macro')
                f1_R_micro = f1_score(np.array(label_all), np.array(pred_right), average='micro')
                kappa_R = cohen_kappa_score(np.array(label_all), np.array(pred_right))
                cm_R = confusion_matrix(np.array(label_all), np.array(pred_right), labels=[i for i in range(len(task_info['label_names']))])
                drawing_cm_map(cm_R, task_info['label_names'], task_info['label_names'], 'cm_map_right', save_dir)

                # statistics
                num_samples_class = []
                for i in range(len(task_info['label_names'])):
                    index_sample_class = (np.array(label_all)==i)*1
                    num_samples_class.append(index_sample_class.sum())

                ratios_class = [float(i)/len(label_all) for i in num_samples_class]

                with open("%s/testout_index.txt" % (save_dir), "a") as f:
                    f.writelines(
                        ["\n", mode, ":", "\n", "params: ", str(params_num), "test", ":", "\n",
                         "sample nums per class: ",str(num_samples_class),"\n",
                         "sample ratio per class: ",str(ratios_class),"\n",
                         "accuracy left:", str(acc_L), " right:", str(acc_R), "\n",
                         "precision_macro left:", str(precision_L_macro), " right:", str(precision_R_macro),"\n",
                         "precision_micro left:", str(precision_L_micro), " right:", str(precision_R_micro),"\n",
                         "recall_macro left:", str(recall_L_macro), " right:", str(recall_R_macro),"\n",
                         "recall_micro left:", str(recall_L_micro), " right:", str(recall_R_micro),"\n",
                         "f1_macro left:", str(f1_L_macro), " right:", str(f1_R_macro),"\n",
                         "f1_micro left:", str(f1_L_micro), " right:", str(f1_R_micro),"\n",
                         "kappa left:", str(kappa_L), " right:", str(kappa_R),"\n",
                         "cm left:", str(cm_L.tolist()), " right:", str(cm_R.tolist()),"\n",
                         ])

                return [acc_L,acc_R,precision_L_macro,precision_R_macro,precision_L_micro,precision_R_micro,recall_L_macro,recall_R_macro,recall_L_micro,recall_R_micro,f1_L_macro,f1_R_macro,f1_L_micro,f1_R_micro,kappa_L,kappa_R],cm_L.tolist(),cm_R.tolist()




    else: # not 'roc'
        if mode != 'test':
            error_list = []
            with torch.no_grad():  # operations inside don't track history
                # test_dataset = Test_Loaders

                for i, (img_L, label_L, img_R, label_R) in enumerate(Test_Loaders):
                    if Train_data == 'L':
                        img = img_L
                        label = label_L
                    elif Train_data == 'R':
                        img = img_R
                        label = label_R
                    elif Train_data == 'LR_Mix':
                        img = torch.cat((img_L, img_R), dim=0)
                        label = torch.cat((label_L, label_R), dim=0)
                    elif Train_data == 'LR_Combine':
                        img = torch.cat((img_L, img_R), dim=0)
                        label = label_R

                    img = img.cuda()

                    test_pred_i = model(img)
                    pred_prob_i = test_pred_i.squeeze().cpu()
                    MAE_i = (pred_prob_i - label).abs().numpy().tolist()

                    error_list = error_list + MAE_i


            mean_m = np.mean(error_list)
            std_m = np.std(error_list)
            with open("%s/testout_index.txt" % (save_dir), "a") as f:
                f.writelines(
                    ["\n\n\n", mode, ":","\n", "params: ", str(params_num),  ",total number: ", str(len(error_list)),  "MAE:", str(mean_m), ",std: ", str(std_m)
                     ])

            return mean_m

        else:
            if Train_data != 'LR_Combine':
                pred_list_left = []
                pred_list_right = []
                label_all = []
                with torch.no_grad():  # operations inside don't track history
                    # test_dataset = Test_Loaders

                    for i, (img_L, label_L, img_R, label_R) in enumerate(Test_Loaders):

                        # left eye
                        img_L = img_L.cuda()
                        test_pred_i_L = model(img_L)
                        pred_prob_i_L = test_pred_i_L.squeeze().cpu()
                        #MAE_i_L = (pred_prob_i_L - label_L).abs().numpy().tolist()
                        pred_list_left = pred_list_left + pred_prob_i_L.numpy().tolist()
                        label_all += label_L.numpy().tolist()

                        # right eye
                        img_R = img_R.cuda()
                        test_pred_i_R = model(img_R)
                        pred_prob_i_R = test_pred_i_R.squeeze().cpu()
                        # MAE_i_L = (pred_prob_i_L - label_L).abs().numpy().tolist()
                        pred_list_right = pred_list_right + pred_prob_i_R.numpy().tolist()


                        # left error

                # save
                np.save(save_dir + 'predicted_value_L.npy', np.array(pred_list_left))
                np.save(save_dir + 'gt_L.npy', np.array(label_all))
                np.save(save_dir + 'predicted_value_R.npy', np.array(pred_list_right))
                np.save(save_dir + 'gt_R.npy', np.array(label_all))

                left_error_numpy = np.abs((np.array(pred_list_left)-np.array(label_all)))
                mean_left = np.mean(left_error_numpy)
                std_left = np.std(left_error_numpy)
                drawing_pred_map(np.array(pred_list_left), np.array(label_all), 'predict_left_true_value_plot', save_dir)


                # right error
                right_error_numpy = np.abs((np.array(pred_list_right) - np.array(label_all)))
                mean_right = np.mean(right_error_numpy)
                std_right = np.std(right_error_numpy)
                drawing_pred_map(np.array(pred_list_right), np.array(label_all), 'predict_right_true_value_plot', save_dir)

                #overall error
                overall_error_numpy = np.concatenate((left_error_numpy,right_error_numpy),axis=0)
                mean_overall = np.mean(overall_error_numpy)
                std_overall = np.std(overall_error_numpy)

                # average error
                average_error_numpy = np.abs(((np.array(pred_list_left)+np.array(pred_list_right))/2 - np.array(label_all)))
                mean_average = np.mean(average_error_numpy)
                std_average = np.std(average_error_numpy)
                # statistic
                data_mean = np.mean(np.array(label_all))
                data_std = np.std(np.array(label_all))
                # statistic test
                p_value = stats.ttest_rel(np.array(pred_list_left), np.array(pred_list_right)).pvalue

                with open("%s/testout_index.txt" % (save_dir), "a") as f:
                    f.writelines(
                        ["\n", mode, ":", "\n", "params: ", str(params_num), ",total number: ", str(len(label_all)), "\n",
                         "left MAE:", str(mean_left), ",left std: ", str(std_left), "\n",
                         "right MAE:", str(mean_right), ",right std: ", str(std_right), "\n",
                         "overall MAE:", str(mean_overall), ",overall std: ", str(std_overall), "\n",
                         "average MAE:", str(mean_average), ",average std: ", str(std_average), "\n",
                         "test data mean:", str(data_mean), ", std: ", str(data_std), "\n",
                         "left-right p-value:", str(p_value)
                         ])

                return [mean_left,mean_right,mean_overall,mean_average,data_mean]

            else:
                pred_list = []
                label_all = []
                with torch.no_grad():  # operations inside don't track history
                    # test_dataset = Test_Loaders

                    for i, (img_L, label_L, img_R, label_R) in enumerate(Test_Loaders):
                        img = torch.cat((img_L, img_R), dim=0)
                        img = img.cuda()
                        test_pred_i = model(img)
                        pred_prob_i = test_pred_i.squeeze().cpu()
                        # MAE_i_L = (pred_prob_i_L - label_L).abs().numpy().tolist()
                        pred_list = pred_list + pred_prob_i.numpy().tolist()
                        label_all += label_L.numpy().tolist()


                        # error
                error_numpy = np.abs((np.array(pred_list) - np.array(label_all)))
                mean_error = np.mean(error_numpy)
                std_error = np.std(error_numpy)

                # statistic
                data_mean = np.mean(np.array(label_all))
                data_std = np.std(np.array(label_all))
                # statistic test


                with open("%s/testout_index.txt" % (save_dir), "a") as f:
                    f.writelines(
                        ["\n", mode, ":", "\n", "params: ", str(params_num), ",total number: ", str(len(label_all)),
                         "\n",
                         " MAE:", str(mean_error), ", std: ", str(std_error), "\n",
                         "test data mean:", str(data_mean), ", std: ", str(data_std)
                         ])

                return mean_error


