""" Script for training a several types of CNNs+FC layers for classifying
    different types of real or complex signals.
    With Tensorboard logging
    With option to select model hyperparameters, model and datasets from CLI
    With DataLoader class and shuffle of samples
    
    It is an modified version of train_bpsk_ofdm.py intended for testing different hiperparameters
    of the convolutional layers so that we avoid overfitting problem for large signals

    Anxo Tato Arias & Jorge Combo Val
    atato@gradiant.org & jcombo@gradiant.org
"""
# Torch related imports (new)
from scipy.signal import spectrogram
import os
import argparse
import matplotlib.pyplot as plt
import torch
from spectrum_awareness_dl.synthetic.several_cnns import CNN_4l_stride_1d_fft
from datetime import datetime as datetime
import numpy as np
from torch import nn  # import torch.nn as nn
from torch import tensor  # import torch.tensor
from torch import Generator
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torch.nn.modules import pooling
from data.datasets import SignalDataset, SignalDatasetDataAug
from files_and_types_manager import pair
import pickle
from datetime import datetime as datetime
from sklearn.metrics import confusion_matrix, f1_score
import matplotlib
matplotlib.use("agg")

def get_device(cpu):
    if cpu:
        print("\nUsing only CPU")
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("\nCUDA available, using", torch.cuda.device_count(), "GPUs")
    else:
        device = torch.device("cpu")
        print("\nCUDA is not available, using only CPU")

        return device

def train(model, epochs, 
          num_batches, 
          dataloader_train, 
          dataloader_test, 
          progress, 
          device, 
          optimizer, 
          loss_function, 
          classes_list, 
          file_best_model, 
          file_last_model, 
          model_dir_path, 
          log_tb,
          writer):
    best_val_accuracy = 0
    threshold_val_accuracy_to_save = 0.85
    val_accuracy_to_stop = 0.995
    initial_time = datetime.now()
    for epoch in range(epochs):
        total_loss = 0
        t0 = datetime.now()
        for b, batch in enumerate(dataloader_train):

            # For showing the progress in the processing of the dataset (one 'x' per 10th part of the dataset processed)
            if progress:
                if b % (num_batches / 10) == 0:
                    nx = int(b / (num_batches / 10))
                    print("x " * nx, "\r", end="")

            input, target = batch["signal"], batch["label"]
            input = input.to(device)
            target = target.reshape(len(target)).to(device)

            model.train(True)
            optimizer.zero_grad()
            output = model.forward(input)  # Pass Batch

            loss = loss_function(output, target)
            loss.backward()  # Calculate Gradients
            optimizer.step()  # Update Weights

            total_loss += loss.item()

        t1 = datetime.now()

        # Calculate performance in training and validation
        acc_train, f1, _, conf_mat_train = validate_model(
            model, dataloader_train, classes_list, device, 8
        )
        acc_val, f1, _, conf_mat_val = validate_model(
            model, dataloader_test, classes_list, device, 8
        )

        # Get average accuracy of each class
        acc_val_diag = np.round(np.diagonal(conf_mat_val) * 100)
        acc_val_diag = [int(elem) for elem in acc_val_diag]

        # Saving models
        torch.save(model.state_dict(), file_last_model)

        if acc_val >= best_val_accuracy:
            best_val_accuracy = acc_val
            # Save best model
            torch.save(model.state_dict(), file_best_model)

        if acc_val >= threshold_val_accuracy_to_save:
            # Save model for this epoch
            file_this_epoach = os.path.join(
                model_dir_path, "epochs", "{:d}.pt".format(epoch)
            )
            torch.save(model.state_dict(), file_this_epoach)

        if acc_val >= best_val_accuracy:
            print(
                "Epoch",
                epoch,
                "lasted ",
                (t1 - t0).seconds,
                "s. Train loss: {0:<0.3f}".format(total_loss),
                "Accuracy train {0:<0.4f}".format(acc_train),
                "Accuracy val. {0:<0.4f}".format(acc_val),
                "(",
                acc_val_diag,
                ")",
            )
        else:
            print(
                "Epoch",
                epoch,
                "lasted ",
                (t1 - t0).seconds,
                "s. Train loss: {0:<0.3f}".format(total_loss),
                "Accuracy train {0:<0.4f}".format(acc_train),
                "Accuracy val. {0:<0.4f}".format(acc_val),
                "(",
                acc_val_diag,
                ")",
                "*model not saved",
            )
        if log_tb:
            # Logging in TensorBoard
            writer.add_scalar("Loss/train", total_loss, epoch)
            writer.add_scalar("Accuracy/train", acc_train, epoch)
            writer.add_scalar("Accuracy/validation", acc_val, epoch)

        if acc_val >= val_accuracy_to_stop:
            break

    final_time = datetime.now()

    print("\nTotal training time:", (final_time - initial_time).seconds, "s")
    return model

def set_param(model,kernels, channels, stride, dilation, pooling):

    if model == "cnn3" or model == "cldnn_3l_stride":
        num_cnn_layers = 3
        kernels = kernels[:3]
        channels = channels[:3]
        stride = stride[:3]
        dilation = dilation[:3]

    elif "cnn4" in model:
        num_cnn_layers = 4
        kernels = kernels[:4]
        channels = channels[:4]
        stride = stride[:4]
        dilation = dilation[:4]
        pooling_kernel = pooling[:4]

    elif model == "cnn6" or model == "cnn6_2branches":
        num_cnn_layers = 6
        kernels = kernels[:6]
        channels = channels[:6]
        stride = stride[:6]
        dilation = dilation[:6]
        
    elif model == "cldnn" or "cldnn_lstm":
        channels = channels[0]
        kernels = []
        stride = []

    return dilation, stride, channels, kernels, num_cnn_layers, pooling_kernel
    
# Calculation of accuracy and confussion matrix of model in a given dataset using dataloader
def validate_model(model, dataloader, classes_list, device, num_batches=None):

    model.train(False)
    predictions = []
    true_labels = []
    classes_list_nums = list(range(len(classes_list)))

    if num_batches == None:  # Process all dataset to compute validation
        num_batches = -1

    for i, batch in enumerate(dataloader):
        signals, labels = batch["signal"], batch["label"]
        signals = signals.to(device)
        labels = labels.cpu().reshape(len(labels)).numpy()
        true_labels.extend(labels)

        with torch.no_grad():
            output = model.forward(signals)
            preds = torch.argmax(output, dim=1).cpu().numpy()
            predictions.extend(preds)

        if i == num_batches - 1:
            break

    # Global accuracy
    # accuracy = nok/(nok+nnok)
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    accuracy = np.sum(predictions == true_labels) / len(predictions)
    f1 = f1_score(
        true_labels,
        predictions,
        labels=classes_list_nums,
        pos_label=None,
        average="weighted",
    )
    conf_mat = confusion_matrix(
        true_labels, predictions, labels=classes_list_nums, normalize=None
    )
    conf_mat_n = confusion_matrix(
        true_labels, predictions, labels=classes_list_nums, normalize="true"
    )

    return accuracy, f1, conf_mat, conf_mat_n

def main():

    # For saving this with timestamp
    time_now = datetime.now()
    day_time = time_now.strftime("%Y-%m-%d_%H:%M:%S")
    day_time_short = datetime.now().strftime("%y-%m-%d_%H%M")
    day_time_short_name = time_now.strftime("%b%d_%H%M")

    print("\nSimulation start time:", day_time)

    # Read command line params
    # Call: python3 script.py dataset.pkl ... rest of parameters

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="cnn4_1d_fft",
        help="Model: (default cnn4_1d_fft). Others: cnn4, cnn6, cldnn, cldnn_lstm, cldnn_3l_stride, cldnn_4l_stride",
    )
    parser.add_argument(
        "--kernels",
        type=int,
        nargs="*",
        default=[256, 64, 16, 4],
        help="Kernels size of each conv. layer (list of integers), default = [256, 64, 16, 4]",
    )
    parser.add_argument(
        "--channels",
        type=int,
        nargs="*",
        default=[4, 8, 12, 16],
        help="Num. of channels in each conv. layer (list of integers), default = [4, 8, 12, 16]",
    )
    parser.add_argument(
        "--stride",
        type=int,
        nargs="*",
        default=[4, 2, 2, 1],
        help="Stride applied in each convolutional layer (list of integers), default = [4, 2, 2, 1]",
    )
    parser.add_argument(
        "--dense",
        type=int,
        default=40,
        help="Number of neurons in first dense layer (default 40)",
    )
    parser.add_argument(
        "--lr", type=float, default=0.0005, help="Optimer Learning rate (default 0.0005)"
    )
    parser.add_argument(
        "--dilation",
        type=int,
        nargs="*",
        default=[1, 1, 1, 1],
        help="Spacing between kernel elements (default 1)",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        default=False,
        help="Show progress of training inside an epoch (default false)",
    )
    parser.add_argument(
        "--pooling",
        type=int,
        nargs="*",
        default=[1, 1, 1, 1],
        help="Kernel size of the pooling layers",
    )
    parser.add_argument(
        "--rfdataset",
        action="store_true",
        default=False,
        help="Use dataset class with captured RF Signals",
    )
    parser.add_argument(
        "--examples-per-class",
        type=int,
        default=100000,
        help="Number of examples per class (defult 100k)",
    )

    parser.add_argument("--dataset", help="Dataset filename")
    parser.add_argument("--duration", type=int, default=None,
                        help="Cut signals to this length in samples (default None, not cutting signals)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of epochs of the training (default 50)")
    parser.add_argument("--batch", type=int, default=10000,
                        help="Batch size (default 10.000)")
    parser.add_argument("--cpu", action='store_true', default=False,
                        help="Force to use CPU instead of GPU (default use GPU)")
    parser.add_argument("--nolog", action='store_true', default=False,
                        help="Don't log anything in Tensorboard (default logging)")
    parser.add_argument("--load", default=None,
                        help="Path to trained model in order to load its parameters")

    parser.add_argument("--dataAugmentation", action='store_true', default=False,
                        help="Apply Data Augmentation to input dataset (default false)")

    parser.add_argument("--SNR", action="store", type=pair, default=None,
                        help="Add noise (specify SNR range) in dB, default None. Example: --SNR='3,10'")

    parser.add_argument("--phaseShift", action='store_true', default=False,
                        help="Apply random phase offset ~U(-pi, pi), default False")

    parser.add_argument("--frequencyShift", type=pair, default=None,
                         help="Random frequency offset ~U(a,b), default None")
    
    parser.add_argument("--normFrequencyShift", type=bool, default=False,
                        help="True for normalized the frequency offset also to the subcarrier spacing (default False, normalize only to bandwidht of technology)")

     
    parser.add_argument("--datasetPercentage", type=float, default=100,
                        help="Set the percentage of the dataset used for validation")

    parser.add_argument("--datasetsDir", default="/data/Openverso/datasets", help="Folder where datasets are located. Default: guybrush hard disk folder '/data/Openverso/datasets')")
    parser.add_argument("--outputDir", default="output", help="Folder to save output results. Default='output', save inside project folder in folder named output")
        #####################################################################
    args = parser.parse_args()

    print(args)  

    epochs = args.epochs
    batch_size = args.batch
    progress = args.progress
    log_tb = False if args.nolog else True
    lr = args.lr
    duration = args.duration
    stride = args.stride
    dense_size = args.dense

    # Data Augmentation parameters
    SNR = args.SNR
    phaseShift = args.phaseShift
    frequencyShift = args.frequencyShift
    normFrequencyShift = args.normFrequencyShift

    # Folder to save output results (figs, models, runs)
    outputDir = args.outputDir
    # Folder with datasets
    datasets_folder = args.datasetsDir

    # Configuration

    dataset_path = os.path.join(datasets_folder, args.dataset)

    print("Dataset path:", dataset_path)

    # Remove extension
    ds_file, _ = os.path.splitext(args.dataset)
    # Remove dataset or ds prefix
    ds_file_short = ds_file[ds_file.find("_") + 1 :]
    ds_file_short = ds_file_short.replace("/", "__")
    print("Dataset name short:", ds_file_short)

    dilation, stride, channels, kernels, num_cnn_layers, pooling_kernel = set_param(args.model, args.kernels, args.channels, args.stride, args.dilation, pooling)
    
    # CUDA or not CUDA
    device = get_device(args.cpu)
    
    # Using new classes
    if args.dataAugmentation:
        signals_dataset = SignalDatasetDataAug(
            dataset_path,
            duration,
            datasetPercentage=args.datasetPercentage,
            examples_per_class=args.examples_per_class,
            SNR=SNR,
            phaseShift=phaseShift,
            frequencyShift=frequencyShift,
            normFrequencyShift=normFrequencyShift
        )
    else:
        signals_dataset = SignalDataset(
            dataset_path,
            duration,
            datasetPercentage=args.datasetPercentage,
            examples_per_class=args.examples_per_class
        )

    is_complex = signals_dataset.is_complex()

    # Divide dataset in Training and Testing
    N = len(signals_dataset)
    train_split = 0.8
    lengths = [int(train_split * N), N - int(train_split * N)]
    [train_set, test_set] = random_split(
        signals_dataset, lengths, generator=Generator().manual_seed(0)
    )
    # Create DataLoader for each dataset
    dataloader_train = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    dataloader_test = DataLoader(test_set, batch_size=batch_size, shuffle=True)

    # Transfer data from dictionary to variables
    classes_list, num_classes = (
        signals_dataset.classes_list,
        signals_dataset.num_classes,
    )
    params = signals_dataset.params
    random_phase = signals_dataset.random_phase
    num_samples = signals_dataset.duration

    # Prints to check type of dataset that is being processed
    print("\nDataset:", args.dataset)
    print("Lenght of dataset:", len(signals_dataset))
    print("Length of training dataset:", len(train_set))
    print("Length of testing dataset:", len(test_set))
    print("Number of samples of the signals:", num_samples)
    print("Signals are complex:", is_complex)
    print("Number of classes:", num_classes, classes_list)
    print("Parameters of the signals (Nu, Ng):", params)
    print("Initial random phase", phaseShift)
    print("SNR", SNR, "dB")

    # Split between training and validation dataset
    num_batches = int(len(train_set) / batch_size)

    print("\nLength training dataset:", len(train_set))
    print("Length testing dataset:", len(test_set))
    print("Batch size:", batch_size)
    print("Number of batches:", num_batches)
    print("# of epochs", epochs)

    # Model creation reading an arguement from command line
    # Model parameters
    params_cnn = {
        "kernels": kernels,
        "channels": channels,
        "stride": stride,
        "dense": dense_size,
        "dilation": dilation,
        "pooling": pooling_kernel,
    }

    #################################################################################################################
    # Last model Paper BlackSeaCom
    if args.model == "cnn4_1d_fft":
        # Model creation
        model = CNN_4l_stride_1d_fft(
            num_samples, num_classes, params_cnn, is_complex
        ).to(device)
        log_dir = os.path.join(outputDir, "runs", ds_file_short, "cnn4_1d_fft", day_time_short_name)
        for name, child in model.named_children():
            if name in ['layer3', 'layer4']:
                print(name + ' is unfrozen')
        for param in child.parameters():
           param.requires_grad = True
        else:
            print(name + ' is frozen')
        for param in child.parameters():
           param.requires_grad = False
    #################################################################################################################
    
    else:
        print("Model", args.model, "not implemented")
        return

    if args.load == None:
        print("\nTraining model from scratch")
    else:
        print("\nLoading model from disk:", args.load)
        model.load_state_dict(torch.load(args.load, map_location=device))

    root_dir = os.path.dirname(os.path.abspath("train_cnns.py"))

    # Get outputDir path
    if outputDir[0] == "/":
        # Save in another location the output folder
        outputDirPath = os.path.join(outputDir)
    else:
        # Save inside project
        outputDirPath = os.path.join(root_dir, outputDir)
        # this command for creating directory
        os.makedirs(outputDirPath, exist_ok=True)

    # For saving models: models/dataset/timestamp/{best_model.pt, last_model.pt, epochs/xx.pt}
    model_dir_path = os.path.join(outputDirPath, "models/dev", ds_file_short, args.model, day_time_short)
    
    # this command for creating directory
    os.makedirs(model_dir_path, exist_ok=True)
    # this command for creating directory
    os.makedirs(os.path.join(model_dir_path, "epochs"), exist_ok=True)
    file_best_model = os.path.join(model_dir_path, "best_model.pt")
    file_last_model = os.path.join(model_dir_path, "last_model.pt")

    # Save model hyperparameters.yaml
    model.save_hyperparameters(model_dir_path)

    print("\n\nTrain with model", args.model)
    print("Model saved on:", model_dir_path)
    print(
        "Kernels =",
        kernels,
        "Num. of channels =",
        channels,
        "Stride = ",
        stride,
        "Dense size = ",
        dense_size,
        "Pooling kernel size = ",
        pooling_kernel,
    )
    print("Number of trainable parameters = ", model.n_trainable_parameters)

    # Optimizer and loss function
    # optimizer = optim.Adam(model.parameters(), lr=0.01)
    # model.freeze()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loss_function = nn.CrossEntropyLoss()

    print("\nOptimizer SGD with learning rate", lr, "and momentum 0.9")

    if log_tb:
        print("\nLoging in Tensorboard folder ", log_dir, "\n")
        writer = SummaryWriter(log_dir)
        text_description = """Training with\n Dataset {0}:\n
            \t Length of dataset {1}, signals of length {2}, number of classes {3}\n
            \t Paraters of the signals (Nu, Ng): {4}\n
            \t Inital random phase {5}, frequency offset {15}, random phase parameter {16} and SNR {6} dB\n\n
            Model {7} with {8} parameters:\n
            \t kernels = {9},  channels = {10}, stride = {11}, dense_size = {12}, pool kernel size = {14}\n\n
            SGD optimizer with \n
            \t Learning rate = {13}""".format(
            args.dataset,
            len(signals_dataset),
            num_samples,
            num_classes,
            params,
            random_phase,
            SNR,
            args.model,
            model.n_trainable_parameters,
            kernels,
            channels,
            stride,
            dense_size,
            lr,
            pooling_kernel,
            args.frequencyShift,
            args.phaseShift,
        )

        writer.add_text(tag="Experiment description", text_string=text_description)
    else:
        print("\nNot logging in Tensorboard neither in model and figs")

    print()

    # In order to not save model which worse performance that a model from a previous epoch
    
    model= train(model, epochs, num_batches, dataloader_train, dataloader_test, progress,device, optimizer, loss_function, classes_list, file_best_model, file_last_model, model_dir_path, log_tb, writer)
    
    # END TRAINING

    # Import best model for evaluation
    model.load_state_dict(torch.load(file_best_model, map_location=device))

    # Calculate confussion matrices with more data
    acc_train, f1_train, conf_mat_int_train, conf_mat_train = validate_model(
        model, dataloader_train, classes_list, device
    )
    acc_val, f1_val, conf_mat_int_val, conf_mat_val = validate_model(
        model, dataloader_test, classes_list, device
    )

    print("\nAccuracy whole training dataset =", acc_train)
    print("Accuracy whole validation dataset =", acc_val)

    print("\nF1 score training dataset =", f1_train)
    print("F1 socre validation dataset =", f1_val)

    print("\nConfussion matrix train (whole training dataset) no normalized:")
    print(conf_mat_int_train)
    print("\nConfussion matrix train (whole training dataset):")
    print(conf_mat_train)

    print("\n\nConfussion matrix validation (whole validation dataset) no normalized:")
    print(conf_mat_int_val)
    print("\nConfussion matrix validation (whole validation dataset):")
    print(conf_mat_val)

    # Get average accuracy of each class
    print("\n Average accuracy of each class in validation:")
    acc_val_diag = np.round(np.diagonal(conf_mat_val) * 100)
    acc_val_diag = [int(elem) for elem in acc_val_diag]
    print(acc_val_diag)

    if log_tb:
        # Add confussion matrices as text to Tensorboard
        s_conf_mat_train = np.array2string(
            conf_mat_train, max_line_width=None, precision=3
        )
        s_conf_mat_val = np.array2string(conf_mat_val, max_line_width=None, precision=3)

        writer.add_text(
            tag="Confussion matrix (training)", text_string=s_conf_mat_train
        )
        writer.add_text(
            tag="Confussion matrix (validation)", text_string=s_conf_mat_val
        )

        writer.add_text(
            tag="F1 score (training)", text_string="{0:<0.4f}".format(f1_train)
        )
        writer.add_text(
            tag="F1 score (validation)", text_string="{0:<0.4f}".format(f1_val)
        )

        writer.add_text(
            tag="Average accuracies",
            text_string="\t Training accuracy: {0:<0.4f} \n \t Validation accuracy: {1:<0.4f}".format(
                acc_train, acc_val
            ),
        )

        # Plot confusssion matrix training
        figs_dir_path = os.path.join(outputDirPath, "figs", ds_file_short, args.model, day_time_short)

        # this command for creating directory
        os.makedirs(figs_dir_path, exist_ok=True)
        mat_conf_filename = (
            "conf_mat__"
            + ds_file_short
            + "__"
            + args.model
            + "__"
            + day_time_short
            + "__train"
            + ".png"
        )
        mat_conf_file_path = os.path.join(figs_dir_path, mat_conf_filename)

        classes_list_num = list(range(len(classes_list)))
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111)
        cax = ax.matshow(conf_mat_train, cmap="viridis")
        # fig.colorbar(cax)
        cb = fig.colorbar(cax, fraction=0.046, pad=0.04)
        cb.set_label("Accuracy")
        ax.set_xticks(classes_list_num)
        ax.set_yticks(classes_list_num)
        ax.set_xticklabels(classes_list_num)
        ax.set_yticklabels(classes_list)
        for i in range(0, num_classes):
            for j in range(0, num_classes):
                c = conf_mat_train[j, i]
                ax.text(i, j, "{:0.3f}".format(c), va="center", ha="center")

        plt.title("Confussion Matrix (training)")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(mat_conf_file_path)

        print("\nConfussion matrix saved on:", mat_conf_file_path)

        # Add loggin information to Tensorboard
        writer.add_figure("Confussion matrix (training)", fig)

        # Plot confusssion matrix validation
        mat_conf_filename = (
            "conf_mat__"
            + ds_file_short
            + "__"
            + args.model
            + "__"
            + day_time_short
            + "__val"
            + ".png"
        )
        mat_conf_file_path = os.path.join(figs_dir_path, mat_conf_filename)

        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111)
        cax = ax.matshow(conf_mat_val, cmap="viridis")
        # fig.colorbar(cax)
        cb = fig.colorbar(cax, fraction=0.046, pad=0.04)
        cb.set_label("Accuracy")
        ax.set_xticks(classes_list_num)
        ax.set_yticks(classes_list_num)
        ax.set_xticklabels(classes_list_num)
        ax.set_yticklabels(classes_list)
        for i in range(0, num_classes):
            for j in range(0, num_classes):
                c = conf_mat_val[j, i]
                ax.text(i, j, "{:0.3f}".format(c), va="center", ha="center")

        plt.title("Confussion Matrix (validation)")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(mat_conf_file_path)

        # Add loggin information to Tensorboard
        writer.add_figure("Confussion matrix validation", fig)

        # Add Model graph
        if is_complex:
            writer.add_graph(
                model,
                input_to_model=torch.zeros((batch_size, 1, 2, num_samples)).to(device),
                verbose=False,
            )
        else:
            writer.add_graph(
                model,
                input_to_model=torch.zeros((batch_size, 1, 1, num_samples)).to(device),
                verbose=False,
            )

if __name__ == "__main__":
    main()
