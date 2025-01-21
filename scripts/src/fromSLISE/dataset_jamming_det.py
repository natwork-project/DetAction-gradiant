"""
    Generation of a dataset for training and validating the Jamming Detection model
    This script reads signals from a MongoDB database from both classes.
    Resampling them to a uniform sample rate: 5Msps
    Fill out a list with 200k signals for each class and write it to a <dataset_name>.pkl

Two classes of signals:

["Not_Jamming","Jamming"] 

Modified by:
Adriana Febles Rodríguez
afebles@gradiant.org
04/2023

Based on a previous work of:
Anxo Tato Arias
atato@gradiang.org
22/11/2022

"""
import pdb
import numpy as np
import pickle
import os.path
import os
import argparse
#from progress.bar import Bar
from datetime import datetime as datetime
from fractions import Fraction
from scipy.signal import resample_poly
import matplotlib.pyplot as plt
import gc
import scipy.misc
from scipy.signal import spectrogram
from matplotlib.patches import Rectangle
from PIL import Image as im
from torch import Generator
from torch.utils.data import random_split
from loguru import logger

from spectrum_awareness_dl.synthetic.files_and_types_manager import max_short, complex_float_to_complex_short
from pymongo import MongoClient
import random
import math      

#Connecting to MongoDB database and the Sigmf collection
myclient = MongoClient("mongodb://localhost:5800")    
db = myclient["signaldb"]
collection = db["sigmf"]

def load_signal(signal, data_file):
    return samples

def get_label(label):
    return str(label)

def normalize_signal(signal):
    #This function performs a -1 to 1 normalization of signal with datatype complex64 
    min_real = np.min(np.real(signal))
    max_real = np.max(np.real(signal))
    min_imag = np.min(np.imag(signal))
    max_imag = np.max(np.imag(signal))
    range_real = max_real - min_real
    range_imag = max_imag - min_imag
    real_signal = 2 * ((np.real(signal) - min_real)/range_real) -1
    imag_signal= 2 * ((np.imag(signal) - min_imag)/range_imag) -1
    norm_signal = real_signal + 1j*imag_signal
    return norm_signal.astype(np.complex64)

def plot_save_spectrogram(samples, signal, N_resample, fs, fs_orig, index, id, label):
    nfft = 1000
    noverlap = 900
    time_start = index / (fs_orig)
    time_end = (index + N_resample) / (fs_orig )
    rect_width = time_end - time_start
    f_start = -10e6
    f_end = 10e6
    rect_height = f_end -f_start
    plt.figure()
    plt.specgram(samples, NFFT=nfft, Fs=fs_orig, noverlap=noverlap, sides='twosided', detrend='none')
    rect = Rectangle((time_start,f_start), rect_width, rect_height, edgecolor='red', facecolor='none')
    plt.gca().add_patch(rect)
    plt.ylabel('Frecuency (MHz)')
    plt.xlabel('Time (s)')
    plt.savefig(f"09_24_specgrams_orig_sign_retraining/spect_{id}_rect_{index}_{label}.png", dpi=50)
    plt.close()

    plt.figure()
    plt.specgram(signal, NFFT=100, Fs=fs, noverlap=90)
    plt.ylabel('Frecuency (MHz)')
    plt.xlabel('Time (s)')
    plt.savefig(f"09_24_specgrams_orig_sign_retraining/spect_{id}_8192_{index}_{label}.png", dpi=50)
    plt.close()     

def main(dataset_name, examples_num, datasets_folder):
    
    time_now = datetime.now()
    day_time = time_now.strftime("%Y-%m-%d_%H:%M:%S")
    day_time_short = datetime.now().strftime("%y-%m-%d_%H%M")
    day_time_short_name = time_now.strftime("%b%d_%H%M")

    print("\nSimulation start time:", day_time)

    # For evaluation of dataset file
    version = "1.0"
    # Contiguous dataset
    contiguous = False
    # RF dataset and over sampling factor
    rf_dataset = False
    OSF = 1
    # Generate dummy dataset for testing Dataset Loader class
    dummy_dataset = False
    # Add or not initial random phase start
    random_noise = False
    # Normalization
    normalized = True
    # Not used
    random_phase = False
    random_delay = False
    params = {0:"not_jamming", 1:"jamming"}
    
    #Defining the parameters to receive from the database (just as a reference)
    select = {"_id": 1, "metadata.global.core:datatype": 1, "metadata.global.core:sample_rate": 1,"metadata.annotations.core:label": 1, "metadata.annotations.core:sample_count": 1, "metadata.captures.core:frequency":1}
    #myquery = {"$or":[{"metadata.captures": {"$elemMatch": {"core:frequency": 763000000}}},{"metadata.annotations": {"$elemMatch": {"core:label": '5G'}}}]}
    myquery = {}
    cursor = collection.find(myquery, select)
    signals=list(cursor)         
    stop_spec = 1
    spec_ids = []
    train_dataset = []
    test_dataset = []
    signal_length = 8192    
    N = len(signals)
    #The sample rate to which resampling all the signals
    samp_rate = 5e6
    #Starting a counter of signals for each class
    count_samples = {'1':0, '0':0}
    indices_list = []
    random.seed(10)
    train_split = 0.8

    lengths = [int(train_split * N), N - int(train_split * N)]
    train_set = random.sample(signals, lengths[0])
    test_set = [item for item in signals if item not in train_set]
    
    exam_num_train = train_split * examples_num
    exam_num_test = examples_num - train_split * examples_num

    #Generating training dataset
    while any(counter < exam_num_train for counter in count_samples.values()):
        i = random.randint(0,lengths[0]-1)
        label = get_label(train_set[i]['metadata']['annotations'][0]['core:label'])
        
        if count_samples[label] < exam_num_train:
            count_samples[label] += 1
            id = train_set[i]['_id']
            logger.info(f"Samples per class: {count_samples}, Signal ID:{id}")
            data_file = f"/data/slise-db/mongodb/data/db/{id}.sigmf-data"
            N = train_set[i]['metadata']['annotations'][0]['core:sample_count']
            samples = load_signal(train_set[i], data_file)
            orig_samp_rate = float(train_set[i]['metadata']['global']['core:sample_rate'])
            samp_rate_ratio = float(samp_rate)/ orig_samp_rate
            fraction = Fraction.from_float(samp_rate_ratio).limit_denominator()
            logger.info(f"Samples per class: {count_samples}, Signal ID:{id},Fraction: {fraction}")
            #Select samples in groups of N_resample and append them into the dataset list with the start index and the label
            N_resample = math.ceil(signal_length/samp_rate_ratio) 
            last_index = N - N_resample
            #Select a random index to select (N_resamples) samples
            j = random.randint(0,last_index)
            signal = samples[j:(j+N_resample)]
            if fraction.numerator != 1 or fraction.denominator != 1:
                signal = resample_poly(signal, up=fraction.numerator, down=fraction.denominator)
            signal_norm_short = normalize_signal(signal[:(signal_length)])
            signal_norm_short = complex_float_to_complex_short(signal_norm_short)
            entry = {'id': id, 'start_idx':j, 'signal': signal_norm_short, 'label': label}
            train_dataset.append(entry)
            if id not in spec_ids:
                spec_ids.append(id)
                if len(spec_ids) == lengths[0]:
                    stop_spec == 1
            if stop_spec==0:
               plot_save_spectrogram(samples, signal, N_resample, samp_rate, orig_samp_rate, j, id, label)                   
    # Number o technologies
    list_classes = ['not_jamming', 'jamming']
    num_classes = len(list_classes)   
    SNR = np.Inf
     # Dataset storage
    data = {
        'dataset': train_dataset,
        'dataset_name': f"train_{dataset_name}",
        'num_classes': num_classes,
        'classes_list': list_classes,
        'params': params,
        'contiguous': contiguous,
        'signal_length': signal_length,
        'num_examples_per_class': exam_num_train,
        'normalized': normalized,
        'random_phase': random_phase,
        'random_delay': random_delay,
        'random_noise': random_noise,
        'SNR': SNR,
        'dummy': dummy_dataset,
        'rf_dataset': rf_dataset,
        'OSF': OSF,
        'samp_rate': samp_rate,
        'date': day_time,
        'version': version
    }

    dataset_path = os.path.join(datasets_folder, f"train_{dataset_name}" + ".pkl")

    with open(dataset_path, 'wb') as f:
        # Pickle the 'data' dictionary using the highest protocol available.
        pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)
    
    #Generating test dataset
    count_samples = {'1':0, '0':0}
    while any(counter < exam_num_test for counter in count_samples.values()):
        i = random.randint(0,lengths[1]-1)
        label = get_label(test_set[i]['metadata']['annotations'][0]['core:label'])
        
        if count_samples[label] < exam_num_test:
            count_samples[label] += 1
            id = test_set[i]['_id']
            logger.info(f"Samples per class: {count_samples}, Signal ID:{id}")
            data_file = f"/data/slise-db/mongodb/data/db/{id}.sigmf-data"
            N = test_set[i]['metadata']['annotations'][0]['core:sample_count']
            samples = load_signal(test_set[i], data_file)
            orig_samp_rate = float(test_set[i]['metadata']['global']['core:sample_rate'])
            samp_rate_ratio = float(samp_rate)/ orig_samp_rate
            fraction = Fraction.from_float(samp_rate_ratio).limit_denominator()
            logger.info(f"Samples per class: {count_samples}, Signal ID:{id},Fraction: {fraction}")
            #Select samples in groups of N_resample and append them into the dataset list with the start index and the label
            N_resample = math.ceil(signal_length/samp_rate_ratio) 
            last_index = N - N_resample
            #Select a random index to select (N_resamples) samples
            j = random.randint(0,last_index)
            signal = samples[j:(j+N_resample)]
            if fraction.numerator != 1 or fraction.denominator != 1:
                signal = resample_poly(signal, up=fraction.numerator, down=fraction.denominator)
            signal_norm_short = normalize_signal(signal[:(signal_length)])
            signal_norm_short = complex_float_to_complex_short(signal_norm_short)
            entry = {'id': id, 'start_idx':j, 'signal': signal_norm_short, 'label': label}
            test_dataset.append(entry)
            if id not in spec_ids:
                spec_ids.append(id)
                if len(spec_ids) == lengths[0]:
                    stop_spec == 1
            if stop_spec==0:
               plot_save_spectrogram(samples, signal, N_resample, samp_rate, orig_samp_rate, j, id)                   
    
     # Dataset storage
    data = {
        'dataset': test_dataset,
        'dataset_name': f"test_{dataset_name}",
        'num_classes': num_classes,
        'classes_list': list_classes,
        'params': params,
        'contiguous': contiguous,
        'signal_length': signal_length,
        'num_examples_per_class': exam_num_test,
        'normalized': normalized,
        'random_phase': random_phase,
        'random_delay': random_delay,
        'random_noise': random_noise,
        'SNR': SNR,
        'dummy': dummy_dataset,
        'rf_dataset': rf_dataset,
        'OSF': OSF,
        'samp_rate': samp_rate,
        'date': day_time,
        'version': version
    }

    dataset_path = os.path.join(datasets_folder, f"test_{dataset_name}" + ".pkl")

    with open(dataset_path, 'wb') as f:
        # Pickle the 'data' dictionary using the highest protocol available.
        pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)


    print("\t Dummy dataset:", dummy_dataset)
    print("\t OSF:", OSF)
    print("\t date:", day_time)
    print("\t version:", version)

    time_now = datetime.now()
    day_time = time_now.strftime("%Y-%m-%d_%H:%M:%S")
    day_time_short = datetime.now().strftime("%y-%m-%d_%H%M")
    day_time_short_name = time_now.strftime("%b%d_%H%M")

    print("\nSimulation end time:", day_time)
    
 
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    # Actions
    parser.add_argument("--dataset", help="Dataset filename", default="two_class_dataset_200kclass_09_2024", required=False)
    parser.add_argument("--examples_num", help="Number of signal for each class", default=200000, type=int, required=False)
    parser.add_argument("--datasets_folder", default="slise_dataset", help="Folder where datasets are located')")
    args = parser.parse_args()

    main(args.dataset,args.examples_num, args.datasets_folder)