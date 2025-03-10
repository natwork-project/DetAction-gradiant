import torch
from torch.utils.data import DataLoader
from preprocess import preprocess_dataset_fft, preprocess_dpu
from utils.data_loader import get_datasets, SignalDataset
from models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning
from utils.validate import validate_model
from utils.config import load_config
from utils.validate import validate_model_FPGA
import xir
import vart
import threading
import time
import sys
from typing import List
from loguru import logger
import numpy as np
import pdb

def get_child_subgraph_dpu(graph: "Graph") -> List["Subgraph"]:
    assert graph is not None, "'graph' should not be None."
    root_subgraph = graph.get_root_subgraph()
    assert (root_subgraph
            is not None), "Failed to get root subgraph of input Graph object."
    if root_subgraph.is_leaf:
        return []
    child_subgraphs = root_subgraph.toposort_child_subgraph()
    assert child_subgraphs is not None and len(child_subgraphs) > 0
    return [
        cs for cs in child_subgraphs
        if cs.has_attr("device") and cs.get_attr("device").upper() == "DPU"
    ]


def prediction_reshape(fix_pred, output_scale):
    fix_pred = torch.as_tensor(fix_pred)
    fix_pred = fix_pred.to(torch.float32)
    # dequantize
    fix_pred *= output_scale
    prediction = fix_pred.permute(0, 3, 1, 2)
    return prediction

def runDPU(runner: "Runner", imgs, id_list, float_model):
    inputTensors = runner.get_input_tensors()
    outputTensors = runner.get_output_tensors()
    out_tensors = {t.name:np.empty(t.dims, dtype=np.int8, order="C") for t in outputTensors}
    input_ndim = tuple(inputTensors[0].dims)
    logger.debug(f"input_ndim: {input_ndim}") 

    n_of_images = len(imgs)
    logger.debug(f"len(imgs) = {n_of_images}")
    count = 0

    while count < n_of_images:
        runSize = input_ndim[0]
        inputData = [np.empty(input_ndim, dtype=np.int8, order="C")]
        outputData = [out_tensors[t.name] for t in outputTensors]
        # input image will be reshaped before feeding the model
        for j in range(runSize):
            cyclic_index = (count + j) % n_of_images
            imageRun = inputData[0]
            imageRun[j, ...] = imgs[cyclic_index].reshape(input_ndim[1:])
        # run with batch runSize
        job_id = runner.execute_async(inputData, outputData)
        runner.wait(job_id)    
        output_fixpos = outputTensors[0].get_attr("fix_point")
        output_scale = 1. / (2**output_fixpos)
        outputData[0] = prediction_reshape(outputData[0], output_scale)
        outputData[0] = float_model.postprocess_Linear(outputData[0])
        outputData[0] = int(torch.argmax(outputData[0], dim=1).cpu())
        global prediction_list
        prediction_list[id_list[cyclic_index]] = outputData[0] 
        count += 1

def main(argv):
    global threadnum
    threadnum = int(argv[1])
    g = xir.Graph.deserialize(argv[2])
    subgraphs = get_child_subgraph_dpu(g)

    for k, sgraph in enumerate(subgraphs):
        logger.debug(f"#{k} subgraph = {sgraph.get_name()}")

    # only one DPU kernel?
    if len(subgraphs) < 0:
        logger.error("No subgraphs have been detected!!")
    if len(subgraphs) > 1:
        logger.warning(f"There are more than a single DPU subgraph ({len(subgraphs)})")
    all_dpu_runners = []
    for i in range(int(threadnum)):
        all_dpu_runners.append(vart.Runner.create_runner(subgraphs[0], "run"))

    logger.debug(f"len all_dpu_runners {len(all_dpu_runners)}")
    
    config = load_config("scripts/src/utils/config/config_zcu102.yaml")
    data_path = config["data_path"]
    

    model = CNN_4l_stride_2d_fft_finetuning(
        input_samples=config["input_samples"],
        n_classes=config["n_classes"],
        params=config["model_params"],
        is_complex=config["is_complex"]
    ).to(config["device"])
    model.load_state_dict(torch.load(config["model_save_path"], map_location=torch.device('cpu')))  
    model.eval()
    
    input_fixpos = all_dpu_runners[0].get_input_tensors()[0].get_attr("fix_point")
    input_scale = 2**input_fixpos

    val_dataset = SignalDataset(
            f"{data_path}/{argv[3]}",
            config["input_samples"]
            )
    val_dataset = preprocess_dataset_fft(val_dataset, config["device"])[:10]

    time_start = time.time()
    predictions, true_labels = validate_model_FPGA(model, val_dataset, config["classes_list"], config["device"])
    time_end = time.time()
    time_total_cpu= time_end - time_start
    total_frames_cpu = len(predictions)
    fps_cpu = total_frames_cpu/time_total_cpu

    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    accuracy_cpu = np.sum(predictions == true_labels) / len(predictions)*100
    
    input_dpu_dataset, labels = preprocess_dpu(val_dataset, config["device"], input_scale)

    global prediction_list
    prediction_list = [None] * len(input_dpu_dataset)

    if len(input_dpu_dataset) % threadnum != 0:
        last_idx = (threadnum * len(input_dpu_dataset)//threadnum) -1
        input_dpu_dataset = input_dpu_dataset[:last_idx]
        labels = labels[:last_idx]
    threadAll = []
    start = 0

    for i in range(int(threadnum)):
        if (i==threadnum-1):
            end = len(input_dpu_dataset)
        else:
            end = start + (len(input_dpu_dataset)//threadnum)
        in_q = input_dpu_dataset[start:end]
        id_list = list(range(start, end))
        t1 = threading.Thread(target=runDPU, args=(all_dpu_runners[i], in_q, id_list, model))
        threadAll.append(t1)
        start = end

    time_start = time.time()
    for x in threadAll:
        x.start()
    for x in threadAll:
        x.join()
    time_end = time.time()
    time_total= time_end - time_start

    del all_dpu_runners
    total_frames = len(input_dpu_dataset)
    fps_dpu = total_frames/time_total
    prediction_list = np.array(prediction_list)
    labels = np.array(labels)
    accuracy = np.sum(prediction_list == labels) / len(prediction_list)*100
    
    print(
        "FPS DPU=%.2f, total frames = %.2f , time total =%.6f seconds"
        % (fps_dpu, total_frames, time_total)
    )
    print(
        "FPS CPU=%.2f, total frames = %.2f , time total =%.6f seconds"
        % (fps_cpu, total_frames_cpu, time_total_cpu)
    )
    print(
        "Accuracy CPU float model=%.2f"
        % (accuracy), "%"
    )
    print(
        "Accuracy DPU =%.2f"
        % (accuracy_cpu), "%"
    )

if __name__ == "__main__":
    if len(sys.argv) != 4 and len(sys.argv)!= 5:
        print("usage : python3 app.py <thread_number> <xmodel_file> <Input_pairs>")
    else:
        main(sys.argv)