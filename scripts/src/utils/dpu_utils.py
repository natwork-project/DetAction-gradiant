import xir
import vart
from models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning 
import torch
import numpy as np
from typing import List
from loguru import logger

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

def get_subgraphs(xmodel):
    g = xir.Graph.deserialize(xmodel)
    subgraphs = get_child_subgraph_dpu(g)
    for k, sgraph in enumerate(subgraphs):
        logger.debug(f"#{k} subgraph = {sgraph.get_name()}")

    if len(subgraphs) < 0:
        logger.error("No subgraphs have been detected!!")
    if len(subgraphs) > 1:
        logger.warning(f"There are more than a single DPU subgraph ({len(subgraphs)})")
    return subgraphs

def get_dpu_runners(threadnum, subgraphs):
    all_dpu_runners = []
    for i in range(int(threadnum)):
        all_dpu_runners.append(vart.Runner.create_runner(subgraphs[0], "run"))
    logger.debug(f"len all_dpu_runners {len(all_dpu_runners)}")
    input_fixpos = all_dpu_runners[0].get_input_tensors()[0].get_attr("fix_point")
    input_scale = 2**input_fixpos
    return all_dpu_runners, input_scale
    
def calculate_accuracy(predictions, labels):
    predictions = np.array(predictions)[:len(labels)]
    labels = np.array(labels)
    accuracy = np.sum(predictions == labels) / len(predictions)*100
    return accuracy

def get_index_id_lists(i, dataset, threadnum, index_range, tensor_range):
    N = len(dataset)
    if (i==threadnum-1):
        if threadnum == 1:
            index_range[1] = index_range[0] + N
            tensor_range[1] = N
        else:
            index_range[1] = index_range[0] + (N//threadnum)
            tensor_range[1] = tensor_range[0] + (N//threadnum)
    else:
        index_range[1] = index_range[0] + (N//threadnum)
        tensor_range[1] = tensor_range[0] + (N//threadnum)
    in_q = dataset[tensor_range[0]:tensor_range[1]]
    id_list = list(range(index_range[0], index_range[1]))
    index_range[0] = index_range[1]
    tensor_range[0] = tensor_range[1] 
    return in_q, id_list, index_range, tensor_range

