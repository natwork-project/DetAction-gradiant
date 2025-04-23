import torch
import numpy as np
#from sklearn.metrics import confusion_matrix, f1_score

def validate_model(model, float_model, dataloader, classes_list, device, num_batches=None):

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
            output = model.forward(signals[0])
            output = float_model.postprocess_Linear(output)
            preds = torch.argmax(output, dim=1).cpu().numpy()
            predictions.extend(preds)

        if i == num_batches - 1:
            break

    # Global accuracy
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    accuracy = np.sum(predictions == true_labels) / len(predictions)
    """ f1 = f1_score(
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
    """
    return accuracy

def validate_model_FPGA(float_model, dataloader, classes_list, device, num_batches=None):

    float_model.train(False)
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
            output = float_model.forward(signals[0])
            output = float_model.postprocess_Linear(output)
            preds = torch.argmax(output, dim=1).cpu().numpy()
            predictions.extend(preds)

        if i == num_batches - 1:
            break
    return predictions, true_labels

    