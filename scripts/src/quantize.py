import torch
from torch.utils.data import DataLoader
from models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning
from utils.preprocess import preprocess_dataset_fft
from utils.data_loader import get_datasets, SignalDataset
from utils.config import load_config
import pdb
import argparse
import sys
from pytorch_nndct.apis import Inspector
from pytorch_nndct.apis import torch_quantizer
from utils.validate import validate_model

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('-q',  
                        '--quant_mode', 
                        type=str, 
                        default='calib', 
                        choices=['float','calib','test'], 
                        help='Quantization mode (float, calib or test). Default is calib')
    parser.add_argument('--nndct_quant',
                        default = False, 
                        action='store_true', 
                        help='Train nndct QAT model')
    opt = parser.parse_args()
    return opt

def run(args):
    # Cargar configuración e hiperparámetros
    config = load_config("utils/config/config.yml")
    data_path = config["data_path"]
    quant_model_save = config["build_dir"]
    quant_mode = args.quant_mode
    nndct_quant = args.nndct_quant
    # Inicializar el modelo
    model = CNN_4l_stride_2d_fft_finetuning(
        input_samples=config["input_samples"],
        n_classes=config["n_classes"],
        params=config["model_params"],
        is_complex=config["is_complex"]
    ).to(config["device"])

    val_dataset = SignalDataset(
        f"{data_path}/test_two_class_dataset_200kclass_09_2024.pkl",
        config["input_samples"]
    )
    
    model.load_state_dict(torch.load(config["model_save_path"]))  
    model.eval()

    val_dataset = preprocess_dataset_fft(val_dataset, config["device"]) 
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=True)
    num_batches = int(len(val_dataset))

    print('----------Float model-----------')
    #acc_test, f1, _, conf_mat_test = validate_model(model, val_loader, config["classes_list"], config["device"], 1)
    acc_test = validate_model(model, model, val_loader, config["classes_list"], config["device"], 1)
    print("The validation accuracy of the float model is:", acc_test)

    #----------------------- Quantize --------------------------
    input = torch.rand(1, 1, 1, 16384)
    #input = input.to(memory_format=torch.channels_last)
    if quant_mode == 'float':
        #----------------- NNDCT QUANTIZATION ----------------------
        inspector = Inspector('DPUCZDX8G_ISA1_B4096')  # by name
        inspector.inspect(model, input)
        sys.exit()
    device = torch.device(config["device"])
    quantizer = torch_quantizer(quant_mode, model, input, device=device, output_dir=quant_model_save)
    quant_model = quantizer.quant_model                           
    #-------------- NNDCT QUANTIZATION FORWARDING ---------------
    #acc_test, f1, _, conf_mat_test = validate_model(model, val_loader, config["classes_list"], config["device"], 1)
    acc_test = validate_model(quant_model, model, val_loader, config["classes_list"], config["device"], 1)
    print("The validation accuracy of the quantized model is:", acc_test)
    #--------------- HANDLE QUANTIZATION RESULTS ----------------
    if quant_mode=='test' and nndct_quant=='False':
        nndct_quant= True
    if nndct_quant:
        dump_xmodel = True
        if dump_xmodel:
            assert quant_mode == 'test', "Quant model should be 'test' for dumping xmodel"
            assert batch_size == 1, "Dump xmodel only support batch size 1"
    if quant_mode == 'calib':
        quantizer.export_quant_config()
    if quant_mode == 'test':
        quantizer.export_xmodel(deploy_check=True, output_dir=quant_model_save)

if __name__ == "__main__":
    opt = parse_opt()
    run(opt)
