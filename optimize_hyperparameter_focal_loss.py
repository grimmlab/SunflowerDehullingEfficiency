import subprocess
from sklearn.model_selection import ParameterGrid
from scipy.stats import loguniform
import numpy as np
from pathlib import Path

if __name__ == "__main__":

    encoder_name = "resnet18"
    seed = 52
    lower_lr = 5e-5
    upper_lr = 1e-3
    bs = 2
    u_epoch = 1
    max_epochs = 1
    np.random.seed(seed)
    learning_rates = loguniform.rvs(lower_lr, upper_lr, size=20)
    freeze_n_layers = [0]
    criterion = "FocalLoss"
    param_grid = {'learning_rate': learning_rates, 'freeze_n_layer' : freeze_n_layers}
    out_folder = Path(f"./results/{encoder_name}/{criterion}/logs").glob('**/*_gt_preds.csv')
    all_files = [str(x).split("/")[-1][:-13] for x in out_folder if x.is_file()]
    parameters = list(ParameterGrid(param_grid))
    for idx, val in enumerate(parameters):
        folder_str = f"{idx+1}_{encoder_name}_{val['freeze_n_layer']}_{bs}_{criterion}_multiplier"
        if folder_str in all_files:
            print(f"skipping run for {folder_str}")
        else:
            print(f"starting run {idx+1}/{len(parameters)} with encoder: {encoder_name} and lr: {val['learning_rate']} with bs={bs}")
            subprocess.run(f"python3 train.py --run_number {idx+1} --encoder {encoder_name} --lr {val['learning_rate']} --batch_size {bs} --unfreeze_epoch {u_epoch} --max_epochs {max_epochs} --freeze_n_layers {val['freeze_n_layer']} --criterion {criterion}", shell=True, check=True)
