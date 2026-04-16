from utils.training_utils import get_HDdataloaders, FocalLoss, create_train_parser, train_epoch, validate_batch, seed_all, get_model, EarlyStopping, save_model
import torch
from pathlib import Path
from torch import nn
import numpy as np
import pandas as pd
import torch.optim as optim
import multiprocessing
multiprocessing.set_start_method("spawn", True)
multiprocessing.Queue(100)

if __name__ == "__main__":
    args = create_train_parser()
    model_save_path = Path(f"./results/{args.encoder}/{args.criterion}/models")
    log_path = Path(f"./results/{args.encoder}/{args.criterion}/logs")
    model_save_path.mkdir(parents=True, exist_ok=True)
    log_path.mkdir(parents=True, exist_ok=True)

    fname = f"{args.run_number}_{args.encoder}_{args.freeze_n_layers}_{args.batch_size}_{args.criterion}_multiplier"
    val_log = []
    gt_preds = []
    seed_all(seed=52)
    train_loader, val_loader = get_HDdataloaders(data_path=args.data_path, split_folder="splits", batch_size=args.batch_size, n_workers=args.n_workers)
    model = get_model(args.encoder, pretrained=True)
    early_stop = EarlyStopping(patience=args.es_patience)
    if args.criterion == "CE":
        criterion = nn.CrossEntropyLoss()
    elif args.criterion == "FocalLoss":
        criterion = FocalLoss(alpha=[a/ len(train_loader.dataset) for a in list(train_loader.dataset.get_class_distribution().values())], num_classes=9)
    else:
        raise NotImplementedError(f"Criterion {args.criterion} is not implemented.")
    print(f"Training on {args.criterion}")
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.lr_scheduler_factor, min_lr=1e-6, patience=args.lr_scheduler_patience)
    model = model.to("cuda")
    last_lr = args.lr
    epoch = 0
    best_f1 = 0
    scaler = torch.amp.GradScaler("cuda")
    for epoch in range(args.max_epochs):
        train_epoch(train_loader, model, optimizer, criterion, scaler, epoch)

        if epoch % args.validate_every_n_epochs == args.validate_every_n_epochs-1:
            f1_s, gts, preds = validate_batch(val_loader, model, device="cuda")
            val_log.append([epoch, f1_s])
            gt_preds.append([gts, preds])
            early_stop(f1_s)
            scheduler.step(metrics=f1_s)
            if f1_s > best_f1:
                print(f"Best Found at epoch {epoch}, best f1 {f1_s}")
                save_model(model, args.encoder, epoch, args.lr, args.lr_scheduler_factor, args.freeze_n_layers, save_path=model_save_path, fname=fname+ "_best")
                model = model.to("cuda")
                best_f1 = f1_s
            if early_stop.do_stop:
                print(f"Stopped early at epoch: {epoch+1}")
                break
    save_model(model, args.encoder, epoch, args.lr, args.lr_scheduler_factor, args.freeze_n_layers, save_path=model_save_path, fname=fname+"_last")
    val_log = np.asarray(val_log)
    print(val_log)
    np.savetxt(f"{str(log_path)}/{fname}.csv", val_log, delimiter=",", fmt=["%d", "%.5f"])

    pd.DataFrame(np.asarray(gt_preds[0]).T).to_csv(f"{str(log_path)}/{fname}_gt_preds.csv")
