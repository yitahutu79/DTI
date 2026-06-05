import os
import time

import torch

from src.utils import ensure_dir, save_dict_rows_csv


def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            total_loss += loss.item() * xb.size(0)
            total_n += xb.size(0)
    return total_loss / max(total_n, 1)


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs,
    lr,
    checkpoint_path,
    train_log_path,
    start_epoch=1,
    optimizer_state_dict=None,
    best_val_init=float("inf"),
    best_epoch_init=-1,
    existing_logs=None,
):
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if optimizer_state_dict is not None:
        optimizer.load_state_dict(optimizer_state_dict)

    ensure_dir(os.path.dirname(checkpoint_path))
    ensure_dir(os.path.dirname(train_log_path))

    best_val = float(best_val_init)
    best_epoch = int(best_epoch_init)
    logs = list(existing_logs) if existing_logs else []

    if start_epoch > epochs:
        print(
            f"[train] start_epoch={start_epoch} > epochs={epochs}. "
            "No additional training steps will run."
        )
        return {
            "best_val": best_val,
            "best_epoch": best_epoch,
        }

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        n = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

            running += loss.item() * xb.size(0)
            n += xb.size(0)

        train_loss = running / max(n, 1)
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        print(
            f"[epoch {epoch:03d}] train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
            f"time={elapsed:.2f}s"
        )

        is_best = val_loss < best_val

        if is_best:
            best_val = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                },
                checkpoint_path,
            )
            print(f"  -> saved new best model to {checkpoint_path}")

        logs.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "time_sec": elapsed,
                "best_so_far": int(is_best),
                "best_val_so_far": best_val,
            }
        )

        # Flush log every epoch so interrupted runs still keep progress records.
        save_dict_rows_csv(
            train_log_path,
            rows=logs,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "time_sec",
                "best_so_far",
                "best_val_so_far",
            ],
        )

    return {
        "best_val": best_val,
        "best_epoch": best_epoch,
    }
