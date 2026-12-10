"""Train GastroMoE from scratch using the included fixed dataset splits."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone, timedelta
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

from data_utils import ROOT, Featurizer, load_targets, loader, metrics, seed_everything, write_json
from model import GastroMoE_Ultra

DEFAULTS = {
    "seed": 42, "finger_dim": 2054, "genes": 978, "num_experts": 6,
    "pretrain_epochs": 150, "finetune_epochs": 100,
    "source_batch_size": 256, "target_batch_size": 128,
    "learning_rate": 7.5e-6, "weight_decay": 0.01,
    "gradient_clip": 1.0, "load_balancing_coefficient": 0.1,
    "scheduler": {"name": "CosineAnnealingWarmRestarts", "T_0": 1},
}


@torch.no_grad()
def predict(model, batches, device):
    model.eval()
    return np.concatenate([model(f.to(device), d.to(device))[0].cpu().numpy() for f, d, _ in batches])


def train_epoch(model, batches, optimizer, device, config):
    model.train()
    loss_sum, count = 0., 0
    for f, d, y in batches:
        f, d, y = (x.to(device) for x in [f, d, y])
        optimizer.zero_grad(set_to_none=True)
        pred, weights = model(f, d)
        importance = weights.sum(dim=0)
        loss = torch.nn.functional.huber_loss(pred, y) + config["load_balancing_coefficient"] * importance.std() / (importance.mean() + 1e-8)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
        optimizer.step()
        loss_sum += loss.item() * len(y)
        count += len(y)
    return loss_sum / count


def export_test(key, data, model, device, output, best_validation):
    directory = output / key
    directory.mkdir(exist_ok=True)
    selected = data["splits"]["test"]
    scaled = predict(model, loader(data, selected, 128), device)
    prediction = data["scaler"].inverse_transform(scaled)
    truth = data["Y"][selected]
    if not np.isfinite(prediction).all():
        raise ValueError(f"Nonfinite predictions: {key}")
    with (directory / "test_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", "label", "prediction"])
        for local, row in enumerate(selected):
            for gene_index, gene in enumerate(data["genes"]):
                name = f"{data['names'][row]}|row={data['rows'][row]}|gene={gene}"
                writer.writerow([name, format(float(truth[local, gene_index]), ".10g"),
                                 format(float(prediction[local, gene_index]), ".10g")])
    result = {
        "dataset": key, "test_samples": len(selected), "test_objects": len(set(data["names"][selected])),
        "genes": len(data["genes"]), "prediction_csv_rows": int(truth.size),
        "best_validation": best_validation, "raw_scale": metrics(truth, prediction),
        "standardized_scale": metrics(data["scaled"][selected], scaled),
        "evaluation_scope": "fixed_post_hoc_top50_percent_test_subset",
        "notice": "The supplied test subset was selected using previous test labels/predictions; its metrics are not unbiased independent test performance.",
    }
    write_json(directory / "metrics.json", result)
    return result


def train(targets, featurizer, model, device, config, args, output):
    source = featurizer.read_source(ROOT / "data" / "source")
    if any(source["genes"] != data["genes"] for data in targets.values()):
        raise ValueError("Source/target gene order mismatch")
    if any(set(source["names"]) & set(data["names"]) for data in targets.values()):
        raise ValueError("Source/target experiment names overlap")
    scaler = StandardScaler().fit(source["Y"])
    source["scaled"] = scaler.transform(source["Y"]).astype(np.float32)
    joblib.dump(scaler, output / "source_label_scaler.joblib")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=config["scheduler"]["T_0"])
    best = {key: {"pcc": -float("inf")} for key in targets}
    validation = {key: loader(data, data["splits"]["validation"], config["target_batch_size"]) for key, data in targets.items()}
    with (output / "training_history.csv").open("w", newline="") as stream:
        history = csv.DictWriter(stream, fieldnames=["dataset", "phase", "epoch", "loss", "val_pcc", "seconds"])
        history.writeheader()
        def validate(key, phase, epoch, loss, seconds):
            data = targets[key]
            stats = metrics(data["scaled"][data["splits"]["validation"]], predict(model, validation[key], device))
            history.writerow({"dataset": key, "phase": phase, "epoch": epoch, "loss": loss, "val_pcc": stats["pcc"], "seconds": seconds})
            stream.flush()
            if stats["pcc"] > best[key]["pcc"]:
                best[key] = {"phase": phase, "epoch": epoch, **stats}
                directory = output / key
                directory.mkdir(exist_ok=True)
                torch.save({"model": model.state_dict(), "best_validation": best[key]}, directory / "best_model.pt")
            return stats["pcc"]
        batches = loader(source, np.arange(len(source["Y"])), config["source_batch_size"], True)
        for epoch in range(1, args.pretrain_epochs + 1):
            start = time.monotonic()
            loss = train_epoch(model, batches, optimizer, device, config)
            scheduler.step()
            seconds = time.monotonic() - start
            scores = {key: validate(key, "Pre-train", epoch, loss, seconds) for key in targets}
            print(f"Pre-train {epoch}/{args.pretrain_epochs} loss={loss:.6f} validation={scores}", flush=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, output / "pretrained.pt")
        results = {}
        for key, data in targets.items():
            checkpoint = torch.load(output / "pretrained.pt", map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            torch.set_rng_state(checkpoint["rng"].cpu())
            if device.type == "cuda":
                torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu(), device)
            del checkpoint
            batches = loader(data, data["splits"]["train"], config["target_batch_size"], True)
            for epoch in range(1, args.finetune_epochs + 1):
                start = time.monotonic()
                loss = train_epoch(model, batches, optimizer, device, config)
                scheduler.step()
                score = validate(key, "Fine-tune", epoch, loss, time.monotonic() - start)
                print(f"{key} Fine-tune {epoch}/{args.finetune_epochs} loss={loss:.6f} val_pcc={score:.6f}", flush=True)
            model.load_state_dict(torch.load(output / key / "best_model.pt", map_location=device, weights_only=False)["model"])
            joblib.dump(data["scaler"], output / key / "label_scaler.joblib")
            results[key] = export_test(key, data, model, device, output, best[key])
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, etc.")
    parser.add_argument("--output", type=Path, help="New output folder; defaults to outputs/run_<time>")
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--pretrain-epochs", type=int, default=DEFAULTS["pretrain_epochs"])
    parser.add_argument("--finetune-epochs", type=int, default=DEFAULTS["finetune_epochs"])
    args = parser.parse_args()
    if args.pretrain_epochs < 1 or args.finetune_epochs < 1:
        parser.error("Epoch counts must be positive")
    config = {**DEFAULTS, "seed": args.seed, "pretrain_epochs": args.pretrain_epochs,
              "finetune_epochs": args.finetune_epochs}
    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    output = (args.output or ROOT / "outputs" / f"run_{timestamp}").resolve()
    if output == ROOT / "data" or ROOT / "data" in output.parents:
        parser.error("Output must not be inside data/")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Output folder must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(config["seed"])
    torch.set_num_threads(4)
    device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; choose --device cpu or enable GPU access")
    featurizer = Featurizer(ROOT / "data" / "Drugs_metadata.csv")
    targets = load_targets(ROOT, featurizer)
    seed_everything(config["seed"])
    model = GastroMoE_Ultra(finger_dim=config["finger_dim"], out_dim=config["genes"], num_experts=config["num_experts"]).to(device)
    print(f"device={device} output={output}", flush=True)
    results = train(targets, featurizer, model, device, config, args, output)
    write_json(output / "summary.json", results)
    write_json(output / "run_config.json", {**config, "device": str(device)})
    with (output / "test_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "test_samples", "pcc", "scc", "r2", "mse"])
        writer.writeheader()
        for key, result in results.items():
            writer.writerow({"dataset": key, "test_samples": result["test_samples"], **result["raw_scale"]})
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
