
from __future__ import annotations

import json
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
TARGETS = ("HT29", "SW620_LOVO", "SW948_HCT116_NCIH508")
CELL_TYPES = ("HCT116", "HT29", "LOVO", "MCF7", "NCIH508", "SW620", "SW948", "<UNK>")
CELL_FEATURE_DIM = 8
RDLogger.DisableLog("rdApp.warning")


def parse_cell(name):
    parts = str(name).rsplit("_", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"Expected drug_cell_dose experiment name, got: {name}")
    return parts[-2]


def cell_features(names):
    lookup = {cell: i for i, cell in enumerate(CELL_TYPES)}
    indices = [lookup.get(parse_cell(name), CELL_FEATURE_DIM - 1) for name in names]
    return np.eye(CELL_FEATURE_DIM, dtype=np.float32)[indices]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class Featurizer:
    def __init__(self, metadata):
        meta = pd.read_csv(metadata).fillna("")
        self.mapping = dict(zip(meta.pert_id.astype(str).str[:13], meta.canonical_smiles))
        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.cache = {}

    def read(self, path):
        return self.transform(pd.read_csv(path), str(path))

    def read_source(self, directory):
        paths = sorted(directory.glob("MCF7_part*.csv.gz"))
        if not paths:
            raise FileNotFoundError(f"No MCF7 data parts in {directory}")
        frames = [pd.read_csv(path) for path in paths]
        if any(list(frame.columns) != list(frames[0].columns) for frame in frames):
            raise ValueError("Gene order differs between MCF7 parts")
        return self.transform(pd.concat(frames, ignore_index=True), str(directory))

    def transform(self, frame, path):
        if frame.columns[0] != "Drug_Experiment" or frame.shape[1] != 979:
            raise ValueError(f"Expected Drug_Experiment and 978 genes: {path}")
        features, doses = [], []
        for name in frame.Drug_Experiment.astype(str):
            short = name.split("_")[0][:13]
            if short not in self.cache:
                smiles = self.mapping.get(short, "")
                mol = Chem.MolFromSmiles(smiles) if smiles else None
                if mol is None:
                    raise ValueError(f"Missing/invalid structure for {name} in {path}; no rows are silently skipped")
                fp = self.generator.GetFingerprintAsNumPy(mol).astype(np.float32)
                desc = np.asarray([
                    Descriptors.MolLogP(mol), Descriptors.MolWt(mol) / 100.,
                    Descriptors.TPSA(mol) / 100., Descriptors.NumHAcceptors(mol),
                    Descriptors.NumHDonors(mol), Descriptors.MolMR(mol) / 100.,
                ], dtype=np.float32)
                self.cache[short] = np.concatenate([fp, desc])
            features.append(self.cache[short])
            text = name.split("_")[-1]
            dose = float(text) if text.replace(".", "").isdigit() else 10.
            doses.append([np.log1p(dose)])
        truth = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
        if not np.isfinite(truth).all():
            raise ValueError(f"Nonfinite labels in {path}")

        combined = np.concatenate([np.asarray(features, dtype=np.float32),
                                   cell_features(frame.Drug_Experiment.astype(str))], axis=1)
        return {"frame": frame, "F": combined,
                "D": np.asarray(doses, dtype=np.float32), "Y": truth,
                "genes": list(frame.columns[1:]), "names": frame.Drug_Experiment.to_numpy()}


def load_targets(root, featurizer):
    targets = {}
    for key in TARGETS:
        directory = root / "data" / key
        split_frames = {name: pd.read_csv(directory / f"{name}.csv.gz")
                        for name in ["train", "validation", "test"]}
        row_ids = pd.concat([part["source_row"] for part in split_frames.values()], ignore_index=True)
        if row_ids.isna().any() or not row_ids.is_unique:
            raise ValueError(f"Missing/duplicate source row IDs in {directory}")
        parts = {name: featurizer.transform(part.drop(columns=["source_row"]), str(directory / f"{name}.csv.gz"))
                 for name, part in split_frames.items()}
        genes = parts["train"]["genes"]
        if any(part["genes"] != genes for part in parts.values()):
            raise ValueError(f"Gene order differs between {key} splits")
        names = {split: set(part["names"]) for split, part in parts.items()}
        if names["train"] & names["validation"] or names["train"] & names["test"] or names["validation"] & names["test"]:
            raise ValueError(f"Experiment names overlap between {key} splits")
        data = {field: np.concatenate([part[field] for part in parts.values()])
                for field in ["F", "D", "Y", "names"]}
        data["genes"], data["splits"], source_rows = genes, {}, []
        start = 0
        for split, part in parts.items():
            source_rows.extend(split_frames[split].source_row.tolist())
            data["splits"][split] = np.arange(start, start + len(part["Y"]))
            start += len(part["Y"])
        data["rows"] = np.asarray(source_rows)
        data["scaler"] = StandardScaler().fit(parts["train"]["Y"])
        data["scaled"] = data["scaler"].transform(data["Y"]).astype(np.float32)
        targets[key] = data
    return targets


def loader(data, indices, batch_size, shuffle=False):
    tensors = TensorDataset(*(torch.from_numpy(data[field][indices]) for field in ["F", "D", "scaled"]))
    return DataLoader(tensors, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      pin_memory=torch.cuda.is_available(), drop_last=shuffle and len(indices) % batch_size == 1)


def metrics(truth, prediction):
    t, p = np.asarray(truth, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    valid = (t.std(axis=1) > 1e-7) & (p.std(axis=1) > 1e-7)
    def corr(a, b):
        a = a - a.mean(axis=1, keepdims=True)
        b = b - b.mean(axis=1, keepdims=True)
        return (a*b).sum(axis=1) / np.sqrt((a*a).sum(axis=1) * (b*b).sum(axis=1))
    result = {"pcc": 0., "scc": 0., "r2": 0., "mse": float(np.mean((t-p)**2))}
    if valid.any():
        tv, pv = t[valid], p[valid]
        result.update(pcc=float(corr(tv, pv).mean()),
                      scc=float(corr(rankdata(tv, axis=1), rankdata(pv, axis=1)).mean()),
                      r2=float((1 - ((tv-pv)**2).sum(axis=1) / ((tv-tv.mean(axis=1, keepdims=True))**2).sum(axis=1)).mean()))
    return result
