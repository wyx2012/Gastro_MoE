import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, Descriptors
from sklearn.preprocessing import StandardScaler

# 初始化指纹生成器
fmgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

class GastroDataset_Pro(Dataset):
    def __init__(self, csv_path, meta_path, y_scaler=None, is_train=True):
        print(f"正在高级预处理: {csv_path}")
        df = pd.read_csv(csv_path, index_col=0).fillna(0)
        meta = pd.read_csv(meta_path).fillna("")
        meta['short_id'] = meta['pert_id'].astype(str).str[:13]
        id_map = dict(zip(meta['short_id'], meta['canonical_smiles']))
        
        self.F, self.D, self.Y_raw = [], [], []
        
        for idx, row in df.iterrows():
            pid = str(idx).split('_')[0][:13]
            dose = float(str(idx).split('_')[-1]) if str(idx).split('_')[-1].replace('.','').isdigit() else 10.0
            smiles = id_map.get(pid, "")
            
            if smiles:
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    # A. 2048维 Morgan 指纹
                    fp = fmgen.GetFingerprintAsNumPy(mol).astype(np.float32)
                    
                    # B. 关键理化描述符
                    desc = np.array([
                        Descriptors.MolLogP(mol),
                        Descriptors.MolWt(mol) / 100.0,
                        Descriptors.TPSA(mol) / 100.0,
                        Descriptors.NumHAcceptors(mol),
                        Descriptors.NumHDonors(mol),
                        Descriptors.MolMR(mol) / 100.0
                    ], dtype=np.float32)
                    
                    combined_fp = np.concatenate([fp, desc])
                    self.F.append(combined_fp)
                    self.D.append([np.log1p(dose)])
                    self.Y_raw.append(row.values)

        self.F = np.array(self.F)
        self.D = np.array(self.D)
        self.Y_raw = np.array(self.Y_raw)

        if is_train:
            self.y_scaler = StandardScaler()
            self.Y = self.y_scaler.fit_transform(self.Y_raw)
        else:
            self.y_scaler = y_scaler
            if self.y_scaler:
                self.Y = self.y_scaler.transform(self.Y_raw)
            else:
                self.Y = self.Y_raw

        print(f"完成！特征维度: {self.F.shape[1]}, 样本数: {len(self.F)}")

    def __len__(self): return len(self.F)
    def __getitem__(self, i): 
        return torch.tensor(self.F[i]), torch.tensor(self.D[i]), torch.tensor(self.Y[i])