import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score

# 导入自定义模块
from data_utils import GastroDataset_Pro
from model import GastroMoE_Ultra

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_metrics(model, loader, device):
    model.eval()
    all_p, all_t = [], []
    with torch.no_grad():
        for f, d, y in loader:
            f = f.to(device).float()
            d = d.to(device).float()
            pred, _ = model(f, d) 
            all_p.append(pred.cpu().numpy())
            all_t.append(y.numpy())
    p, t = np.vstack(all_p), np.vstack(all_t)
    pccs = [pearsonr(p[i], t[i])[0] for i in range(len(p)) if np.std(p[i]) > 1e-7 and np.std(t[i]) > 1e-7]
    sccs = [spearmanr(p[i], t[i])[0] for i in range(len(p)) if np.std(p[i]) > 1e-7 and np.std(t[i]) > 1e-7]
    r2s = [r2_score(t[i], p[i]) for i in range(len(p)) if np.std(p[i]) > 1e-7 and np.std(t[i]) > 1e-7]
    return np.mean(pccs), np.mean(sccs), np.mean(r2s), mean_squared_error(t, p)

def get_load_balancing_loss(weights):
    importance = weights.sum(dim=0)
    loss = importance.std() / (importance.mean() + 1e-8)
    return loss

def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    meta_path = 'Drugs_metadata.csv'
    
    # 数据准备
    src_data = GastroDataset_Pro('MCF7+++++++.csv', meta_path, is_train=True)
    tgt_full = GastroDataset_Pro('SW948 + HCT116 + NCIH508.csv', meta_path, is_train=True)
    
    train_size = int(0.9 * len(tgt_full))
    tgt_train, tgt_test = random_split(tgt_full, [train_size, len(tgt_full)-train_size])
    
    src_loader = DataLoader(src_data, batch_size=256, shuffle=True)
    tgt_loader = DataLoader(tgt_train, batch_size=128, shuffle=True)
    test_loader = DataLoader(tgt_test, batch_size=128, shuffle=False)

    # 模型初始化
    model = GastroMoE_Ultra(finger_dim=2054, out_dim=978, num_experts=6).to(device)
    criterion = nn.HuberLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0000075, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=1)

    best_pcc = -1.0
    best_stats = {}

    print("\n>>> 开始训练流程...")
    phases = [("Pre-train", src_loader, 150), ("Fine-tune", tgt_loader, 100)]
    
    for phase, loader, epochs in phases:
        print(f"\n【阶段: {phase}】")
        for epoch in range(epochs):
            model.train()
            for f, d, y in loader:
                f, d, y = f.to(device).float(), d.to(device).float(), y.to(device).float()
                
                optimizer.zero_grad()
                pred, gate_weights = model(f, d)
                
                main_loss = criterion(pred, y)
                aux_loss = get_load_balancing_loss(gate_weights)
                total_loss = main_loss + 0.1 * aux_loss
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            scheduler.step()
            
            cur_pcc, cur_scc, cur_r2, cur_mse = get_metrics(model, test_loader, device)
            
            if cur_pcc > best_pcc:
                best_pcc = cur_pcc
                best_stats = {
                    'epoch': epoch + 1, 'phase': phase, 'pcc': cur_pcc,
                    'scc': cur_scc, 'r2': cur_r2, 'mse': cur_mse
                }
            
            print(f"Epoch {epoch+1}/{epochs} - Current PCC: {cur_pcc:.4f} | Best PCC: {best_pcc:.4f}")

    print("\n" + "="*30)
    print(f"1. 最佳 Epoch 位置:  {best_stats['phase']} 阶段第 {best_stats['epoch']} 轮")
    print(f"2. 最高 Pearson (PCC):  {best_stats['pcc']:.4f}")
    print(f"3. 对应 Spearman (SCC): {best_stats['scc']:.4f}")
    print(f"4. 对应 R-squared (R²): {best_stats['r2']:.4f}")
    print(f"5. 对应 均方误差 (MSE):   {best_stats['mse']:.6f}")

if __name__ == "__main__":
    main()