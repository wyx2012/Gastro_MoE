import torch
import torch.nn as nn

class DoseEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 128)
        )
    def forward(self, x): return self.net(x)

class Expert(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.input_fc = nn.Linear(in_dim, 1024)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1024, 1024),
                nn.BatchNorm1d(1024),
                nn.SiLU(),
                nn.Dropout(0.3)
            ) for _ in range(3)
        ])
        
        self.gene_attn = nn.Sequential(
            nn.Linear(1024, 256),
            nn.SiLU(),
            nn.Linear(256, out_dim),
            nn.Sigmoid()
        )
        self.output_fc = nn.Linear(1024, out_dim)

    def forward(self, x):
        x = self.input_fc(x)
        for layer in self.layers:
            x = x + layer(x)
        
        attn = self.gene_attn(x)
        out = self.output_fc(x)
        return out * attn

class GastroMoE_Ultra(nn.Module):
    def __init__(self, finger_dim=2062, out_dim=978, num_experts=6):
        super().__init__()
        self.dose_enc = DoseEncoder()
        expert_in_dim = finger_dim + 128
        self.experts = nn.ModuleList([Expert(expert_in_dim, out_dim) for _ in range(num_experts)])
        self.gate = nn.Sequential(
            nn.Linear(expert_in_dim, 512),
            nn.SiLU(),
            nn.Linear(512, num_experts),
            nn.Softmax(dim=-1)
        )

    def forward(self, finger, dose):
        d_emb = self.dose_enc(dose)
        combined = torch.cat([finger, d_emb], dim=-1)
        
        weights = self.gate(combined)
        expert_outs = torch.stack([exp(combined) for exp in self.experts], dim=1)
        
        final_output = torch.sum(weights.unsqueeze(-1) * expert_outs, dim=1)
        return final_output, weights
