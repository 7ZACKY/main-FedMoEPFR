import torch
import torch.nn as nn
import torch.nn.functional as F
from engine import Engine


class LoRALayer(nn.Module):
    """Low-rank adaptation layer for embedding"""
    def __init__(self, in_features, out_features, rank=4):
        super(LoRALayer, self).__init__()
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        self.scaling = 0.5
        
    def forward(self, x):
        return self.scaling * (x @ self.lora_A @ self.lora_B)


class GatedMoEPredictor(nn.Module):
    """Gated MoE with global shared expert + local private experts"""
    def __init__(self, dim_item, hidden=16, use_global_expert=True):
        super().__init__()
        self.use_global_expert = use_global_expert
        
        # Local Expert A: shallow (private)
        self.e1_fc1 = nn.Linear(dim_item, hidden)
        self.e1_fc2 = nn.Linear(hidden, 1)
        
        # Local Expert B: deep (private)
        self.e2_fc1 = nn.Linear(dim_item, hidden)
        self.e2_fc2 = nn.Linear(hidden, hidden)
        self.e2_fc3 = nn.Linear(hidden, 1)
        
        # Global Expert G: shallow (shared, aggregated)
        if use_global_expert:
            self.eg_fc1 = nn.Linear(dim_item, hidden)
            self.eg_fc2 = nn.Linear(hidden, 1)
            num_experts = 3
        else:
            num_experts = 2
        
        # Gating network (local)
        self.g_fc1 = nn.Linear(dim_item, hidden)
        self.g_fc2 = nn.Linear(hidden, num_experts)

    def forward(self, item_emb):
        # Local Expert A
        h1 = F.relu(self.e1_fc1(item_emb))
        o1 = self.e1_fc2(h1)  # [B, 1]
        
        # Local Expert B
        h2 = F.relu(self.e2_fc1(item_emb))
        h2 = F.relu(self.e2_fc2(h2))
        o2 = self.e2_fc3(h2)  # [B, 1]
        
        # Global Expert G (if enabled)
        if self.use_global_expert:
            hg = F.relu(self.eg_fc1(item_emb))
            og = self.eg_fc2(hg)  # [B, 1]
        
        # Gating weights
        g = F.relu(self.g_fc1(item_emb))
        g = F.softmax(self.g_fc2(g), dim=-1)  # [B, 2] or [B, 3]
        
        # Weighted combination
        if self.use_global_expert:
            logit = g[:, :1] * o1 + g[:, 1:2] * o2 + g[:, 2:3] * og  # [B, 1]
        else:
            logit = g[:, :1] * o1 + g[:, 1:2] * o2  # [B, 1]
        
        score = torch.sigmoid(logit)
        return score


class MoEClientModel(nn.Module):
    """Item embedding + LoRA + Gated MoE (with global shared expert)"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_items = config['num_items']
        self.latent_dim = config['latent_dim']
        self.use_lora = config.get('use_lora', True)
        self.lora_rank = config.get('lora_rank', 4)
        self.use_global_expert = config.get('use_global_expert', True)
        
        self.embedding_item = nn.Embedding(
            num_embeddings=self.num_items, 
            embedding_dim=self.latent_dim
        )
        
        # LoRA adaptation layer (local only)
        if self.use_lora:
            self.lora_layer = LoRALayer(
                in_features=self.latent_dim,
                out_features=self.latent_dim,
                rank=self.lora_rank
            )
        
        self.affine_output = GatedMoEPredictor(
            dim_item=self.latent_dim,
            hidden=config.get('hidden_dim', 16),
            use_global_expert=self.use_global_expert
        )
        
    def forward(self, item_indices):
        item_emb = self.embedding_item(item_indices)
        
        # Apply LoRA adaptation if enabled
        if self.use_lora:
            item_emb = item_emb + self.lora_layer(item_emb)
        
        score = self.affine_output(item_emb)
        return score


class MLPEngine(Engine):
    def __init__(self, config):
        self.model = MoEClientModel(config)
        if config['use_cuda'] is True:
            self.model.cuda()
        super(MLPEngine, self).__init__(config)
        print(self.model)
