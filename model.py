"""CSEMamba and its neural network components."""
# model/components.py
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange, repeat, einsum

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]

class MambaBlock(nn.Module):
    def __init__(self, d_inner, dt_rank, d_model=16, d_ff=32,d_conv=4, top_k=5,):
        super(MambaBlock, self).__init__()
        self.d_inner = d_inner
        self.dt_rank = dt_rank

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        self.conv1d = nn.Conv1d(
            in_channels = self.d_inner,
            out_channels = self.d_inner,
            bias = True,
            kernel_size = d_conv,
            padding = d_conv - 1,
            groups = self.d_inner
        )

        # takes in x and outputs the input-specific delta, B, C
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_ff * 2, bias=False)

        # projects delta
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = repeat(torch.arange(1, d_ff + 1), "n -> d n", d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        """
        Figure 3 in Section 3.4 in the paper
        """
        (b, l, d) = x.shape

        x_and_res = self.in_proj(x) # [B, L, 2 * d_inner]
        (x, res) = x_and_res.split(split_size=[self.d_inner, self.d_inner], dim=-1)

        x = rearrange(x, "b l d -> b d l")
        x = self.conv1d(x)[:, :, :l]
        x = rearrange(x, "b d l -> b l d")

        x = F.silu(x)

        y = self.ssm(x)
        y = y * F.silu(res)

        output = self.out_proj(y)
        return output


    def ssm(self, x):
        """
        Algorithm 2 in Section 3.2 in the paper
        """
        
        (d_in, n) = self.A_log.shape

        A = -torch.exp(self.A_log.float()) # [d_in, n]
        D = self.D.float() # [d_in]

        x_dbl = self.x_proj(x) # [B, L, d_rank + 2 * d_ff]
        (delta, B, C) = x_dbl.split(split_size=[self.dt_rank, n, n], dim=-1) # delta: [B, L, d_rank]; B, C: [B, L, n]
        delta = F.softplus(self.dt_proj(delta)) # [B, L, d_in]
        y = self.selective_scan(x, delta, A, B, C, D)

        return y

    def selective_scan(self, u, delta, A, B, C, D):
        (b, l, d_in) = u.shape
        n = A.shape[1]

        deltaA = torch.exp(einsum(delta, A, "b l d, d n -> b l d n")) # A is discretized using zero-order hold (ZOH) discretization
        deltaB_u = einsum(delta, B, u, "b l d, b l n, b l d -> b l d n") # B is discretized using a simplified Euler discretization instead of ZOH. From a discussion with authors: "A is the more important term and the performance doesn't change much with the simplification on B"

        # selective scan, sequential instead of parallel
        x = torch.zeros((b, d_in, n), device=deltaA.device)
        ys = []
        for i in range(l):
            x = deltaA[:, i] * x + deltaB_u[:, i]
            y = einsum(x, C[:, i, :], "b d n, b n -> b d")
            ys.append(y)

        y = torch.stack(ys, dim=1) # [B, L, d_in]
        y = y + u * D

        return y

class ExogenousPatchEmbedding(nn.Module):
    """
    外生变量 Patch Embedding
    保留变量维度，同时以 patch 形式保留局部时间信息
    加入变量身份嵌入，区分不同外生变量的语义
    """
    def __init__(self, seq_len, patch_len, d_model, n_vars=1, dropout=0.1):
        super().__init__()
        self.patch_len = max(1, min(patch_len, seq_len))
        self.stride = self.patch_len
        self.n_patches = max(1, math.ceil(seq_len / self.stride))
        self.n_vars = n_vars

        total_len = self.n_patches * self.patch_len
        self.pad_len = total_len - seq_len
        self.patch_projector = nn.Linear(self.patch_len, d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model, max_len=self.n_patches)
        self.variable_embedding = nn.Embedding(n_vars, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # x: [Batch, Seq_Len, n_vars]
        x = x.permute(0, 2, 1)  # [Batch, n_vars, Seq_Len]
        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len), mode='replicate')

        b, n_vars, _ = x.shape
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B, n_vars, n_patches, patch_len]
        x = self.patch_projector(x)  # [B, n_vars, n_patches, d_model]

        var_ids = torch.arange(n_vars, device=x.device)  # [n_vars]
        var_emb = self.variable_embedding(var_ids)  # [n_vars, d_model]
        var_emb = var_emb.unsqueeze(1)  # [n_vars, 1, d_model]
        x = x + var_emb  # [B, n_vars, n_patches, d_model]

        x = x.reshape(b * n_vars, self.n_patches, -1)
        x = x + self.position_embedding(x)
        x = x.reshape(b, n_vars * self.n_patches, -1)
        return self.dropout(x)

class EndogenousEmbedding(nn.Module):
    """内生变量单序列 Embedding"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.layer = nn.Sequential(nn.Linear(1, dim))

    def forward(self, x):
        # 此时假设 x 的输入维度是: [batch_size, seq_len] 或者是 [batch_size, seq_len, 1]
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # 确保形状是 [batch_size, seq_len, 1]
            
        # 输出维度: [batch_size, seq_len, dim]
        return self.layer(x)

class SimpleHead(nn.Module):
    """轻量级预测头"""
    def __init__(self, d_model, pred_len, dropout=0.1):
        super().__init__()
        self.linear = nn.Linear(d_model, pred_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [Batch, 1, d_model] (融合后的最终状态)
        x = x.squeeze(1)          # [Batch, d_model]
        x = self.dropout(x)
        x = self.linear(x)        # [Batch, pred_len]
        return x.unsqueeze(-1)

class CrossScaleDegradationAttention(nn.Module):
    """
    Cross-Scale Degradation Attention，CSDA
    跨尺度退化注意力模块

    输入:
        x: [B, L, D]
    输出:
        out: [B, L, D]

    设计思想:
        1) 原尺度分支保留局部容量波动；
        2) 中/长尺度分支通过时间池化捕获阶段性退化与长期衰减趋势；
        3) 共享门控网络生成尺度-通道权重，对不同尺度特征进行自适应重标定；
        4) 融合后采用残差连接，避免破坏原始内生退化表示。
    """
    def __init__(self, d_model, scales=(1, 2, 4), reduction=4, dropout=0.1):
        super().__init__()
        self.scales = tuple(scales)
        self.last_scale_usage = None
        hidden_dim = max(1, d_model // reduction)


        # 根据多尺度上下文生成 K × D 的尺度-通道权重
        self.scale_channel_gate = nn.Sequential(
            nn.Linear(d_model, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim, len(self.scales) * d_model, bias=False),
            nn.Sigmoid()
        )

        # 将多尺度重标定后的特征融合回 d_model 维度
        self.fusion = nn.Sequential(
            nn.Linear(len(self.scales) * d_model, d_model),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model)
        )

    def forward(self, x):
        # x: [B, L, D]
        B, L, D = x.shape
        multi_scale_features = []

        for scale in self.scales:
            if scale <= 1 or L <= 1:
                xs = x
            else:
                # [B, L, D] -> [B, D, L]
                xs = x.transpose(1, 2)

                # 当序列长度小于尺度时，自动缩小池化核，避免报错
                kernel_size = min(int(scale), L)
                xs = F.avg_pool1d(
                    xs,
                    kernel_size=kernel_size,
                    stride=kernel_size,
                    ceil_mode=True
                )

                # 上采样回原始时间长度，保证后续可以与原尺度对齐
                xs = F.interpolate(
                    xs,
                    size=L,
                    mode="linear",
                    align_corners=False
                )

                # [B, D, L] -> [B, L, D]
                xs = xs.transpose(1, 2)

            multi_scale_features.append(xs)

        # 每个尺度沿时间维做全局汇聚，获得尺度上下文: K × [B, D]
        scale_contexts = [feat.mean(dim=1) for feat in multi_scale_features]

        # 按 CS-SE 思想，将多个尺度上下文汇总后生成尺度-通道权重
        context = torch.stack(scale_contexts, dim=1).sum(dim=1)  # [B, D]
        weights = self.scale_channel_gate(context).view(B, len(self.scales), D)
        scale_usage = weights.mean(dim=(0, 2))
        self.last_scale_usage = scale_usage / scale_usage.sum().clamp_min(1e-8)

        recalibrated_features = []
        for i, feat in enumerate(multi_scale_features):
            recalibrated_features.append(feat * weights[:, i:i + 1, :])

        out = torch.cat(recalibrated_features, dim=-1)  # [B, L, K*D]
        out = self.fusion(out)                          # [B, L, D]

        return x + out

class EncoderLayer(nn.Module):
    """
    Encoder Layer
    """
    def __init__(self, d_model, d_ff=None, dropout=0.1, activation="relu", expand=2, d_conv=4, use_attention=False, n_heads=8):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        
        self.use_attention = use_attention
        self.mamba = None if use_attention else MambaBlock(
            d_inner=d_model * expand, dt_rank=math.ceil(d_model / 16),
            d_model=d_model, d_ff=d_ff, d_conv=d_conv)
        self.self_attention = (nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True)
            if use_attention else None)
        self.position_embedding = PositionalEmbedding(d_model) if use_attention else None

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # FFN 部分（标准 Linear 实现）
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        # x: [B, Seq_Len, D]
        
        if self.use_attention:
            positioned = x + self.position_embedding(x)
            x_mamba = self.self_attention(positioned, positioned, positioned, need_weights=False)[0]
        else:
            x_mamba = self.mamba(x)
        
        # 融合
        x = self.norm1(x + self.dropout(x_mamba))
        if self.fc1 is None:
            return self.norm2(x)
        
        # 2. Feed Forward Network（标准 FFN）
        y = x
        y = self.dropout(self.activation(self.fc1(y)))
        y = self.dropout(self.fc2(y))

        return self.norm2(x + y)

class Encoder(nn.Module):
    def __init__(self, layers, norm_layer=None):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        if self.norm is not None:
            x = self.norm(x)
        return x

class ExogenousEnhancement(nn.Module):
    """Query exogenous patches without normalizing or replacing the capacity state."""
    def __init__(self, d_model, pred_len, n_heads=8, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.head = SimpleHead(d_model, pred_len, dropout)
        nn.init.zeros_(self.head.linear.weight)
        nn.init.zeros_(self.head.linear.bias)

    def forward(self, capacity_state, exogenous_tokens):
        correction, _ = self.cross_attn(capacity_state, exogenous_tokens, exogenous_tokens,
                                        need_weights=False)
        return self.head(correction)


# model/CSEMamba.py
import torch
from torch import nn

class CSEMamba(nn.Module):
    """Input [batch, seq_len, exogenous+capacity], output [batch, pred_len].

    Capacity column is SOH (Ah/rated), exogenous columns use train-only scaling.
    Mamba+FFN is one encoder; encoder norms removed, CSDA fusion norm retained.
    """
    def __init__(self, config, n_exogenous, capacity_center=0., capacity_scale=1.):
        super().__init__()
        self.config=dict(config);self.capacity_frozen=False
        self.exogenous_enabled=False
        self.register_buffer('capacity_center',torch.tensor(float(capacity_center)))
        self.register_buffer('capacity_scale',torch.tensor(float(capacity_scale)))
        if capacity_scale<=0:raise ValueError('capacity_scale must be positive')
        dim=config['d_model'];drop=config['dropout']
        self.en_embedding=EndogenousEmbedding(dim)
        self.endo_attention=CrossScaleDegradationAttention(dim, scales=config['scales'], dropout=drop)
        layers=[]
        for _ in range(config['e_layers']):
            layer=EncoderLayer(dim,config['d_ff'],dropout=drop,activation='gelu')
            layer.norm1=nn.Identity();layer.norm2=nn.Identity();layers.append(layer)
        self.encoder=Encoder(layers,norm_layer=None)
        self.head=SimpleHead(dim,config['pred_len'],drop)
        self.ex_embedding=ExogenousPatchEmbedding(config['seq_len'],config['patch_len'],dim,n_exogenous,drop)
        self.exogenous_enhancement=ExogenousEnhancement(dim,config['pred_len'],config['n_heads'],drop)

    def capacity_modules(self):
        return tuple(m for m in (self.en_embedding,self.endo_attention,self.encoder,self.head) if m is not None)

    def set_stage(self, stage):
        if stage not in ('capacity','exogenous'):raise ValueError(stage)
        self.capacity_frozen=stage=='exogenous';self.exogenous_enabled=self.capacity_frozen
        for module in self.capacity_modules():module.requires_grad_(not self.capacity_frozen)
        for module in (self.ex_embedding,self.exogenous_enhancement):
            if module is not None:module.requires_grad_(self.capacity_frozen)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.capacity_frozen:
            for module in self.capacity_modules():module.eval()
        return self

    def forward(self, x, return_components=False):
        if x.ndim!=3 or x.shape[1]!=self.config['seq_len']:
            raise ValueError('Expected [batch, configured seq_len, features]')
        capacity=(x[:,:,-1:]-self.capacity_center)/self.capacity_scale
        state=self.en_embedding(capacity)
        state=self.endo_attention(state)
        encoded=self.encoder(state)
        raw_state=encoded[:,-1:,:]
        state=raw_state
        capacity_output=self.head(state).squeeze(-1)
        enhancement_output=torch.zeros_like(capacity_output)
        if self.exogenous_enabled:
            ex=x[:,:,:-1];mean=ex.mean(1,keepdim=True).detach()
            std=torch.sqrt(ex.var(1,keepdim=True,unbiased=False)+1e-5)
            tokens=self.ex_embedding((ex-mean)/std)
            query=state
            enhancement_output=self.exogenous_enhancement(query,tokens).squeeze(-1)
        # Match the original wrapper's order of arithmetic: sum in standardized
        # coordinates, then invert once, avoiding extra float32 rounding.
        prediction=(capacity_output+enhancement_output)*self.capacity_scale+self.capacity_center
        baseline=capacity_output*self.capacity_scale+self.capacity_center
        enhancement=prediction-baseline
        return (prediction,baseline,enhancement) if return_components else prediction

    def scale_penalty(self):
        usage=self.endo_attention.last_scale_usage
        if usage is None:return self.capacity_center.new_zeros(())
        usage=usage.clamp_min(1e-8);usage=usage/usage.sum().clamp_min(1e-8)
        return ((usage-1/usage.numel())**2).mean()
