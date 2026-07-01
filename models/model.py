import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

NORM_EPS = 1e-8


class GCNConv(nn.Module):
    """Standard GCN layer with symmetric adjacency normalization."""

    def __init__(self, in_ft, out_ft, bias=True, add_self_loop=True):
        super().__init__()
        self.weight = Parameter(torch.empty(in_ft, out_ft))
        if bias:
            self.bias = Parameter(torch.empty(out_ft))
        else:
            self.register_parameter("bias", None)
        self.add_self_loop = add_self_loop
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    @staticmethod
    def normalize_adjacency(A: torch.Tensor, add_self_loop: bool = True) -> torch.Tensor:
        if add_self_loop:
            A = A + torch.eye(A.size(0), device=A.device, dtype=A.dtype)
        deg = A.sum(dim=1)
        deg_inv_sqrt = torch.pow(deg.clamp(min=1e-6), -0.5)
        return deg_inv_sqrt.unsqueeze(1) * A * deg_inv_sqrt.unsqueeze(0)

    def forward(self, x: torch.Tensor, G: torch.Tensor):
        G_norm = self.normalize_adjacency(G, add_self_loop=self.add_self_loop)
        out = G_norm.matmul(x.matmul(self.weight))
        if self.bias is not None:
            out = out + self.bias
        return out


class GraphEncoder(nn.Module):
    """Single-view GCN encoder."""

    def __init__(self, in_dim, hidden_dims, out_dim, dropout=0.5):
        super().__init__()
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        self.layers = nn.ModuleList(
            [GCNConv(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self.dropout = float(dropout)
        self.encoder_type = "gcn"

    def forward(self, x, G):
        z = x
        for i, layer in enumerate(self.layers):
            z_next = layer(z, G)
            if i != len(self.layers) - 1:
                z_next = F.relu(z_next)
                z_next = F.dropout(z_next, p=self.dropout, training=self.training)
                z = z_next + z if z_next.shape == z.shape else z_next
            else:
                z = z_next
        return F.normalize(z, dim=1, eps=NORM_EPS)


class MaskMeanFusion(nn.Module):
    """Masked weighted mean fusion."""

    def __init__(self, alpha_power=1.0):
        super().__init__()
        self.alpha_power = float(alpha_power)

    def forward(self, h_list, alpha):
        z_sum = 0.0
        denom = 0.0
        for v, h in enumerate(h_list):
            a = alpha[:, v].unsqueeze(1).float().clamp(min=0.0)
            if self.alpha_power != 1.0:
                a = a.pow(self.alpha_power)
            z_sum = z_sum + h * a
            denom = denom + a
        z_fused = z_sum / denom.clamp(min=1e-6)
        return F.normalize(z_fused, dim=1, eps=NORM_EPS)


class IMVHGNN(nn.Module):
    """RGT-IMVC mainline model.

    The model only keeps modules required by the final objective:
      - per-view GCN encoders,
      - masked fusion,
      - reliability estimation,
      - shared projector for transfer loss,
      - prototype centers for lightweight DEC-style clustering.
    """

    def __init__(self, config):
        super().__init__()
        self.latent_dim = int(config["latent_dim"])
        self.in_dims = list(config["in_dims"])
        self.num_views = len(self.in_dims)
        self.n_clusters = int(config.get("n_clusters", 10))
        hidden_dims = config.get("encoder_hidden_dims", [256])
        self.encoder_type = "gcn"
        self.reliability_alpha_weight = float(config.get("reliability_alpha_weight", 0.30))
        fusion_alpha_power = float(config.get("fusion_alpha_power", 1.0))
        self.use_reliability_in_fusion = bool(config.get("use_reliability_in_fusion", False))

        self.encoders = nn.ModuleList(
            [
                GraphEncoder(
                    in_dim=self.in_dims[v],
                    hidden_dims=hidden_dims,
                    out_dim=self.latent_dim,
                    dropout=float(config.get("dropout", 0.5)),
                )
                for v in range(self.num_views)
            ]
        )
        self.shared_projector = nn.Linear(self.latent_dim, self.latent_dim)
        self.cluster_centers = Parameter(torch.empty(self.n_clusters, self.latent_dim))
        self.fusion = MaskMeanFusion(alpha_power=fusion_alpha_power)
        nn.init.xavier_uniform_(self.cluster_centers.data)

    def estimate_reliability(self, h_list, z_seed, mask, alpha):
        sim_scores = torch.stack(
            [
                (1.0 + F.cosine_similarity(h, z_seed, dim=1, eps=NORM_EPS)) / 2.0
                for h in h_list
            ],
            dim=1,
        )
        alpha_weight = self.reliability_alpha_weight
        valid = mask.float()
        reliability_scores = (
            (1.0 - alpha_weight) * sim_scores + alpha_weight * alpha.float().clamp(0.0, 1.0)
        ) * valid
        return reliability_scores.clamp(0.0, 1.0)

    def soft_assign(self, z: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        dist = torch.sum((z.unsqueeze(1) - self.cluster_centers.unsqueeze(0)).pow(2), dim=2)
        q = 1.0 / (1.0 + dist / alpha)
        q = q.pow((alpha + 1.0) / 2.0)
        return q / q.sum(dim=1, keepdim=True).clamp(min=1e-8)

    def forward(self, X_list, G_list, mask, alpha=None, compute_reliability=False):
        if alpha is None:
            alpha = mask.float()
        else:
            alpha = alpha.float()

        h_list = [self.encoders[v](X_list[v], G_list[v]) for v in range(self.num_views)]
        z_seed = self.fusion(h_list, alpha)
        reliability_scores = self.estimate_reliability(h_list, z_seed, mask, alpha)

        if self.use_reliability_in_fusion:
            alpha_refined = alpha * (0.5 + 0.5 * reliability_scores)
        else:
            alpha_refined = alpha

        z_fused = self.fusion(h_list, alpha_refined)
        zf_proj = F.normalize(self.shared_projector(z_fused), dim=1, eps=NORM_EPS)
        q = self.soft_assign(z_fused)

        return {
            "h_list": h_list,
            "z_fused": z_fused,
            "zf_proj": zf_proj,
            "reliability_scores": reliability_scores,
            "alpha_refined": alpha_refined,
            "q": q,
        }

    @torch.no_grad()
    def encode(self, X_list, G_list, mask, alpha=None):
        return self.forward(X_list, G_list, mask, alpha=alpha)["z_fused"]
