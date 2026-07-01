import torch
import torch.nn.functional as F

EPS = 1e-12
NORM_EPS = 1e-8


def row_normalize_torch(A: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Row-normalize a dense adjacency/affinity matrix."""
    s = A.sum(dim=1, keepdim=True)
    s = torch.where(s <= eps, torch.ones_like(s), s)
    return A / s


def representation_consistency_loss(h_list, z_fused, obs_mask, reliability=None):
    """View-fusion semantic alignment loss.

    Align each observed view representation with the fused representation.
    """
    z = F.normalize(z_fused, dim=1, eps=NORM_EPS)
    loss = z.new_tensor(0.0)
    count = 0

    for v, h in enumerate(h_list):
        valid = obs_mask[:, v] > 0
        if valid.sum() == 0:
            continue
        hv = F.normalize(h[valid], dim=1, eps=NORM_EPS)
        zv = z[valid]
        dist = 1.0 - F.cosine_similarity(hv, zv, dim=1)
        if reliability is not None:
            w = reliability[:, v][valid].float().clamp(min=0.0)
            if w.sum() <= EPS:
                loss = loss + dist.mean()
            else:
                w = w / w.sum().clamp(min=EPS)
                loss = loss + torch.sum(dist * w)
        else:
            loss = loss + dist.mean()
        count += 1

    if count == 0:
        return z.new_tensor(0.0)
    return loss / count


def target_distribution(q: torch.Tensor) -> torch.Tensor:
    """DEC target distribution."""
    weight = (q * q) / q.sum(dim=0, keepdim=True).clamp(min=EPS)
    return weight / weight.sum(dim=1, keepdim=True).clamp(min=EPS)


def clustering_kl_loss(q: torch.Tensor, sample_weight: torch.Tensor = None) -> torch.Tensor:
    """Lightweight prototype clustering loss: KL(P || Q)."""
    p = target_distribution(q.detach())
    per_sample = F.kl_div(torch.log(q.clamp(min=EPS)), p, reduction="none").sum(dim=1)
    if sample_weight is None:
        return per_sample.mean()
    w = sample_weight.float().clamp(min=0.0)
    if w.sum() <= EPS:
        return per_sample.mean()
    w = w / w.sum().clamp(min=EPS)
    return torch.sum(per_sample * w)


def reliability_weighted_transfer_loss(
    z_query,
    h_target_list,
    G_teacher_list,
    obs_mask,
    pseudo_mask,
    reliability,
    view_weight=None,
    sample_quality=None,
    sample_threshold=0.30,
    gate_mode="soft",
    temperature=0.5,
):
    """Reliability-gated transfer consistency loss.

    Under pseudo-missing views, the model predicts neighbor distributions and
    matches the selected teacher graph. The loss is active only for reliable
    sample-view pairs.
    """
    num_views = len(G_teacher_list)
    loss = z_query.new_tensor(0.0)
    total_view_weight = z_query.new_tensor(0.0)

    for v in range(num_views):
        hidden_idx = (obs_mask[:, v] > 0) & (pseudo_mask[:, v] == 0)
        cand_idx = obs_mask[:, v] > 0
        if hidden_idx.sum() == 0 or cand_idx.sum() <= 1:
            continue

        qv = F.normalize(z_query[hidden_idx], dim=1, eps=NORM_EPS)
        kv = F.normalize(h_target_list[v][cand_idx].detach(), dim=1, eps=NORM_EPS)
        pred_logits = torch.matmul(qv, kv.t()) / max(float(temperature), 1e-6)
        pred_logprob = F.log_softmax(pred_logits, dim=1)

        true_A = G_teacher_list[v][hidden_idx][:, cand_idx]
        true_A = row_normalize_torch(true_A)

        weight_v = reliability[:, v][hidden_idx].float().clamp(min=0.0, max=1.0)
        if sample_quality is not None:
            quality_v = sample_quality[:, v][hidden_idx].float().clamp(min=0.0, max=1.0)
            joint_conf = torch.sqrt(weight_v * quality_v + EPS)
        else:
            joint_conf = weight_v

        if gate_mode == "none":
            gate = torch.ones_like(joint_conf)
        elif gate_mode == "hard":
            gate = (joint_conf >= sample_threshold).float()
        elif gate_mode == "soft":
            gate = torch.clamp(
                (joint_conf - sample_threshold) / max(1e-6, 1.0 - sample_threshold),
                min=0.0,
                max=1.0,
            )
        else:
            raise ValueError(f"Unknown gate_mode: {gate_mode}")

        effective_weight = joint_conf * gate
        if effective_weight.sum() <= EPS:
            continue
        effective_weight = effective_weight / effective_weight.sum().clamp(min=EPS)
        sample_loss = F.kl_div(pred_logprob, true_A, reduction="none").sum(dim=1)
        view_loss = torch.sum(sample_loss * effective_weight)

        if view_weight is None:
            vw = view_loss.new_tensor(1.0)
        else:
            vw = torch.as_tensor(view_weight[v], device=view_loss.device, dtype=view_loss.dtype).clamp(min=0.0)
        if vw.item() <= 0:
            continue

        loss = loss + vw * view_loss
        total_view_weight = total_view_weight + vw

    if total_view_weight.item() <= 0:
        return z_query.new_tensor(0.0)
    return loss / total_view_weight.clamp(min=EPS)
