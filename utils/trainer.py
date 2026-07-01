import copy
import random
from contextlib import nullcontext
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from models.model import IMVHGNN
from utils.datasets import apply_missing_to_features, load_dataset, summarize_dataset
from utils.graph_utils import (
    build_pseudo_transfer_diagnostic_for_view,
    build_view_hypergraph_missing_aware,
    evaluate_transfer_hitrate_with_observed_graph,
    row_normalize,
)
from utils.loss import (
    clustering_kl_loss,
    reliability_weighted_transfer_loss,
    representation_consistency_loss,
    target_distribution,
)

EPS = 1e-12


# =============================================================================
# Basic utilities
# =============================================================================

def amp_enabled(config: Dict, device: torch.device) -> bool:
    return bool(config.get("training", {}).get("use_amp", True)) and device.type == "cuda"


def autocast_context(config: Dict, device: torch.device):
    if amp_enabled(config, device):
        return torch.cuda.amp.autocast()
    return nullcontext()


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cluster_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    d = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((d, d), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    return float(w[row_ind, col_ind].sum() / y_pred.size)


def compute_selection_score(eval_stats: Dict, metric: str) -> float:
    metric = str(metric).lower()
    if metric in eval_stats:
        return float(eval_stats[metric])
    if metric == "joint":
        return float(0.40 * eval_stats["acc"] + 0.40 * eval_stats["nmi"] + 0.20 * eval_stats["ari"])
    raise ValueError(f"Unknown select_metric: {metric}")


def resolve_graph_mode(train_cfg: Dict) -> str:
    mode = str(train_cfg.get("graph_mode", "") or "").strip().lower()
    if mode in {"base", "graph", "residual_transfer"}:
        return mode
    if bool(train_cfg.get("use_rel_graph", True)) and bool(train_cfg.get("use_rel_transfer", True)):
        return "residual_transfer"
    if bool(train_cfg.get("use_rel_graph", True)):
        return "graph"
    return "base"


def set_missing_rate(config: Dict, rate: float) -> Dict:
    cfg = copy.deepcopy(config)
    data_cfg = cfg.setdefault("data", {})
    miss_cfg = data_cfg.setdefault("missing", {"enabled": True, "protocol": "sample_level_uniform"})
    miss_cfg["enabled"] = True
    miss_cfg["rate"] = float(rate)
    miss_ratios = data_cfg.get("miss_ratios", None)
    if isinstance(miss_ratios, list) and len(miss_ratios) > 0:
        data_cfg["miss_ratios"] = [float(rate) for _ in miss_ratios]
    return cfg


# =============================================================================
# Graph selection and teacher graph utilities
# =============================================================================

def select_graph_pack_by_mode(graph_pack: Dict, graph_mode: str) -> Dict:
    mode = resolve_graph_mode({"graph_mode": graph_mode})
    zero_prior = np.zeros_like(graph_pack["A_trans"], dtype=np.float32)

    if mode == "base":
        return {
            "graph_mode": mode,
            "G": np.asarray(graph_pack["G_base"], dtype=np.float32),
            "graph_conf": np.asarray(graph_pack["graph_conf_base"], dtype=np.float32),
            "A_edge_prior": zero_prior,
            "A_edge_rel": np.zeros_like(zero_prior, dtype=np.float32),
            "enable_transfer_loss": False,
        }

    if mode == "graph":
        return {
            "graph_mode": mode,
            "G": np.asarray(graph_pack["G_graph"], dtype=np.float32),
            "graph_conf": np.asarray(graph_pack["graph_conf_graph"], dtype=np.float32),
            "A_edge_prior": zero_prior,
            "A_edge_rel": np.zeros_like(zero_prior, dtype=np.float32),
            "enable_transfer_loss": False,
        }

    if mode == "residual_transfer":
        return {
            "graph_mode": mode,
            "G": np.asarray(graph_pack["G_residual_transfer"], dtype=np.float32),
            "graph_conf": np.asarray(graph_pack["graph_conf_residual"], dtype=np.float32),
            "A_edge_prior": np.asarray(graph_pack["A_edge_prior_residual"], dtype=np.float32),
            "A_edge_rel": np.asarray(graph_pack["A_edge_rel_residual"], dtype=np.float32),
            "enable_transfer_loss": True,
        }

    raise ValueError(f"Unknown graph mode: {graph_mode}")


def row_quality_against_reference(A_ref: np.ndarray, G_cand: np.ndarray, mask: np.ndarray, eps: float = EPS) -> np.ndarray:
    A_ref = np.asarray(A_ref, dtype=np.float32)
    G_cand = np.asarray(G_cand, dtype=np.float32)
    mask = np.asarray(mask).reshape(-1)
    quality = np.zeros((A_ref.shape[0],), dtype=np.float32)
    eval_idx = np.where(mask > 0)[0]
    for i in eval_idx:
        pred = A_ref[i].copy()
        true = G_cand[i].copy()
        if pred.sum() <= eps or true.sum() <= eps:
            continue
        pred = pred / (pred.sum() + eps)
        true = true / (true.sum() + eps)
        l1 = np.abs(pred - true).sum() * 0.5
        quality[i] = float(np.clip(1.0 - l1, 0.0, 1.0))
    return quality.astype(np.float32)


def select_transfer_teacher(
    diag_A: np.ndarray,
    mask_v: np.ndarray,
    G_obs: np.ndarray,
    G_graph: np.ndarray,
    teacher_mode: str,
    graph_mix: float,
    auto_blends,
    auto_margin: float,
):
    """Select the teacher graph for transfer loss.

    Default mode is obs, which matches the current experiments.
    """
    teacher_mode = str(teacher_mode).lower()
    graph_mix = float(np.clip(graph_mix, 0.0, 1.0))
    auto_margin = float(max(0.0, auto_margin))

    candidates = [("obs", np.asarray(G_obs, dtype=np.float32)), ("graph", np.asarray(G_graph, dtype=np.float32))]
    if graph_mix > 0.0:
        candidates.append((f"blend_{graph_mix:.2f}", row_normalize((1.0 - graph_mix) * G_obs + graph_mix * G_graph)))
    for mix in auto_blends or []:
        mix = float(np.clip(mix, 0.0, 1.0))
        if mix <= 0:
            continue
        name = f"blend_{mix:.2f}"
        if name not in [n for n, _ in candidates]:
            candidates.append((name, row_normalize((1.0 - mix) * G_obs + mix * G_graph)))

    quality_list = [row_quality_against_reference(diag_A, cand_G, mask_v) for _, cand_G in candidates]
    valid = np.asarray(mask_v).reshape(-1) > 0
    means = [float(q[valid].mean()) if np.any(valid) else 0.0 for q in quality_list]

    if teacher_mode == "obs":
        idx = 0
    elif teacher_mode == "graph":
        idx = 1
    elif teacher_mode == "blend":
        target_name = f"blend_{graph_mix:.2f}"
        idx = next((i for i, (name, _) in enumerate(candidates) if name == target_name), 0)
    elif teacher_mode == "auto_view":
        idx = 0
        best = means[0]
        for i in range(1, len(candidates)):
            if means[i] > best + auto_margin:
                idx = i
                best = means[i]
    else:
        idx = 0

    return candidates[idx][1], candidates[idx][0], quality_list[idx], [n for n, _ in candidates], means


def compute_transfer_view_weight(view_quality_mean: torch.Tensor, power: float = 2.0, floor: float = 0.55) -> torch.Tensor:
    q = view_quality_mean.float().clamp(min=0.0)
    q = q / q.max().clamp(min=EPS)
    q = q.pow(max(1.0, float(power)))
    return torch.clamp(q, min=float(floor), max=1.0)


def compute_soft_transfer_alpha(train_cfg: Dict, transfer_quality_global: float) -> float:
    gate = float(train_cfg.get("transfer_quality_gate_min", 0.0))
    tau = float(train_cfg.get("aux_quality_soft_gate_tau", 0.02))
    min_alpha = float(train_cfg.get("transfer_alpha_floor", 0.0))
    max_alpha = float(train_cfg.get("transfer_alpha_ceiling", 1.0))
    if tau <= 1e-8:
        alpha = 1.0 if transfer_quality_global >= gate else 0.0
    else:
        alpha = 1.0 / (1.0 + np.exp(-(transfer_quality_global - gate) / max(tau, 1e-8)))
    return float(max(min_alpha, min(max_alpha, alpha)))


# =============================================================================
# Data preparation
# =============================================================================

def prepare_training_data(config: Dict) -> Dict:
    train_cfg = config.get("training", {})
    data_cfg = config.get("data", {})
    graph_mode = resolve_graph_mode(train_cfg)
    debug = bool(config.get("debug", False))

    X_list, mask, y = load_dataset(
        name=config["dataset_name"],
        data_path=data_cfg["data_path"],
        seed=config.get("seed", 42),
        missing_cfg=data_cfg.get("missing", {"enabled": False}),
    )
    summarize_dataset(X_list, mask, y)
    X_list = apply_missing_to_features(X_list, mask)

    knn_k = data_cfg.get("knn_k", 10)
    if isinstance(knn_k, int):
        knn_scales = [knn_k]
        diag_topk = knn_k
    else:
        knn_scales = list(knn_k)
        if len(knn_scales) == 0:
            raise ValueError("knn_k must be int or non-empty list/tuple")
        diag_topk = int(max(knn_scales))

    transfer_k = int(data_cfg.get("transfer_k", 8))
    tau = float(data_cfg.get("tau", 1.0))
    gamma = float(data_cfg.get("gamma", 0.5))
    rel_weights = data_cfg.get("rel_weights", None)

    G_obs_list, G_teacher_list, G_list = [], [], []
    A_edge_rel_list, A_edge_prior_list = [], []
    graph_conf_base_list, graph_conf_graph_list, graph_conf_selected_list = [], [], []
    transfer_conf_full_list, transfer_quality_teacher_list, transfer_hitrate_teacher_list = [], [], []
    teacher_name_list, teacher_quality_candidate_means = [], []
    history_states = [None for _ in range(len(X_list))]

    for v in range(len(X_list)):
        graph_pack = build_view_hypergraph_missing_aware(
            X_list=X_list,
            mask=mask,
            target_view=v,
            K_neigs=knn_scales,
            K_neigs_graph=train_cfg.get("graph_knn_k", [10, 20, 30]),
            is_probH=True,
            m_prob=1,
            transfer_k=transfer_k,
            topk_target=diag_topk,
            tau=tau,
            gamma=gamma,
            rel_weights=rel_weights,
            use_rel_graph_mix=bool(train_cfg.get("use_rel_graph_mix", True)),
            use_rel_fusion_alpha=bool(train_cfg.get("use_rel_fusion_alpha", True)),
            graph_scale=float(train_cfg.get("graph_scale", 0.20)),
            graph_topk=int(train_cfg.get("graph_topk", 10)),
            graph_use_conf_alpha=bool(train_cfg.get("graph_use_conf_alpha", False)),
            residual_topk=int(train_cfg.get("residual_topk", 8)),
            residual_scale=float(train_cfg.get("residual_scale", 0.25)),
            rgt_ablation_mode=str(train_cfg.get("rgt_ablation_mode", "full_rgt")),
            residual_min_conf=float(train_cfg.get("residual_min_conf", 0.20)),
            residual_use_only_missing=bool(train_cfg.get("residual_use_only_missing", True)),
            residual_margin_base=float(train_cfg.get("residual_margin_base", 0.02)),
            residual_margin_adaptive=bool(train_cfg.get("residual_margin_adaptive", True)),
            residual_graph_conf_floor=float(train_cfg.get("residual_graph_conf_floor", 0.0)),
            residual_fusion_conf_floor=float(train_cfg.get("residual_fusion_conf_floor", 0.0)),
            residual_use_reliability_in_fusion=bool(train_cfg.get("residual_use_reliability_in_fusion", True)),
            residual_margin_strength=float(train_cfg.get("residual_margin_strength", 1.0)),
            proto_consistency_weight=float(train_cfg.get("proto_consistency_weight", 0.20)),
            edge_mutual_topk=int(train_cfg.get("edge_mutual_topk", 10)),
            edge_shared_nn_topk=int(train_cfg.get("edge_shared_nn_topk", 10)),
            edge_shared_nn_min=int(train_cfg.get("edge_shared_nn_min", 2)),
            edge_conf_combination=train_cfg.get("edge_conf_combination", "product"),
            history_state=history_states[v],
        )
        history_states[v] = graph_pack.get("history_state", None)
        selected = select_graph_pack_by_mode(graph_pack, graph_mode)

        G_obs = np.nan_to_num(np.asarray(graph_pack["G_obs"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        G_graph = np.nan_to_num(np.asarray(graph_pack["G_graph"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        Gv = np.nan_to_num(np.asarray(selected["G"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        diag_pack = build_pseudo_transfer_diagnostic_for_view(
            X_list=X_list,
            mask=mask,
            target_view=v,
            transfer_k=transfer_k,
            topk_target=diag_topk,
            tau=tau,
            rel_weights=rel_weights,
            proto_consistency_weight=float(train_cfg.get("proto_consistency_weight", 0.20)),
            edge_mutual_topk=int(train_cfg.get("edge_mutual_topk", 10)),
            edge_shared_nn_topk=int(train_cfg.get("edge_shared_nn_topk", 10)),
            edge_shared_nn_min=int(train_cfg.get("edge_shared_nn_min", 2)),
            edge_conf_combination=train_cfg.get("edge_conf_combination", "product"),
        )

        G_teacher, teacher_name, teacher_quality, candidate_names, candidate_means = select_transfer_teacher(
            diag_A=diag_pack["A_trans_diag"],
            mask_v=mask[:, v],
            G_obs=G_obs,
            G_graph=G_graph,
            teacher_mode=str(train_cfg.get("transfer_teacher_mode", "obs")),
            graph_mix=float(train_cfg.get("transfer_teacher_graph_mix", 0.20)),
            auto_blends=train_cfg.get("transfer_teacher_auto_blends", []),
            auto_margin=float(train_cfg.get("transfer_teacher_auto_margin", 0.01)),
        )
        transfer_hitrate = evaluate_transfer_hitrate_with_observed_graph(
            diag_pack["A_trans_diag"], G_teacher, mask[:, v], topk=diag_topk
        )

        G_obs_list.append(torch.tensor(G_obs, dtype=torch.float32))
        G_teacher_list.append(torch.tensor(G_teacher, dtype=torch.float32))
        G_list.append(torch.tensor(Gv, dtype=torch.float32))
        A_edge_prior_list.append(torch.tensor(np.asarray(selected["A_edge_prior"], dtype=np.float32), dtype=torch.float32))
        A_edge_rel_list.append(torch.tensor(np.asarray(selected["A_edge_rel"], dtype=np.float32), dtype=torch.float32))

        graph_conf_base_list.append(np.asarray(graph_pack["graph_conf_base"], dtype=np.float32))
        graph_conf_graph_list.append(np.asarray(graph_pack["graph_conf_graph"], dtype=np.float32))
        graph_conf_selected_list.append(np.asarray(selected["graph_conf"], dtype=np.float32))
        transfer_conf_full_list.append(np.asarray(graph_pack["transfer_conf_full"], dtype=np.float32))
        transfer_quality_teacher_list.append(teacher_quality.astype(np.float32))
        transfer_hitrate_teacher_list.append(transfer_hitrate.astype(np.float32))
        teacher_name_list.append(teacher_name)
        teacher_quality_candidate_means.append((candidate_names, candidate_means))

    mask_np = np.asarray(mask, dtype=np.float32)
    transfer_conf_full_np = np.stack(transfer_conf_full_list, axis=1).astype(np.float32)
    transfer_quality_teacher_np = np.stack(transfer_quality_teacher_list, axis=1).astype(np.float32)
    transfer_hitrate_teacher_np = np.stack(transfer_hitrate_teacher_list, axis=1).astype(np.float32)
    graph_conf_selected_np = np.stack(graph_conf_selected_list, axis=1).astype(np.float32)

    transfer_view_quality_mean = []
    for v in range(mask_np.shape[1]):
        valid = mask_np[:, v] > 0
        transfer_view_quality_mean.append(float(transfer_quality_teacher_np[:, v][valid].mean()) if np.any(valid) else 0.0)
    transfer_view_quality_mean = np.asarray(transfer_view_quality_mean, dtype=np.float32)

    data = {
        "X": [torch.tensor(Xv, dtype=torch.float32) for Xv in X_list],
        "G": G_list,
        "G_obs": G_obs_list,
        "G_teacher": G_teacher_list,
        "A_edge_prior": A_edge_prior_list,
        "A_edge_rel": A_edge_rel_list,
        "graph_conf_base": torch.tensor(np.stack(graph_conf_base_list, axis=1).astype(np.float32)),
        "graph_conf_graph": torch.tensor(np.stack(graph_conf_graph_list, axis=1).astype(np.float32)),
        "graph_conf": torch.tensor(graph_conf_selected_np, dtype=torch.float32),
        "transfer_conf_full": torch.tensor(transfer_conf_full_np, dtype=torch.float32),
        "transfer_conf_used": torch.tensor(transfer_conf_full_np.copy(), dtype=torch.float32),
        "transfer_quality_teacher": torch.tensor(transfer_quality_teacher_np, dtype=torch.float32),
        "transfer_hitrate_teacher": torch.tensor(transfer_hitrate_teacher_np, dtype=torch.float32),
        "transfer_view_quality_mean": torch.tensor(transfer_view_quality_mean, dtype=torch.float32),
        "mask": torch.tensor(mask, dtype=torch.float32),
        "Y": torch.tensor(y, dtype=torch.long),
        "history_states": history_states,
        "graph_mode": graph_mode,
        "enable_transfer_loss": bool(graph_mode == "residual_transfer"),
        "teacher_name_list": teacher_name_list,
        "teacher_quality_candidate_means": teacher_quality_candidate_means,
    }

    print(
        f"[GraphMode] mode={graph_mode} | "
        f"rgt_ablation={train_cfg.get('rgt_ablation_mode', 'full_rgt')} | "
        f"residual_graph={'on' if graph_mode == 'residual_transfer' else 'off'} | "
        f"graph_rel_gate=off_for_full_rgt"
    )
    if debug:
        for v, teacher_name in enumerate(teacher_name_list):
            names, means = teacher_quality_candidate_means[v]
            mean_str = ", ".join(f"{name}={m:.4f}" for name, m in zip(names, means))
            print(f"[TeacherSelect] view={v} teacher={teacher_name} | candidate_quality={mean_str}")
        print("[TeacherWeight] " + " | ".join([f"view={v},mean_quality={float(q):.4f}" for v, q in enumerate(transfer_view_quality_mean.tolist())]))

    config["in_dims"] = [Xv.shape[1] for Xv in X_list]
    config["n_clusters"] = int(len(np.unique(y)))
    config.setdefault("training", {})["graph_mode"] = graph_mode
    return data


# =============================================================================
# Training
# =============================================================================

def select_runtime_graphs(data: Dict, config: Dict, device: torch.device):
    graph_mode = str(data.get("graph_mode", resolve_graph_mode(config.get("training", {}))))
    if graph_mode == "base":
        return [g.to(device) for g in data["G_obs"]], data["graph_conf_base"].to(device), graph_mode
    if graph_mode in {"graph", "residual_transfer"}:
        return [g.to(device) for g in data["G"]], data["graph_conf"].to(device), graph_mode
    raise ValueError(f"Unknown graph mode: {graph_mode}")


@torch.no_grad()
def initialize_cluster_centers(model: IMVHGNN, data: Dict, config: Dict, device: torch.device):
    model.eval()
    X_list = [x.to(device) for x in data["X"]]
    mask = data["mask"].to(device)
    G_list, alpha, _ = select_runtime_graphs(data, config, device)
    with autocast_context(config, device):
        z = model.encode(X_list, G_list, mask, alpha=alpha).detach().cpu().numpy()
    km = KMeans(
        n_clusters=config["n_clusters"],
        n_init=int(config.get("training", {}).get("init_kmeans_n_init", 10)),
        random_state=config.get("seed", 42),
    )
    km.fit(z)
    centers = torch.tensor(km.cluster_centers_, dtype=torch.float32, device=device)
    model.cluster_centers.data.copy_(F.normalize(centers, dim=1))


@torch.no_grad()
def stabilize_cluster_centers(model: IMVHGNN, z_fused: torch.Tensor, q: torch.Tensor, config: Dict, epoch: int) -> None:
    train_cfg = config.get("training", {})
    if not bool(train_cfg.get("use_cluster_center_stabilization", True)):
        return
    start_epoch = int(train_cfg.get("cluster_center_update_start", 5))
    if epoch < start_epoch:
        return

    q_detached = q.detach().float()
    num_clusters = q_detached.shape[1]
    uniform_conf = 1.0 / max(1, num_clusters)
    min_margin = float(train_cfg.get("cluster_center_conf_margin", 0.03))
    mean_conf = float(q_detached.max(dim=1).values.mean().item())
    if mean_conf < uniform_conf + min_margin:
        return

    momentum = float(train_cfg.get("cluster_center_momentum", 0.90))
    z = F.normalize(z_fused.detach().float(), dim=1)
    p = target_distribution(q_detached)
    centers_batch = p.t().matmul(z)
    centers_batch = centers_batch / p.sum(dim=0, keepdim=True).t().clamp(min=EPS)
    centers_batch = F.normalize(centers_batch, dim=1)
    model.cluster_centers.data.copy_(
        F.normalize(momentum * model.cluster_centers.data + (1.0 - momentum) * centers_batch, dim=1)
    )


def sample_pseudo_missing_mask(
    mask: torch.Tensor,
    hide_rate: float = 0.15,
    seed: int = 42,
    transfer_conf: torch.Tensor = None,
    epoch: int = 1,
    max_epoch: int = 200,
    schedule: str = "curriculum",
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    mask_np = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask).copy()
    pseudo = mask_np.copy()
    conf_np = None
    if transfer_conf is not None:
        conf_np = transfer_conf.detach().cpu().numpy() if isinstance(transfer_conf, torch.Tensor) else np.asarray(transfer_conf)

    progress = min(1.0, max(0.0, epoch / max(1, max_epoch)))
    alpha = 1.0 - 0.6 * progress

    _, num_views = pseudo.shape
    for v in range(num_views):
        visible = np.where(mask_np[:, v] > 0)[0]
        if len(visible) == 0:
            continue
        n_hide = int(round(len(visible) * hide_rate))
        if n_hide <= 0:
            continue
        candidate = [idx for idx in visible if pseudo[idx].sum() > 1]
        if len(candidate) == 0:
            continue
        if len(candidate) <= n_hide:
            chosen = candidate
        elif conf_np is None or schedule == "random":
            rng.shuffle(candidate)
            chosen = candidate[:n_hide]
        else:
            score = np.clip(conf_np[candidate, v], 0.0, 1.0)
            prob = alpha * score + (1.0 - alpha) * (1.0 - score)
            prob = prob.astype(np.float64)
            prob = prob / (prob.sum() + EPS)
            chosen = rng.choice(candidate, size=n_hide, replace=False, p=prob)
        pseudo[chosen, v] = 0.0

    return torch.tensor(pseudo, dtype=torch.float32)


def build_pseudo_inputs(X_list, G_list, graph_conf, obs_mask, pseudo_mask):
    X_pseudo = [x.clone() for x in X_list]
    G_pseudo = [g.clone() for g in G_list]
    alpha_pseudo = graph_conf.clone()
    for v in range(len(X_list)):
        hidden = (obs_mask[:, v] > 0) & (pseudo_mask[:, v] == 0)
        if hidden.sum() == 0:
            continue
        X_pseudo[v][hidden] = 0.0
        G_pseudo[v][hidden, :] = 0.0
        G_pseudo[v][:, hidden] = 0.0
        alpha_pseudo[hidden, v] = 0.0
    return X_pseudo, G_pseudo, alpha_pseudo

@torch.no_grad()
def compute_training_diagnostics(model, out_real, config):
    """Unsupervised diagnostics for representation/prototype collapse."""
    z = F.normalize(out_real["z_fused"].detach().float(), dim=1)
    q = out_real["q"].detach().float()

    # 1) Embedding collapse / over-smoothing
    sim = torch.matmul(z, z.t())
    eye = torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
    off_diag = sim[~eye]
    z_std = z.std(dim=0).mean()
    z_mean_cos = off_diag.mean()

    # 2) Cluster assignment collapse
    assign = q.argmax(dim=1)
    hist = torch.bincount(assign, minlength=int(config["n_clusters"])).float()
    hist_ratio = hist / hist.sum().clamp(min=1.0)
    q_entropy = (-(q * torch.log(q.clamp(min=EPS))).sum(dim=1)).mean()
    max_cluster_ratio = hist_ratio.max()

    # 3) Prototype center collapse
    c = F.normalize(model.cluster_centers.detach().float(), dim=1)
    center_sim = torch.matmul(c, c.t())
    c_eye = torch.eye(center_sim.size(0), dtype=torch.bool, device=center_sim.device)
    center_off = center_sim[~c_eye]
    center_mean_cos = center_off.mean()
    center_max_cos = center_off.max()

    return {
        "z_std": float(z_std.item()),
        "z_mean_cos": float(z_mean_cos.item()),
        "q_entropy": float(q_entropy.item()),
        "max_cluster_ratio": float(max_cluster_ratio.item()),
        "center_mean_cos": float(center_mean_cos.item()),
        "center_max_cos": float(center_max_cos.item()),
        "cluster_hist": hist.detach().cpu().numpy().astype(int).tolist(),
    }
def train_one_epoch(model, optimizer, scaler, data, config, epoch, device):
    model.train()
    train_cfg = config.get("training", {})

    X_list = [x.to(device) for x in data["X"]]
    G_list = [g.to(device) for g in data["G"]]
    G_teacher_list = [g.to(device) for g in data["G_teacher"]]
    mask = data["mask"].to(device)
    graph_conf = data["graph_conf"].to(device)
    transfer_view_quality_mean = data["transfer_view_quality_mean"].to(device)

    with autocast_context(config, device):
        out_real = model(X_list, G_list, mask, alpha=graph_conf, compute_reliability=True)
        reliability = out_real["reliability_scores"].clamp(0.0, 1.0) * mask.float()
        sample_weight = reliability.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        loss_align = representation_consistency_loss(out_real["h_list"], out_real["z_fused"], mask, reliability=reliability)
        loss_proto = clustering_kl_loss(out_real["q"], sample_weight=sample_weight)
        diag_stats = compute_training_diagnostics(model, out_real, config)
        loss_transfer = torch.zeros((), device=device)

        lambda_align = float(train_cfg.get("lambda_align", 1.0))
        lambda_proto = float(train_cfg.get("lambda_cluster", train_cfg.get("lambda_proto", 0.05)))
        lambda_transfer = float(train_cfg.get("lambda_transfer", 0.0))

        cluster_warmup_epochs = int(train_cfg.get("cluster_warmup_epochs", 15))
        if cluster_warmup_epochs > 0:
            lambda_proto_eff = lambda_proto * min(1.0, epoch / float(cluster_warmup_epochs))
        else:
            lambda_proto_eff = lambda_proto

        transfer_start_epoch = int(train_cfg.get("transfer_start_epoch", 25))
        graph_mode_runtime = str(data.get("graph_mode", resolve_graph_mode(train_cfg)))
        transfer_ready = graph_mode_runtime == "residual_transfer" and lambda_transfer > 0.0 and epoch >= transfer_start_epoch
        use_transfer = bool(transfer_ready)

        transfer_quality_global = float(transfer_view_quality_mean.mean().item())
        transfer_soft_alpha = compute_soft_transfer_alpha(train_cfg, transfer_quality_global)
        adaptive_transfer = bool(train_cfg.get("adaptive_transfer", False))
        warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
        total_epochs = int(train_cfg.get("epoch", 200))
        transfer_gap_ref = float(train_cfg.get("transfer_gap_ref", 0.38))
        transfer_min_scale = float(train_cfg.get("transfer_min_scale", 0.0))
        lambda_transfer_eff = 0.0
        warm_scale = 0.0
        gap_scale = 1.0
        diag_gap = torch.zeros((), device=device)
        quality_hidden_mean = torch.zeros((), device=device)

        if use_transfer:
            transfer_quality_teacher = data["transfer_quality_teacher"].to(device)
            if bool(train_cfg.get("use_transfer_view_weight", False)):
                transfer_view_weight = compute_transfer_view_weight(
                    transfer_view_quality_mean,
                    power=float(train_cfg.get("transfer_view_weight_power", 2.0)),
                    floor=float(train_cfg.get("transfer_view_weight_floor", 0.55)),
                )
            else:
                transfer_view_weight = None

            quality_mix = float(np.clip(train_cfg.get("transfer_quality_mix", 0.50), 0.0, 1.0))
            transfer_weight = ((1.0 - quality_mix) * reliability + quality_mix * transfer_quality_teacher.clamp(0.0, 1.0)) * mask.float()
            pseudo_mask = sample_pseudo_missing_mask(
                mask,
                hide_rate=float(train_cfg.get("pseudo_hide_rate", 0.15)),
                seed=epoch + int(config.get("seed", 42)),
                transfer_conf=transfer_weight,
                epoch=epoch,
                max_epoch=int(train_cfg.get("epoch", 200)),
                schedule=train_cfg.get("pseudo_schedule", "curriculum"),
            ).to(device)
            X_pseudo, G_pseudo, alpha_pseudo = build_pseudo_inputs(X_list, G_list, graph_conf, mask, pseudo_mask)
            out_pseudo = model(X_pseudo, G_pseudo, pseudo_mask, alpha=alpha_pseudo, compute_reliability=True)

            loss_transfer = reliability_weighted_transfer_loss(
                z_query=out_pseudo["zf_proj"],
                h_target_list=out_real["h_list"],
                G_teacher_list=G_teacher_list,
                obs_mask=mask,
                pseudo_mask=pseudo_mask,
                reliability=transfer_weight,
                view_weight=transfer_view_weight,
                sample_quality=None,
                sample_threshold=float(train_cfg.get("transfer_sample_threshold", 0.30)),
                gate_mode=str(train_cfg.get("transfer_sample_gate_mode", "soft")),
                temperature=float(train_cfg.get("transfer_temperature", 0.5)),
            )

            hidden_pairs = ((mask > 0) & (pseudo_mask == 0)).float()
            diag_gap = torch.sum(hidden_pairs * torch.abs(reliability - transfer_quality_teacher)) / (hidden_pairs.sum() + EPS)
            quality_hidden_mean = torch.sum(hidden_pairs * transfer_quality_teacher) / (hidden_pairs.sum() + EPS)

            if adaptive_transfer:
                if epoch <= warmup_epochs:
                    warm_scale = 0.0
                else:
                    warm_scale = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
                    warm_scale = float(np.clip(warm_scale, 0.0, 1.0))
                gap_value = float(diag_gap.item())
                gap_scale = 1.0 - gap_value / max(1e-6, transfer_gap_ref)
                gap_scale = float(np.clip(gap_scale, transfer_min_scale, 1.0))
                lambda_transfer_eff = lambda_transfer * warm_scale * gap_scale
            else:
                warm_scale = 1.0
                gap_scale = 1.0
                lambda_transfer_eff = lambda_transfer

            decay_start = int(train_cfg.get("transfer_decay_start_epoch", 0))
            decay_end = int(train_cfg.get("transfer_decay_end_epoch", 0))
            decay_min_scale = float(train_cfg.get("transfer_decay_min_scale", 1.0))
            if decay_start > 0 and decay_end > decay_start and epoch >= decay_start:
                progress = min(1.0, max(0.0, (epoch - decay_start) / float(decay_end - decay_start)))
                decay_scale = 1.0 - progress * (1.0 - decay_min_scale)
                lambda_transfer_eff *= decay_scale

            lambda_transfer_eff *= transfer_soft_alpha
            data["transfer_conf_used"] = transfer_weight.detach().cpu()
        else:
            data["transfer_conf_used"] = reliability.detach().cpu()

        loss = lambda_align * loss_align + lambda_proto_eff * loss_proto + lambda_transfer_eff * loss_transfer

    if not torch.isfinite(loss).all():
        raise ValueError(f"Non-finite loss detected: {loss}")

    optimizer.zero_grad()
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

    stabilize_cluster_centers(model, out_real["z_fused"], out_real["q"], config, epoch)

    return {
        "loss": float(loss.item()),
        "loss_align": float(loss_align.item()),
        "loss_proto": float(loss_proto.item()),
        "loss_transfer": float(loss_transfer.item()),
        "lambda_proto_eff": float(lambda_proto_eff),
        "lambda_transfer_eff": float(lambda_transfer_eff),
        "transfer_soft_alpha": float(transfer_soft_alpha),
        "warm_scale": float(warm_scale),
        "gap_scale": float(gap_scale),
        "diag_gap": float(diag_gap.item()),
        "quality_hidden_mean": float(quality_hidden_mean.item()),
        "reliability_mean": float(reliability.mean().item()),
        "grad_norm": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
        "graph_mode": graph_mode_runtime,
        "use_transfer": bool(use_transfer),

        # Collapse diagnostics
        "z_std": diag_stats["z_std"],
        "z_mean_cos": diag_stats["z_mean_cos"],
        "q_entropy": diag_stats["q_entropy"],
        "max_cluster_ratio": diag_stats["max_cluster_ratio"],
        "center_mean_cos": diag_stats["center_mean_cos"],
        "center_max_cos": diag_stats["center_max_cos"],
        "cluster_hist": diag_stats["cluster_hist"],
    }

@torch.no_grad()
def evaluate_metrics(model: IMVHGNN, data: Dict, config: Dict, device: torch.device) -> Dict:
    model.eval()
    X_list = [x.to(device) for x in data["X"]]
    mask = data["mask"].to(device)
    y_true = data["Y"].cpu().numpy()
    G_list, graph_conf, _ = select_runtime_graphs(data, config, device)

    with autocast_context(config, device):
        z = model.encode(X_list, G_list, mask, alpha=graph_conf).detach()
    if not torch.isfinite(z).all():
        bad_ratio = float((~torch.isfinite(z)).float().mean().item())
        raise ValueError(f"Non-finite embedding before KMeans: bad_ratio={bad_ratio:.6f}")

    z_np = np.nan_to_num(z.cpu().numpy(), nan=0.0, posinf=1.0, neginf=-1.0)
    km = KMeans(
        n_clusters=config["n_clusters"],
        n_init=int(config.get("training", {}).get("kmeans_n_init", 10)),
        random_state=config.get("seed", 42),
    )
    y_pred = km.fit_predict(z_np)
    return {
        "acc": float(cluster_acc(y_true, y_pred)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "y_pred": y_pred,
        "z": z.detach(),
        "eval_head": "kmeans",
    }


def run_train_imvc(model: IMVHGNN, data: Dict, config: Dict, device: torch.device):
    initialize_cluster_centers(model, data, config, device)

    train_cfg = config.get("training", {})
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled(config, device))
    epochs = int(train_cfg.get("epoch", 200))
    print_num = int(config.get("print_num", 10))
    eval_interval = max(1, int(train_cfg.get("eval_interval", 5)))
    select_metric = train_cfg.get("select_metric", "nmi")
    early_stop_patience = int(train_cfg.get("early_stop_patience", 0))
    best_min_epoch = min(int(train_cfg.get("best_min_epoch", 1)), epochs)
    if bool(train_cfg.get("allow_early_best", True)):
        best_min_epoch = 0

    best_record = {"epoch": -1, "acc": -1.0, "nmi": -1.0, "ari": -1.0, "score": -1.0, "eval_head": "none"}
    best_state = None
    history = []
    last_eval_stats = {"acc": -1.0, "nmi": -1.0, "ari": -1.0}
    no_improve_evals = 0

    if bool(train_cfg.get("eval_before_train", True)):
        eval_stats = evaluate_metrics(model, data, config, device)
        score = compute_selection_score(eval_stats, select_metric)
        best_record = {
            "epoch": 0,
            "acc": eval_stats["acc"],
            "nmi": eval_stats["nmi"],
            "ari": eval_stats["ari"],
            "score": score,
            "eval_head": eval_stats.get("eval_head", "kmeans"),
        }
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        last_eval_stats = {k: eval_stats[k] for k in ("acc", "nmi", "ari")}
        history.append({"epoch": 0, "evaluated": True, "loss": 0.0, **last_eval_stats})
        # Initial evaluation is kept for best-model selection, but the public
        # training log does not print ACC/NMI/ARI before training finishes.
        pass

    for epoch in range(1, epochs + 1):
        train_stats = train_one_epoch(model, optimizer, scaler, data, config, epoch, device)
        should_eval = (epoch == 1) or (epoch % eval_interval == 0) or (epoch == epochs)
        if should_eval:
            eval_stats = evaluate_metrics(model, data, config, device)
            last_eval_stats = {k: eval_stats[k] for k in ("acc", "nmi", "ari")}
            score = compute_selection_score(eval_stats, select_metric)
        else:
            eval_stats = dict(last_eval_stats)
            score = float("-inf")

        if should_eval and epoch >= best_min_epoch and score > best_record["score"]:
            best_record = {
                "epoch": epoch,
                "acc": eval_stats["acc"],
                "nmi": eval_stats["nmi"],
                "ari": eval_stats["ari"],
                "score": score,
                "eval_head": eval_stats.get("eval_head", "kmeans"),
            }
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_evals = 0
        elif should_eval and epoch >= best_min_epoch:
            no_improve_evals += 1

        history.append({"epoch": epoch, **train_stats, "evaluated": bool(should_eval), **{k: eval_stats[k] for k in ("acc", "nmi", "ari")}})

        if epoch == 1 or epoch % print_num == 0 or epoch == epochs:
            print(
                f"[Epoch {epoch:03d}/{epochs:03d}] loss={train_stats['loss']:.4f} "
                f"align={train_stats['loss_align']:.4f} "
                f"proto={train_stats['loss_proto']:.4f} "
                f"transfer={train_stats['loss_transfer']:.4f} "
                f"lambda_p={train_stats['lambda_proto_eff']:.4f} "
                f"lambda_t={train_stats['lambda_transfer_eff']:.4f} "
                f"model=RGT-IMVC use_transfer={int(train_stats['use_transfer'])} eval={int(should_eval)}"
            )
            if bool(config.get("debug", False)):
                print(
                    f"  [Debug] alpha_t={train_stats['transfer_soft_alpha']:.3f} "
                    f"warm={train_stats['warm_scale']:.3f} gap_scale={train_stats['gap_scale']:.3f} "
                    f"diag_gap={train_stats['diag_gap']:.4f} q_mean={train_stats['quality_hidden_mean']:.4f} "
                    f"rel_mean={train_stats['reliability_mean']:.4f} grad={train_stats['grad_norm']:.4f}"
                )
                print(
                    f"  [Collapse] z_std={train_stats['z_std']:.4f} "
                    f"z_cos={train_stats['z_mean_cos']:.4f} "
                    f"q_ent={train_stats['q_entropy']:.4f} "
                    f"max_cluster={train_stats['max_cluster_ratio']:.4f} "
                    f"c_mean={train_stats['center_mean_cos']:.4f} "
                    f"c_max={train_stats['center_max_cos']:.4f} "
                    f"hist={train_stats['cluster_hist']}"
                )
        if should_eval and early_stop_patience > 0 and no_improve_evals >= early_stop_patience:
            print(f"[EarlyStop] epoch={epoch} | patience={early_stop_patience}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_record, history
