import numpy as np
import torch

EPS = 1e-12


def Eu_dis(x):
    x = np.asarray(x, dtype=np.float32)
    xx = np.sum(x * x, axis=1, keepdims=True)
    dist_mat = xx + xx.T - 2.0 * x @ x.T
    dist_mat = np.maximum(dist_mat, 0.0)
    dist_mat = np.sqrt(dist_mat)
    dist_mat = np.maximum(dist_mat, dist_mat.T)
    return dist_mat.astype(np.float32)


def hyperedge_concat(*H_list):
    H = None
    for h in H_list:
        if h is not None and h != []:
            if H is None:
                H = h
            else:
                if type(h) != list:
                    H = np.hstack((H, h))
                else:
                    tmp = []
                    for a, b in zip(H, h):
                        tmp.append(np.hstack((a, b)))
                    H = tmp
    return H


def generate_G_from_H(H, variable_weight=False):
    if type(H) != list:
        return _generate_G_from_H(H, variable_weight)
    return [generate_G_from_H(sub_H, variable_weight) for sub_H in H]


def _generate_G_from_H(H, variable_weight=False):
    H = np.array(H, dtype=np.float32)
    n_edge = H.shape[1]
    if n_edge == 0:
        if variable_weight:
            N = H.shape[0]
            return (
                np.zeros((N, 0), dtype=np.float32),
                np.zeros((0, 0), dtype=np.float32),
                np.zeros((0, N), dtype=np.float32),
            )
        return np.zeros((H.shape[0], H.shape[0]), dtype=np.float32)

    W = np.ones(n_edge, dtype=np.float32)
    DV = np.sum(H * W, axis=1)
    DE = np.sum(H, axis=0)

    eps = 1e-8
    DV = np.where(DV > eps, DV, eps)
    DE = np.where(DE > eps, DE, eps)

    invDE = np.diag(np.power(DE, -1.0)).astype(np.float32)
    DV2 = np.diag(np.power(DV, -0.5)).astype(np.float32)
    W = np.diag(W).astype(np.float32)

    if variable_weight:
        DV2_H = DV2 @ H
        invDE_HT_DV2 = invDE @ H.T @ DV2
        return DV2_H.astype(np.float32), W.astype(np.float32), invDE_HT_DV2.astype(np.float32)

    G = DV2 @ H @ W @ invDE @ H.T @ DV2
    G = np.asarray(G, dtype=np.float32)
    return np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)


def construct_H_with_KNN_from_distance(dis_mat, k_neig, is_probH=True, m_prob=1):
    dis_mat = np.asarray(dis_mat, dtype=np.float32)
    n_obj = dis_mat.shape[0]
    n_edge = n_obj
    H = np.zeros((n_obj, n_edge), dtype=np.float32)
    for center_idx in range(n_obj):
        dis_vec = dis_mat[center_idx].copy()
        dis_vec[center_idx] = 0.0
        nearest_idx = np.argsort(dis_vec)
        avg_dis = max(float(np.average(dis_vec)), 1e-8)
        if not np.any(nearest_idx[:k_neig] == center_idx):
            nearest_idx[k_neig - 1] = center_idx
        for node_idx in nearest_idx[:k_neig]:
            if is_probH:
                H[node_idx, center_idx] = np.exp(-(dis_vec[node_idx] ** 2) / ((m_prob * avg_dis) ** 2))
            else:
                H[node_idx, center_idx] = 1.0
    return H.astype(np.float32)


def construct_H_with_KNN(X, K_neigs=[10], split_diff_scale=False, is_probH=True, m_prob=1):
    if len(X.shape) != 2:
        X = X.reshape(-1, X.shape[-1])
    if isinstance(K_neigs, int):
        K_neigs = [K_neigs]
    dis_mat = Eu_dis(X)
    H = []
    for k_neig in K_neigs:
        H_tmp = construct_H_with_KNN_from_distance(dis_mat, k_neig, is_probH, m_prob)
        if not split_diff_scale:
            H = hyperedge_concat(H, H_tmp)
        else:
            H.append(H_tmp)
    return H


def row_normalize(A, eps=EPS):
    A = np.asarray(A, dtype=np.float32)
    s = A.sum(axis=1, keepdims=True)
    s = np.where(s <= eps, 1.0, s)
    return (A / s).astype(np.float32)


def safe_entropy(prob, eps=EPS):
    prob = np.asarray(prob, dtype=np.float32)
    prob = prob / (prob.sum() + eps)
    return float(-(prob * np.log(prob + eps)).sum())


def topk_set_jaccard_score(index_sets):
    if len(index_sets) <= 1:
        return 1.0
    vals = []
    for i in range(len(index_sets)):
        for j in range(i + 1, len(index_sets)):
            a, b = index_sets[i], index_sets[j]
            inter = len(a & b)
            union = max(1, len(a | b))
            vals.append(inter / union)
    if len(vals) == 0:
        return 1.0
    return float(np.clip(np.mean(vals), 0.0, 1.0))


def construct_H_with_KNN_masked(X, mask, K_neigs=[10], is_probH=True, m_prob=1):
    mask = np.asarray(mask).reshape(-1)
    visible_idx = np.where(mask > 0)[0]
    if len(visible_idx) == 0:
        return np.zeros((X.shape[0], 0), dtype=np.float32)
    X_vis = X[visible_idx]
    H_vis = construct_H_with_KNN(
        X_vis, K_neigs=K_neigs, split_diff_scale=False, is_probH=is_probH, m_prob=m_prob
    )
    H_full = np.zeros((X.shape[0], H_vis.shape[1]), dtype=np.float32)
    H_full[visible_idx, :] = H_vis
    return H_full.astype(np.float32)


def keep_topk_per_row(A, topk):
    A = np.asarray(A, dtype=np.float32).copy()
    if topk is None or int(topk) <= 0:
        return A
    topk = int(topk)
    N = A.shape[0]
    for i in range(N):
        row = A[i]
        pos = np.where(row > 0)[0]
        if len(pos) <= topk:
            continue
        keep = pos[np.argsort(-row[pos])[:topk]]
        mask = np.zeros_like(row, dtype=bool)
        mask[keep] = True
        row[~mask] = 0.0
        A[i] = row
    return A.astype(np.float32)


def symmetrize_max(A):
    A = np.asarray(A, dtype=np.float32)
    return np.maximum(A, A.T).astype(np.float32)


def mutual_knn_mask(A, topk=10):
    A = np.asarray(A, dtype=np.float32)
    N = A.shape[0]
    M = np.zeros_like(A, dtype=np.float32)
    topk = max(1, int(topk))
    for i in range(N):
        pos = np.where(A[i] > 0)[0]
        if len(pos) == 0:
            continue
        keep = pos[np.argsort(-A[i, pos])[:topk]]
        M[i, keep] = 1.0
    return np.minimum(M, M.T).astype(np.float32)


def _shared_neighbor_overlap_mask(A, topk=10, min_shared=2):
    A = np.asarray(A, dtype=np.float32)
    N = A.shape[0]
    topk = max(1, int(topk))
    min_shared = max(1, int(min_shared))
    nbrs = []
    for i in range(N):
        pos = np.where(A[i] > 0)[0]
        if len(pos) == 0:
            nbrs.append(set())
            continue
        keep = pos[np.argsort(-A[i, pos])[:topk]]
        nbrs.append(set(keep.tolist()))

    M = np.zeros((N, N), dtype=np.float32)
    rows, cols = np.where(A > 0)
    for i, j in zip(rows.tolist(), cols.tolist()):
        if i == j:
            continue
        shared = len(nbrs[i] & nbrs[j])
        if shared >= min_shared:
            M[i, j] = 1.0
    return np.maximum(M, M.T).astype(np.float32)


def apply_high_confidence_edge_filter(
    A_trans,
    A_edge_rel,
    mutual_topk=10,
    shared_nn_topk=10,
    shared_nn_min=2,
    combination='product',
):
    A_trans = np.asarray(A_trans, dtype=np.float32)
    A_edge_rel = np.asarray(A_edge_rel, dtype=np.float32)

    mutual = mutual_knn_mask(A_trans, topk=mutual_topk)
    shared = _shared_neighbor_overlap_mask(A_trans, topk=shared_nn_topk, min_shared=shared_nn_min)

    if combination == 'product':
        gate = mutual * shared
    elif combination == 'mean':
        gate = 0.5 * (mutual + shared)
        gate = (gate >= 0.5).astype(np.float32)
    elif combination == 'mutual_only':
        gate = mutual
    elif combination == 'shared_only':
        gate = shared
    else:
        gate = mutual * shared

    A_edge_rel = A_edge_rel * gate
    A_edge_rel = np.clip(A_edge_rel, 0.0, 1.0)
    A_edge_rel = symmetrize_max(A_edge_rel)
    return A_edge_rel.astype(np.float32), mutual.astype(np.float32), shared.astype(np.float32)


def _torch_row_normalize(A: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    s = A.sum(dim=1, keepdim=True)
    s = torch.where(s <= eps, torch.ones_like(s), s)
    return A / s


def _default_history_state():
    return {'ema_reliability': None, 'initialized': False}


def estimate_transfer_reliability_for_view(
    X_list,
    mask,
    target_view,
    transfer_k=8,
    topk_target=10,
    tau=1.0,
    rel_weights=None,
    inject_mask=None,
    proto_consistency_weight=0.20,
    edge_mutual_topk=10,
    edge_shared_nn_topk=10,
    edge_shared_nn_min=2,
    edge_conf_combination='product',
    history_state=None,
):
    default_rel_weights = {
        'support': 0.20,
        'peakiness': 0.15,
        'margin': 0.10,
        'compactness': 0.10,
        'coverage': 0.10,
        'source_mix': 0.25,
        'consensus_mix': 0.20,
        'anchor_mix': 0.55,
        'target_cohesion_mix': 0.35,
        'anchor_agree_power': 1.5,
        'target_cohesion_power': 1.5,
        'history_strength': 0.05,
        'history_ema_momentum': 0.90,
        'history_scale': 0.10,
        'inject_topk': min(10, max(3, int(topk_target))),
        'min_reliability': 0.0,
    }
    if rel_weights is None:
        rel_weights = default_rel_weights.copy()
    else:
        rel_weights = dict(rel_weights)
        for k, v in default_rel_weights.items():
            rel_weights.setdefault(k, v)

    if history_state is None:
        history_state = _default_history_state()

    num_views = len(X_list)
    N = X_list[target_view].shape[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    mask_np = np.asarray(mask, dtype=np.float32)
    target_visible_np = mask_np[:, target_view] > 0
    available_other_np = (mask_np.sum(axis=1) - mask_np[:, target_view]).clip(min=0)

    X_target = np.asarray(X_list[target_view], dtype=np.float32)
    H_target_obs = construct_H_with_KNN_masked(
        X_target,
        mask_np[:, target_view],
        K_neigs=[topk_target],
        is_probH=True,
        m_prob=1,
    )
    if H_target_obs.shape[1] > 0:
        G_target_anchor = row_normalize(generate_G_from_H(H_target_obs).astype(np.float32))
    else:
        G_target_anchor = np.zeros((N, N), dtype=np.float32)

    target_visible_t = torch.tensor(target_visible_np, dtype=torch.bool, device=device)

    A_trans = torch.zeros((N, N), dtype=torch.float32, device=device)
    A_edge_rel = torch.zeros((N, N), dtype=torch.float32, device=device)
    rel_full = torch.zeros((N,), dtype=torch.float32, device=device)
    rel_missing = torch.zeros((N,), dtype=torch.float32, device=device)

    detail = {
        k: np.zeros((N,), dtype=np.float32)
        for k in [
            'support_ratio', 'peakiness', 'margin', 'compactness', 'coverage',
            'proto_consistency', 'set_consistency_score', 'source_reliability',
            'anchor_agreement', 'target_cohesion', 'history_gate', 'uncertainty_gate',
            'set_consistency_gate', 'uncertainty_score', 'target_neighbor_mass',
        ]
    }

    votes_all = torch.zeros((N, N), dtype=torch.float32, device=device)
    support_count = torch.zeros((N,), dtype=torch.float32, device=device)
    coverage_sum = torch.zeros((N,), dtype=torch.float32, device=device)
    compactness_sum = torch.zeros((N,), dtype=torch.float32, device=device)

    valid_other = torch.tensor(available_other_np > 0, dtype=torch.bool, device=device)
    per_view_topk_sets = [None for _ in range(num_views)]

    for u in range(num_views):
        if u == target_view:
            continue

        Xu = torch.tensor(np.asarray(X_list[u], dtype=np.float32), dtype=torch.float32, device=device)
        view_visible = torch.tensor(mask_np[:, u] > 0, dtype=torch.bool, device=device)

        query_idx = torch.where(view_visible & valid_other)[0]
        cand_idx = torch.where(view_visible & target_visible_t)[0]

        local_topk_sets = {}

        if query_idx.numel() == 0 or cand_idx.numel() <= 1:
            per_view_topk_sets[u] = local_topk_sets
            continue

        Xq = Xu[query_idx]
        Xc = Xu[cand_idx]

        dist = torch.cdist(Xq, Xc, p=2.0)
        same_mask = query_idx[:, None] == cand_idx[None, :]
        dist = dist.masked_fill(same_mask, float('inf'))

        k_eff = min(max(1, transfer_k), dist.shape[1])
        knn_dist, knn_pos = torch.topk(dist, k=k_eff, dim=1, largest=False)
        knn_idx = cand_idx[knn_pos]

        weight = torch.exp(-knn_dist / max(float(tau), 1e-6))
        weight = torch.where(torch.isfinite(knn_dist), weight, torch.zeros_like(weight))

        local_votes = torch.zeros((N, N), dtype=torch.float32, device=device)
        local_votes[query_idx[:, None], knn_idx] += weight
        votes_all += local_votes

        valid_count = (weight > 0).float().sum(dim=1)
        used_mask = valid_count > 0

        support_count[query_idx] += used_mask.float()
        coverage_sum[query_idx] += valid_count / max(1, transfer_k)

        safe_den = torch.clamp(valid_count, min=1.0)
        mean_valid_dist = torch.where(
            used_mask,
            torch.sum(torch.where(weight > 0, knn_dist, torch.zeros_like(knn_dist)), dim=1) / safe_den,
            torch.zeros_like(valid_count),
        )
        compactness_view = torch.exp(-mean_valid_dist / max(float(tau), 1e-6))
        compactness_sum[query_idx] += compactness_view * used_mask.float()

        query_idx_np = query_idx.detach().cpu().numpy()
        knn_idx_np = knn_idx.detach().cpu().numpy()
        weight_np = weight.detach().cpu().numpy()
        for row_i, qid in enumerate(query_idx_np):
            cand_set = set(knn_idx_np[row_i][weight_np[row_i] > 0].tolist())
            if len(cand_set) > 0:
                local_topk_sets[int(qid)] = cand_set

        per_view_topk_sets[u] = local_topk_sets

    ema_prev = history_state.get('ema_reliability', None)
    if ema_prev is not None:
        ema_prev = np.asarray(ema_prev, dtype=np.float32).reshape(-1)
        if ema_prev.shape[0] != N:
            ema_prev = None

    ema_momentum = float(np.clip(rel_weights.get('history_ema_momentum', 0.90), 0.0, 0.999))
    history_strength = float(np.clip(rel_weights.get('history_strength', 0.05), 0.0, 1.0))
    history_scale = float(max(EPS, rel_weights.get('history_scale', 0.10)))
    rel_curr_for_ema = np.zeros((N,), dtype=np.float32)

    source_mix = float(np.clip(rel_weights.get('source_mix', 0.25), 0.0, 1.0))
    consensus_mix = float(np.clip(rel_weights.get('consensus_mix', 0.20), 0.0, 1.0))
    anchor_mix = float(np.clip(rel_weights.get('anchor_mix', 0.55), 0.0, 1.0))
    mix_sum = max(EPS, source_mix + consensus_mix + anchor_mix)
    source_mix /= mix_sum
    consensus_mix /= mix_sum
    anchor_mix /= mix_sum

    target_cohesion_mix = float(np.clip(rel_weights.get('target_cohesion_mix', 0.35), 0.0, 1.0))
    anchor_agree_power = float(max(1.0, rel_weights.get('anchor_agree_power', 1.5)))
    target_cohesion_power = float(max(1.0, rel_weights.get('target_cohesion_power', 1.5)))
    inject_topk = int(max(1, rel_weights.get('inject_topk', min(10, max(3, int(topk_target))))))
    min_reliability = float(np.clip(rel_weights.get('min_reliability', 0.0), 0.0, 1.0))

    for i in range(N):
        if available_other_np[i] <= 0:
            continue

        row = votes_all[i]
        if torch.sum(row) <= EPS:
            continue

        cand = torch.where(row > 0)[0]
        if cand.numel() == 0:
            continue

        k_eff = min(max(1, topk_target), cand.numel())
        row_cand = row[cand]
        score, pos = torch.topk(row_cand, k=k_eff, largest=True)
        cand = cand[pos]
        prob = score / (torch.sum(score) + EPS)
        prob_np = prob.detach().cpu().numpy()
        cand_np = cand.detach().cpu().numpy()

        used_views = float(support_count[i].item())
        support_ratio = float(used_views / max(1, int(available_other_np[i])))

        entropy = safe_entropy(prob_np)
        entropy_max = np.log(max(2, len(prob_np)))
        peakiness = float(np.clip(1.0 - entropy / max(entropy_max, EPS), 0.0, 1.0))

        top1 = float(prob_np[0]) if len(prob_np) >= 1 else 0.0
        top2 = float(prob_np[1]) if len(prob_np) >= 2 else 0.0
        margin = float(np.clip(top1 - top2, 0.0, 1.0))

        compactness = float(
            compactness_sum[i].item() / max(1.0, support_count[i].item())
        ) if support_count[i].item() > 0 else 0.0

        coverage = float(
            coverage_sum[i].item() / max(1.0, support_count[i].item())
        ) if support_count[i].item() > 0 else 0.0

        proto_consistency = float(np.sum(np.sort(prob_np)[-3:])) if len(prob_np) >= 3 else float(np.sum(prob_np))
        proto_consistency = float(np.clip(proto_consistency, 0.0, 1.0))

        source_reliability = (
            rel_weights['support'] * support_ratio
            + rel_weights['peakiness'] * peakiness
            + rel_weights['margin'] * margin
            + rel_weights['compactness'] * compactness
            + rel_weights['coverage'] * coverage
        )
        source_reliability = float(np.clip(source_reliability, 0.0, 1.0))
        source_reliability = float(
            np.clip((1.0 - proto_consistency_weight) * source_reliability + proto_consistency_weight * proto_consistency, 0.0, 1.0)
        )

        index_sets = []
        for u in range(num_views):
            if u == target_view:
                continue
            local_sets = per_view_topk_sets[u]
            if local_sets is None:
                continue
            if i in local_sets:
                index_sets.append(local_sets[i])
        set_consistency_score = topk_set_jaccard_score(index_sets)
        set_consistency_gate = float(np.clip(set_consistency_score, 0.0, 1.0))

        if target_visible_np[i]:
            anchor_row = G_target_anchor[i, cand_np]
            if anchor_row.sum() > EPS:
                anchor_row = anchor_row / (anchor_row.sum() + EPS)
                anchor_agreement = float(np.clip(1.0 - 0.5 * np.abs(prob_np - anchor_row).sum(), 0.0, 1.0))
            else:
                anchor_agreement = 0.0
            target_neighbor_mass = float(np.clip(G_target_anchor[i, cand_np].sum(), 0.0, 1.0))
        else:
            sub = G_target_anchor[np.ix_(cand_np, cand_np)]
            if sub.size > 0:
                off = sub.copy()
                np.fill_diagonal(off, 0.0)
                denom = max(1, off.shape[0] * max(1, off.shape[1] - 1))
                target_cohesion = float(np.clip(off.sum() / denom, 0.0, 1.0))
            else:
                target_cohesion = 0.0
            target_neighbor_mass = float(np.clip(G_target_anchor[cand_np][:, cand_np].sum() / max(1, len(cand_np) ** 2), 0.0, 1.0))
            anchor_agreement = target_cohesion

        if target_visible_np[i]:
            sub = G_target_anchor[np.ix_(cand_np, cand_np)]
            if sub.size > 0:
                off = sub.copy()
                np.fill_diagonal(off, 0.0)
                denom = max(1, off.shape[0] * max(1, off.shape[1] - 1))
                target_cohesion = float(np.clip(off.sum() / denom, 0.0, 1.0))
            else:
                target_cohesion = 0.0

        anchor_term = float(np.clip(anchor_agreement, 0.0, 1.0)) ** anchor_agree_power
        cohesion_term = float(np.clip(target_cohesion, 0.0, 1.0)) ** target_cohesion_power
        anchor_reliability = float(np.clip((1.0 - target_cohesion_mix) * anchor_term + target_cohesion_mix * cohesion_term, 0.0, 1.0))

        uncertainty_score = peakiness
        uncertainty_gate = float(np.clip(0.5 + 0.5 * uncertainty_score, 0.0, 1.0))

        if ema_prev is None or (not history_state.get('initialized', False)):
            history_gate = 1.0
        else:
            delta = abs(anchor_reliability - float(ema_prev[i]))
            history_gate = float(np.exp(-delta / history_scale))
            history_gate = (1.0 - history_strength) + history_strength * history_gate
            history_gate = float(np.clip(history_gate, 0.0, 1.0))

        reliability = (
            source_mix * source_reliability
            + consensus_mix * set_consistency_gate
            + anchor_mix * anchor_reliability
        )
        reliability = reliability * uncertainty_gate * history_gate
        reliability = float(np.clip(reliability, min_reliability, 1.0))
        rel_curr_for_ema[i] = reliability

        rel_full[i] = reliability
        detail['support_ratio'][i] = support_ratio
        detail['peakiness'][i] = peakiness
        detail['margin'][i] = margin
        detail['compactness'][i] = compactness
        detail['coverage'][i] = coverage
        detail['proto_consistency'][i] = proto_consistency
        detail['set_consistency_score'][i] = set_consistency_score
        detail['source_reliability'][i] = source_reliability
        detail['anchor_agreement'][i] = anchor_agreement
        detail['target_cohesion'][i] = target_cohesion
        detail['history_gate'][i] = history_gate
        detail['uncertainty_gate'][i] = uncertainty_gate
        detail['set_consistency_gate'][i] = set_consistency_gate
        detail['uncertainty_score'][i] = uncertainty_score
        detail['target_neighbor_mass'][i] = target_neighbor_mass

        should_inject = (mask_np[i, target_view] == 0) if inject_mask is None else bool(inject_mask[i] > 0)
        if should_inject:
            keep_k = min(inject_topk, len(cand_np))
            keep_prob = prob_np.copy()
            if len(cand_np) > keep_k:
                order = np.argsort(-keep_prob)
                keep_mask = np.zeros_like(keep_prob, dtype=np.float32)
                keep_mask[order[:keep_k]] = 1.0
                keep_prob = keep_prob * keep_mask
                keep_prob = keep_prob / (keep_prob.sum() + EPS)
            trans_score = reliability * keep_prob
            trans_tensor = torch.tensor(trans_score, dtype=torch.float32, device=device)
            A_trans[i, cand] = trans_tensor
            A_trans[cand, i] = torch.maximum(A_trans[cand, i], trans_tensor)
            A_edge_rel[i, cand] = trans_tensor
            A_edge_rel[cand, i] = torch.maximum(A_edge_rel[cand, i], trans_tensor)

        if mask_np[i, target_view] == 0:
            rel_missing[i] = reliability

    if ema_prev is None:
        ema_new = rel_curr_for_ema.copy()
    else:
        ema_new = ema_momentum * ema_prev + (1.0 - ema_momentum) * rel_curr_for_ema
    history_state['ema_reliability'] = ema_new.astype(np.float32)
    history_state['initialized'] = True

    A_trans = _torch_row_normalize(A_trans).detach().cpu().numpy().astype(np.float32)
    A_edge_rel = A_edge_rel.detach().cpu().numpy().astype(np.float32)

    A_edge_rel, mutual_mask, shared_conf = apply_high_confidence_edge_filter(
        A_trans=A_trans,
        A_edge_rel=A_edge_rel,
        mutual_topk=edge_mutual_topk,
        shared_nn_topk=edge_shared_nn_topk,
        shared_nn_min=edge_shared_nn_min,
        combination=edge_conf_combination,
    )

    rel_full_np = rel_full.detach().cpu().numpy().astype(np.float32)
    rel_missing_np = rel_missing.detach().cpu().numpy().astype(np.float32)

    detail['mutual_edge_mean'] = np.full((N,), float(mutual_mask.mean()), dtype=np.float32)
    detail['shared_conf_mean'] = np.full((N,), float(shared_conf.mean()), dtype=np.float32)
    detail['reliability_full'] = rel_full_np
    detail['reliability_missing'] = rel_missing_np

    return (
        A_trans.astype(np.float32),
        A_edge_rel.astype(np.float32),
        rel_full_np,
        rel_missing_np,
        detail,
        history_state,
    )


def evaluate_transfer_quality_with_observed_graph(A_trans, G_obs, mask, pseudo_mask=None, eps=EPS):
    N = A_trans.shape[0]
    quality = np.zeros((N,), dtype=np.float32)
    eval_idx = np.where(mask > 0)[0] if pseudo_mask is None else np.where((mask > 0) & (pseudo_mask == 0))[0]
    for i in eval_idx:
        pred = A_trans[i].copy()
        true = G_obs[i].copy()
        if pred.sum() <= eps or true.sum() <= eps:
            continue
        pred = pred / (pred.sum() + eps)
        true = true / (true.sum() + eps)
        l1 = np.abs(pred - true).sum() * 0.5
        quality[i] = float(np.clip(1.0 - l1, 0.0, 1.0))
    return quality.astype(np.float32)


def evaluate_transfer_hitrate_with_observed_graph(A_trans, G_obs, mask, topk=10, pseudo_mask=None, eps=EPS):
    N = A_trans.shape[0]
    hitrate = np.zeros((N,), dtype=np.float32)
    eval_idx = np.where(mask > 0)[0] if pseudo_mask is None else np.where((mask > 0) & (pseudo_mask == 0))[0]
    for i in eval_idx:
        pred = A_trans[i].copy()
        true = G_obs[i].copy()
        if pred.sum() <= eps or true.sum() <= eps:
            continue
        pred_idx = np.argsort(-pred)[:topk]
        true_idx = np.argsort(-true)[:topk]
        hitrate[i] = float(len(set(pred_idx.tolist()) & set(true_idx.tolist())) / max(1, len(true_idx)))
    return hitrate.astype(np.float32)


def build_graph_only_enhanced_graph(
    X_target,
    mask_target,
    G_obs,
    K_neigs_graph=[10, 20, 30],
    is_probH=True,
    m_prob=1,
    graph_scale=0.30,
    graph_use_conf_alpha=False,
    rel_full=None,
):
    X_target = np.asarray(X_target, dtype=np.float32)
    mask_target = np.asarray(mask_target, dtype=np.float32).reshape(-1)
    G_obs = np.asarray(G_obs, dtype=np.float32)

    H_graph = construct_H_with_KNN_masked(
        X_target,
        mask_target,
        K_neigs=K_neigs_graph,
        is_probH=is_probH,
        m_prob=m_prob,
    )

    if H_graph.shape[1] > 0:
        G_obs_strong = generate_G_from_H(H_graph).astype(np.float32)
    else:
        G_obs_strong = np.zeros((X_target.shape[0], X_target.shape[0]), dtype=np.float32)

    G_obs_strong = row_normalize(np.nan_to_num(G_obs_strong, nan=0.0, posinf=0.0, neginf=0.0))
    graph_scale = float(np.clip(graph_scale, 0.0, 1.0))
    G_graph = row_normalize((1.0 - graph_scale) * G_obs + graph_scale * G_obs_strong)

    if graph_use_conf_alpha and rel_full is not None:
        rel_full = np.asarray(rel_full, dtype=np.float32).reshape(-1)
        graph_conf = mask_target + (1.0 - mask_target) * np.clip(rel_full, 0.0, 1.0)
        graph_conf = np.clip(graph_conf, 0.0, 1.0)
    else:
        # For observed-graph-only variants, a missing target view should not
        # contribute to fusion. The previous all-one confidence let zero-filled
        # missing views enter the fused representation.
        graph_conf = mask_target.copy().astype(np.float32)

    return G_graph.astype(np.float32), graph_conf.astype(np.float32), G_obs_strong.astype(np.float32)

def build_anchor_supported_residual(
    A_trans,
    G_anchor,
    residual_topk=10,
    support_floor=0.05,
    support_power=1.0,
    eps=EPS,
):
    """Build an anchor-supported residual transfer graph.

    For a missing target-view sample i, G_anchor[i, :] is usually zero.
    Directly using [A_trans - G_anchor]_+ therefore degenerates to A_trans.
    This function evaluates a candidate edge i->j by checking whether the
    candidate node j is structurally compatible with the candidate set of i
    in the target anchor graph.
    """
    A_trans = np.asarray(A_trans, dtype=np.float32)
    G_anchor = np.asarray(G_anchor, dtype=np.float32)

    # Use a symmetric anchor graph for compatibility scoring.
    G_ref = symmetrize_max(G_anchor)
    G_ref = row_normalize(G_ref)

    # Keep only the candidate neighborhood first.
    A_top = keep_topk_per_row(A_trans.copy(), residual_topk)
    A_top = row_normalize(A_top)

    # Support[i, j] = sum_k A_top[i, k] * G_ref[j, k].
    # This measures whether candidate j is supported by the target-anchor
    # structure around the transferred candidate set of i.
    support = A_top @ G_ref.T

    # Row-wise max normalization to [0, 1].
    row_max = support.max(axis=1, keepdims=True)
    support_norm = np.divide(
        support,
        row_max + eps,
        out=np.zeros_like(support, dtype=np.float32),
        where=row_max > eps,
    )
    support_norm = np.clip(support_norm, 0.0, 1.0)

    if support_power != 1.0:
        support_norm = np.power(support_norm, float(support_power)).astype(np.float32)

    # Optional floor avoids deleting all transferred edges when anchor support is sparse.
    support_floor = float(np.clip(support_floor, 0.0, 1.0))
    support_gate = support_floor + (1.0 - support_floor) * support_norm

    R = A_trans * support_gate
    R = keep_topk_per_row(R, residual_topk)
    return R.astype(np.float32)
def build_full_transfer_graph(
    G_anchor,
    A_trans,
    rel_missing,
    mask_target,
    gamma=0.5,
    use_rel_graph_mix=True,
    use_rel_fusion_alpha=True,
):
    G_anchor = np.asarray(G_anchor, dtype=np.float32)
    A_trans = np.asarray(A_trans, dtype=np.float32)
    rel_missing = np.asarray(rel_missing, dtype=np.float32).reshape(-1)
    mask_target = np.asarray(mask_target, dtype=np.float32).reshape(-1)

    plain_missing = 1.0 - mask_target
    gamma_i = gamma * rel_missing.reshape(-1, 1) if use_rel_graph_mix else gamma * plain_missing.reshape(-1, 1)

    if use_rel_fusion_alpha:
        graph_conf = mask_target + (1.0 - mask_target) * rel_missing
    else:
        graph_conf = np.ones_like(mask_target, dtype=np.float32)

    G_final = row_normalize((1.0 - gamma_i) * G_anchor + gamma_i * A_trans)
    return G_final.astype(np.float32), np.clip(graph_conf, 0.0, 1.0).astype(np.float32)


def build_residual_transfer_graph(
    G_anchor,
    A_trans,
    rel_missing,
    mask_target,
    residual_topk=10,
    residual_scale=0.35,
    residual_use_only_missing=True,
    residual_min_conf=0.0,
    residual_keep_self=False,
    residual_margin_base=0.0,
    residual_margin_adaptive=False,
    rgt_ablation_mode="full_rgt",
    residual_graph_conf_floor=0.0,
    residual_fusion_conf_floor=0.0,
    residual_use_reliability_in_fusion=True,
    residual_margin_strength=0.0,
):
    """Build the final anchor-supported residual transfer graph.

    Public-release policy:
      - only the final RGT-IMVC graph is retained;
      - no ablation graph variants are exposed;
      - transfer reliability is used for missing-view fusion confidence, not as
        a graph-side residual injection gate.
    """
    G_anchor = np.asarray(G_anchor, dtype=np.float32)
    A_trans = np.asarray(A_trans, dtype=np.float32)
    rel_missing = np.asarray(rel_missing, dtype=np.float32).reshape(-1)
    mask_target = np.asarray(mask_target, dtype=np.float32).reshape(-1)

    missing_gate = (1.0 - mask_target) if residual_use_only_missing else np.ones_like(mask_target, dtype=np.float32)

    R = build_anchor_supported_residual(
        A_trans=A_trans,
        G_anchor=G_anchor,
        residual_topk=residual_topk,
        support_floor=0.05,
        support_power=1.0,
    )
    if not residual_keep_self:
        np.fill_diagonal(R, 0.0)
    R = symmetrize_max(R)

    node_gate = residual_scale * missing_gate
    R_weighted = symmetrize_max(R * node_gate[:, None])
    G_final = row_normalize(G_anchor + R_weighted)

    if residual_use_reliability_in_fusion:
        rel_gate = np.clip(rel_missing, residual_min_conf, 1.0).astype(np.float32)
        residual_fusion_conf_floor = float(np.clip(residual_fusion_conf_floor, 0.0, 1.0))
        fusion_missing_conf = residual_fusion_conf_floor + (1.0 - residual_fusion_conf_floor) * rel_gate
    else:
        fusion_missing_conf = np.ones_like(mask_target, dtype=np.float32)

    graph_conf = mask_target + (1.0 - mask_target) * np.clip(fusion_missing_conf, 0.0, 1.0)

    return (
        R.astype(np.float32),
        R_weighted.astype(np.float32),
        G_final.astype(np.float32),
        np.clip(graph_conf, 0.0, 1.0).astype(np.float32),
    )

def build_view_graph_variants_missing_aware(
    X_list,
    mask,
    target_view,
    K_neigs=[10],
    K_neigs_graph=[10, 20, 30],
    is_probH=True,
    m_prob=1,
    transfer_k=8,
    topk_target=10,
    tau=1.0,
    gamma=0.5,
    rel_weights=None,
    use_rel_graph_mix=True,
    use_rel_fusion_alpha=True,
    inject_mask=None,
    residual_topk=10,
    residual_scale=0.35,
    residual_use_only_missing=True,
    residual_min_conf=0.0,
    residual_margin_base=0.0,
    residual_margin_adaptive=False,
    residual_graph_conf_floor=0.0,
    residual_fusion_conf_floor=0.0,
    residual_use_reliability_in_fusion=True,
    residual_margin_strength=0.0,
    graph_scale=0.30,
    rgt_ablation_mode="full_rgt",
    graph_topk=10,
    graph_use_conf_alpha=False,
    proto_consistency_weight=0.20,
    edge_mutual_topk=10,
    edge_shared_nn_topk=10,
    edge_shared_nn_min=2,
    edge_conf_combination='product',
    history_state=None,
):
    X_target = X_list[target_view]
    mask_target = np.asarray(mask)[:, target_view]

    H_obs = construct_H_with_KNN_masked(
        X_target, mask_target, K_neigs=K_neigs, is_probH=is_probH, m_prob=m_prob
    )
    if H_obs.shape[1] > 0:
        G_obs = generate_G_from_H(H_obs).astype(np.float32)
    else:
        G_obs = np.zeros((X_target.shape[0], X_target.shape[0]), dtype=np.float32)
    G_obs = row_normalize(np.nan_to_num(G_obs, nan=0.0, posinf=0.0, neginf=0.0))

    A_trans, A_edge_rel, rel_full, rel_missing, rel_detail, history_state = estimate_transfer_reliability_for_view(
        X_list=X_list,
        mask=mask,
        target_view=target_view,
        transfer_k=transfer_k,
        topk_target=topk_target,
        tau=tau,
        rel_weights=rel_weights,
        inject_mask=inject_mask,
        proto_consistency_weight=proto_consistency_weight,
        edge_mutual_topk=edge_mutual_topk,
        edge_shared_nn_topk=edge_shared_nn_topk,
        edge_shared_nn_min=edge_shared_nn_min,
        edge_conf_combination=edge_conf_combination,
        history_state=history_state,
    )

    G_base = G_obs.astype(np.float32)
    graph_conf_base = mask_target.copy().astype(np.float32)

    G_graph, graph_conf_graph, A_graph_enh = build_graph_only_enhanced_graph(
        X_target=X_target,
        mask_target=mask_target,
        G_obs=G_obs,
        K_neigs_graph=K_neigs_graph,
        is_probH=is_probH,
        m_prob=m_prob,
        graph_scale=graph_scale,
        graph_use_conf_alpha=graph_use_conf_alpha,
        rel_full=rel_full,
    )

    G_full_transfer, graph_conf_full = build_full_transfer_graph(
        G_anchor=G_graph,
        A_trans=A_trans,
        rel_missing=rel_missing,
        mask_target=mask_target,
        gamma=gamma,
        use_rel_graph_mix=use_rel_graph_mix,
        use_rel_fusion_alpha=use_rel_fusion_alpha,
    )

    R_trans, R_weighted, G_residual_transfer, graph_conf_residual = build_residual_transfer_graph(
        G_anchor=G_graph,
        A_trans=A_trans,
        rel_missing=rel_missing,
        mask_target=mask_target,
        residual_topk=residual_topk,
        residual_scale=residual_scale,
        residual_use_only_missing=residual_use_only_missing,
        residual_min_conf=residual_min_conf,
        residual_margin_base=residual_margin_base,
        residual_margin_adaptive=residual_margin_adaptive,
        rgt_ablation_mode=rgt_ablation_mode,
        residual_graph_conf_floor=residual_graph_conf_floor,
        residual_fusion_conf_floor=residual_fusion_conf_floor,
        residual_use_reliability_in_fusion=residual_use_reliability_in_fusion,
        residual_margin_strength=residual_margin_strength,
    )

    return {
        'H_obs': H_obs.astype(np.float32),
        'G_base': G_base,
        'graph_conf_base': graph_conf_base.astype(np.float32),
        'G_obs': G_obs.astype(np.float32),
        'G_graph': G_graph.astype(np.float32),
        'graph_conf_graph': graph_conf_graph.astype(np.float32),
        'A_graph_enh': A_graph_enh.astype(np.float32),
        'G_full_transfer': G_full_transfer.astype(np.float32),
        'graph_conf_full_transfer': graph_conf_full.astype(np.float32),
        'G_residual_transfer': G_residual_transfer.astype(np.float32),
        'graph_conf_residual': graph_conf_residual.astype(np.float32),
        'A_trans': A_trans.astype(np.float32),
        'A_edge_rel': A_edge_rel.astype(np.float32),
        'A_edge_rel_full': A_edge_rel.astype(np.float32),
        'A_edge_rel_residual': A_edge_rel.astype(np.float32),
        'A_edge_prior_full': A_trans.astype(np.float32),
        'A_edge_prior_residual': R_weighted.astype(np.float32),
        'R_trans': R_trans.astype(np.float32),
        'R_weighted': R_weighted.astype(np.float32),
        'transfer_conf_full': rel_full.astype(np.float32),
        'transfer_conf_full_transfer': rel_full.astype(np.float32),
        'transfer_conf_residual': rel_missing.astype(np.float32),
        'transfer_conf_missing': rel_missing.astype(np.float32),
        'transfer_detail': rel_detail,
        'transfer_detail_full': rel_detail,
        'transfer_detail_residual': rel_detail,
        'history_state': history_state,
    }


def build_pseudo_transfer_diagnostic_for_view(
    X_list,
    mask,
    target_view,
    transfer_k=8,
    topk_target=10,
    tau=1.0,
    rel_weights=None,
    proto_consistency_weight=0.20,
    edge_mutual_topk=10,
    edge_shared_nn_topk=10,
    edge_shared_nn_min=2,
    edge_conf_combination='product',
):
    visible_mask = (np.asarray(mask)[:, target_view] > 0).astype(np.float32)

    A_trans, A_edge_rel, rel_full, rel_missing, rel_detail, _ = estimate_transfer_reliability_for_view(
        X_list=X_list,
        mask=mask,
        target_view=target_view,
        transfer_k=transfer_k,
        topk_target=topk_target,
        tau=tau,
        rel_weights=rel_weights,
        inject_mask=visible_mask,
        proto_consistency_weight=proto_consistency_weight,
        edge_mutual_topk=edge_mutual_topk,
        edge_shared_nn_topk=edge_shared_nn_topk,
        edge_shared_nn_min=edge_shared_nn_min,
        edge_conf_combination=edge_conf_combination,
        history_state=None,
    )
    return {
        'A_trans_diag': A_trans.astype(np.float32),
        'A_edge_rel_diag': np.clip(A_edge_rel, 0.0, 1.0).astype(np.float32),
        'transfer_conf_full_diag': rel_full.astype(np.float32),
        'transfer_conf_missing_diag': rel_missing.astype(np.float32),
        'transfer_detail_diag': rel_detail,
    }


def build_view_hypergraph_missing_aware(
    X_list,
    mask,
    target_view,
    K_neigs=[10],
    K_neigs_graph=[10, 20, 30],
    is_probH=True,
    m_prob=1,
    transfer_k=8,
    topk_target=10,
    tau=1.0,
    gamma=0.5,
    rel_weights=None,
    use_rel_graph_mix=True,
    use_rel_fusion_alpha=True,
    inject_mask=None,
    use_residual_transfer=True,
    residual_topk=10,
    residual_scale=0.35,
    residual_use_only_missing=True,
    residual_min_conf=0.0,
    residual_margin_base=0.0,
    residual_margin_adaptive=False,
    residual_graph_conf_floor=0.0,
    residual_fusion_conf_floor=0.0,
    residual_use_reliability_in_fusion=True,
    residual_margin_strength=0.0,
    graph_scale=0.30,
    rgt_ablation_mode="full_rgt",
    graph_topk=10,
    graph_use_conf_alpha=False,
    proto_consistency_weight=0.20,
    edge_mutual_topk=10,
    edge_shared_nn_topk=10,
    edge_shared_nn_min=2,
    edge_conf_combination='product',
    history_state=None,
):
    pack = build_view_graph_variants_missing_aware(
        X_list=X_list,
        mask=mask,
        target_view=target_view,
        K_neigs=K_neigs,
        K_neigs_graph=K_neigs_graph,
        is_probH=is_probH,
        m_prob=m_prob,
        transfer_k=transfer_k,
        topk_target=topk_target,
        tau=tau,
        gamma=gamma,
        rel_weights=rel_weights,
        use_rel_graph_mix=use_rel_graph_mix,
        use_rel_fusion_alpha=use_rel_fusion_alpha,
        inject_mask=inject_mask,
        residual_topk=residual_topk,
        residual_scale=residual_scale,
        residual_use_only_missing=residual_use_only_missing,
        residual_min_conf=residual_min_conf,
        residual_margin_base=residual_margin_base,
        residual_margin_adaptive=residual_margin_adaptive,
        residual_graph_conf_floor=residual_graph_conf_floor,
        residual_fusion_conf_floor=residual_fusion_conf_floor,
        residual_use_reliability_in_fusion=residual_use_reliability_in_fusion,
        residual_margin_strength=residual_margin_strength,
        rgt_ablation_mode=rgt_ablation_mode,
        graph_scale=graph_scale,
        graph_topk=graph_topk,
        graph_use_conf_alpha=graph_use_conf_alpha,
        proto_consistency_weight=proto_consistency_weight,
        edge_mutual_topk=edge_mutual_topk,
        edge_shared_nn_topk=edge_shared_nn_topk,
        edge_shared_nn_min=edge_shared_nn_min,
        edge_conf_combination=edge_conf_combination,
        history_state=history_state,
    )

    if use_residual_transfer:
        G_final = pack['G_residual_transfer']
        graph_conf = pack['graph_conf_residual']
        A_edge_prior = pack['A_edge_prior_residual']
    else:
        G_final = pack['G_full_transfer']
        graph_conf = pack['graph_conf_full_transfer']
        A_edge_prior = pack['A_edge_prior_full']

    return {
        'H_obs': pack['H_obs'],
        'G_base': pack['G_base'],
        'graph_conf_base': pack['graph_conf_base'],
        'G_obs': pack['G_obs'],
        'A_trans': pack['A_trans'],
        'A_edge_rel': pack['A_edge_rel'],
        'A_edge_rel_full': pack['A_edge_rel_full'],
        'A_edge_rel_residual': pack['A_edge_rel_residual'],
        'A_edge_prior': A_edge_prior,
        'A_edge_prior_full': pack['A_edge_prior_full'],
        'A_edge_prior_residual': pack['A_edge_prior_residual'],
        'R_trans': pack['R_trans'],
        'R_weighted': pack['R_weighted'],
        'G_final': G_final,
        'graph_conf': graph_conf,
        'transfer_conf_full': pack['transfer_conf_full'],
        'transfer_conf_full_transfer': pack['transfer_conf_full_transfer'],
        'transfer_conf_residual': pack['transfer_conf_residual'],
        'transfer_conf_missing': pack['transfer_conf_missing'],
        'transfer_detail': pack['transfer_detail'],
        'transfer_detail_full': pack['transfer_detail_full'],
        'transfer_detail_residual': pack['transfer_detail_residual'],
        'history_state': pack['history_state'],
        'G_graph': pack['G_graph'],
        'G_full_transfer': pack['G_full_transfer'],
        'G_residual_transfer': pack['G_residual_transfer'],
        'graph_conf_graph': pack['graph_conf_graph'],
        'graph_conf_full_transfer': pack['graph_conf_full_transfer'],
        'graph_conf_residual': pack['graph_conf_residual'],
    }
