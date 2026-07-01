import numpy as np
import scipy.io as sio
import h5py


# =========================
# Common data utilities
# =========================

def standardize_train_matrix(X):
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((X - mean) / std).astype(np.float32)


def text_tfidf_l2_matrix(X):
    X = np.asarray(X, dtype=np.float32)
    X = np.maximum(X, 0.0)
    X = np.log1p(X)
    df = (X > 0).sum(axis=0, keepdims=True).astype(np.float32)
    idf = np.log((1.0 + X.shape[0]) / (1.0 + df)) + 1.0
    X = X * idf
    row_norm = np.linalg.norm(X, axis=1, keepdims=True)
    row_norm = np.where(row_norm < 1e-8, 1.0, row_norm)
    return (X / row_norm).astype(np.float32)


def relabel_to_zero_base(y):
    y = np.asarray(y).squeeze()
    unique_labels = np.unique(y)
    label_map = {old: new for new, old in enumerate(unique_labels)}
    return np.array([label_map[v] for v in y], dtype=np.int64)


def _first_existing_key(mat, candidates):
    for key in candidates:
        if key in mat:
            return key
    return None


def _ensure_samples_first(Xv, n_samples, dataset_name, view_name):
    Xv = np.asarray(Xv, dtype=np.float32)
    if Xv.ndim != 2:
        raise ValueError(f'[{dataset_name}] {view_name} is not 2D: shape={Xv.shape}')
    if Xv.shape[0] == n_samples:
        return Xv
    if Xv.shape[1] == n_samples:
        return Xv.T.astype(np.float32)
    raise ValueError(f'[{dataset_name}] {view_name} shape={Xv.shape} incompatible with n_samples={n_samples}')


def _create_freecsl_style_missing_mask(num_samples, num_views, missing_rate, seed=42):
    """
    FreeCSL-style missing protocol.

    Semantics:
      - missing_rate controls the ratio of incomplete samples, not the
        global entry-missing ratio.
      - A random (1 - missing_rate) portion of samples keeps all views.
      - The remaining samples randomly drop (num_views - 1) view indices
        with replacement, matching the uploaded FreeCSL dataloader.
      - Each sample keeps at least one visible view.

    This replaces the previous sample_level_uniform / exact_budget /
    independent_viewwise protocols to keep the experiment protocol aligned
    with the reference code.
    """
    missing_rate = float(missing_rate)
    missing_rate = min(max(missing_rate, 0.0), 1.0)

    mask = np.ones((num_samples, num_views), dtype=np.float32)
    if num_views <= 1 or missing_rate <= 0.0:
        return mask

    rng = np.random.default_rng(int(seed))

    # The reference code keeps the first int((1 - mr) * N) samples complete
    # after shuffling. Here we use an explicit permutation so the complete
    # subset is random even if the raw dataset is label-sorted.
    complete_count = int((1.0 - missing_rate) * num_samples)
    complete_count = max(0, min(num_samples, complete_count))
    perm = rng.permutation(num_samples)
    incomplete_idx = perm[complete_count:]

    for i in incomplete_idx:
        # Match: np.random.randint(0, high=view_num, size=view_num - 1).
        # Replacement is intentional.
        miss_views = rng.integers(0, num_views, size=num_views - 1)
        mask[i, miss_views] = 0.0

        # Safety guard: avoid invalid all-missing rows if this code is changed later.
        if mask[i].sum() <= 0:
            restore_v = int(rng.integers(0, num_views))
            mask[i, restore_v] = 1.0

    return mask.astype(np.float32)


def create_missing_mask_multiview(num_samples, miss_ratios, rng=None):
    """Backward-compatible wrapper."""
    miss_ratios = np.asarray(miss_ratios, dtype=np.float64).reshape(-1)
    if miss_ratios.size == 0:
        raise ValueError('miss_ratios must contain at least one value')
    seed = 42
    if rng is not None:
        try:
            seed = int(rng.integers(0, 2**31 - 1))
        except Exception:
            seed = 42
    return _create_freecsl_style_missing_mask(
        num_samples=num_samples,
        num_views=len(miss_ratios),
        missing_rate=float(miss_ratios[0]),
        seed=seed,
    )


def build_missing_mask(num_samples, num_views, missing_cfg, seed=42):
    """
    Build missing mask using only the FreeCSL-style protocol.

    The previous protocols are intentionally removed. The configured
    missing.rate is now interpreted as incomplete-sample ratio, consistent
    with get_mask(view_num, alldata_len, missing_rate).
    """
    if missing_cfg is None or not missing_cfg.get('enabled', False):
        return np.ones((num_samples, num_views), dtype=np.float32)

    rate = float(missing_cfg.get('rate', 0.5))
    return _create_freecsl_style_missing_mask(
        num_samples=num_samples,
        num_views=num_views,
        missing_rate=rate,
        seed=seed,
    )


def apply_missing_to_features(X_list, mask):
    assert mask.ndim == 2
    assert len(X_list) == mask.shape[1]

    X_masked = []
    for v, Xv in enumerate(X_list):
        Xv_new = Xv.copy()
        miss_idx = (mask[:, v] == 0)
        Xv_new[miss_idx] = 0.0
        X_masked.append(Xv_new.astype(np.float32))
    return X_masked


def summarize_dataset(X_list, mask, y):
    print('[DataSummary]')
    for v, X in enumerate(X_list):
        missing_ratio = 1.0 - mask[:, v].mean()
        print(f'  View {v}: X shape={X.shape}, missing ratio={missing_ratio:.3f}')

    overall_missing_ratio = 1.0 - mask.mean()
    all_visible_ratio = np.mean(mask.sum(axis=1) == mask.shape[1])
    visible_count_hist = np.bincount(mask.sum(axis=1).astype(np.int64), minlength=mask.shape[1] + 1)
    class_counts = np.bincount(y)

    print(f'  Overall entry-missing ratio={overall_missing_ratio:.3f}')
    print(f'  All-visible ratio={all_visible_ratio:.3f}')
    print(f'  Visible-view-count histogram={visible_count_hist.tolist()}')
    print(f'  Class counts={class_counts.tolist()}')


# =========================
# Dataset loaders
# =========================

def load_msrc_v1_data(mat_path, seed=42, missing_cfg=None):
    mat = sio.loadmat(mat_path)

    X_list = [
        mat['msr1'].astype(np.float32),
        mat['msr2'].astype(np.float32),
        mat['msr3'].astype(np.float32),
        mat['msr4'].astype(np.float32),
        mat['msr5'].astype(np.float32),
    ]
    y = relabel_to_zero_base(mat['truth'])
    X_list = [standardize_train_matrix(X) for X in X_list]

    n_samples = len(y)
    num_views = len(X_list)
    mask = build_missing_mask(n_samples, num_views, missing_cfg, seed)
    return X_list, mask, y


def load_Caltech101_7_data(mat_path, seed=42, missing_cfg=None):
    with h5py.File(mat_path, 'r') as data:
        y = np.array(data['Y'], dtype=np.float32).reshape(-1)
        y = relabel_to_zero_base(y)
        n_samples = len(y)

        x_refs = data['X']
        num_views = x_refs.shape[1]
        X_list = []
        for i in range(num_views):
            ref = x_refs[0, i]
            Xv = np.array(data[ref], dtype=np.float32)
            if Xv.ndim != 2:
                raise ValueError(f'[Caltech101_7] view {i} is not 2D: shape={Xv.shape}')
            if Xv.shape[1] == n_samples:
                Xv = Xv.T
            elif Xv.shape[0] != n_samples:
                raise ValueError(f'[Caltech101_7] view {i} shape={Xv.shape} incompatible with n_samples={n_samples}')
            X_list.append(standardize_train_matrix(Xv))

    mask = build_missing_mask(n_samples, len(X_list), missing_cfg, seed)
    return X_list, mask, y


def load_Scene_15_data(mat_path, seed=42, missing_cfg=None):
    mat = sio.loadmat(mat_path)
    X = mat['X']
    Y = mat['Y']
    y = relabel_to_zero_base(Y)
    n_samples = len(y)
    views = X.squeeze()

    X_list = []
    for i, v in enumerate(views):
        Xv = np.asarray(v, dtype=np.float32)
        if Xv.ndim != 2:
            raise ValueError(f'[Scene_15] view {i} is not 2D: shape={Xv.shape}')
        if Xv.shape[0] == n_samples:
            pass
        elif Xv.shape[1] == n_samples:
            Xv = Xv.T
        else:
            raise ValueError(f'[Scene_15] view {i} shape={Xv.shape} incompatible with n_samples={n_samples}')
        X_list.append(standardize_train_matrix(Xv))

    mask = build_missing_mask(n_samples, len(X_list), missing_cfg, seed)
    return X_list, mask, y


def load_LandUse_21_mat_data(mat_path, seed=42, missing_cfg=None):
    mat = sio.loadmat(mat_path)
    X = mat['X']
    Y = mat['Y']
    y = relabel_to_zero_base(Y)

    views = X.squeeze()
    X_list = [standardize_train_matrix(np.asarray(v, dtype=np.float32)) for v in views]

    n_samples = len(y)
    mask = build_missing_mask(n_samples, len(X_list), missing_cfg, seed)
    return X_list, mask, y


def load_HandWritten_mat_data(mat_path, seed=42, missing_cfg=None):
    mat = sio.loadmat(mat_path)
    X = mat['X']
    Y = mat['Y']
    y = relabel_to_zero_base(Y)
    n_samples = len(y)

    views = X.squeeze()
    X_list = []
    for i, v in enumerate(views):
        Xv = np.asarray(v, dtype=np.float32)
        if Xv.ndim != 2:
            raise ValueError(f'[HandWritten] view {i} is not 2D: shape={Xv.shape}')
        if Xv.shape[0] == n_samples:
            pass
        elif Xv.shape[1] == n_samples:
            Xv = Xv.T
        else:
            raise ValueError(f'[HandWritten] view {i} shape={Xv.shape} incompatible with n_samples={n_samples}')
        X_list.append(standardize_train_matrix(Xv))

    mask = build_missing_mask(n_samples, len(X_list), missing_cfg, seed)
    return X_list, mask, y


def load_ALOI_100_mat_data(mat_path, seed=42, missing_cfg=None):
    mat = sio.loadmat(mat_path)
    X_list = [
        np.asarray(mat['X1'], dtype=np.float32),
        np.asarray(mat['X2'], dtype=np.float32),
        np.asarray(mat['X3'], dtype=np.float32),
        np.asarray(mat['X4'], dtype=np.float32),
    ]
    y = relabel_to_zero_base(mat['Y'])
    X_list = [standardize_train_matrix(X) for X in X_list]
    n_samples = len(y)
    mask = build_missing_mask(n_samples, len(X_list), missing_cfg, seed)
    return X_list, mask, y


def _triplet_to_dense(A, n_samples):
    A = np.asarray(A, dtype=np.float64)
    assert A.ndim == 2 and A.shape[1] == 3, f'Expected (nnz, 3), got {A.shape}'

    rows = A[:, 0]
    cols = A[:, 1]
    vals = A[:, 2]

    row_min, row_max = int(rows.min()), int(rows.max())
    col_min, col_max = int(cols.min()), int(cols.max())

    if row_min == 1 and row_max == n_samples:
        rows = rows.astype(np.int64) - 1
    elif row_min == 0 and row_max == n_samples - 1:
        rows = rows.astype(np.int64)
    else:
        raise ValueError(f'Unexpected row range: min={row_min}, max={row_max}, n_samples={n_samples}')

    if col_min == 1:
        cols = cols.astype(np.int64) - 1
        n_features = int(col_max)
    elif col_min == 0:
        cols = cols.astype(np.int64)
        n_features = int(col_max) + 1
    else:
        raise ValueError(f'Unexpected col range: min={col_min}, max={col_max}')

    X = np.zeros((n_samples, n_features), dtype=np.float32)
    X[rows, cols] = vals.astype(np.float32)
    return X


def load_Reuters_mat_data(mat_path, seed=42, missing_cfg=None):
    mat = sio.loadmat(mat_path)
    y = relabel_to_zero_base(mat['truth'])
    n_samples = len(y)

    view_names = ['EN_EN_sample', 'EN_FR_sample', 'EN_GR_sample', 'EN_IT_sample', 'EN_SP_sample']
    X_list = []
    for name in view_names:
        Xv = _triplet_to_dense(mat[name], n_samples)
        X_list.append(text_tfidf_l2_matrix(Xv))

    mask = build_missing_mask(n_samples, len(X_list), missing_cfg, seed)
    return X_list, mask, y


def load_100Leaves_mat_data(mat_path, seed=42, missing_cfg=None):
    mat = sio.loadmat(mat_path)
    X = mat['X']
    y = mat['Y'].squeeze().astype(np.int64)
    if y.min() == 1:
        y = y - 1

    X_list = []
    n = len(y)
    for i in range(X.shape[1]):
        Xi = np.asarray(X[0, i], dtype=np.float32)
        assert Xi.shape[0] == n, f'View {i} sample mismatch: {Xi.shape} vs n={n}'
        X_list.append(Xi)

    X_list = [standardize_train_matrix(Xv) for Xv in X_list]
    mask = build_missing_mask(n, len(X_list), missing_cfg, seed)
    return X_list, mask, y


def load_BDGP_mat_data(mat_path, seed=42, missing_cfg=None):
    mat = sio.loadmat(mat_path)
    X1 = standardize_train_matrix(np.asarray(mat['X1'], dtype=np.float32))
    X2 = standardize_train_matrix(np.asarray(mat['X2'], dtype=np.float32))
    y = relabel_to_zero_base(mat['Y'])
    X_list = [X1, X2]
    n_samples = len(y)
    mask = build_missing_mask(n_samples, len(X_list), missing_cfg, seed)
    return X_list, mask, y


def load_CUB_mat_data(mat_path, seed=42, missing_cfg=None):
    mat = sio.loadmat(mat_path)

    y_key = _first_existing_key(mat, ['Y', 'y', 'gt', 'label', 'labels', 'truth'])
    if y_key is None:
        raise ValueError('[CUB] label key not found. Expected one of Y/y/gt/label/labels/truth')
    y = relabel_to_zero_base(mat[y_key])
    n_samples = len(y)

    x_candidates = ['X', 'x', 'Xs', 'features']
    x_key = _first_existing_key(mat, x_candidates)

    X_list = []
    if x_key is not None:
        X_obj = mat[x_key]
        if isinstance(X_obj, np.ndarray) and X_obj.dtype == object:
            for i, v in enumerate(X_obj.squeeze()):
                Xv = _ensure_samples_first(v, n_samples, 'CUB', f'view_{i}')
                X_list.append(standardize_train_matrix(Xv))
        else:
            Xv = _ensure_samples_first(X_obj, n_samples, 'CUB', x_key)
            X_list.append(standardize_train_matrix(Xv))

    if len(X_list) == 0:
        ignore_keys = {'__header__', '__version__', '__globals__', y_key}
        feature_keys = [k for k in mat.keys() if k not in ignore_keys]
        preferred_order = [
            'X1', 'X2', 'fea1', 'fea2', 'img', 'text', 'googlenet', 'doc2vec', 'v1', 'v2'
        ]
        ordered_keys = [k for k in preferred_order if k in feature_keys]
        ordered_keys += [k for k in feature_keys if k not in ordered_keys]

        for key in ordered_keys:
            try:
                Xv = _ensure_samples_first(mat[key], n_samples, 'CUB', key)
                X_list.append(standardize_train_matrix(Xv))
            except Exception:
                continue

    if len(X_list) < 2:
        raise ValueError(f'[CUB] expected at least 2 usable views, got {len(X_list)}')

    mask = build_missing_mask(n_samples, len(X_list), missing_cfg, seed)
    return X_list, mask, y


def load_cell_multiview_mat_data(mat_path, seed=42, missing_cfg=None, dataset_name='CellMV'):
    mat = sio.loadmat(mat_path)

    x_key = _first_existing_key(mat, ['X', 'x', 'Xs', 'features', 'data'])
    if x_key is None:
        raise ValueError(f'[{dataset_name}] feature key not found. Expected one of X/x/Xs/features/data')

    y_key = _first_existing_key(mat, ['Y', 'y', 'gt', 'label', 'labels', 'truth'])
    if y_key is None:
        raise ValueError(f'[{dataset_name}] label key not found. Expected one of Y/y/gt/label/labels/truth')

    y = relabel_to_zero_base(mat[y_key])
    n_samples = len(y)
    X_obj = mat[x_key]
    text_like = dataset_name in {'3Sources', 'BBCSport', 'WebKB'}

    X_list = []
    if isinstance(X_obj, np.ndarray) and X_obj.dtype == object:
        views = X_obj.squeeze()
        for i, v in enumerate(views):
            Xv = _ensure_samples_first(v, n_samples, dataset_name, f'view_{i}')
            if text_like:
                X_list.append(text_tfidf_l2_matrix(Xv))
            else:
                X_list.append(standardize_train_matrix(Xv))
    else:
        Xv = _ensure_samples_first(X_obj, n_samples, dataset_name, x_key)
        if text_like:
            X_list.append(text_tfidf_l2_matrix(Xv))
        else:
            X_list.append(standardize_train_matrix(Xv))

    if len(X_list) < 2:
        raise ValueError(f'[{dataset_name}] expected at least 2 usable views, got {len(X_list)}')

    mask = build_missing_mask(n_samples, len(X_list), missing_cfg, seed)
    return X_list, mask, y


def load_3Sources_mat_data(mat_path, seed=42, missing_cfg=None):
    return load_cell_multiview_mat_data(mat_path, seed, missing_cfg, dataset_name='3Sources')


def load_BBCSport_mat_data(mat_path, seed=42, missing_cfg=None):
    return load_cell_multiview_mat_data(mat_path, seed, missing_cfg, dataset_name='BBCSport')


def load_UCI_mat_data(mat_path, seed=42, missing_cfg=None):
    return load_cell_multiview_mat_data(mat_path, seed, missing_cfg, dataset_name='UCI')


def load_WebKB_mat_data(mat_path, seed=42, missing_cfg=None):
    return load_cell_multiview_mat_data(mat_path, seed, missing_cfg, dataset_name='WebKB')


def load_Yale_mat_data(mat_path, seed=42, missing_cfg=None):
    return load_cell_multiview_mat_data(mat_path, seed, missing_cfg, dataset_name='Yale')


# =========================
# Dataset registry
# =========================

DATASET_REGISTRY = {
    'MSRC_v1': {'loader': load_msrc_v1_data, 'default_path': 'data/MSRC_v1.mat'},
    'Caltech101_7': {'loader': load_Caltech101_7_data, 'default_path': 'data/Caltech101_7.mat'},
    'HandWritten': {'loader': load_HandWritten_mat_data, 'default_path': 'data/handwritten-5view.mat'},
    'Scene_15': {'loader': load_Scene_15_data, 'default_path': 'data/Scene_15.mat'},
    'ALOI_100': {'loader': load_ALOI_100_mat_data, 'default_path': 'data/ALOI_100_converted.mat'},
    'LandUse_21': {'loader': load_LandUse_21_mat_data, 'default_path': 'data/LandUse_21.mat'},
    '100Leaves': {'loader': load_100Leaves_mat_data, 'default_path': 'data/100leaves.mat'},
    'BDGP': {'loader': load_BDGP_mat_data, 'default_path': 'data/BDGP.mat'},
    'Reuters': {'loader': load_Reuters_mat_data, 'default_path': 'data/Reuters.mat'},
    'CUB': {'loader': load_CUB_mat_data, 'default_path': 'data/cub_googlenet_doc2vec_c10.mat'},
    '3Sources': {'loader': load_3Sources_mat_data, 'default_path': 'data/3Sources.mat'},
    'BBCSport': {'loader': load_BBCSport_mat_data, 'default_path': 'data/BBCSport.mat'},
    'UCI': {'loader': load_UCI_mat_data, 'default_path': 'data/UCI.mat'},
    'WebKB': {'loader': load_WebKB_mat_data, 'default_path': 'data/WebKB.mat'},
    'Yale': {'loader': load_Yale_mat_data, 'default_path': 'data/Yale.mat'},
    'bdgp': {'loader': load_BDGP_mat_data, 'default_path': 'data/BDGP.mat'},
    'reuters': {'loader': load_Reuters_mat_data, 'default_path': 'data/Reuters.mat'},
    'cub': {'loader': load_CUB_mat_data, 'default_path': 'data/cub_googlenet_doc2vec_c10.mat'},
    'cub_googlenet_doc2vec_c10': {'loader': load_CUB_mat_data, 'default_path': 'data/cub_googlenet_doc2vec_c10.mat'},
    '3sources': {'loader': load_3Sources_mat_data, 'default_path': 'data/3Sources.mat'},
    'bbcsport': {'loader': load_BBCSport_mat_data, 'default_path': 'data/BBCSport.mat'},
    'uci': {'loader': load_UCI_mat_data, 'default_path': 'data/UCI.mat'},
    'webkb': {'loader': load_WebKB_mat_data, 'default_path': 'data/WebKB.mat'},
    'yale': {'loader': load_Yale_mat_data, 'default_path': 'data/Yale.mat'},
}


def load_dataset(name, seed=42, missing_cfg=None, data_path=None):
    if name not in DATASET_REGISTRY:
        raise ValueError(f'Unknown dataset: {name}')

    entry = DATASET_REGISTRY[name]
    loader = entry['loader']
    path = data_path or entry['default_path']
    return loader(mat_path=path, seed=seed, missing_cfg=missing_cfg)
