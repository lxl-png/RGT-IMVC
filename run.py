import argparse
import copy
import csv
import json
import os
from statistics import mean, pstdev
from typing import Any, Dict, List, Tuple

import torch

from configure import get_default_config
from models.model import IMVHGNN
from utils.trainer import prepare_training_data, run_train_imvc, set_missing_rate, set_seed


# 数据集名称映射：兼容命令行中的大小写和常见写法。
DATASET_ALIASES = {
    '100leaves': '100Leaves',
    '100Leaves': '100Leaves',
    'handwritten': 'HandWritten',
    'Handwritten': 'HandWritten',
    'HandWritten': 'HandWritten',
    'bdgp': 'BDGP',
    'BDGP': 'BDGP',
    'uci': 'UCI',
    'UCI': 'UCI',
}


def normalize_dataset_name(name: str) -> str:
    """统一数据集名称，避免大小写不一致导致读取失败。"""
    name = str(name).strip()
    return DATASET_ALIASES.get(name, DATASET_ALIASES.get(name.lower(), name))


def parse_csv_list(value: Any, cast=str) -> List:
    """解析逗号分隔参数，例如 'UCI,BDGP' 或 '0.1,0.3,0.5'。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [cast(x) for x in value]
    text = str(value).strip()
    if not text:
        return []
    return [cast(x.strip()) for x in text.split(',') if x.strip()]


def safe_name(text: str) -> str:
    """将实验标签转换为安全文件名。"""
    text = str(text)
    for ch in ['/', '\\', ':', ' ', '\t', '\n', '|']:
        text = text.replace(ch, '_')
    return text


def make_output_dir(path: str) -> None:
    """创建输出目录；目录已存在时不报错。"""
    if path:
        os.makedirs(path, exist_ok=True)


def force_full_model_config(config: Dict) -> Dict:
    """固定为最终 RGT-IMVC 模型配置。
    """
    cfg = copy.deepcopy(config)
    train = cfg.setdefault('training', {})
    train['graph_mode'] = 'residual_transfer'
    train['use_rel_graph'] = True
    train['use_rel_transfer'] = True
    train['rgt_ablation_mode'] = 'full_rgt'
    train['early_stop_patience'] = 0
    train['residual_margin_base'] = 0.0
    train['residual_margin_strength'] = 0.0
    train['residual_margin_adaptive'] = False
    return cfg


def run_single_experiment(config: Dict) -> Tuple[Dict, List[Dict]]:
    """运行单次实验：准备数据、建立模型、训练并返回最佳结果。"""
    cfg = copy.deepcopy(config)
    seed = int(cfg.get('seed', 42))
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(
        f"[RunConfig] dataset={cfg['dataset_name']} | seed={seed} | "
        f"rate={cfg.get('data', {}).get('missing', {}).get('rate', 'na')} | "
        f"model=RGT-IMVC | encoder_type={cfg.get('encoder_type', 'gcn')}"
    )

    # 数据准备：读取特征、生成缺失掩码、构建图结构。
    data = prepare_training_data(cfg)

    # 模型训练：返回训练期间选择到的最佳聚类结果。
    model = IMVHGNN(cfg).to(device)
    best_record, history = run_train_imvc(model, data, cfg, device)

    # 只在单次实验完成后输出 Best，训练过程中不打印 ACC/NMI/ARI。
    print(
        f"[Best] dataset={cfg['dataset_name']} | "
        f"rate={cfg.get('data', {}).get('missing', {}).get('rate', 'na')} | "
        f"seed={seed} | model=RGT-IMVC | "
        f"ACC={best_record['acc']:.4f} | "
        f"NMI={best_record['nmi']:.4f} | "
        f"ARI={best_record['ari']:.4f}"
    )

    # 释放显存，避免多数据集/多种子连续运行时显存累积。
    del model, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_record, history


def build_config(dataset: str, rate: float, seed: int, epochs: int = None, debug: bool = False) -> Dict:
    """根据数据集、缺失率和随机种子生成完整实验配置。"""
    dataset = normalize_dataset_name(dataset)
    cfg = get_default_config(dataset)
    cfg = set_missing_rate(cfg, rate)
    cfg['seed'] = int(seed)
    cfg['debug'] = bool(debug)
    if epochs is not None:
        cfg.setdefault('training', {})['epoch'] = int(epochs)
    return force_full_model_config(cfg)


def run_one(dataset: str, rate: float, seed: int, epochs: int = None, debug: bool = False) -> Dict:
    """运行一个 dataset-rate-seed 组合，并整理为结果字典。"""
    cfg = build_config(dataset, rate, seed, epochs=epochs, debug=debug)

    print('\n' + '=' * 100)
    print(
        f"[Run] dataset={cfg['dataset_name']} | rate={float(rate):.1f} | "
        f"seed={int(seed)} | model=RGT-IMVC"
    )

    best_record, _ = run_single_experiment(cfg)
    return {
        'dataset': cfg['dataset_name'],
        'rate': float(rate),
        'seed': int(seed),
        'model': 'RGT-IMVC',
        'acc': float(best_record.get('acc', -1.0)),
        'nmi': float(best_record.get('nmi', -1.0)),
        'ari': float(best_record.get('ari', -1.0)),
    }


def aggregate_rows(rows: List[Dict], dataset_order: List[str], rate_order: List[float]) -> List[Dict]:
    """按数据集、缺失率和模型名称汇总多随机种子结果。"""
    grouped = {}
    for r in rows:
        key = (r['dataset'], float(r['rate']), r['model'])
        grouped.setdefault(key, []).append(r)

    dataset_rank = {normalize_dataset_name(d): i for i, d in enumerate(dataset_order)}
    rate_rank = {float(r): i for i, r in enumerate(rate_order)}

    summary = []
    for (dataset, rate, model), items in grouped.items():
        accs = [float(x['acc']) for x in items]
        nmis = [float(x['nmi']) for x in items]
        aris = [float(x['ari']) for x in items]
        seeds = [int(x['seed']) for x in items]

        acc_mean = mean(accs)
        acc_std = pstdev(accs) if len(accs) > 1 else 0.0
        nmi_mean = mean(nmis)
        nmi_std = pstdev(nmis) if len(nmis) > 1 else 0.0
        ari_mean = mean(aris)
        ari_std = pstdev(aris) if len(aris) > 1 else 0.0

        summary.append({
            'Dataset': dataset,
            'rate': float(rate),
            'model': model,
            'runs': len(items),
            'seeds': ','.join(str(s) for s in sorted(seeds)),
            'acc_mean': acc_mean,
            'acc_std': acc_std,
            'nmi_mean': nmi_mean,
            'nmi_std': nmi_std,
            'ari_mean': ari_mean,
            'ari_std': ari_std,
            'ACC': f'{acc_mean * 100:.2f}±{acc_std * 100:.2f}',
            'NMI': f'{nmi_mean * 100:.2f}±{nmi_std * 100:.2f}',
            'ARI': f'{ari_mean * 100:.2f}±{ari_std * 100:.2f}',
        })

    summary.sort(key=lambda x: (
        dataset_rank.get(x['Dataset'], 10_000),
        rate_rank.get(float(x['rate']), 10_000),
    ))
    return summary


def save_csv(path: str, rows: List[Dict]) -> None:
    """保存 CSV 结果文件。"""
    if not rows:
        return
    make_output_dir(os.path.dirname(path))
    fieldnames = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: str, rows: List[Dict]) -> None:
    """保存 JSON 结果文件，便于后续复查实验配置和结果。"""
    make_output_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)


def main():
    """命令行入口：解析参数并依次运行所有实验组合。"""
    parser = argparse.ArgumentParser(description='Run the final RGT-IMVC model.')
    parser.add_argument('--datasets', type=str, default='UCI',
                        help='Comma-separated dataset names, e.g., UCI,BDGP,HandWritten,100Leaves.')
    parser.add_argument('--rates', type=str, default='0.5',
                        help='Comma-separated missing rates, e.g., 0.1,0.3,0.5,0.7.')
    parser.add_argument('--seeds', type=str, default='42',
                        help='Comma-separated random seeds, e.g., 42,43,44,45,46.')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Optional number of training epochs. Use default settings when omitted.')
    parser.add_argument('--debug', action='store_true',
                        help='Print extra diagnostic information.')
    parser.add_argument('--outdir', type=str, default='outputs',
                        help='Directory for saving result files.')
    parser.add_argument('--tag', type=str, default='RGT_IMVC',
                        help='Prefix used for saved result files.')
    args = parser.parse_args()

    # 解析命令行输入。
    datasets = [normalize_dataset_name(d) for d in parse_csv_list(args.datasets, str)]
    rates = parse_csv_list(args.rates, float)
    seeds = parse_csv_list(args.seeds, int)

    if not datasets:
        raise ValueError('No dataset specified. Use --datasets.')
    if not rates:
        raise ValueError('No missing rate specified. Use --rates.')
    if not seeds:
        raise ValueError('No seed specified. Use --seeds.')

    # 设置输出文件路径。
    make_output_dir(args.outdir)
    detail_path = os.path.join(args.outdir, f'{safe_name(args.tag)}_detail.csv')
    detail_json_path = os.path.join(args.outdir, f'{safe_name(args.tag)}_detail.json')
    summary_path = os.path.join(args.outdir, f'{safe_name(args.tag)}_summary.csv')
    summary_json_path = os.path.join(args.outdir, f'{safe_name(args.tag)}_summary.json')

    print('\n' + '#' * 100)
    print('[RGT-IMVC Run]')
    print(f'datasets={datasets}')
    print(f'rates={rates}')
    print(f'seeds={seeds}')
    print(f'outdir={args.outdir} | tag={args.tag}')
    print('#' * 100)

    # 逐个运行所有 dataset-rate-seed 组合，并实时保存结果。
    all_rows = []
    for dataset in datasets:
        for rate in rates:
            for seed in seeds:
                row = run_one(
                    dataset=dataset,
                    rate=float(rate),
                    seed=int(seed),
                    epochs=args.epochs,
                    debug=bool(args.debug),
                )
                all_rows.append(row)

                summary = aggregate_rows(all_rows, datasets, rates)
                save_csv(detail_path, all_rows)
                save_json(detail_json_path, all_rows)
                save_csv(summary_path, summary)
                save_json(summary_json_path, summary)

    print(f'\n[Saved] {summary_path}')
    print(f'[Saved] {detail_path}')


if __name__ == '__main__':
    main()
