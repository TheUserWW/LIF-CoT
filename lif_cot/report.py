"""Build a human-readable experiment report and CSV comparison from observed logs."""
import argparse
import csv
import html
import json
from pathlib import Path

from .runtime import ROOT


def summarize(run_dir):
    run_dir = Path(run_dir)
    events = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text().splitlines()]
    stages = [event for event in events if event.get('event') == 'stage_complete']
    # Resume may report an already completed stage again; use the newest record.
    grouped = {}
    for event in stages:
        if event['stage'] not in grouped:
            grouped[event['stage']] = dict(event)
        else:
            previous = grouped[event['stage']]
            previous.update(final_validation_loss=event['final_validation_loss'],
                            elapsed_seconds=previous['elapsed_seconds'] + event['elapsed_seconds'],
                            peak_gpu_gib=max(previous['peak_gpu_gib'], event['peak_gpu_gib']),
                            optimizer_updates=max(previous['optimizer_updates'], event['optimizer_updates']))
    stages = list(grouped.values())
    evaluation = json.loads((run_dir / 'evaluation.json').read_text()) if (run_dir / 'evaluation.json').exists() else None
    phase1 = json.loads((run_dir / 'phase1-evaluation.json').read_text()) if (run_dir / 'phase1-evaluation.json').exists() else None
    inherited_seconds = 0.0
    if (run_dir / 'origin.json').exists():
        origin = json.loads((run_dir / 'origin.json').read_text())
        source_log = Path(origin['phase1_source_run']) / 'metrics.jsonl'
        source_stages = {}
        for line in source_log.read_text().splitlines():
            event = json.loads(line)
            if event.get('event') == 'stage_complete' and event['stage'] in ('teacher', 'student', 'emulator', 'coupled'):
                source_stages[event['stage']] = event['elapsed_seconds']
        inherited_seconds = sum(source_stages.values())
    report = {'run_dir': str(run_dir), 'complete': (run_dir / 'complete.json').exists(),
              'training_seconds_reported': sum(stage['elapsed_seconds'] for stage in stages),
              'inherited_phase1_training_seconds': inherited_seconds,
              'total_training_seconds_including_inherited': sum(stage['elapsed_seconds'] for stage in stages) + inherited_seconds,
              'optimizer_updates': sum(stage['optimizer_updates'] for stage in stages),
              'peak_training_gpu_gib': max((stage['peak_gpu_gib'] for stage in stages), default=0),
              'stages': stages, 'phase1': phase1, 'evaluation': evaluation,
              'interpretation': 'A small-subset trained artifact. No claim of paper-level reproduction or hybrid superiority.'}
    (run_dir / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    title = html.escape(run_dir.name)
    parts = [f'<!doctype html><html lang="zh"><meta charset="utf-8"><title>{title}</title>',
             '<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#152238}',
             'table{border-collapse:collapse;width:100%;margin:24px 0}th,td{padding:10px;border-bottom:1px solid #ddd;text-align:left}',
             '.note{padding:16px;background:#eef3f9;border-radius:10px}h1{font-size:26px}code{font-size:14px}</style>',
             f'<h1>{title}</h1><p class="note">GSM8K 子集两阶段实验记录。准确率以独立测试集的实际输出计算；',
             '本报告不代表论文复现，也不能单独证明融合模型优于基线。</p>',
             f'<p>优化器更新：{report["optimizer_updates"]}；阶段记录训练时间：{report["training_seconds_reported"]:.1f} 秒；',
             f'峰值显存：{report["peak_training_gpu_gib"]:.2f} GiB。</p>',
             '<table><tr><th>阶段</th><th>更新数</th><th>初始验证损失</th><th>最终验证损失</th><th>显存 GiB</th></tr>']
    for stage in stages:
        parts.append(f'<tr><td>{html.escape(stage["stage"])}</td><td>{stage["optimizer_updates"]}</td>'
                     f'<td>{stage["initial_validation_loss"]:.4f}</td><td>{stage["final_validation_loss"]:.4f}</td>'
                     f'<td>{stage["peak_gpu_gib"]:.3f}</td></tr>')
    parts.append('</table><h2>独立评估</h2><table><tr><th>模型</th><th>连续步数</th><th>正确/总数</th><th>准确率</th>'
                 '<th>平均延迟 s</th><th>估计前向 GFLOPs/题</th></tr>')
    for label, result in [('Implicit CoT', phase1), ('Hybrid / baseline', evaluation)]:
        if result:
            for budget, metrics in result['budgets'].items():
                parts.append(f'<tr><td>{label}</td><td>{budget}</td><td>{metrics["correct"]}/{metrics["count"]}</td>'
                             f'<td>{metrics["answer_accuracy"]:.1%}</td><td>{metrics["mean_latency_seconds"]:.3f}</td>'
                             f'<td>{metrics["mean_estimated_forward_flops"]/1e9:.2f}</td></tr>')
    parts.append('</table>')
    memory_path = run_dir / 'memory-benchmark.json'
    if memory_path.exists():
        memory = json.loads(memory_path.read_text())
        parts.append(f'<p class="note">后续整段 Emulator 重算优化：最长样本的 6 步前后向及 Adam 状态测试峰值 '
                     f'{memory["peak_gpu_allocated_gib"]:.2f} GiB。此数字是独立优化测试，'
                     '原训练过程的峰值记录仍按实际保留。导出权重未修改。</p>')
    parts.append('<p>FLOPs 为稠密矩阵与注意力的解析估计，不包括逐元素运算及优化器开销。</p>'
                 '<p>配置、数据哈希、源码哈希、逐题输出、完整损失日志与 checkpoint 位于同一目录。</p></html>')
    (run_dir / 'report.html').write_text(''.join(parts), encoding='utf-8')
    return report


def compare(root, output):
    rows = []
    for path in Path(root).glob('*/evaluation.json'):
        evaluation = json.loads(path.read_text())
        summary = summarize(path.parent)
        for budget, metrics in evaluation['budgets'].items():
            rows.append({'run': path.parent.name, 'mode': evaluation['mode'], 'latent_steps': budget,
                         'accuracy': metrics['answer_accuracy'], 'test_examples': metrics['count'],
                         'mean_latency_seconds': metrics['mean_latency_seconds'],
                         'parameter_count': evaluation['parameter_count'],
                         'estimated_forward_flops': metrics['mean_estimated_forward_flops'],
                         'reported_training_seconds': summary['training_seconds_reported'],
                         'total_training_seconds_including_inherited': summary['total_training_seconds_including_inherited']})
    if rows:
        with Path(output).open('w', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir')
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare(ROOT / 'outputs', ROOT / 'outputs/comparison.csv'), indent=2))
    else:
        directory = args.run_dir or json.loads((ROOT / 'outputs/latest.json').read_text())['run_dir']
        print(json.dumps(summarize(directory), indent=2))
