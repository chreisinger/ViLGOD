"""Reproduce the README's Waymo validation table from saved ViLGOD predictions."""
import argparse
import logging
import pickle
from pathlib import Path

CLASSES = ['Vehicle', 'Pedestrian', 'Cyclist']
# Published BEV and 3D AP (%). The other columns are computed from predictions.
PAPER = {'Vehicle': (49.0, 44.8), 'Pedestrian': (16.8, 14.1),
         'Cyclist': (7.6, 7.4), 'Overall': (36.3, 32.3)}


def load_predictions(folder, dataset):
    import numpy as np

    files = {}
    for path in folder.rglob('*_indices.pkl'):
        name = path.name[:-len('_indices.pkl')]
        if name in files:
            raise ValueError(f'Multiple predictions for {name}. Select one run.')
        files[name] = path

    names = dataset.sequence_names
    if len(names) != 202 or len(dataset.infos) != 39987:
        raise ValueError('Expected the complete Waymo validation split (202 sequences, 39,987 frames).')
    if set(files) != set(names):
        raise ValueError(f'Prediction coverage mismatch in {folder}: '
                         f'{len(set(names) - files.keys())} missing, {len(files.keys() - set(names))} unexpected.')

    rows = []
    mapping = dataset.sequence_mapping
    for name in names:
        path = files[name]
        with path.open('rb') as f:
            indices = pickle.load(f)
        with path.with_name(name + '.pkl').open('rb') as f:
            predictions = pickle.load(f)
        start, length = mapping[name]['start'], mapping[name]['length']
        if (start != len(rows) or len(predictions) != length
                or not np.array_equal(indices, np.arange(start, start + length))):
            raise ValueError(f'Misaligned predictions or frame indices for {name}')
        for row in predictions:
            if not (len(row['boxes_lidar']) == len(row['name']) == len(row['score'])
                    and set(row['name']).issubset(CLASSES)
                    and np.isfinite(row['boxes_lidar']).all() and np.isfinite(row['score']).all()):
                raise ValueError(f'Invalid predictions in {name}')
        rows.extend(predictions)
    return rows


def evaluate(dataset, rows):
    # ViLGOD's Waymo adapter prepends the unused UNKNOWN threshold.
    config = dict(difficulties=[2], breakdown_range=False, iou_thresholds=[0.4] * 4)
    results = {name: [] for name in PAPER}
    for bev in (True, False):
        for pooled in (False, True):
            scores = dataset.evaluation(rows, class_names=CLASSES, indices=range(len(rows)), eval_cfg=config,
                                        eval_range=[-50., -20., 50., 20.], sampling_rate=1,
                                        score_thresh=0., bev=bev, class_agnostic=pooled)
            # Pooled evaluation remaps all three classes to the Vehicle slot.
            for name in (['Overall'] if pooled else CLASSES):
                label = CLASSES[0] if pooled else name
                ap = scores[f'OBJECT_TYPE_TYPE_{label.upper()}_LEVEL_2/AP'][0]
                results[name].append(float(ap) * 100)
    return results


def table(results, method='Release'):
    lines = [f'| Class | Paper BEV AP | {method} BEV AP | Paper 3D AP | {method} 3D AP |',
             '|---|---:|---:|---:|---:|']
    for name, (paper_bev, paper_3d) in PAPER.items():
        bev, ap3d = results[name]
        cells = [name, f'{paper_bev:.1f}', f'{bev:.2f}', f'{paper_3d:.1f}', f'{ap3d:.2f}']
        if name == 'Overall':
            cells = [f'**{cell}**' for cell in cells]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    tools = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True, help='Prediction directory for one run')
    parser.add_argument('--data-root', type=Path, default=tools.parent / 'data/waymo')
    parser.add_argument('--output', type=Path, help='Optional Markdown table file')
    args = parser.parse_args()

    from omegaconf import OmegaConf
    from src.datasets.waymo_dataset import WaymoDataset
    cfg = OmegaConf.load(tools / 'configs/dataset/waymo_dataset.yaml')
    dataset = WaymoDataset(cfg, CLASSES, training=False, root_path=args.data_root, logger=logging.getLogger(__name__))
    rows = load_predictions(args.predictions, dataset)
    print(f'Evaluating {len(rows):,} frames at Level 2, IoU 0.4')
    methods = {'ViLGOD++' if path.parent.name.endswith('_vilgod_plus_plus') else 'Release'
               for path in args.predictions.rglob('*_indices.pkl')}
    if len(methods) != 1:
        raise ValueError('Select one run. Found both release and ViLGOD++ predictions.')
    report = table(evaluate(dataset, rows), methods.pop())
    print(report)
    if args.output:
        args.output.write_text(report)


if __name__ == '__main__':
    main()
