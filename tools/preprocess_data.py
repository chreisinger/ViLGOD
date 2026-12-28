import os
import sys
import hydra
import gc
import torch
import pickle

import numpy as np

from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
from pathlib import Path

from src.utils.clip_utils import ClipWrapper
from src.utils import common_utils, cluster_utils, eval_utils
from src.vilgod.zero_shot_detector import ZeroShotDetector


def resolve_tuple(*args):
    return tuple(args)

OmegaConf.register_new_resolver('as_tuple', resolve_tuple)
OmegaConf.register_new_resolver('join', lambda x : '_'.join(x))
OmegaConf.register_new_resolver('format_split_join', lambda x : '_'.join(x.format('').split(' ')[:-1]))

@hydra.main(version_base=None, config_path="configs", config_name="preprocessing")
def main(cfg : DictConfig) -> None:
    # init
    logger = common_utils.create_logger(__name__)
    logger.info("Working directory: {}".format(os.getcwd()))
    
    if cfg.get('random_seed', False):
        common_utils.set_random_seed(cfg.random_seed)
        
    # dataset
    mode = cfg.get('parallel_mode')
    if cfg.vilgod_plus_plus:
        if cfg.preprocessor.name != 'waymo' or not cfg.dataset.DISABLE_NLZ_FLAG_ON_POINTS:
            raise ValueError('ViLGOD++ requires Waymo with unfiltered TOP LiDAR returns')
        if not {'track_clusters', 'propagate_labels', 'evaluate_sequence'}.issubset(cfg.pipeline_active):
            raise ValueError('ViLGOD++ requires the complete detection pipeline')
        if not mode:
            cfg.paths.sequence_data += '_vilgod_plus_plus'
    training = not mode or cfg.split == 'train'
    dataset = instantiate(cfg.dataset_class, logger=logger, training=training,
                          start_sequence=cfg.start_sequence, end_sequence=cfg.end_sequence)
    # adjust dataset
    if not mode and cfg.split != 'train':
        dataset.set_split(cfg.split)
    dataset.training = False
    if mode and dataset.split != cfg.split:
        raise ValueError(f'Expected split {cfg.split}, got {dataset.split}')
    if mode and (dataset.start_sequence, dataset.end_sequence) != (cfg.start_sequence, cfg.end_sequence):
        raise ValueError(f'Requested range exceeds the {len(dataset.sequence_mapping)} available sequences')

    # clustering model
    cluster_model = None
    if mode != 'evaluate' and {'spatial_clustering', 'spatio_temporal_clustering'}.intersection(cfg.pipeline_active):
        cluster_model = cluster_utils.init(cfg.preprocessor.clustering.model)
    # clip model
    clip_model = None
    if mode != 'evaluate' and 'classification' in cfg.pipeline_active:
        clip_model = ClipWrapper(cfg.preprocessor.clip, cfg.paths.clip_model, device='cuda')
    
    result_path = Path(cfg.paths.results) / cfg.results_folder / '_'.join(cfg.pipeline_active) 
    if cfg.vilgod_plus_plus:
        result_path = result_path.with_name(result_path.name + '_vilgod_plus_plus')
    common_utils.check_and_create_dir(result_path)
    
    # log pipeline
    logger.info('_' * 40)
    logger.info('Pipeline:')
    t_idx = 1
    for task in cfg.pipeline:
        if task['name'] in cfg.pipeline_active:
            logger.info(f"[{t_idx}] {task['name']}")
            t_idx += 1
    logger.info('_' * 40)
            
    indices = []
    detection_results = []
    
    result_data = None
    if cfg.load_detection_results:
        if Path(cfg.result_path).exists():
            with Path(cfg.result_path).open('rb') as f:
                result_data = pickle.load(f)

    # main loop
    for index, sequence_name in enumerate(dataset.next_sequence(), cfg.start_sequence or 0):
        if result_data is not None:
            continue
        
        result_file = result_path / f'{sequence_name}.pkl'
        indices_file = result_path / f'{sequence_name}_indices.pkl'
        
        use_cache = cfg.use_cached_results and 'evaluate_sequence' in cfg.pipeline_active
        if mode == 'evaluate' or (use_cache and result_file.exists()):
            with result_file.open('rb') as f:
                rows = pickle.load(f)
            with indices_file.open('rb') as f:
                frame_indices = pickle.load(f)
            if mode == 'evaluate' and (frame_indices != dataset.sequence_indices or len(rows) != len(frame_indices)):
                raise ValueError(f'Incomplete or misaligned predictions for {sequence_name}')
            detection_results.extend(rows)
            indices.extend(frame_indices)
            continue

        if mode == 'infer' and cfg.random_seed:
            # The release processed consecutive pairs in fresh processes.
            if not cfg.get('seed_per_pair', False):
                common_utils.set_random_seed(cfg.random_seed + index)
            elif index % 2 == 0:
                common_utils.set_random_seed(cfg.random_seed)
        zsd = ZeroShotDetector(dataset, sequence_name, 
                               cfg=cfg, logger=logger,
                               cluster_model=cluster_model,
                               clip_model=clip_model)
        zsd.process()
        if mode != 'infer':
            detection_results.extend(zsd.detection_3d_result_list)
            indices.extend(zsd.dataset.sequence_indices)
        
        if 'evaluate_sequence' in cfg.pipeline_active:    
            # save detection results    
            with open(result_file, 'wb') as f:
                pickle.dump(zsd.detection_3d_result_list, f)
            with open(indices_file, 'wb') as f:
                pickle.dump(zsd.dataset.sequence_indices, f)
                
        del zsd
        gc.collect()
        torch.cuda.empty_cache()
    
    if result_data is not None:
        detection_results = result_data
    
    # eval all sequences
    if len(detection_results) > 0:
        det3d_args = [pp for pp in cfg.pipeline if pp.name=='evaluate_sequence'][0]['args']
        det3d_cfg = det3d_args['detection_3d']
        
        logger.info('_' * 100)
        logger.info('Evaluate all Sequences - Detection 3D')
        logger.info('_' * 100)
        ap_dict = dataset.evaluation(detection_results, class_names=dataset.class_names, 
                                     indices=indices, eval_cfg=cfg.eval_cfg, 
                                     class_agnostic=det3d_cfg['class_agnostic'], 
                                     eval_range=det3d_args['eval_range'], 
                                     bev=det3d_cfg['bev'], 
                                     moving=det3d_args['moving'], static=det3d_args['static'],
                                     score_thresh=det3d_cfg['score_thresh'],
                                     sampling_rate=det3d_cfg['sampling_rate'])
        # log results
        eval_utils.print_eval_log(ap_dict, logger)
        logger.info('_' * 100)

if __name__ == "__main__":
    if '--vilgod++' in sys.argv:
        sys.argv[sys.argv.index('--vilgod++')] = 'vilgod_plus_plus=true'
    main()
