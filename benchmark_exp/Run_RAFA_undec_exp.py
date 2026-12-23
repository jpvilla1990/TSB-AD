# -*- coding: utf-8 -*-
# EXPERIMENTAL: RAFA variants with the undecision-range + Spectral-Residual
# score blend enabled. Deliberately standalone so that TSB_AD/HP_list.py and
# TSB_AD/model_wrapper.py stay unmodified (the feature is not yet in the pool
# or HP lists). Run from benchmark_exp/ with PYTHONPATH=..
#
# Usage (one per variant, parallel OK):
#   PYTHONPATH=.. nohup ../.venv/bin/python Run_RAFA_undec_exp.py --variant RAFA_both > /tmp/rafa_both_undec.log 2>&1 &
#   PYTHONPATH=.. nohup ../.venv/bin/python Run_RAFA_undec_exp.py --variant RAFA_densityonly > /tmp/rafa_densityonly_undec.log 2>&1 &
#   PYTHONPATH=.. nohup ../.venv/bin/python Run_RAFA_undec_exp.py --variant RAFA_distanceonly > /tmp/rafa_distanceonly_undec.log 2>&1 &
#
# Scores/metrics are written under eval/score/uni/<Variant>_undec and
# eval/metrics/uni/<Variant>_undec.csv so baselines are never overwritten.

import argparse
import logging
import os
import time

import numpy as np
import pandas as pd
import random, torch

from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank
from TSB_AD.models.RAFA import RAFA

# seeding (identical to Run_Detector_U.py)
seed = 2024
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# Base HPs identical to the main HP_list (radius_percentile 0.4), plus the
# experimental undecision_range applied when scoring windows.
BASE = {
    'slidingWindow': 100, 'n_neighbors': 100, 'radius_percentile': 0.4,
    'calib_samples': 1000, 'margin': 20, 'step': 25, 'n_jobs': 1,
}
VARIANTS = {
    'RAFA_both': dict(BASE, use_density=True, use_knn_distance=True),
    'RAFA_densityonly': dict(BASE, use_density=True, use_knn_distance=False),
    'RAFA_distanceonly': dict(BASE, use_density=False, use_knn_distance=True),
}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='EXPERIMENTAL RAFA undecision-range runs')
    parser.add_argument('--variant', type=str, default='RAFA_both', choices=sorted(VARIANTS))
    parser.add_argument('--undecision_range', type=float, nargs=2, default=[0.4, 0.6],
                        metavar=('START', 'END'))
    parser.add_argument('--dataset_dir', type=str, default='../Datasets/TSB-AD-U/')
    parser.add_argument('--file_lsit', type=str, default='../Datasets/File_List/TSB-AD-U-Eva.csv')
    parser.add_argument('--score_dir', type=str, default='eval/score/uni/')
    parser.add_argument('--save_dir', type=str, default='eval/metrics/uni/')
    parser.add_argument('--save', type=bool, default=True)
    args = parser.parse_args()

    ad_name = args.variant
    out_name = f'{ad_name}_undec'
    hp = dict(VARIANTS[ad_name], undecision_range=list(args.undecision_range))
    print(f'EXPERIMENTAL run: {ad_name} + undecision_range={hp["undecision_range"]}')
    print('HP:', hp)

    target_dir = os.path.join(args.score_dir, out_name)
    os.makedirs(target_dir, exist_ok=True)
    logging.basicConfig(filename=f'{target_dir}/000_run_{out_name}.log', level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')

    file_list = pd.read_csv(args.file_lsit)['file_name'].values
    write_csv = []
    for filename in file_list:
        out_npy = os.path.join(target_dir, filename.split('.')[0] + '.npy')
        if os.path.exists(out_npy):
            continue
        print(f'Processing:{filename} by {out_name}', flush=True)

        df = pd.read_csv(os.path.join(args.dataset_dir, filename)).dropna()
        data = df.iloc[:, 0:-1].values.astype(float)
        label = df['Label'].astype(int).to_numpy()
        slidingWindow = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)

        start_time = time.time()
        clf = RAFA(slidingWindow=hp['slidingWindow'], n_neighbors=hp['n_neighbors'],
                   radius_percentile=hp['radius_percentile'],
                   calib_samples=hp['calib_samples'], margin=hp['margin'],
                   step=hp['step'], n_jobs=hp['n_jobs'],
                   use_density=hp['use_density'],
                   use_knn_distance=hp['use_knn_distance'],
                   undecision_range=hp['undecision_range'])
        try:
            clf.fit(data)
            output = clf.decision_scores_.ravel()
            run_time = time.time() - start_time
            logging.info(f'Success at {filename} using {out_name} | Time cost: {run_time:.3f}s at length {len(label)}')
            np.save(out_npy, output)
        except Exception as exc:
            logging.error(f'At {filename}: {exc!r}')
            continue
        finally:
            clf.close()

        if args.save:
            try:
                evaluation_result = get_metrics(output, label, slidingWindow=slidingWindow)
                print('evaluation_result: ', evaluation_result)
                list_w = list(evaluation_result.values())
            except Exception as exc:
                print(f'get_metrics failed at {filename}: {exc!r}')
                evaluation_result = {}
                list_w = [0] * 9
            list_w.insert(0, run_time)
            list_w.insert(0, filename)
            write_csv.append(list_w)
            col_w = ['AUC-PR', 'AUC-ROC', 'VUS-PR', 'VUS-ROC', 'Standard-F1',
                     'PA-F1', 'Event-based-F1', 'R-based-F1', 'Affiliation-F']
            col_w.insert(0, 'Time')
            col_w.insert(0, 'file')
            pd.DataFrame(write_csv, columns=col_w).to_csv(f'{args.save_dir}/{out_name}.csv', index=False)

    print(f'Done with {out_name}', flush=True)
