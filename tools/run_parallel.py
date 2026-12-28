"""Run ViLGOD on disjoint sequence ranges with one CPU set and one GPU per worker."""
import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def assignment(spec):
    gpu, cpu_list = spec.split(':')
    cpus = set()
    for part in cpu_list.split(','):
        first, _, last = part.partition('-')
        start, end = int(first), int(last or first)
        if start < 0 or end < start or part.endswith('-'):
            raise ValueError(spec)
        cpus.update(range(start, end + 1))
    if not gpu.isdecimal():
        raise ValueError(spec)
    return int(gpu), sorted(cpus)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='append', required=True, type=assignment, metavar='GPU:CPUS',
                        help='Visible GPU index and logical CPU IDs, e.g. 0:0-3,8. Repeat for each worker.')
    parser.add_argument('--dataset', choices=['waymo', 'argoverse'], default='waymo')
    parser.add_argument('--split', choices=['train', 'val'], default='val')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, required=True, help='Exclusive end sequence index')
    parser.add_argument('--seed-per-pair', action='store_true',
                        help='Reproduce the release sampling by restarting the seed every two sequences')
    parser.add_argument('--output', type=Path, required=True, help='New directory for this run')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate all predictions together on the first GPU')
    parser.add_argument('--vilgod++', dest='vilgod_plus_plus', action='store_true',
                        help='Enable ViLGOD++ refinement for Waymo')
    parser.add_argument('--dry-run', action='store_true', help='Show assignments without starting inference')
    args = parser.parse_args()
    if args.vilgod_plus_plus and args.dataset != 'waymo':
        parser.error('--vilgod++ requires Waymo TOP LiDAR calibration.')
    count = len(args.worker)
    unit = 2 if args.seed_per_pair else 1
    if args.start % unit or args.end % unit:
        parser.error('--seed-per-pair requires even start and end indices.')
    units = (args.end - args.start) // unit
    if args.start < 0 or units < count:
        parser.error(f'Choose a nonnegative range with at least {unit} sequence(s) per worker.')

    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    used = set()
    workers = []
    for gpu, cpus in args.worker:
        if used.intersection(cpus):
            parser.error('Workers must use disjoint CPU sets.')
        used.update(cpus)
        if visible is not None:
            devices = visible.split(',')
            if gpu >= len(devices) or devices[gpu].strip() in ('', '-1'):
                parser.error(f'GPU {gpu} is unavailable under CUDA_VISIBLE_DEVICES={visible}.')
            gpu = devices[gpu].strip()
        workers.append((str(gpu), cpus))
    if not args.dry_run:
        if not hasattr(os, 'sched_getaffinity') or not used <= os.sched_getaffinity(0):
            parser.error('Choose logical CPUs available to this process on Linux.')
        try:
            args.output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f'Output directory already exists: {args.output}')

    output = args.output.resolve()
    jobs = {}

    def launch(name, worker, start, end, mode):
        gpu, cpus = worker
        cpu_list = ','.join(map(str, cpus))
        print(f'{name}: sequences [{start}, {end}), CPUs {cpu_list}, GPU {gpu}', flush=True)
        if args.dry_run:
            return
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gpu
        env.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'NUMBA_NUM_THREADS', 'LOKY_MAX_CPU_COUNT'):
            env[key] = str(len(cpus))
        cmd = ['taskset', '-c', cpu_list, sys.executable, '-u', 'preprocess_data.py',
               f'preprocessor={args.dataset}', f'split={args.split}', f'+parallel_mode={mode}',
               f'+seed_per_pair={args.seed_per_pair}',
               f'start_sequence={start}', f'end_sequence={end}', 'results_folder=predictions',
               'paths.results=' + json.dumps(str(output)),
               'paths.sequence_data=' + json.dumps(str(output / 'cache')),
               'hydra.run.dir=' + json.dumps(str(output / name))]
        if args.vilgod_plus_plus:
            cmd.append('vilgod_plus_plus=true')
        log = output / (name + '.log')
        with log.open('w') as stream:
            jobs[log] = subprocess.Popen(cmd, cwd=Path(__file__).resolve().parent, env=env,
                                         stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)

    def wait():
        while jobs:
            for log, job in list(jobs.items()):
                if job.poll() is not None:
                    del jobs[log]
                    if job.returncode:
                        raise SystemExit(f'Process exited with status {job.returncode}. See {log}')
            if jobs:
                time.sleep(0.5)

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        for i, worker in enumerate(workers):
            start = args.start + unit * (i * units // count)
            end = args.start + unit * ((i + 1) * units // count)
            launch(f'worker-{i}', worker, start, end, 'infer')
        wait()
        if args.evaluate:
            launch('evaluation', workers[0], args.start, args.end, 'evaluate')
            wait()
    finally:
        for job in jobs.values():
            with suppress(ProcessLookupError):
                os.killpg(job.pid, signal.SIGTERM)
        for job in jobs.values():
            job.wait()


if __name__ == '__main__':
    main()
