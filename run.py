import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from scripts import run_paper_network_suite as suite


ROOT = Path(__file__).resolve().parent
PLOT_PYTHON = os.environ.get('PLOT_PYTHON', sys.executable)
RESULTS = ROOT / 'artifacts/revision'
PROFILES = json.loads((ROOT / 'config/suites.json').read_text())
DATA = {'bank': 'bank-full.csv', 'credit': 'default of credit card clients.csv',
        'susy': 'SUSY.csv.gz', 'housing': 'california_housing.csv'}
STAGES = ('main', 'sgboost', 'ablation', 'credit', 'susy500', 'plaintext', 'housing', 'plots')
THREADS = dict(JOB_CPUS='8', XGB_ACTIVE_THREADS='8', VFL_KERNEL_THREADS='4',
               VFL_BFV_WORKERS='7', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OMP_DYNAMIC='FALSE', OMP_MAX_ACTIVE_LEVELS='1',
               OMP_WAIT_POLICY='PASSIVE', PYTHONUNBUFFERED='1')


def profile(stage):
    settings = PROFILES['main' if stage == 'original-plan' else stage].copy()
    if stage == 'main':
        settings.update(algorithms=['XGB_MPC', 'SGBoost+', 'EzBoost'], skip_susy_for=['EzBoost'])
    if stage == 'original-plan':
        settings['suite_name'] = 'original-plan'
    settings['reuse_partitions'] = [str(ROOT / path) for path in settings['reuse_partitions']]
    return settings


def options(settings):
    args = []
    for key, value in settings.items():
        if value is None or value is False or value == []:
            continue
        args.append('--' + key.replace('_', '-'))
        if value is not True:
            args.extend(map(str, value if isinstance(value, list) else [value]))
    return args


def check_inputs(names):
    hashes = json.loads((ROOT / 'config/inputs.json').read_text())
    for name in names:
        path = ROOT / 'data/raw' / DATA[name]
        if not path.is_file() or suite.digest(path) != hashes[path.name]:
            raise SystemExit(f'Missing or mismatched input: {path}. See config/inputs.json.')


def command(*args, cwd=ROOT):
    subprocess.run(args, cwd=cwd, check=True)


def build(source, output, *targets, flags=()):
    command('cmake', '-S', source, '-B', output, '-DCMAKE_BUILD_TYPE=Release', *flags)
    command('cmake', '--build', output, '--parallel', '2', '--target', *targets)


def ablation_tree():
    target = ROOT / 'artifacts/no_index_work'
    target.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    for name in ('XGB_MPC', 'common', 'distributed', 'scripts'):
        shutil.copytree(ROOT / name, target / name, dirs_exist_ok=True, ignore=ignore)
    shutil.copy2(ROOT / 'run_distributed.py', target)
    shutil.copy2(ROOT / 'run.py', target)
    shutil.copytree(ROOT / 'no_index', target, dirs_exist_ok=True, ignore=ignore)
    for name in ('data', 'artifacts/revision'):
        link = target / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(ROOT / name, target_is_directory=True)
    return target


def network(stage):
    if sys.platform != 'linux' or len(os.sched_getaffinity(0)) < 8:
        raise SystemExit('Network experiments require Linux with at least 8 available logical CPUs.')
    settings = profile(stage)
    check_inputs(settings['datasets'])
    RESULTS.mkdir(parents=True, exist_ok=True)
    base = ablation_tree() if stage == 'ablation' else ROOT
    binaries = base / 'artifacts/build'
    algorithms = settings['algorithms']
    if 'XGB_MPC' in algorithms:
        build(base / 'XGB_MPC/native', binaries / 'xgb_mpc_native', 'xgb_mpc_role')
    if 'EzBoost' in algorithms:
        omp = subprocess.check_output(['g++', '-print-file-name=include'], text=True).strip()
        flags = [f'-DEZBOOST_OMP_INCLUDE={omp}']
        if os.getenv('SCI_DIR'):
            flags.append('-DSCI_DIR=' + os.environ['SCI_DIR'])
        build(base / 'EzBoost/EzBoost', binaries / 'ezboost_original',
              'party', 'user', 'S1', 'S2', flags=flags)
    if 'SGBoost' in algorithms:
        if not os.environ.get('JAVA_HOME') and shutil.which('javac'):
            os.environ['JAVA_HOME'] = str(Path(shutil.which('javac')).resolve().parents[1])
        javac = Path(os.environ.get('JAVA_HOME', '')) / 'bin/javac'
        if not javac.exists() or not subprocess.check_output([javac, '-version'], text=True).startswith('javac 17.'):
            raise SystemExit('Set JAVA_HOME to a JDK 17 installation.')
        command('sh', 'projects/sgboost_java/build.sh')
    runner = base / 'scripts/run_paper_network_suite.py'
    command(sys.executable, runner, *options(settings), cwd=base)
    result = RESULTS / settings['suite_name']
    jobs = suite.matrix(settings)
    failed = [job for job in jobs if status(result, job) != 'success']
    if failed and stage == 'credit':
        retry = dict(settings, suite_name='credit_retry', retry_from=str(result))
        command(sys.executable, runner, *options(retry), cwd=base)
        failed = [job for job in failed if status(RESULTS / 'credit_retry', job) != 'success']
    if failed:
        raise SystemExit(f'{len(failed)} jobs incomplete. Inspect {result}/jobs before continuing.')


def status(result, job):
    path = result / 'jobs' / (job['id'] + '.result.json')
    return json.loads(path.read_text())['status'] if path.is_file() else 'missing'


def predictive(stage):
    if stage == 'plaintext':
        names = ['bank', 'credit', 'susy']
        check_inputs(names)
        settings = profile('main')
        for name in names:
            job = next(job for job in suite.matrix(settings) if job['dataset'] == name)
            suite.configuration(settings, RESULTS / 'predictive', job)
        command(sys.executable, 'housing/baselines.py', *names)
    else:
        check_inputs(['housing'])
        build(ROOT / 'housing/native', ROOT / 'housing/build', 'xgb_mpc_role')
        command(sys.executable, 'housing/baselines.py', 'housing')
        command(sys.executable, 'housing/housing_native.py', '100')
        command(sys.executable, 'housing/verify.py', '--housing-only')
        command(PLOT_PYTHON, 'housing/plot_housing.py')


def main():
    parser = argparse.ArgumentParser(description='Reproduce the XGB-MPC paper experiments.')
    parser.add_argument('stage', choices=(*STAGES, 'all', 'original-plan'))
    parser.add_argument('--plan-only', action='store_true', help='Display job settings without training or building.')
    args = parser.parse_args()
    if args.stage == 'original-plan' and not args.plan_only:
        parser.error('original-plan is for inspection only; use main and sgboost to run the reported comparisons')
    if not __debug__:
        parser.error('Python assertions must be enabled for numerical validation.')
    os.umask(0o077)
    os.chdir(ROOT)
    os.environ.update(THREADS)
    os.environ.pop('HOUSING_CSV', None)
    if not args.plan_only and args.stage in ('all', 'housing', 'plots'):
        command(PLOT_PYTHON, '-c', 'import numpy, matplotlib.pyplot')
    if not args.plan_only and args.stage in ('all', 'main') and not importlib.util.find_spec('tenseal'):
        parser.error('Install TenSEAL before running the comparison suite.')
    for stage in STAGES if args.stage == 'all' else [args.stage]:
        print(f'== {stage} ==', flush=True)
        if args.plan_only:
            if stage in PROFILES or stage == 'original-plan':
                settings = profile(stage)
                print(json.dumps(dict(jobs=len(suite.matrix(settings)), settings=settings), indent=2))
            elif stage == 'plaintext':
                print('Bank, Credit, SUSY: hist, 6 trees, 3 levels, 16 bins, seed 42')
            elif stage == 'housing':
                print('California Housing: 6 local roles, 100 trees, 4 levels, checks every 20 trees')
            else:
                print('Figures 6–8 from measured runs and Credit rechecks')
        elif stage in PROFILES:
            network(stage)
        elif stage in ('plaintext', 'housing'):
            predictive(stage)
            if stage == 'housing' and args.stage == 'all':
                command(sys.executable, 'housing/verify.py')
        else:
            command(PLOT_PYTHON, 'scripts/plot_costs.py')
            command(PLOT_PYTHON, 'scripts/plot_costs.py', '--susy')


if __name__ == '__main__':
    main()
