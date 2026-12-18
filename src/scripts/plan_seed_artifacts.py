#!/usr/bin/env python3
"""Produce read-only multi-seed artifact inventory and exact training-stage YAMLs.

Example (from repository root, with the dataset environment configured):
  python src/scripts/plan_seed_artifacts.py \
    --experiment-dir /absolute/experiment --output-dir /outside/repo/plan_01 \
    --seeds 11,12 --override model=mlp --override attack=transformer_gan \
    --override seed_roles.split=7 --override seed_roles.target=5 \
    --override seed_roles.surrogate=6

The generated commands are *instructions*, never run by this script. Only
explicit operator execution invokes existing training actions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys

_SOURCE_ROOT = str(Path(__file__).resolve().parents[1])
if _SOURCE_ROOT not in sys.path:
    sys.path.insert(0, _SOURCE_ROOT)

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from core.seed_roles import validated_worker_seeds
from runtime.experiment import ExperimentStore
from workflow.artifact_plan import plan_seed_artifacts
from workflow.budget import apply_budget


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seeds', required=True, help='Comma-separated evaluation worker seeds')
    parser.add_argument('--override', action='append', default=[],
                        help='Hydra override, repeated for each setting')
    args = parser.parse_args()

    worker_seeds = validated_worker_seeds([int(s) for s in args.seeds.split(',')])
    experiment = args.experiment_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    repo = Path(__file__).resolve().parents[2]
    if (output == repo or repo in output.parents or output == experiment
            or experiment in output.parents):
        parser.error('Plan output must be outside the repository and experiment')
    if output.exists():
        parser.error('Plan output must be a new directory; previous plans are immutable')

    requested = [f'experiment_dir={experiment}',
                 f'seeds=[{",".join(map(str, worker_seeds))}]', *args.override]
    with initialize_config_dir(version_base='1.3', config_dir=str(repo / 'src/configs')):
        cfg = compose(config_name='config', overrides=requested)
        # Match main._action: generator registration hashes the effective
        # smoke-budget configuration, never the unmodified Hydra defaults.
        apply_budget(cfg)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        surrogate = (resolved.get('surrogate_model') or {})
        source_model = None
        if (resolved.get('evaluation') or {}).get('attack_access', 'transfer') == 'transfer':
            # Use the actual model config group. Never clone the target's training
            # settings or silently inherit an adversarial-training defense.
            model_overrides = [s for s in requested if not (s.startswith('model=') or s.startswith('model.'))]
            source_cfg = compose(config_name='config', overrides=[*model_overrides,
                                  f"model={surrogate.get('name', 'jmila_surrogate')}"])
            source_model = OmegaConf.to_container(source_cfg.model, resolve=True)

    store = ExperimentStore(experiment, dataset=str(resolved['dataset']['name']))
    plan = plan_seed_artifacts(store, resolved, worker_seeds,
                               surrogate_training_model=source_model)
    plan['experiment_manifest_sha256'] = hashlib.sha256(store.manifest_file.read_bytes()).hexdigest()
    plan['resolved_configuration_sha256'] = hashlib.sha256(json.dumps(
        resolved, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    plan['original_overrides'] = args.override

    # The output contains *only* a plan and resolved stage configs: no dataset,
    # checkpoint, source traffic or model is read/written outside registry checks.
    output.mkdir(parents=True, exist_ok=False)
    commands = []
    for stage in plan['stages']:
        name = f"stage_{stage['stage']:02d}"
        OmegaConf.save(OmegaConf.create(stage.pop('config')),
                       output / f'{name}.yaml', resolve=True)
        command = [str(repo / '.venv/bin/python3'), str(repo / 'src/main.py'),
                   f'--config-path={output}', f'--config-name={name}']
        stage['config_file'] = str(output / f'{name}.yaml')
        stage['command'] = shlex.join(command)
        commands.append(stage['command'])
    (output / 'artifact_plan.json').write_text(
        json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    (output / 'OWNER_COMMANDS.txt').write_text(
        '# Review all statuses and experiment identities before authorizing training.\n'
        '# Commands must run one stage at a time; re-plan after each stage.\n'
        + ('\n'.join(commands) + '\n' if commands else '# No training stages recommended.\n'),
        encoding='utf-8')
    print(json.dumps({'status': plan['status'], 'output_dir': str(output),
                      'stage_count': len(commands), 'blockers': plan['blockers']}, indent=2))
    return 2 if plan['status'] == 'HOLD' else 0


if __name__ == '__main__':
    raise SystemExit(main())
