"""Inspect the Ego2Multi workflows or prepare an experiment workspace."""

import argparse
import json
import os
from pathlib import Path

from .preflight import CHECK_SCOPE, checkout_root, external_checks, locations, source_info, workflow_plan
from .workflows import TASKS, WORKFLOWS
from .workspace import materialize_workspace


def display_external(checks):
    print('External paths')
    for check in checks:
        suffix = f" ({check['path']})" if check['path'] is not None else ''
        print(f"  {check['state']:<14} {check['label']}{suffix}")
        if check['state'] not in ('available', 'creatable'):
            print(f"                 {check['expectation']}")
        if 'detail' in check:
            print(f"                 {check['detail']}")


def display_sources(sources):
    for step in sources:
        state = 'present' if step['present'] else 'missing'
        print(f"  {state:<8} {step['role']}\n           {step['path']}")


def arguments():
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument('--root', help='Ego2Multi checkout directory')
    common.add_argument('--data-root', help='External HumanEgo data directory')
    common.add_argument('--output-root', help='External results and checkpoint directory')
    common.add_argument('--runtime-root', help='Directory containing sim/bin/python and train/bin/python')
    common.add_argument('--sim-python', help='Override the simulation interpreter path')
    common.add_argument('--train-python', help='Override the training interpreter path')
    common.add_argument('--json', action='store_true', help='Print machine-readable JSON')
    parser = argparse.ArgumentParser(prog='python -m ego2multi', description=__doc__, parents=[common])
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list', parents=[common], help='List workflows and supported tasks')
    plan = commands.add_parser('plan', parents=[common], help='Show the ordered sources and prerequisites for a workflow')
    plan.add_argument('workflow', choices=tuple(WORKFLOWS))
    plan.add_argument('--task', choices=TASKS, help='Select one task in the workflow')
    doctor = commands.add_parser('doctor', parents=[common], help='Check source files and external paths')
    doctor.add_argument('--workflow', choices=tuple(WORKFLOWS), help='Check one workflow')
    doctor.add_argument('--task', choices=TASKS, help='Check one task')
    doctor.add_argument('--strict', action='store_true', help='Exit unsuccessfully for incomplete external paths')
    workspace = commands.add_parser('workspace', parents=[common], help='Copy engine inputs into a new historical workspace')
    workspace.add_argument('directory', type=Path, help='New workspace directory')
    return parser


def main(argv=None):
    parser = arguments()
    args = parser.parse_args(argv)
    json_mode = getattr(args, 'json', False)
    if args.command == 'list':
        entries = [dict(workflow=name, title=workflow.title, tasks=list(workflow.tasks)) for name, workflow in WORKFLOWS.items()]
        if json_mode:
            print(json.dumps(entries, indent=2))
        else:
            for item in entries:
                print(f"{item['workflow']:<13} {item['title']} ({', '.join(item['tasks'])})")
        return 0

    if args.command == 'workspace':
        destination = args.directory.expanduser()
        try:
            count = materialize_workspace(checkout_root(args, os.environ), destination)
        except (OSError, ValueError) as error:
            parser.exit(1, f'Workspace setup failed: {error}\n')
        if json_mode:
            print(json.dumps({'workspace': str(destination.resolve()), 'files_copied': count}, indent=2))
        else:
            print(f'Copied {count} files to {destination.resolve()}')
        return 0

    paths = locations(args, os.environ)
    if args.workflow is not None and args.task is not None and args.task not in WORKFLOWS[args.workflow].tasks:
        supported = ', '.join(WORKFLOWS[args.workflow].tasks)
        parser.error(f'{args.workflow} supports these tasks: {supported}')
    if args.command == 'plan':
        workflow = WORKFLOWS[args.workflow]
        report = workflow_plan(args.workflow, workflow, (args.task,) if args.task else workflow.tasks, paths)
        if json_mode:
            print(json.dumps(report, indent=2))
        else:
            print(f"{report['title']}\n{report['context']}\n\nPackage root: {paths.root}")
            print('Tasks: ' + ', '.join(f"{task['name']} ({task['task']})" for task in report['tasks']))
            if report['sources']:
                print('\nShared sources')
                display_sources(report['sources'])
            for task in report['tasks']:
                if task['sources']:
                    print(f"\n{task['name']} ({task['task']})")
                    display_sources(task['sources'])
            print()
            display_external(report['external'])
            print(f"\n{report['scope']}")
        return 0

    selected = [(workflow, (args.task,) if args.task else workflow.tasks) for name, workflow in WORKFLOWS.items()
                if (args.workflow is None or args.workflow == name) and (args.task is None or args.task in workflow.tasks)]
    sources = {}
    for workflow, tasks in selected:
        for step in (*workflow.sources, *(step for task in tasks for step in workflow.task_sources.get(task, ()))):
            sources[step.path] = source_info(paths.root, step)
    available = all(step['present'] for step in sources.values())
    missing = [step for step in sources.values() if not step['present']]
    external = external_checks(selected, paths)
    external_available = all(step['state'] in ('available', 'creatable') for step in external)
    report = dict(package_root=str(paths.root), source_files=len(sources), missing_sources=missing,
                  sources_available=available, external=external, external_paths_available=external_available,
                  scope=CHECK_SCOPE)
    if json_mode:
        print(json.dumps(report, indent=2))
    else:
        print(f"Package root: {paths.root}\nSource files: {len(sources)-len(missing)}/{len(sources)} present")
        display_sources(missing)
        print()
        display_external(external)
        print(f"\n{report['scope']}")
    return int(not available or (args.strict and not external_available))


if __name__ == '__main__':
    raise SystemExit(main())
