"""Audited, sequential per-instance full-method cost experiment. Dry run by default."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from telemetry import Ledger, read_events, summarize_requests
import java_pipeline

HERE = Path(__file__).resolve().parent
ADAPTER = HERE.parent / 'engines' / 'python'
COMPACT = HERE.parent / 'engines' / 'fusion' / 'apply_function_compact_v2_fileprior.py'


class StaticDriftSkip(RuntimeError):
    """The fresh static candidate order differs too much to compare safely."""


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def stages(args, root):
    graph = root / 'graph_cache'
    out = lambda stage: root / stage
    records = lambda stage: out(stage) / 'records.jsonl'
    shared = ['--graph-cache', graph, '--repo-cache', args.repo_cache,
              '--dataset-cache', root / 'dataset_cache', '--dataset', args.dataset_name,
              '--model', args.model, '--api-base-url', args.api_base]
    def entry(name, script, flags):
        return name, str(script), list(map(str, flags))
    return [
        entry('static', HERE / 'prepare_static.py', [
            '--row', root / 'row.json', '--graph-cache', graph,
            '--repo-cache', args.repo_cache, '--output-dir', out('static'),
            '--profile', args.static_profile]),
        entry('file', args.adapter / 'run_file_selective_responsibility_v2.py', [
            '--candidate-records', records('static'), '--dataset', root / 'dataset.jsonl',
            '--instance-list', root / 'instance_list.txt', '--repository-cache', args.repo_cache,
            '--graph-cache', graph, '--output-dir', out('file'), '--model', args.model,
            '--api-base-url', args.api_base, '--function-consensus-evidence', '--functions-per-file', 2]),
        entry('semantic', args.adapter / 'run_function_fullrank_v1.py', shared + [
            '--output-dir', out('semantic'), '--file-records', records('file'),
            '--file-topk', 10, '--ranking-architecture', 'hierarchical-compact-v1']),
        entry('fusion', args.compact_script, [
            '--input-records', records('semantic'), '--output-dir', out('fusion'), '--keep', 30]),
        entry('text', args.adapter / 'run_function_card_rerank_v1.py', shared + [
            '--output-dir', out('text'), '--stage1-records', records('fusion'),
            '--panel-size', 30, '--output-size', 10, '--direct-topk',
            '--direct-use-responsibility-prompt', '--use-responsibility-cards',
            '--strict-grounded-responsibility', '--use-static-discrepancies',
            '--tiered-static-discrepancies', '--audit-issue-profile',
            '--stable-rerank-prompt', '--stable-candidate-rank', '--rank-depth-guidance']),
        entry('codegraph', args.adapter / 'run_function_statement_visual_rerank_v1.py', shared + [
            '--function-records', records('text'), '--stage1-records', records('fusion'),
            '--base-prompt-dir', out('text'), '--output-dir', out('codegraph'),
            '--candidate-source', 'final', '--visual-mode', 'source-context-audit',
            '--blind-visual-rerank', '--blind-audit-gate', 'all', '--joint-multimodal-rerank',
            '--text-aligned-joint-prompt-v3', '--text-aligned-include-full-cards',
            '--text-aligned-v3-legacy-decision-reason', '--codegraph-prompt-variant', 'contract-path',
            '--compact-functions-per-image', 5, '--compact-anchors-per-function', 2,
            '--visual-token-budget', 3600, '--function-candidate-k', 10,
            '--statement-k', 40, '--output-size', 10]),
    ]


def public_stages(args,root):
    """Use the fixed primary stages or one explicitly named component ablation."""
    if args.language=='java':
        return java_pipeline.stages(args,root)
    plan=stages(args,root)
    plan=[(name,str(HERE/'review_stage.py') if name=='codegraph' else script,flags) for name,script,flags in plan]
    variant=getattr(args,'variant','complete')
    if variant=='without-file':
        changed=[]
        for name,script,flags in plan:
            flags=list(flags)
            if name=='file':
                script=str(HERE/'prepare_variant.py')
                flags=['--mode','scope','--input-records',str(root/'static/records.jsonl'),'--output-dir',str(root/'file')]
            elif name=='semantic':
                flags[flags.index('--ranking-architecture')+1]='hierarchical-compact-v2'
                flags.append('--bypass-file-hierarchy')
            elif name=='fusion':
                script=str(HERE/'prepare_variant.py')
                flags=['--mode','keep-ranking','--input-records',str(root/'semantic/records.jsonl'),'--output-dir',str(root/'fusion')]
            changed.append((name,script,flags))
        plan=changed
    elif variant=='without-function-reranking':
        plan=[(name,str(HERE/'function_details_stage.py') if name=='text' else script,
               list(flags)+(['--without-function-text-reranking'] if name=='codegraph' else [])) for name,script,flags in plan]
    elif variant=='without-multimodal':
        plan=[entry for entry in plan if entry[0]!='codegraph']
    elif variant!='complete':raise ValueError('Unknown ablation')
    return plan


def rows_from(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def validate_stage(root, name, instance_id):
    path = root / name / 'records.jsonl'
    if not path.exists():
        raise RuntimeError('Stage produced no records: ' + name)
    rows = rows_from(path)
    if len(rows) != 1 or rows[0].get('instance_id') != instance_id:
        raise RuntimeError('Stage must produce exactly this instance: ' + name)
    # Keep inference fallbacks visible, rather than silently calling them valid.
    return {k: v for k, v in rows[0].items()
            if (k.endswith('error') or k.endswith('warning') or k in
                ('warnings', 'fallback_used', 'gold_mapping_fallback')) and v}


def aggregate(root):
    results = []
    for directory in sorted((root / 'instances').iterdir()):
        if not directory.is_dir():
            continue
        summary = directory / 'cost.json'
        try:
            state = json.loads(summary.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            state = {'instance_id': directory.name, 'status': 'interrupted', 'wall_seconds': None}
        state.update(summarize_requests(read_events(directory / 'requests.jsonl')))
        results.append(state)
    totals = {key: sum(row[key] for row in results) for key in (
        'requests', 'known_prompt_tokens', 'known_completion_tokens', 'known_total_tokens',
        'unknown_usage_requests', 'incomplete_requests', 'corrupt_ledger_lines')}
    finished = [r for r in results if r.get('wall_seconds') is not None]
    attempted = [r for r in results if r['status'] != 'setup_failed']
    successful = [r for r in finished if r['status'] == 'completed']
    stage_summary = {}
    for result in results:
        for stage in result.get('stages', []):
            group = stage_summary.setdefault(stage['stage'], {
                'attempted_instances': 0, 'seconds': 0.0, 'known_total_tokens': 0})
            group['attempted_instances'] += 1
            group['seconds'] += stage['seconds']
            group['known_total_tokens'] += stage.get('usage', {}).get('known_total_tokens', 0)
    for group in stage_summary.values():
        group['mean_seconds'] = group['seconds'] / group['attempted_instances']
    report = dict(totals, selected_instances_with_records=len(results),
                  setup_failed_instances=len(results) - len(attempted), attempted_instances=len(attempted),
                  completed_instances=sum(r['status'] == 'completed' for r in results),
                  measured_instances=len(finished),
                  mean_wall_seconds_measured=sum(r['wall_seconds'] for r in finished) / len(finished) if finished else None,
                  mean_wall_seconds_successful=sum(r['wall_seconds'] for r in successful) / len(successful) if successful else None,
                  mean_known_tokens_per_attempted_instance=totals['known_total_tokens'] / len(attempted) if attempted else None,
                  usage_complete=all(r['usage_complete'] for r in results),
                  timing_boundary='Prepared local repositories to final output; includes interpreter startup, local scoring and I/O; excludes repository download and experiment setup.',
                  cache_policy='Fresh graph, static candidates and all model stages; local repository/snapshot reused. OS/provider caches are not cleared.')
    report['stage_summary'] = stage_summary
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        report['method'] = manifest.get('method', 'our_method')
        report['language'] = manifest.get('language', 'python')
        if manifest.get('method') == 'CoSIL':
            report['timing_boundary'] = manifest['timing_note']
            report['cache_policy'] = 'Fresh CoSIL repository structure, file search and function search; prepared exact source snapshot. OS/provider caches are not cleared.'
    save(root / 'summary.json', report)
    save(root / 'instances.json', results)
    if results:
        keys = ['instance_id', 'status', 'wall_seconds', 'requests', 'known_prompt_tokens',
                'known_completion_tokens', 'known_total_tokens', 'unknown_usage_requests',
                'incomplete_requests', 'usage_complete']
        with (root / 'instances.csv').open('w', encoding='utf-8-sig', newline='') as out:
            writer = csv.DictWriter(out, keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(results)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path)
    p.add_argument('--language', choices=['python', 'java'], default='python')
    p.add_argument('--java-adapter', type=Path, default=java_pipeline.JAVA_ADAPTER)
    p.add_argument('--java-repo-root', type=Path)
    p.add_argument('--dataset-name', default='SWE-bench/SWE-bench_Lite')
    p.add_argument('--instance-id', action='append', default=[])
    p.add_argument('--model')
    p.add_argument('--api-base')
    p.add_argument('--variant', choices=['complete','without-file','without-function-reranking','without-multimodal'], default='complete')
    p.add_argument('--model-profile', choices=['qwen','gpt-low','deepseek-disabled'])
    p.add_argument('--static-profile', choices=['v3', 'v4'])
    p.add_argument('--adapter', type=Path, default=ADAPTER)
    p.add_argument('--compact-script', type=Path, default=COMPACT)
    p.add_argument('--repo-cache', type=Path, default=Path('.cache/frugalloc/repos'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true', help='Opt in to paid model requests.')
    p.add_argument('--summarize', action='store_true', help='Reconstruct usage from durable logs after interruption.')
    p.add_argument('--expected-static', type=Path, help='Optional historical static records: require identical top-50 before model calls.')
    p.add_argument('--static-drift-policy', choices=['strict', 'tolerant'], default='strict',
                   help='In tolerant mode allow only small tail changes; skip larger drift before model calls.')
    args = p.parse_args()
    from model_profiles import resolve_profile
    if args.model:
        args.model_profile = resolve_profile(args.model,args.model_profile)
    if args.language == 'java' and args.variant != 'complete':
        p.error('The paper ablations apply to the Python implementation')
    if args.summarize:
        print(json.dumps(aggregate(args.output), indent=2))
        return
    if not all((args.dataset, args.model, args.api_base)):
        p.error('--dataset, --model, --api-base required')
    if args.language == 'python' and not args.static_profile:
        p.error('Python requires --static-profile')
    if args.language == 'java':
        if not args.java_repo_root:
            p.error('Java requires --java-repo-root')
        if args.static_profile:
            p.error('--static-profile is Python-only; Java uses its existing static implementation')
    if not args.api_base.startswith('https://') or '@' in args.api_base or '?' in args.api_base:
        p.error('Use an HTTPS base URL without credentials or query parameters')
    rows = rows_from(args.dataset)
    all_ids = [r['instance_id'] for r in rows]
    if len(set(all_ids)) != len(all_ids):
        p.error('Duplicate instance IDs in dataset; refusing double counting')
    if set(args.instance_id) - set(all_ids):
        p.error('Requested instance ID missing from dataset')
    rows = [r for r in rows if not args.instance_id or r['instance_id'] in args.instance_id]
    if not rows:
        p.error('No instances selected')
    for row in rows:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', row['instance_id']) or row['instance_id'] in ('.', '..'):
            p.error('Unsafe instance ID')
    if args.output.exists():
        p.error('Output already exists. Use a NEW directory; never reuse historical model outputs.')
    planner = public_stages
    plan = {row['instance_id']: planner(args, args.output / 'instances' / row['instance_id']) for row in rows}
    scripts = {Path(script) for stage_list in plan.values() for _, script, _ in stage_list}
    missing = [str(s) for s in scripts if not s.is_file()]
    if missing:
        p.error('Missing scripts: ' + ', '.join(missing))
    if not args.execute:
        print(json.dumps({'dry_run': True, 'instances': len(rows), 'plan': plan}, ensure_ascii=False, indent=2))
        return
    credential=sys.stdin.readline().strip()
    if not credential:p.error('Credential required on stdin; no API request sent')
    # Complete all read-only readiness checks before the first paid request.
    for row in rows:
        repo = str(row['repo'])
        commit = str(row['base_commit'])
        if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo) or not re.fullmatch(r'[0-9a-fA-F]{7,64}', commit):
            p.error('Invalid repository or commit')
        if args.language == 'java':
            try:
                java_pipeline.validate_snapshot(row, args.java_repo_root)
            except (OSError, ValueError) as exc:
                p.error('Java snapshot preflight failed: ' + str(exc))
            continue
        repo_key = hashlib.sha1(repo.encode('utf-8')).hexdigest()[:10]
        snapshot = args.repo_cache.parent / 'swb_snapshots' / repo_key / commit
        git_repo = args.repo_cache / repo.replace('/', '__')
        if not (snapshot / '.snapshot_complete').is_file():
            p.error('Prepare local snapshot first: ' + str(snapshot))
        check = subprocess.run(['git', '-c', 'safe.directory=' + git_repo.resolve().as_posix(),
                                '-C', str(git_repo), 'cat-file', '-e', commit + '^{commit}'], capture_output=True)
        if check.returncode:
            p.error('Commit missing in local repository: ' + str(git_repo))
    expected = {r['instance_id']: r for r in rows_from(args.expected_static)} if args.expected_static else None
    if expected is not None and any(r['instance_id'] not in expected for r in rows):
        p.error('Expected static records do not cover all selected instances')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'instances').mkdir()
    manifest = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest['python'] = sys.executable
    manifest['instance_ids'] = [r['instance_id'] for r in rows]
    # Hash all adapter sources: imported helper changes must be traceable too.
    active_adapter = args.java_adapter if args.language == 'java' else args.adapter
    sources = set(active_adapter.glob('*.py')) | scripts | set(HERE.glob('*.py'))
    fusion_helper = args.compact_script.parent / 'tune_function_compact_lite_top30_v1.py'
    if fusion_helper.exists():
        sources.add(fusion_helper)
    manifest['source_sha256'] = {str(s): hashlib.sha256(s.read_bytes()).hexdigest() for s in sorted(sources)}
    manifest['dataset_sha256'] = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    save(args.output / 'manifest.json', manifest)
    for row in rows:
        iid = row['instance_id']
        root = args.output / 'instances' / iid
        root.mkdir()
        save(root / 'row.json', row)
        (root / 'dataset.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
        (root / 'instance_list.txt').write_text(iid + '\n', encoding='utf-8')
        ledger = Ledger(root / 'stages.jsonl', {'instance_id': iid})
        state = {'instance_id': iid, 'status': 'running', 'stages': []}
        start = time.perf_counter()
        ledger.emit('instance_start')
        try:
            for name, script, flags in plan[iid]:
                env = os.environ.copy()
                env.pop('OPENAI_API_KEY',None)
                env.update(COST_CONTEXT=json.dumps({'instance_id': iid, 'stage': name}),
                           COST_LANGUAGE=args.language,
                           FRUGALLOC_MODEL_PROFILE=args.model_profile,
                           FRUGALLOC_VARIANT=args.variant,
                           COST_LEDGER=str((root / 'requests.jsonl').resolve()),
                           COST_ROW=str((root / 'row.json').resolve()),
                           COST_REPO_CACHE=str(args.repo_cache.resolve()),
                           OPENAI_API_BASE=args.api_base, OPENAI_BASE_URL=args.api_base,
                           PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
                cmd = [sys.executable, str(HERE / 'bootstrap.py'), str(active_adapter), script, *flags]
                ledger.emit('stage_start', stage=name)
                stage_start = time.perf_counter()
                with (root / (name + '.log')).open('w', encoding='utf-8') as log:
                    completed = subprocess.run(cmd, env=env, input=credential+'\n', encoding='utf-8', stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                elapsed = time.perf_counter() - stage_start
                stage = {'stage': name, 'seconds': elapsed, 'exit_code': completed.returncode}
                state['stages'].append(stage)
                stage_events = [e for e in read_events(root / 'requests.jsonl') if e.get('stage') == name]
                stage['usage'] = summarize_requests(stage_events)
                ledger.emit('stage_end', **stage)
                if completed.returncode:
                    raise RuntimeError('Stage failed: ' + name)
                warnings = validate_stage(root, name, iid)
                if warnings:
                    stage['fallback_or_error_fields'] = warnings
                if name == 'static' and expected is not None:
                    candidate_path = root / 'static' / ('file_records.jsonl' if args.language == 'java' else 'records.jsonl')
                    actual = rows_from(candidate_path)[0]
                    top50 = lambda r: list(r.get('candidate_topk') or r.get('candidate_order') or [])[:50]
                    fresh, historical = top50(actual), top50(expected[iid])
                    # Small repositories legitimately contain fewer than 50
                    # candidate files. Require equal, nonempty saved lists;
                    # strict mode below still requires their exact full order.
                    if not fresh or not historical or len(fresh) != len(historical):
                        raise StaticDriftSkip('Static candidate list length mismatch; stopped before paid requests')
                    top10_overlap = len(set(fresh[:10]) & set(historical[:10]))
                    top50_overlap = len(set(fresh) & set(historical))
                    audit = {'exact_match': fresh == historical,
                             'top5_order_match': fresh[:5] == historical[:5],
                             'top10_overlap': top10_overlap, 'top50_overlap': top50_overlap,
                             'policy': args.static_drift_policy}
                    stage['static_candidate_audit'] = audit
                    state['static_candidate_audit'] = audit
                    if fresh != historical:
                        if args.static_drift_policy == 'strict':
                            raise RuntimeError('Static Top-50 differs from historical input; stopped before paid requests')
                        if not (audit['top5_order_match'] and top10_overlap >= 9 and top50_overlap >= 45):
                            raise StaticDriftSkip('Large static candidate drift; stopped before paid requests')
            state['status'] = 'completed_with_warnings' if any(s.get('fallback_or_error_fields') for s in state['stages']) else 'completed'
        except StaticDriftSkip as exc:
            state['status'] = 'skipped_static_drift'
            state['error_type'] = type(exc).__name__
            print(iid + ': skipped_static_drift; no model request sent', flush=True)
        except Exception as exc:
            state['status'] = 'failed'
            state['error_type'] = type(exc).__name__
            print(iid + ': failed; inspect stage logs', flush=True)
        finally:
            state['wall_seconds'] = time.perf_counter() - start
            if state['status'] == 'running':
                state['status'] = 'interrupted'
            ledger.emit('instance_end', status=state['status'], wall_seconds=state['wall_seconds'])
            state.update(summarize_requests(read_events(root / 'requests.jsonl')))
            save(root / 'cost.json', state)
            aggregate(args.output)
        print(iid + ': ' + state['status'], flush=True)

    from final_predictions import export_predictions
    export_predictions(args.output,args.language,args.variant)


if __name__ == '__main__':
    main()
