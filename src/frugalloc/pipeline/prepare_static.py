"""Rebuild graph and file candidates with the existing method's functions."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--row', type=Path, required=True)
    p.add_argument('--graph-cache', type=Path, required=True)
    p.add_argument('--repo-cache', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--profile', choices=['v3', 'v4'], required=True)
    args = p.parse_args()
    from swebench_static_stage1 import ensure_checkout
    from swebench_stage1_program_graph_v11 import build_bundle
    from swebench_program_graph_v11 import save_bundle
    from swebench_fileonly_static_v1 import process_instance as base_candidates
    from swebench_fileonly_static_v3_from_v1 import process_instance as candidates_v3
    from swebench_fileonly_static_v4_compact import rerank as compact
    row = json.loads(args.row.read_text(encoding='utf-8'))
    repo = ensure_checkout(row['repo'], row['base_commit'], args.repo_cache)
    args.graph_cache.mkdir(parents=True, exist_ok=False)
    bundle = build_bundle(row['instance_id'], repo, row['problem_statement'])
    save_bundle(bundle, args.graph_cache / (row['instance_id'] + '.pkl.gz'))
    base = base_candidates(row, args.graph_cache, args.repo_cache, 50)
    result = candidates_v3(
        base,
        row['problem_statement'],
        args.graph_cache,
        preserve_ambiguity_confidence=(args.profile == 'v4'),
    )
    if args.profile == 'v4':
        result = compact(result)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'records.jsonl').write_text(json.dumps(result) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
