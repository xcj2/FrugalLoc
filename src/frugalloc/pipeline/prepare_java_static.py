"""Call original Java analysis on the exact same snapshot used by model stages."""
import argparse
import json
from pathlib import Path
from java_pipeline import validate_snapshot


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--repo-root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    from java_current_static import analyze_instance, read_jsonl
    rows = read_jsonl(args.dataset)
    if len(rows) != 1:
        raise ValueError('Cost static stage requires exactly one instance')
    row = rows[0]
    repository = validate_snapshot(row, args.repo_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    destination = args.output_dir / row['instance_id']
    audit = analyze_instance(row, repository, destination)
    for name, value in [('records.jsonl', audit),
                        ('file_records.jsonl', json.loads((destination / 'file_static_record.json').read_text(encoding='utf-8'))),
                        ('function_records.jsonl', json.loads((destination / 'function_static_record.json').read_text(encoding='utf-8')))]:
        (args.output_dir / name).write_text(json.dumps(value, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
