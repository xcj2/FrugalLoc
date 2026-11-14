"""Java stage plan. Uses the original Java algorithms, no historical model outputs."""
from pathlib import Path
import json

JAVA_ADAPTER = Path(__file__).resolve().parents[1] / 'engines' / 'java'


def validate_snapshot(row, root):
    commit = str(row['base_commit'])
    path = root / '_c' / commit
    marker = path / '.complete.json'
    data = json.loads(marker.read_text(encoding='utf-8'))
    if data.get('repo') != row['repo'] or data.get('commit') != commit:
        raise ValueError('Java snapshot marker does not match repository/commit')
    if not any(path.rglob('*.java')):
        raise ValueError('Java snapshot contains no Java source')
    # Model stages always read _c/<commit>. Reject conflicting static-stage aliases.
    alias = root / row['instance_id']
    if alias.exists() and alias.resolve() != path.resolve():
        raise ValueError('Conflicting Java instance snapshot alias')
    return path


def stages(args, root):
    def entry(name, script, flags):
        return name, str(script), list(map(str, flags))
    records = lambda name: root / name / 'records.jsonl'
    shared = ['--dataset', root / 'dataset.jsonl', '--analysis-root', root / 'static',
              '--repo-root', args.java_repo_root, '--model', args.model, '--api-base-url', args.api_base]
    a = args.java_adapter
    return [
        entry('static', Path(__file__).parent / 'prepare_java_static.py', [
            '--dataset', root / 'dataset.jsonl', '--repo-root', args.java_repo_root,
            '--output-dir', root / 'static']),
        entry('file', a / 'java_file_model_rerank.py', shared + [
            '--file-records', root / 'static/file_records.jsonl', '--output-dir', root / 'file']),
        entry('semantic', Path(__file__).parent / 'aligned_semantic_stage.py', shared + [
            '--file-rerank-records', records('file'), '--output-dir', root / 'semantic']),
        entry('fusion', Path(__file__).parent / 'aligned_fusion_stage.py', ['--input-records', records('semantic'),
            '--dataset', root / 'dataset.jsonl', '--analysis-root', root / 'static',
            '--repo-root', args.java_repo_root, '--output-dir', root / 'fusion', '--keep', 30]),
        entry('text', Path(__file__).parent / 'aligned_text_stage.py', shared + [
            '--function-records', records('fusion'), '--output-dir', root / 'text']),
        entry('codegraph', Path(__file__).parent / 'aligned_codegraph_stage.py', shared + [
            '--function-text-records', records('text'), '--function-records', records('fusion'),
            '--output-dir', root / 'codegraph']),
    ]
