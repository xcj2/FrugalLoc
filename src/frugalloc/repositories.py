"""Prepare immutable source snapshots before model inference."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import uuid

def git(*args):
    env=os.environ.copy();env['GIT_TERMINAL_PROMPT']='0'
    return subprocess.run(['git',*map(str,args)],env=env,check=True,capture_output=True)

def export_snapshot(repository, commit, destination, marker, metadata):
    destination=Path(destination).resolve()
    if destination.exists():
        if not (destination/marker).is_file():raise ValueError('Existing snapshot lacks a completion marker')
        if marker.endswith('.json'):
            saved=json.loads((destination/marker).read_text(encoding='utf-8'))
            if any(saved.get(k)!=v for k,v in metadata.items()):raise ValueError('Snapshot metadata mismatch')
        return destination
    destination.parent.mkdir(parents=True,exist_ok=True)
    stage=destination.parent/('.partial-'+uuid.uuid4().hex)
    stage.mkdir(exist_ok=False)
    # Git exports only this exact commit; no checkout of a shared working tree.
    with tempfile.TemporaryFile() as archive:
        env=os.environ.copy();env['GIT_TERMINAL_PROMPT']='0'
        subprocess.run(['git','-C',str(repository),'archive','--format=tar',commit],
                       check=True,stdout=archive,stderr=subprocess.PIPE,env=env)
        archive.seek(0)
        with tarfile.open(fileobj=archive,mode='r:') as tar:
            tar.extractall(stage,filter='data')
    (stage/marker).write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    stage.rename(destination)
    return destination

def prepare(args):
    dataset=Path(args.dataset)
    rows=[json.loads(x) for x in dataset.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    ids=[r['instance_id'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate instance IDs')
    if set(args.instance_id)-set(ids):raise ValueError('Requested instance missing from dataset')
    rows=[r for r in rows if not args.instance_id or r['instance_id'] in args.instance_id]
    if not rows:raise ValueError('No instances selected')
    if args.local_repo and len({r['repo'] for r in rows})!=1:raise ValueError('--local-repo requires one repository')
    repo_cache=Path(args.repo_cache).resolve()
    result=[]
    for row in rows:
        slug,commit=str(row['repo']),str(row['base_commit'])
        if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',slug) or not re.fullmatch(r'[0-9a-fA-F]{7,64}',commit):
            raise ValueError('Invalid repository or commit')
        repository=repo_cache/slug.replace('/','__')
        if not repository.exists():
            repository.parent.mkdir(parents=True,exist_ok=True)
            origin=str(Path(args.local_repo).resolve()) if args.local_repo else 'https://github.com/'+slug+'.git'
            git('clone','--no-checkout',origin,repository)
        if not (repository/'.git').exists():raise ValueError('Repository cache is not a Git checkout')
        try:git('-C',repository,'cat-file','-e',commit+'^{commit}')
        except subprocess.CalledProcessError:
            if args.local_repo:raise ValueError('Commit unavailable in local repository')
            git('-C',repository,'fetch','origin',commit)
        full=git('-C',repository,'rev-parse',commit+'^{commit}').stdout.decode().strip()
        if full!=commit:raise ValueError('Use the complete commit hash in dataset rows')
        if args.language=='python':
            key=hashlib.sha1(slug.encode()).hexdigest()[:10]
            dest=repo_cache.parent/'swb_snapshots'/key/commit;marker='.snapshot_complete'
        else:
            dest=Path(args.java_repo_root).resolve()/'_c'/commit;marker='.complete.json'
        export_snapshot(repository,commit,dest,marker,{'repo':slug,'commit':commit})
        result.append({'instance_id':row['instance_id'],'snapshot':str(dest)})
    print(json.dumps({'prepared':result,'model_calls':0},indent=2))
