"""FrugalLoc command-line interface."""
import argparse,importlib.metadata,json,os,shutil,subprocess,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
def doctor():
    packages={}
    for name in ['openai','httpx','pandas','numpy','Pillow','Pygments','requests','tree-sitter','tree-sitter-java']:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    tools={name:bool(shutil.which(name)) for name in ['git','dot']}
    print(json.dumps({'python':sys.version.split()[0],'packages':packages,'tools':tools,
        'code_font_configured':bool(os.environ.get('FRUGALLOC_CODE_FONT')),
        'api_key_in_environment':bool(os.environ.get('OPENAI_API_KEY')),'model_calls':0},indent=2))
    return 0 if all(tools.values()) and all(packages[n] for n in ['openai','httpx','pandas','numpy','Pillow','Pygments','requests']) else 2

def build_worker_command(args):
    from .pipeline.model_profiles import resolve_profile
    profile=resolve_profile(args.model,args.model_profile)
    url=args.api_base or os.environ.get('OPENAI_BASE_URL') or os.environ.get('OPENAI_API_BASE')
    execute=args.command=='run' or (args.command=='ablation' and args.execute)
    if not url:
        if execute:raise ValueError('Set OPENAI_BASE_URL or pass --api-base')
        url='https://example.invalid/v1'
    cmd=[sys.executable,str(HERE/'pipeline/runner.py'),'--dataset',str(Path(args.dataset).resolve()),
         '--language',args.language,'--model',args.model,'--model-profile',profile,'--api-base',url,
         '--variant',args.variant,'--output',str(Path(args.output).resolve())]
    for iid in args.instance_id:cmd+=['--instance-id',iid]
    if args.language=='python':cmd+=['--repo-cache',str(Path(args.repo_cache).resolve()),'--static-profile','v4','--dataset-name',args.dataset_name]
    else:cmd+=['--java-repo-root',str(Path(args.java_repo_root).resolve())]
    if execute:cmd+=['--execute']
    return cmd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('doctor',help='Check local dependencies without API calls')
    for name in ['plan','run','ablation']:
        a=sub.add_parser(name,help={'plan':'Print a stage plan without model calls','run':'Run the full pipeline; sends paid model requests','ablation':'Plan a Python ablation; --execute starts model calls'}[name])
        a.add_argument('--dataset',required=True)
        a.add_argument('--instance-id',action='append',default=[])
        a.add_argument('--language',choices=['python','java'],default='python')
        a.add_argument('--repo-cache',default='.cache/frugalloc/repos')
        a.add_argument('--java-repo-root',default='.cache/frugalloc/java')
        a.add_argument('--dataset-name',default='SWE-bench/SWE-bench_Lite')
        a.add_argument('--model',default='qwen3.8-flash')
        a.add_argument('--model-profile',choices=['qwen','gpt-low','deepseek-disabled'])
        a.add_argument('--variant',choices=['complete','without-file','without-function-reranking','without-multimodal'],default='complete',required=name=='ablation')
        a.add_argument('--api-base')
        a.add_argument('--output',required=True)
        if name=='ablation':a.add_argument('--execute',action='store_true')
    a=sub.add_parser('prepare',help='Prepare exact source snapshots; no model calls')
    a.add_argument('--dataset',required=True);a.add_argument('--instance-id',action='append',default=[])
    a.add_argument('--language',choices=['python','java'],default='python')
    a.add_argument('--repo-cache',default='.cache/frugalloc/repos');a.add_argument('--java-repo-root',default='.cache/frugalloc/java')
    a.add_argument('--local-repo')
    a=sub.add_parser('summarize',help='Read existing timing and usage logs')
    a.add_argument('--output',required=True)
    a=sub.add_parser('freeze-review',help='Export self-contained frozen review inputs; no model calls')
    a.add_argument('--source',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
    a.add_argument('--model',required=True)
    a.add_argument('--variant',choices=['complete','without-file','without-function-reranking'],default='complete')
    a=sub.add_parser('rq4',help='Plan/replay frozen model-specific review inputs; --execute sends model requests')
    a.add_argument('--inputs',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
    a.add_argument('--model',required=True);a.add_argument('--model-profile',choices=['qwen','gpt-low','deepseek-disabled'])
    a.add_argument('--api-base');a.add_argument('--execute',action='store_true')
    args=p.parse_args()
    try:
        if args.command=='doctor':return doctor()
        if args.command=='prepare':
            from .repositories import prepare
            prepare(args);return 0
        if args.command=='freeze-review':
            from .review_experiments import freeze_review
            print(json.dumps(freeze_review(args.source,args.output,args.model,args.variant),ensure_ascii=False,indent=2));return 0
        if args.command=='rq4':
            from .review_experiments import replay_review
            print(json.dumps(replay_review(args),ensure_ascii=False,indent=2));return 0
        env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
        if args.command=='summarize':
            cmd=[sys.executable,str(HERE/'pipeline/runner.py'),'--output',str(Path(args.output).resolve()),'--summarize']
            return subprocess.run(cmd,env=env).returncode
        cmd=build_worker_command(args);payload=''
        if '--execute' in cmd:
            if os.environ.get('FRUGALLOC_OFFLINE')=='1':raise ValueError('API execution is disabled by FRUGALLOC_OFFLINE')
            key=os.environ.get('OPENAI_API_KEY')
            if not key:raise ValueError('Set OPENAI_API_KEY in the process environment')
            payload=key+'\n';env.pop('OPENAI_API_KEY',None)
        return subprocess.run(cmd,input=payload,encoding='utf-8',env=env).returncode
    except (ValueError,FileNotFoundError,FileExistsError) as e:p.error(str(e))

if __name__=='__main__':raise SystemExit(main())
