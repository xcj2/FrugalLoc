"""Freeze and replay actual multimodal inputs without regenerating upstream stages."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,os,re,shutil,sys,time

PIPE=Path(__file__).resolve().parent/'pipeline'
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def rows(p):return [json.loads(l) for l in Path(p).read_text(encoding='utf-8-sig').splitlines() if l.strip()]
def contracts():
    sys.path.insert(0,str(PIPE))
    import ranking_only_review_contract as c
    return c
def system_for(variant):
    value=contracts().SYSTEM_PROMPT
    if variant=='without-function-reranking':
        value=value.replace('PRELIMINARY TEXT ORDER','PRELIMINARY FUSION ORDER').replace('The previous rationale is an\nunverified hypothesis. ', '')
    return value
def candidate_labels(reference):
    if reference.get('anonymous_to_real'):
        labels=reference.get('candidate_labels') or dict(zip(reference.get('candidate_function_ids',[]),reference.get('candidate_function_labels',[])))
        result={f:labels[c] for f,c in reference['anonymous_to_real'].items()}
    else:
        order=reference.get('final_order_ids') or reference.get('ranked_candidate_ids')
        labels=reference.get('final_order_labels') or reference.get('ranked_function_labels')
        if not order or not labels or len(order)!=len(labels):raise ValueError('Saved F-ID/function identity mapping is unavailable')
        result=dict(zip(order,labels))
    if set(result)!={f'F{k:02d}' for k in range(1,11)}:raise ValueError('Require the complete ten-function identity mapping')
    return result

def saved_file_order(iid,model,record_path=None,reference=None):
    paths=[]
    if record_path:paths=[Path(record_path)]
    elif reference:
        for parent in list(Path(reference).parents)[:4]:
            for name in ['file','file_rerank','file_level']:
                p=parent/name/'records.jsonl'
                if p.is_file():paths.append(p)
    found=[]
    for p in dict.fromkeys(paths):
        matches=[r for r in rows(p) if r.get('instance_id')==iid]
        if not matches:continue
        if len(matches)!=1:raise ValueError('Saved file ranking contains duplicate instance records')
        r=matches[0]
        if r.get('model') and r['model']!=model:raise ValueError('Saved file ranking uses a different model')
        order=r.get('file_order') or r.get('file_predictions')
        if isinstance(order,list):found.append(order)
    if not found:return None
    if any(x!=found[0] for x in found[1:]):raise ValueError('Ambiguous saved file rankings; specify the original file-record source')
    return found[0]

def _resolve(folder,path):
    p=Path(path)
    if p.is_absolute():return p
    for parent in [folder,*folder.parents]:
        if (parent/p).is_file():return parent/p
    raise FileNotFoundError('Frozen input file is unavailable: '+str(path))

def discover(source,model,variant):
    source=Path(source)
    run_manifest=source/'manifest.json'
    if run_manifest.is_file():
        run=load(run_manifest)
        if 'arm_inputs' not in run:
            if run.get('model') and run['model']!=model:raise ValueError('Requested model differs from the saved pipeline model')
            if run.get('variant') and run['variant']!=variant:raise ValueError('Requested ablation differs from the saved pipeline variant')
    plan_path=source/'plan.json'
    if plan_path.is_file():
        plan=load(plan_path)
        if plan.get('model') and plan['model']!=model:raise ValueError('Requested model differs from the frozen upstream model')
        jobs=plan.get('jobs',[])
        if jobs and all('prompt_file' in j and 'images' in j and 'reference' in j for j in jobs):
            for j in jobs:
                yield {'instance_id':j['instance_id'],'cohort':j.get('cohort',''),'prompt':Path(j['prompt_file']),
                    'system_text':system_for(variant),'images':[Path(p) for p in j['images']],
                    'labels':candidate_labels(load(j['reference'])),'max_completion_tokens':plan.get('request_parameters',{}).get('max_completion_tokens',1280),
                    'file_predictions':saved_file_order(j['instance_id'],model,j.get('file_records'),j['reference'])}
            return
        if jobs and all('output' in j and 'reference' in j for j in jobs):
            for j in jobs:
                folder=Path(j['output'])/'codegraph'/j['instance_id']
                audit=load(folder/'compressed_input_audit.json')
                images=audit.get('image_order') or list(audit.get('relation_images_unchanged',[]))+[s['compressed'] for s in audit['sources']]
                yield {'instance_id':j['instance_id'],'cohort':j.get('cohort',''),'prompt':folder/'ranking_only_prompt.txt',
                    'system_text':system_for(variant),'images':[Path(p) for p in images],
                    'labels':candidate_labels(load(j['reference'])),'max_completion_tokens':audit.get('max_completion_tokens',1280),
                    'file_predictions':saved_file_order(j['instance_id'],model,j.get('file_records'),j['reference'])}
            return
    manifests=[]
    for p in sorted(source.rglob('manifest.json')):
        v=load(p)
        if 'cropped' in v.get('arm_inputs',{}):manifests.append((p,v))
    if manifests:
        for p,v in manifests:
            folder=p.parent;arm=v['arm_inputs']['cropped'];sysfile=arm.get('system_prompt_file')
            system=_resolve(folder,sysfile).read_text(encoding='utf-8') if sysfile else system_for(variant)
            images=([Path(v['relation_image']['path'])] if v.get('relation_image') else [])+[Path(x['cropped']) for x in v['source_panels']]
            yield {'instance_id':v['instance_id'],'cohort':'','prompt':_resolve(folder,arm.get('prompt_file','prompt.txt')),
                'system_text':system,'images':images,'labels':candidate_labels(v),'max_completion_tokens':1280}
        return
    found=0
    for p in sorted(source.rglob('ranking_only_prompt.txt')):
        folder=p.parent;audit=load(folder/'compressed_input_audit.json')
        ref=folder/'result.json'
        reference=load(ref) if ref.is_file() else rows(folder.parent/'records.jsonl')[0]
        images=audit.get('image_order') or list(audit.get('relation_images_unchanged',[]))+[s['compressed'] for s in audit['sources']]
        found+=1
        relative=p.relative_to(source).parts
        cohort=next((part for part in relative if part in ['lite','verified']), '')
        yield {'instance_id':folder.name,'cohort':cohort,'prompt':p,'system_text':system_for(variant),'images':[Path(x) for x in images],
            'labels':candidate_labels(reference),'max_completion_tokens':audit.get('max_completion_tokens',1280),
            'file_predictions':saved_file_order(folder.name,model,reference=ref)}
    if not found:raise ValueError('No saved review input bundle was found')

def freeze_review(source,output,model,variant='complete'):
    from .pipeline.model_profiles import resolve_profile
    resolve_profile(model)
    output=Path(output)
    if output.exists():raise FileExistsError('Use a new output directory')
    jobs=list(discover(source,model,variant));keys=set()
    for j in jobs:
        key=(j['cohort']+'__' if j['cohort'] else '')+j['instance_id']
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',key) or key in keys:raise ValueError('Duplicate or unsafe input identifier')
        keys.add(key);j['job_key']=key
        if not j['prompt'].is_file() or not all(p.is_file() for p in j['images']):raise FileNotFoundError('A saved prompt or image is missing')
    output.mkdir(parents=True)
    frozen=[]
    for j in jobs:
        folder=output/'inputs'/j['job_key'];folder.mkdir(parents=True)
        shutil.copyfile(j['prompt'],folder/'prompt.txt');(folder/'system.txt').write_text(j['system_text'],encoding='utf-8')
        images=[]
        for i,p in enumerate(j['images'],1):
            target=folder/f'image_{i:02d}.png';shutil.copyfile(p,target);images.append(target.relative_to(output).as_posix())
        files=[folder/'prompt.txt',folder/'system.txt',*[output/p for p in images]]
        frozen.append({'job_key':j['job_key'],'instance_id':j['instance_id'],'cohort':j['cohort'],
            'prompt':(folder/'prompt.txt').relative_to(output).as_posix(),'system':(folder/'system.txt').relative_to(output).as_posix(),
            'images':images,'function_labels':j['labels'],'max_completion_tokens':j['max_completion_tokens'],
            'file_predictions':j.get('file_predictions'),
            'sha256':{p.relative_to(output).as_posix():sha(p) for p in files}})
    save(output/'manifest.json',{'schema':'frugalloc-review-inputs-v1','upstream_model':model,'variant':variant,'jobs':frozen})
    return {'instances':len(frozen),'output':str(output),'model_calls':0}

def checked_inputs(root,model):
    root=Path(root).resolve();manifest=load(root/'manifest.json')
    if manifest.get('schema')!='frugalloc-review-inputs-v1' or manifest.get('upstream_model')!=model:
        raise ValueError('Use an input bundle frozen from the same upstream model')
    keys=set()
    for j in manifest['jobs']:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',j['job_key']) or j['job_key'] in keys:raise ValueError('Duplicate or unsafe job identifier')
        keys.add(j['job_key'])
        if set(j['function_labels'])!={f'F{k:02d}' for k in range(1,11)}:raise ValueError('Candidate identity mapping is incomplete')
        referenced=[j['prompt'],j['system'],*j['images']]
        if set(referenced)!=set(j['sha256']):raise ValueError('Every model input must have a recorded checksum')
        for rel,h in j['sha256'].items():
            p=(root/rel).resolve()
            if root not in p.parents or sha(p)!=h:raise ValueError('Input bundle checksum or path mismatch')
    return manifest

def replay_review(args):
    from .pipeline.model_profiles import resolve_profile,request_parameters
    profile=resolve_profile(args.model,args.model_profile)
    manifest=checked_inputs(args.inputs,args.model)
    if Path(args.output).exists():raise FileExistsError('Use a new output directory')
    if not args.execute:return {'dry_run':True,'instances':len(manifest['jobs']),'model':args.model,'model_profile':profile,'model_calls':0}
    if os.environ.get('FRUGALLOC_OFFLINE')=='1':raise ValueError('API execution is disabled by FRUGALLOC_OFFLINE')
    key=os.environ.get('OPENAI_API_KEY');url=args.api_base or os.environ.get('OPENAI_BASE_URL') or os.environ.get('OPENAI_API_BASE')
    if not key or not url or not url.startswith('https://') or '@' in url or '?' in url:raise ValueError('Set a key and HTTPS API base URL in the process environment')
    import base64,httpx
    from openai import OpenAI
    from .pipeline.telemetry import Ledger,Tracker
    sys.path.insert(0,str(PIPE));from ranking_compat import complete_ranking_prediction
    output=Path(args.output);output.mkdir(parents=True)
    client=OpenAI(api_key=key,base_url=url,max_retries=0,timeout=180,
        http_client=httpx.Client(timeout=180,trust_env=False,proxy=os.environ.get('FRUGALLOC_HTTP_PROXY')))
    results=[]
    try:
        for job in manifest['jobs']:
            folder=output/'instances'/job['job_key'];folder.mkdir(parents=True)
            tracker=Tracker(Ledger(folder/'requests.jsonl',{'instance_id':job['instance_id'],'stage':'multimodal'}))
            create=tracker.wrap(type(client.chat.completions).create)
            content=[{'type':'text','text':(args.inputs/job['prompt']).read_text(encoding='utf-8')}]
            content += [{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode((args.inputs/p).read_bytes()).decode('ascii'),'detail':'high'}} for p in job['images']]
            kwargs=request_parameters({'model':args.model,'messages':[{'role':'system','content':(args.inputs/job['system']).read_text(encoding='utf-8')},{'role':'user','content':content}],
                'temperature':0,'max_completion_tokens':job['max_completion_tokens'],'extra_body':{'enable_thinking':False},'response_format':{'type':'json_object'},
                'stream':True,'stream_options':{'include_usage':True}},profile)
            start=time.perf_counter();parts=[];usage=None
            try:
                stream=create(client.chat.completions,**kwargs)
                try:
                    for chunk in stream:
                        for choice in chunk.choices or []:
                            if isinstance(choice.delta.content,str):parts.append(choice.delta.content)
                        if chunk.usage:usage=chunk.usage.model_dump(exclude_none=True)
                finally:stream.close()
                raw=''.join(parts).strip();(folder/'raw_response.txt').write_text(raw,encoding='utf-8')
                allowed=sorted(job['function_labels'])
                try:order=contracts().validate_response(raw,allowed)
                except (ValueError,TypeError,AttributeError):order=complete_ranking_prediction(raw,{f:f for f in allowed})
                result={'instance_id':job['instance_id'],'cohort':job['cohort'],'model':args.model,'valid_ranking':True,
                    'ranked_candidate_ids':order,'ranked_function_labels':[job['function_labels'][f] for f in order],
                    'file_predictions':job.get('file_predictions'),'function_predictions':[job['function_labels'][f] for f in order],
                    'usage':usage,'stage_seconds':time.perf_counter()-start}
            except Exception as exc:
                result={'instance_id':job['instance_id'],'cohort':job['cohort'],'model':args.model,'valid_ranking':False,
                    'error_type':type(exc).__name__,'usage':usage,'stage_seconds':time.perf_counter()-start}
                save(folder/'result.json',result)
                raise RuntimeError('Review failed; inspect the saved record before another attempt') from None
            finally:tracker.shutdown()
            save(folder/'result.json',result);results.append(result)
            save(output/'summary.json',{'completed':len(results),'planned':len(manifest['jobs']),'model':args.model})
    finally:client.close()
    (output/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results),encoding='utf-8')
    return {'completed':len(results),'model':args.model,'output':str(output)}
