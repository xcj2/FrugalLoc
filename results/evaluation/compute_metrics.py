"""Calculate the paper metrics from final predictions and cost records. No network access."""
from pathlib import Path
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP
import json, statistics

ROOT=Path(__file__).resolve().parents[1]
K=[1,3,5]
METRICS=['top1','top3','top5','map5','mrr5']

def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
def displayed(value,n):
    value=value if isinstance(value,Fraction) else Fraction(str(value))
    return format((Decimal(value.numerator)/Decimal(value.denominator)).quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP),f'.{n}f')

def accuracy(targets,predictions,level):
    n=0;hit=[0,0,0];ap=Fraction(0);rr=Fraction(0);empty=0;cases=[]
    for iid in sorted(predictions):
        gold=set(targets[iid][level])
        if not gold:continue
        value=predictions[iid][level+'_predictions']
        if not isinstance(value,list):raise ValueError('An evaluable case has no saved prediction: '+iid)
        ranking=list(dict.fromkeys(value));positions=[i+1 for i,x in enumerate(ranking[:5]) if x in gold]
        hs=[bool(gold.intersection(ranking[:k])) for k in K]
        for i,h in enumerate(hs):hit[i]+=int(h)
        a=sum((Fraction(i+1,rank) for i,rank in enumerate(positions)),Fraction(0))/len(gold)
        r=Fraction(1,positions[0]) if positions else Fraction(0)
        ap+=a;rr+=r;n+=1;empty+=not ranking
        cases.append({'instance_id':iid,'gold_count':len(gold),'hits':hs,'ap5':float(a),'rr5':float(r),'empty':not ranking})
    if not n:raise ValueError('No evaluable targets')
    return {'n':n,'hits':dict(zip(['1','3','5'],hit)),**dict(zip(['top1','top3','top5'],[Fraction(h,n) for h in hit])),
            'map5':ap/n,'mrr5':rr/n,'er_percent':Fraction(empty*100,n),'cases':cases}


def usage_by_instance(path, predictions):
    records = rows(ROOT / path)
    usage = {row['instance_id']: row for row in records}
    if len(records) != 50 or usage.keys() != predictions.keys():
        raise ValueError(f'Expected 50 distinct cost records matching the predictions in {path}')
    for row in records:
        if row['seconds'] <= 0 or min(row['llm_input'], row['llm_output']) < 0:
            raise ValueError(f'Invalid runtime or token count in {path}')
    return usage


def efficiency(usage, targets, predictions, price):
    # Table 3 uses all reports with a function target, including misses.
    metrics = accuracy(targets, predictions, 'function')
    cases = [usage[case['instance_id']] for case in metrics['cases']]
    hits = metrics['hits']['1']
    seconds = sum(Fraction(str(row['seconds'])) for row in cases)
    usd = sum(row[key] * Fraction(rate) for row in cases for key, rate in price.items()) / 1_000_000
    return {'hits_per_dollar': hits / usd, 'hits_per_hour': 3600 * hits / seconds}


def calculate():
    settings=load(ROOT/'settings.json')
    targets={d:{r['instance_id']:r for r in rows(ROOT/'targets'/f'{d}.jsonl')} for d in ['lite','verified','java']}
    values={};results=[];populations=[]
    subsets = {}
    for group in settings['experiments']:
        raw=rows(ROOT/group['predictions']);pred={r['instance_id']:r for r in raw}
        if len(raw)!=len(pred) or len(raw)!=group['instances']:raise ValueError('Duplicate or missing instance')
        key=(group['rq'],group['dataset'],group['name'])
        if key[0] in ('rq2', 'rq4'):
            if subsets.setdefault(key[1], set(pred)) != pred.keys():
                raise ValueError('Inconsistent subset: ' + str(key))
        if key[0] == 'rq4':
            usage = usage_by_instance(group['records'], pred)
            stats = {
                'mean_seconds': sum(Fraction(str(v['seconds'])) for v in usage.values()) / len(usage),
                'mean_llm_tokens': Fraction(sum(v['llm_input'] + v['llm_output'] for v in usage.values()), len(usage)),
            }
            for k, v in stats.items():
                values[(*key, k)] = v
            results.append({'rq':'rq4_usage', 'dataset':key[1], 'model':group['model'],
                            'n':len(usage), **{k:float(v) for k,v in stats.items()}})
        for level in group['levels']:
            metric=accuracy(targets[group['dataset']],pred,level)
            for name in METRICS+['er_percent']:values[(*key,level,name)]=metric[name]
            fields=['top1','top5'] if group['rq']=='rq2' else METRICS+(['er_percent'] if group['rq']=='rq1' and level=='function' else [])
            results.append({'rq':key[0],'dataset':key[1],'method_or_model':key[2],'level':level,'n':metric['n'],**{n:float(metric[n]) for n in fields}})
            populations.append({'rq':key[0],'dataset':key[1],'name':key[2],'level':level,'n':metric['n']})
    price=settings['prices_usd_per_million_tokens']
    for group in settings['cost_experiments']:
        ds,name=group['dataset'],group['name']
        pred = {row['instance_id']: row for row in rows(ROOT / group['predictions'])}
        usage = usage_by_instance(group['records'], pred)
        records = list(usage.values())
        p=sum(r['llm_input'] for r in records);c=sum(r['llm_output'] for r in records);emb=sum(r['embedding_input'] for r in records)
        usd=(p*Fraction(price['llm_input'])+c*Fraction(price['llm_output'])+emb*Fraction(price['embedding_input']))/1_000_000
        stats={'mean_seconds':statistics.mean(r['seconds'] for r in records),'median_seconds':statistics.median(r['seconds'] for r in records),
               'llm_input_k':Fraction(p,50000),'llm_output_k':Fraction(c,50000),'embedding_input_k':Fraction(emb,50000),'total_usd':usd}
        stats.update(efficiency(usage, targets[ds], pred, price))
        for k,v in stats.items():values[('rq2',ds,name,k)]=v
        for k in ['top1','top5']:values[('rq2',ds,name,k)]=values[('rq2',ds,name,'function',k)]
        results.append({'rq':'rq2_cost','dataset':ds,'method':name,'n':50,**{k:float(v) for k,v in stats.items()}})
        if ds=='lite' and name=='frugalloc':
            for stage in ['file','function','codegraph']:
                part=[next(s for s in r['components'] if s['component']==stage) for r in records]
                stats={'mean_seconds':statistics.mean(r['seconds'] for r in part),'mean_llm_tokens':Fraction(sum(r['llm_tokens'] for r in part),50)}
                for k,v in stats.items():values[('rq2_stages','lite',stage,k)]=v
                results.append({'rq':'rq2_stages','dataset':'lite','component':stage,**{k:float(v) for k,v in stats.items()}})
    return values,results,populations


def source_token_rows(datasets):
    """Table 5: paired final reranking requests, including the shared graph."""
    import csv
    with (ROOT / 'costs/rq2_code_tokens.csv').open(encoding='utf8', newline='') as f:
        pairs = list(csv.DictReader(f))
    text = rows(ROOT / 'predictions/rq2_text.jsonl')
    for records in (pairs, text):
        if {r['dataset'] for r in records} != set(datasets):
            raise ValueError('Unexpected comparison datasets')
    output = []
    for ds, label in datasets.items():
        group = [r for r in pairs if r['dataset'] == ds]
        targets = {r['instance_id']: r for r in rows(ROOT / 'targets' / (ds + '.jsonl'))}
        ids = {r['instance_id'] for r in rows(ROOT / 'costs' / ds / 'frugalloc.jsonl')}
        if len(ids) != 50 or len(group) != 50 or {r['instance_id'] for r in group} != ids:
            raise ValueError(f'Expected 50 paired reports in {ds}')
        totals = {}
        for mode, records in [('text', [r for r in text if r['dataset'] == ds]),
                              ('image', rows(ROOT / 'predictions/rq2' / ds / 'frugalloc.jsonl'))]:
            predictions = {r['instance_id']: r for r in records}
            if len(records) != len(ids) or set(predictions) != ids:
                raise ValueError(f'Unpaired {mode} predictions in {ds}')
            metrics = accuracy(targets, predictions, 'function')
            counts = [int(r[f'{mode}_{part}']) for r in group for part in ('input', 'output')]
            if min(counts) <= 0:
                raise ValueError(f'Missing {mode} token counts in {ds}')
            totals[mode] = sum(counts)
            reduction = Fraction(100 * (totals['text'] - totals[mode]), totals['text'])
            output.append(dict(Dataset=label, Input=mode.title(),
                               **{k: displayed(metrics[k], 3) for k in ('top1', 'top3', 'top5')},
                               mean_total_tokens=displayed(Fraction(totals[mode], len(ids)), 2),
                               reduction_percent=displayed(reduction, 2) if mode == 'image' else ''))
    return output


def table_rows():
    values,_,_=calculate()
    datasets={'lite':'SWE-bench Lite','verified':'SWE-bench Verified','java':'Multi-SWE-bench (Java)'}
    methods={'frugalloc':'FrugalLoc','cosil':'CoSIL','agentless_fl':'Agentless-FL','orcaloca':'OrcaLoca','locagent':'LocAgent'}
    result={}
    def formatted(key,n):
        v=values[key]
        return '0' if v==0 and key[-1] in ['llm_input_k','llm_output_k','embedding_input_k'] else displayed(v,n)
    entries=[]
    for ds in datasets:
        for name in (['frugalloc','cosil','agentless_fl','orcaloca','locagent'] if ds!='java' else ['frugalloc','cosil','agentless_fl']):
            r={'Dataset':datasets[ds],'Method':methods[name]}
            for level in ['file','function']:
                for metric in METRICS:r[level+'_'+metric]=formatted(('rq1',ds,name,level,metric),3)
            r['function_er_percent']=formatted(('rq1',ds,name,'function','er_percent'),2)
            entries.append(r)
    result['rq1.csv']=entries
    entries=[]
    cost_columns={'top1':3,'top5':3,'mean_seconds':2,'median_seconds':2,'llm_input_k':2,'llm_output_k':2,'embedding_input_k':2,'total_usd':3,'hits_per_dollar':2,'hits_per_hour':2}
    for ds in datasets:
        for name in (['cosil','agentless_fl','locagent','orcaloca','frugalloc'] if ds!='java' else ['cosil','agentless_fl','frugalloc']):
            r={'Dataset':datasets[ds],'Method':methods[name]}
            for metric,n in cost_columns.items():r[metric]=formatted(('rq2',ds,name,metric),n)
            entries.append(r)
    result['rq2.csv']=entries
    result['rq2_stages.csv']=[{'Dataset':datasets['lite'],'Method':title,
        'mean_seconds':formatted(('rq2_stages','lite',name,'mean_seconds'),2),
        'mean_llm_tokens':formatted(('rq2_stages','lite',name,'mean_llm_tokens'),2)}
        for name,title in [('file','File-level localization'),('function','Function-level localization'),('codegraph','Multimodal Function Reranking')]]
    entries=[]
    result['rq2_code_tokens.csv']=source_token_rows(datasets)
    variants=[('complete','Complete method'),('without_file','w/o File-level localization'),('without_function_text','w/o Function reranking'),('without_codegraph','w/o Multimodal Function Reranking')]
    for ds in ['lite','verified']:
        for name,title in variants:
            r={'Dataset':datasets[ds],'Method':title}
            for metric in METRICS:r['function_'+metric]=formatted(('rq3',ds,name,'function',metric),3)
            for metric in METRICS:
                decrease=100*(values[('rq3',ds,'complete','function',metric)]-values[('rq3',ds,name,'function',metric)])
                r['function_'+metric+'_drop_pp']=displayed(decrease,2) if name!='complete' and decrease else ''
            entries.append(r)
    result['rq3.csv']=entries
    entries=[]
    models = {(g['dataset'], g['name']): g['model'] for g in load(ROOT/'settings.json')['experiments'] if g['rq']=='rq4'}
    for ds in ['lite','verified']:
        for name in ('qwen','deepseek','gpt'):
            title = models[ds, name]
            r={'Dataset':datasets[ds],'Method':title}
            for level in ['file','function']:
                for metric in METRICS:r[level+'_'+metric]=formatted(('rq4',ds,name,level,metric),3)
            r['mean_seconds'] = formatted(('rq4',ds,name,'mean_seconds'),2)
            r['mean_llm_tokens'] = formatted(('rq4',ds,name,'mean_llm_tokens'),0)
            entries.append(r)
    result['rq4.csv']=entries
    return result

def write_tables():
    import csv
    for name,entries in table_rows().items():
        with (ROOT/'tables'/name).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(entries[0]));writer.writeheader();writer.writerows(entries)

def check_tables():
    import csv
    numeric=decreases=0
    for name,expected in table_rows().items():
        with (ROOT/'tables'/name).open(encoding='utf-8-sig',newline='') as f:actual=list(csv.DictReader(f))
        if actual!=expected:raise ValueError('Table differs from per-instance data: '+name)
        for r in expected:
            for k,v in r.items():
                if k in ['Dataset','Method','Input'] or not v:continue
                if k.endswith('_drop_pp'):decreases+=1
                else:numeric+=1
    return {'numeric_cells':numeric,'ablation_decreases':decreases}

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Recompute the manuscript tables from per-instance data, offline.')
    parser.add_argument('--check',action='store_true',help='Check all CSV cells against recomputed metrics.')
    parser.add_argument('--write-tables',action='store_true',help='Regenerate the table CSV files.')
    args=parser.parse_args()
    if args.write_tables:write_tables()
    if args.check or args.write_tables:print(json.dumps(check_tables(),ensure_ascii=False,indent=2))
    else:
        _,results,_=calculate();print(json.dumps(results,ensure_ascii=False,indent=2))
