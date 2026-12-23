"""Verify the RQ1 and RQ2 comparisons with the same targets, runtimes and token counts."""
import csv
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
results = here.parent
sys.path.insert(0, str(results / 'evaluation'))
import compute_metrics as cm

def indexed(path):
    records = cm.rows(path)
    out = {r['instance_id']:r for r in records}
    assert len(records) == len(out)
    return out

def main():
    with (here/'rq1_original.csv').open(encoding='utf8',newline='') as f:
        original_rows = list(csv.DictReader(f))
    assert len(original_rows) == 2
    for ds, row in zip(('lite','verified'), original_rows):
        target = indexed(results/'targets'/f'{ds}.jsonl')
        before = indexed(here/f'rq1_{ds}_original.jsonl')
        after = indexed(results/'predictions/rq1'/ds/'locagent.jsonl')
        assert before.keys()==after.keys()==target.keys()
        assert all(before[k]['file_predictions']==after[k]['file_predictions'] for k in before)
        for level in ('file','function'):
            m = cm.accuracy(target,before,level)
            for key in cm.METRICS:
                assert cm.displayed(m[key],3)==row[level+'_'+key]
        assert cm.displayed(m['er_percent'],2)==row['function_er_percent']
        print('RQ1',ds,m['hits'],cm.accuracy(target,after,'function')['hits'])
    replay = {}
    if len(sys.argv) == 2:
        records = cm.rows(sys.argv[1])
        replay = {(r['cohort'], r['instance_id']): r for r in records}
        assert len(replay) == len(records) == 100
    with (here/'rq2_original.csv').open(encoding='utf-8-sig', newline='') as f:
        originals = list(csv.DictReader(f))
    corrected = [r for r in cm.table_rows()['rq2.csv'] if r['Method']=='LocAgent']
    assert len(originals) == len(corrected) == 2
    for ds, old, new in zip(('lite','verified'),originals,corrected):
        target = indexed(results/'targets'/f'{ds}.jsonl')
        before = indexed(here/f'{ds}_original.jsonl')
        after = indexed(results/'predictions/rq2'/ds/'locagent.jsonl')
        usage = indexed(results/'costs'/ds/'locagent.jsonl')
        assert len(after)==50 and before.keys()==after.keys()==usage.keys()
        for k in after:
            if replay and target[k]['function']:
                for version, pred in [('original',before),('corrected',after)]:
                    assert pred[k]['function_predictions']==replay[ds,k][version]
        assert all(old[k]==new[k] for k in old if k not in ('top1','top5','hits_per_hour','hits_per_dollar'))
        for label,pred,row in [('original',before,old),('corrected',after,new)]:
            m = cm.accuracy(target,pred,'function')
            assert m['n']==46
            for key in ('top1','top5'):
                assert cm.displayed(m[key],3)==row[key]
            for key,val in cm.efficiency(usage,target,pred,price).items():
                assert cm.displayed(val,2)==row[key]
            print(ds,label,m['hits'],'out of',m['n'],'empty',sum(c['empty'] for c in m['cases']))
    print(cm.check_tables())

if __name__=='__main__':
    price=cm.load(results/'settings.json')['prices_usd_per_million_tokens']
    main()
