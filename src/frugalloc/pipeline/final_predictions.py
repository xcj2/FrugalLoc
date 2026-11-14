"""Export ranked labels from completed stage artifacts, without new inference."""
from pathlib import Path
import json

def export_predictions(output,language,variant):
    output=Path(output);predictions=[]
    for folder in sorted((output/'instances').iterdir()):
        if not folder.is_dir():continue
        state=json.loads((folder/'cost.json').read_text(encoding='utf-8'))
        if state['status'] not in ['completed','completed_with_warnings']:continue
        file=json.loads((folder/'file/records.jsonl').read_text(encoding='utf-8').splitlines()[0])
        if language=='java':
            r=json.loads((folder/'codegraph/records.jsonl').read_text(encoding='utf-8').splitlines()[0]);functions=r['final_order_labels']
        elif variant=='without-multimodal':
            fusion=json.loads((folder/'fusion/records.jsonl').read_text(encoding='utf-8').splitlines()[0])
            text=json.loads((folder/'text/records.jsonl').read_text(encoding='utf-8').splitlines()[0])
            from ablation_cards import extract_cards,card_id_for_candidate
            _,cards=extract_cards((folder/'text'/folder.name/'final_prompt.txt').read_text(encoding='utf-8'))
            labels={card_id_for_candidate(item,cards):item['label'] for item in fusion['ranked_candidates'][:30]}
            functions=[labels[c] for c in text['final_candidate_ids']]
        else:
            r=json.loads((folder/'codegraph/records.jsonl').read_text(encoding='utf-8').splitlines()[0]);functions=r['ranked_function_labels']
        predictions.append({'instance_id':folder.name,'file_predictions':file.get('file_order') or [],'function_predictions':functions})
    (output/'final_predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in predictions),encoding='utf-8')
    return predictions
