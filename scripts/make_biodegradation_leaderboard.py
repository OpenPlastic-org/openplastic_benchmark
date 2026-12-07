"""Separate endpoint boards; incompatible percentages are never averaged together."""
from pathlib import Path
import csv
import json
import sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from benchmark.biodegradation import load_config
from scripts.verify_biodegradation_results import verify


def main():
    c=load_config();base=ROOT/'results/biodegradation'/c['results_version']
    boards={e:[] for e in c['task']['endpoints']}
    for path in sorted((base/'models').glob('*.json')):
        r=verify(path)
        for e,item in r['endpoints'].items():
            boards[e].append({'submission_id':r['submission']['directory'],'name':r['submission']['name'],
                              **item['metrics'],'n_records':item['n_records'],'n_papers':item['n_papers'],
                              'largest_paper_fraction':item['largest_paper_fraction'],
                              'exploratory':item['exploratory'],'evaluations_run':item['evaluations_run']})
    for entries in boards.values():
        entries.sort(key=lambda e:(e['mae'],e['rmse'],e['submission_id']))
        for i,e in enumerate(entries,1):e['rank']=i
    result={'task':'biodegradation_percentage','protocol_version':c['protocol_version'],
            'dataset_version':c['dataset_version'],'score_definition':'100 - MAE (percentage points)',
            'generated_utc':datetime.now(timezone.utc).isoformat(),'endpoints':boards,
            'caveat':'Separate endpoint models; assay conditions are omitted. Conversion has only six papers and is exploratory. Paper splits are not sequence-disjoint.'}
    (base/'leaderboard.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    flat=[dict(endpoint=k,**r) for k,rows in boards.items() for r in rows]
    if flat:
        with (base/'leaderboard.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    for e,entries in boards.items():
        for r in entries:print(e,r['name'],'MAE',round(r['mae'],3),'RMSE',round(r['rmse'],3),'R2',round(r['r2'],3),'Score',round(r['score'],3))


if __name__=='__main__':main()
