"""Recompute every endpoint score from unique, correctly split OOF predictions."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from benchmark.biodegradation import load_config,load_records,metrics,file_sha,validate_prediction


def verify(path):
    c=load_config();result=json.loads(Path(path).read_text());rows=load_records()
    base=ROOT/'data/dataset/biodegradation'/c['dataset_version']
    sp=ROOT/'data/splits/biodegradation'/c['dataset_version']/'cross_paper.json'
    splits=json.loads(sp.read_text());ev=result['evaluation']
    assert ev['status']=='completed' and ev['protocol_version']==c['protocol_version']
    assert ev['dataset_sha256']==file_sha(base/'measurements.jsonl')
    assert ev['splits_sha256']==file_sha(sp)
    assert ev['input_schema_sha256']==file_sha(base/'feature_schema.json')
    assert set(result['endpoints'])==set(c['task']['endpoints'])
    assert ev['evaluations_run']==45
    for endpoint,item in result['endpoints'].items():
        truth={r['id']:r for r in rows if r['endpoint']==endpoint}
        assert item['evaluations_run']==15 and item['n_records']==len(truth)
        paper_counts={paper:sum(r['paper_id']==paper for r in truth.values()) for paper in {r['paper_id'] for r in truth.values()}}
        assert item['n_papers']==len(paper_counts)
        assert np.isclose(item['largest_paper_fraction'],max(paper_counts.values())/len(truth))
        assert item['exploratory']==(len(paper_counts)<20)
        assert len(item['fold_selection'])==15
        assert {(a['repeat'],a['fold']) for a in item['fold_selection']}=={(r,f) for r in range(3) for f in range(5)}
        for audit in item['fold_selection']:
            test_papers=set(splits['repeats'][audit['repeat']]['folds'][audit['fold']])
            train_papers=set(paper_counts)-test_papers
            for inner in audit['selection'].get('inner_folds',[]):
                a,b=set(inner['training_papers']),set(inner['validation_papers'])
                assert not a&b and a|b==train_papers and not (a|b)&test_papers
        assert len(item['predictions'])==3*len(truth)
        per_repeat=[]
        for repeat in range(3):
            pred=[p for p in item['predictions'] if p['repeat']==repeat]
            assert len(pred)==len(truth) and {p['id'] for p in pred}==set(truth)
            for p in pred:
                r=truth[p['id']];assert r['degradation_percent']==p['y_true'] and r['paper_id']==p['paper_id']
                assert p['paper_id'] in splits['repeats'][repeat]['folds'][p['fold']]
                validate_prediction(p['pred'])
            metric=metrics([p['y_true'] for p in pred],[p['pred'] for p in pred],[p['paper_id'] for p in pred])
            for k in ['mae','rmse','r2','score','paper_macro_mae']:
                assert np.isclose(metric[k],item['per_repeat'][repeat][k],atol=1e-8)
            per_repeat.append(metric)
        for k in ['mae','rmse','r2','score','paper_macro_mae']:
            assert np.isclose(np.mean([m[k] for m in per_repeat]),item['metrics'][k],atol=1e-8)
        assert np.isclose(item['metrics']['score'],100-item['metrics']['mae'])
    return result


if __name__=='__main__':
    c=load_config();files=sorted((ROOT/'results/biodegradation'/c['results_version']/'models').glob('*.json'))
    if not files:raise SystemExit('No results to verify')
    for path in files:verify(path);print('Verified',path.name)
