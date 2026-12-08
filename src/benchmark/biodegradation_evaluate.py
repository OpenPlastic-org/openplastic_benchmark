"""Legacy per-endpoint evaluation on the frozen Data 1.6 corpus.

Superseded by ``scripts/evaluate_unified_degradation.py`` (protocol
``biodegradation_v0.2``), which fits one endpoint-aware model per fold on Data 2.0.
This module is kept only to reproduce the archived ``biodegradation_v0.1`` boards; it
refuses to run against a newer protocol so it can never write into a current results
directory.
"""
from pathlib import Path
import argparse
from collections import Counter
from datetime import datetime,timezone
import importlib.util
import json
import time
import numpy as np
from benchmark.biodegradation import (ROOT,load_config,load_records,prediction_view,
                                      training_view,metrics,validate_prediction,file_sha)


def evaluate(model_dir):
    c=load_config();data=load_records()
    base=ROOT/'data/dataset/biodegradation'/c['dataset_version']
    split_path=ROOT/'data/splits/biodegradation'/c['dataset_version']/'cross_paper.json'
    splits=json.loads(split_path.read_text())
    if splits['dataset_sha256']!=file_sha(base/'measurements.jsonl'):
        raise ValueError('Dataset no longer matches frozen splits')
    spec=importlib.util.spec_from_file_location('biodegradation_model',model_dir/'model.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    meta=json.loads((model_dir/'metadata.json').read_text())
    endpoints={}
    for endpoint in c['task']['endpoints']:
        records=[r for r in data if r['endpoint']==endpoint]
        if not records:raise ValueError('Missing endpoint '+endpoint)
        predictions=[];audits=[];times=[]
        for repeat,split in enumerate(splits['repeats']):
            all_test=[p for f in split['folds'] for p in f]
            assert len(all_test)==len(set(all_test))
            assert set(all_test)=={r['paper_id'] for r in data}
            for fold,papers in enumerate(split['folds']):
                test_papers=set(papers)
                train=[r for r in records if r['paper_id'] not in test_papers]
                test=[r for r in records if r['paper_id'] in test_papers]
                assert train and test
                assert not {r['paper_id'] for r in train}&{r['paper_id'] for r in test}
                t=time.perf_counter();model=module.train(training_view(train),[])
                elapsed=time.perf_counter()-t;times.append(elapsed)
                if elapsed>c['limits']['train_seconds_per_fold']:raise ValueError('Training budget exceeded')
                clean=[prediction_view(r) for r in test]
                output=(module.predict_batch(model,clean,endpoint)
                        if hasattr(module,'predict_batch')
                        else [module.predict(model,r,endpoint) for r in clean])
                if len(output)!=len(test):raise ValueError('Wrong number of predictions')
                for r,p in zip(test,output):
                    predictions.append({'id':r['id'],'paper_id':r['paper_id'],'source':r['source'],
                                        'repeat':repeat,'fold':fold,'y_true':r['degradation_percent'],
                                        'pred':validate_prediction(p)})
                # Audit inner grouping using the evaluator's own training-paper set.
                selection=model.get('selection',{})
                outer_train={r['paper_id'] for r in train}
                for inner in selection.get('inner_folds',[]):
                    a,b=set(inner['training_papers']),set(inner['validation_papers'])
                    assert not a&b and a|b<=outer_train and not (a|b)&test_papers
                audits.append({'repeat':repeat,'fold':fold,'train_seconds':elapsed,
                               'selected':model.get('selected'),'selection':selection})
                print(endpoint,'repeat',repeat,'fold',fold,'train',len(train),'test',len(test),
                      'selected',model.get('selected'),'seconds',round(elapsed,2),flush=True)
        per_repeat=[]
        for repeat in range(c['evaluation']['n_repeats']):
            rows=[r for r in predictions if r['repeat']==repeat]
            assert len(rows)==len(records) and {r['id'] for r in rows}=={r['id'] for r in records}
            per_repeat.append(metrics([r['y_true'] for r in rows],[r['pred'] for r in rows],
                                      [r['paper_id'] for r in rows]))
        summary={}
        for key in ['mae','rmse','r2','score','paper_macro_mae']:
            values=[m[key] for m in per_repeat if m[key] is not None]
            summary[key]=float(np.mean(values)) if values else None
            summary[key+'_sd']=float(np.std(values,ddof=1)) if len(values)>1 else None
        counts=Counter(r['paper_id'] for r in records)
        endpoints[endpoint]={'metrics':summary,'n_records':len(records),'n_papers':len(counts),
                             'largest_paper_fraction':max(counts.values())/len(records),
                             'exploratory':len(counts)<20,'per_repeat':per_repeat,
                             'evaluations_run':len(audits),'train_seconds_mean':float(np.mean(times)),
                             'predictions':predictions,'fold_selection':audits}
    return {'submission':dict(meta,directory=model_dir.name),
            'evaluation':{'protocol_version':c['protocol_version'],'dataset_version':c['dataset_version'],
                          'results_version':c['results_version'],'evaluations_run':sum(e['evaluations_run'] for e in endpoints.values()),
                          'n_repeats':3,'n_folds':5,'status':'completed',
                          'dataset_sha256':file_sha(base/'measurements.jsonl'),
                          'splits_sha256':file_sha(split_path),'model_sha256':file_sha(model_dir/'model.py'),
                          'input_schema_sha256':file_sha(base/'feature_schema.json'),
                          'evaluated_utc':datetime.now(timezone.utc).isoformat()},'endpoints':endpoints}


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--out')
    args=ap.parse_args();model_dir=Path(args.model).resolve();c=load_config()
    if c['protocol_version']!='biodegradation_v0.1':
        raise SystemExit('legacy evaluator: biodegradation_v0.1 only; use '
                         'scripts/evaluate_unified_degradation.py for '
                         + c['protocol_version'])
    out=Path(args.out) if args.out else ROOT/'results/biodegradation'/c['results_version']/'models'/(model_dir.name+'.json')
    result=evaluate(model_dir);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for name,e in result['endpoints'].items():print(name,e['metrics'],flush=True)
    print('Saved',out,flush=True)
