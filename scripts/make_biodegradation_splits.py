"""Freeze joint paper splits, balancing endpoint paper coverage without using labels."""
from pathlib import Path
import json
import sys
from collections import Counter, defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from benchmark.biodegradation import load_config,load_records,file_sha


def make_splits(rows, seeds, n_folds):
    by_paper=defaultdict(list)
    for r in rows:by_paper[r['paper_id']].append(r)
    endpoint_papers=Counter(e for rs in by_paper.values() for e in {r['endpoint'] for r in rs})
    repeats=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        papers=sorted(by_paper);rng.shuffle(papers)
        papers.sort(key=lambda p:min(endpoint_papers[e] for e in {r['endpoint'] for r in by_paper[p]}))
        folds=[[] for _ in range(n_folds)];counts=[Counter() for _ in folds];sizes=np.zeros(n_folds)
        for paper in papers:
            endpoints={r['endpoint'] for r in by_paper[paper]}
            costs=[sum((2*counts[f][e]+1)/endpoint_papers[e] for e in endpoints)
                   +.01*sizes[f]/len(rows)+float(rng.uniform(0,1e-8)) for f in range(n_folds)]
            f=int(np.argmin(costs));folds[f].append(paper);counts[f].update(endpoints);sizes[f]+=len(by_paper[paper])
        repeats.append({'seed':seed,'folds':[sorted(f) for f in folds]})
    return repeats


if __name__=='__main__':
    c=load_config(); rows=load_records()
    out=ROOT/'data/splits/biodegradation'/c['dataset_version']/'cross_paper.json'
    if out.exists():raise SystemExit('Frozen splits already exist; do not overwrite')
    data=ROOT/'data/dataset/biodegradation'/c['dataset_version']/'measurements.jsonl'
    result={'dataset_version':c['dataset_version'],'dataset_sha256':file_sha(data),
            'n_repeats':c['evaluation']['n_repeats'],'n_folds':c['evaluation']['n_folds'],
            'repeats':make_splits(rows,c['evaluation']['seeds'],c['evaluation']['n_folds'])}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
    for i,r in enumerate(result['repeats']):
        print('repeat',i,'test paper counts',[len(f) for f in r['folds']])
