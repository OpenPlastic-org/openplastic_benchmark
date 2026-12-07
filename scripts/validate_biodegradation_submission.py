"""Validate the independent ratio interface on synthetic records only."""
from pathlib import Path
import argparse
import sys
import random
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from benchmark.validation import validate_structure,validate_metadata,load_model_module
from benchmark.biodegradation import prediction_view,validate_prediction,training_view


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);args=ap.parse_args()
    path=Path(args.model).resolve();validate_structure(path);meta=validate_metadata(path)
    assert meta['task']=='biodegradation_percentage'
    rng=random.Random(2026);rows=[]
    for i in range(36):
        rows.append({'enzyme_sequence':''.join(rng.choices('ACDEFGHIKLMNPQRSTVWY',k=80)),
                     'sequence_embedding':[rng.random() if i%2 else None for _ in range(16)],
                     'polymer':['PET','PCL','PLA'][i%3],'polymer_class':'polyester',
                     'paper_id':'synthetic_'+str(i%6),'degradation_percent':rng.uniform(0,100)})
    module=load_model_module(path);model=module.train(training_view(rows),[])
    for row in rows[:10]:validate_prediction(module.predict(model,prediction_view(row)))
    print('PASS',meta['name'],'synthetic continuous percentage predictions')
