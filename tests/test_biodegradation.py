"""Endpoint extraction, input isolation and paper-only evaluation invariants."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest
from benchmark.biodegradation import (ROOT,load_config,load_records,training_view,
                                      prediction_view,metrics,file_sha,validate_prediction)
from scripts.build_biodegradation_dataset import label,clean_seq,norm_doi


@pytest.mark.parametrize('value,unit,qualifier,text',[
    (10,'mg','',''),(101,'%','',''),(-1,'%','',''),(float('nan'),'%','',''),
    (60,'%','<',''),(60,'%','','at least 60% degradation'),
    (60,'%','','60% relative activity'),(0,'%','','no-enzyme control')])
def test_incompatible_or_invalid_percentages_rejected(value,unit,qualifier,text):
    assert label(value,unit,qualifier,text)[0] is None


def test_explicit_zero_approximate_and_full_conversion_are_valid():
    assert label(0,'%')[0]==0
    assert label(37.2,'%','~','digitized mean')[0]==37.2
    assert label(100,'%')[0]==100
    assert clean_seq('not a protein') is None
    assert norm_doi('https://doi.org/10.1000/EXAMPLE')=='10.1000/example'


def test_metrics_are_in_percentage_points():
    m=metrics([0,50,100],[10,50,80],['a','a','b'])
    assert m['mae']==10 and m['score']==90
    assert np.isclose(m['rmse'],np.sqrt(500/3))
    assert np.isclose(m['r2'],.9)
    assert m['paper_macro_mae']==12.5
    for p in [float('nan'),-1,101,True]:
        with pytest.raises(ValueError):validate_prediction(p)


def test_all_folds_group_cross_source_papers_and_cover_every_record():
    rows=load_records();c=load_config();path=ROOT/'data/splits/biodegradation/v0.1.0/cross_paper.json'
    s=json.loads(path.read_text());assert s['dataset_sha256']==file_sha(ROOT/'data/dataset/biodegradation/v0.1.0/measurements.jsonl')
    assert len({r['id'] for r in rows})==len(rows)
    for r in rows:
        assert 0<=r['degradation_percent']<=100 and clean_seq(r['enzyme_sequence'])
        if r['doi']:assert r['paper_id']=='doi:'+norm_doi(r['doi'])
    for repeat in s['repeats']:
        papers=[p for f in repeat['folds'] for p in f]
        assert len(papers)==len(set(papers)) and set(papers)=={r['paper_id'] for r in rows}
        for endpoint in c['task']['endpoints']:
            for fold in repeat['folds']:
                assert any(r['endpoint']==endpoint and r['paper_id'] in fold for r in rows)


def test_only_sequence_and_polymer_reach_model():
    row=load_records()[0];modified=deepcopy(row)
    modified.update(temperature=99,ph=14,buffer='Tris',reaction_time=999,enzyme_concentration=888,
                    features={'buffer':'secret'},provenance={'target':100})
    assert prediction_view(row)==prediction_view(modified)
    assert set(prediction_view(row))=={'enzyme_sequence','sequence_embedding','polymer','polymer_class'}
    assert set(training_view([row])[0])==set(prediction_view(row))|{'paper_id','degradation_percent','endpoint'}


def test_baseline_reads_only_polymer_and_falls_back_to_global_median():
    path=ROOT/'src/models/biodegradation_baseline_polymer_only/model.py'
    spec=importlib.util.spec_from_file_location('bio_baseline_test',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    rows=[{'enzyme_sequence':'ACDEFGHIKLMNPQRSTVWY','sequence_embedding':[None]*16,
           'polymer':'PET' if i%2==0 else 'PCL','polymer_class':'polyester',
           'paper_id':'p'+str(i%6),'endpoint':'mass_loss_percent',
           'degradation_percent':float((i*11)%101)} for i in range(24)]
    model=m.train(rows,[])
    table=model['tables']['mass_loss_percent']
    assert table['medians']=={'PET':42.0,'PCL':46.5}
    pet=rows[0];pcl=rows[1]
    assert m.predict(model,pet,'mass_loss_percent')==42.0
    assert m.predict(model,pcl,'mass_loss_percent')==46.5
    unseen=dict(pet,polymer='UNSEEN')
    assert m.predict(model,unseen,'mass_loss_percent')==43.0
    assert m.predict(model,{'polymer':None},'mass_loss_percent')==43.0
    modified=dict(pet,temperature=999,pH=0,buffer='Tris',duration=999,
                  enzyme_concentration=999,paper_id='other')
    assert m.predict(model,modified,'mass_loss_percent')==m.predict(
        model,pet,'mass_loss_percent')
    rare=[dict(r,polymer='PLA') for r in rows[:3]]
    assert m.predict(m.train(rare,[]),rare[0],'mass_loss_percent')==float(
        np.median([r['degradation_percent'] for r in rare]))


def test_selection_uses_disjoint_training_papers_and_ignores_excluded_fields():
    pytest.importorskip("sklearn")
    path=ROOT/'src/models/biodegradation_seqpoly/model.py'
    spec=importlib.util.spec_from_file_location('ratio_model_test',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    rows=[{'enzyme_sequence':'ACDEFGHIKLMNPQRSTVWY'*(i%4+2),'sequence_embedding':[None]*16,
           'polymer':'PET' if i%2 else 'PCL','polymer_class':'polyester','paper_id':'p'+str(i%6),
           'endpoint':'mass_loss_percent','degradation_percent':float((i*7)%101)}
          for i in range(24)]
    model=m.train(rows,[])
    selection=model['selection']['mass_loss_percent']
    assert len(selection['inner_folds'])==3
    for fold in selection['inner_folds']:
        assert not set(fold['training_papers'])&set(fold['validation_papers'])
        assert set(fold['training_papers'])|set(fold['validation_papers'])=={r['paper_id'] for r in rows}
    original=rows[0];modified=dict(original,temperature=999,pH=0,buffer='secret',duration=999,
                                  enzyme_concentration=999,provenance={'answer':100})
    assert m.predict(model,original,'mass_loss_percent')==m.predict(
        model,modified,'mass_loss_percent')
    unseen=dict(original,polymer='UNSEEN',sequence_embedding=[1.]*16)
    assert 0<=m.predict(model,unseen,'mass_loss_percent')<=100
    assert 'UNSEEN' not in model['models']['mass_loss_percent']['encoder']['polymer'].categories_[0]
