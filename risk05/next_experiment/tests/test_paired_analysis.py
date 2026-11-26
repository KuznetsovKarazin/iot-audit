import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from paired_analysis import threshold,coeff,paired_group_cost,paired_group_radius,align,validate

def test_threshold_matches_exhaustive_and_ties():
 y=np.array([0,1,1,2,0,2,0,1]);s=np.array([.2,.6,.6,.8,.1,.3,.6,.9]);q=np.array([.6,.4])
 for r in [.001,.1,1,10]:
  for eta in [0,.5,.99,1]:
   t,A,B=threshold(y,s,q,0,3,r,eta)
   brute=[]
   for z in np.r_[np.nextafter(1.,2.),np.unique(s)]:
    a,b=coeff(y,s>=z,q,0,3)
    if 1-a>=eta-1e-12:brute.append((r*a+b,-z,a,b))
   best=min(brute)
   assert np.isclose(r*A+B,best[0]);assert np.isclose(t,-best[1])

def test_paired_identical_models_have_exact_zero_gap():
 y=np.tile(np.array([0,1,2]),8);g=np.repeat(np.arange(8),3);a=np.arange(24)%4!=0
 z=paired_group_cost(y,[a,a.copy()],g,np.array([.5,.5]),0,3,2,reps=100)
 assert np.array_equal(z[:,0],z[:,1])

def test_group_resampling_preserves_cluster_dependence():
 # Two heterogeneous clusters, every class in each. An entire cluster is redrawn.
 y=np.array([0,1,0,1]);g=np.array([0,0,1,1]);a=np.array([False,True,True,False])
 z=paired_group_cost(y,[a],g,np.array([1.]),0,2,1,reps=300,seed=3)[:,0]
 assert set(np.round(z,5))=={0.,1.,2.}

def test_rare_class_absence_is_reportable_not_silently_redrawn():
 y=np.array([0,1]);g=np.array([0,1]);a=np.array([False,True])
 z=paired_group_cost(y,[a],g,np.array([1.]),0,2,1,reps=100,seed=3)
 assert np.isnan(z).any() and np.isfinite(z).any()

def test_alignment_rejects_different_truth_or_groups():
 ref={'row_id':np.array([2,1]),'group_id':np.array([1,1]),'y_true':np.array([0,1])}
 a={k:v[::-1] for k,v in ref.items()};assert np.array_equal(align(a,ref)['row_id'],[1,2])
 a['group_id']=np.array([5,6])
 with pytest.raises(ValueError):align(a,ref)

def test_validation_rejects_fake_or_incomplete_scores():
 a={'row_id':np.array([1,2]),'group_id':np.array([1,2]),'y_true':np.array([0,1]),'y_pred':np.array([0,1]),'proba':np.array([[.8,.2],[.1,.9]])}
 validate(a,2)
 a['proba'][0,0]=2
 with pytest.raises(ValueError):validate(a,2)

def test_radius_preserves_pairing_and_matches_exact_boundary():
 y=np.tile([0,0,1,1,2,2],8);groups=np.repeat(np.arange(8),6)
 p0=np.tile([0,0,0,1,2,2],8);p1=np.tile([1,0,1,1,2,2],8)
 chosen,point,samples=paired_group_radius(y,[p0,p1],groups,np.array([.5,.5]),0,3,[1.],reps=100)
 assert chosen[0]==0 and np.isclose(point[0],1/3)
 assert np.allclose(samples,1/3)

def test_new_splitter_matches_archived_split_on_synthetic_groups():
 import pandas as pd
 from export_predictions import make_parts,x
 df=pd.DataFrame({x.TARGET:np.tile(['A','B','Normal'],40),'Timestamp':np.arange(120),'Avg_CPU':np.repeat(np.arange(20),6)})
 parts=make_parts(df,x.window_groups(df),42)
 for k,old in zip(['train','validation','test'],x.split(df)):assert np.array_equal(parts[k],old)

def test_cli_generates_only_conditional_synthetic_results(tmp_path):
 import json,subprocess,csv
 root=tmp_path/'input';root.mkdir();out=tmp_path/'out'
 (root/'metadata.json').write_text(json.dumps({'labels':['Normal','A','B'],'benign':'Normal','grouping':'synthetic test groups'}))
 for part,offset in [('validation',0),('test',1000)]:
  y=np.tile([0,1,2],10);groups=np.repeat(np.arange(10)+offset,3)
  for m in ['rf','xgb','lgbm','logreg','rf_no_host','logreg_no_host']:
   p=np.full((len(y),3),.1);p[np.arange(len(y)),y]=.8
   np.savez(root/f'{m}__{part}.npz',row_id=np.arange(len(y))+offset,group_id=groups,y_true=y,y_pred=y,proba=p)
 script=Path(__file__).resolve().parents[1]/'paired_analysis.py'
 subprocess.run([sys.executable,str(script),'--input',str(root),'--out',str(out),'--reps','30'],check=True,capture_output=True)
 rows=list(csv.DictReader((out/'fixed_cost_vs_f1.csv').open()))
 assert len(rows)==18 and all(float(r['delta_cost_100k'])==0 for r in rows)
 assert (out/'paired_group_radius.csv').exists()

def test_batched_group_coefficients_match_original_shared_group_cost():
 from paired_analysis import paired_group_coefficients
 y=np.tile([0,1,2],8);g=np.repeat(np.arange(8),3);a=np.arange(24)%4!=0;b=np.arange(24)%5!=0
 z,d=paired_group_coefficients(y,[a,b],g,np.array([.5,.5]),0,3,reps=60,seed=3)
 legacy=paired_group_cost(y,[a,b],g,np.array([.5,.5]),0,3,2,reps=60,seed=3)
 assert np.allclose(2*z[:,:,0]+z[:,:,1],legacy,equal_nan=True)
 assert d['invalid_draws']==0 and d['redraws']==0

def test_missing_class_fraction_is_explicit():
 from paired_analysis import paired_group_coefficients
 y=np.array([0,1]);g=np.array([0,1]);a=np.array([False,True])
 z,d=paired_group_coefficients(y,[a,a],g,np.array([1.]),0,2,reps=100,seed=3)
 assert 0<d['invalid_fraction']<1
 assert sum(d['missing_class_draws'])==d['invalid_draws']
 assert np.isnan(z[:,0,0]).sum()==d['invalid_draws']

def test_cost_and_f1_selection_are_distinct_and_use_validation_only():
 from paired_analysis import build_decisions,POOLS
 y=np.tile(np.r_[np.zeros(10,int),np.ones(10,int),np.full(10,2)],3)
 data={}
 for m in POOLS['six']:
  pred=y.copy()
  if m=='rf_no_host':pred[np.where(y==0)[0][::2]]=1
  else:pred[y==1]=2;pred[y==2]=1
  p=np.full((len(y),3),.05);p[np.arange(len(y)),pred]=.9
  data[m]={'y_true':y,'y_pred':pred,'proba':p}
 plans,rules,_=build_decisions(data,np.array([.5,.5]),0,3)
 six=[p for p in plans if p['pool']=='six']
 assert all(p['macro_f1']=='fixed:rf_no_host' for p in six)
 assert all(p['fixed_cost']!='fixed:rf_no_host' for p in six)
 assert all(rules[p['fixed_cost']]['B']==0 for p in six)

def test_radius_pool_monotonicity_with_unchanged_winner():
 y=np.r_[np.zeros(100,int),np.ones(10,int),np.full(10,2)];g=np.zeros(len(y),int)
 first=y.copy();first[100:102]=0
 second=y.copy();second[:20]=1
 added=y.copy();added[:11]=1
 c3,p3,_=paired_group_radius(y,[first,second],g,np.array([.5,.5]),0,3,[1.],reps=2)
 c6,p6,_=paired_group_radius(y,[first,second,added],g,np.array([.5,.5]),0,3,[1.],reps=2)
 assert c3[0]==c6[0]==0
 assert np.isclose(p3[0],1/3) and np.isclose(p6[0],1/21)

def test_zero_comparator_cost_does_not_create_infinite_percentage():
 from paired_analysis import contrast
 z=np.zeros((10,2));a=np.ones((10,2))
 c=contrast(.01,1,(1,1),(0,0),a,z)
 assert c['delta_percent'] is None and c['conditional_percent_q025'] is None
 assert c['valid_draws']==10 and c['undefined_percent_draws']==10

def test_cli_primary_nonzero_comparison_and_selection_ignores_test(tmp_path):
 import json,csv,subprocess
 from paired_analysis import POOLS
 root=tmp_path/'input';root.mkdir();first=tmp_path/'analyses'/'first';second=tmp_path/'analyses'/'second'
 metadata={'labels':['Normal','A','B'],'benign':'Normal','grouping':'synthetic','split_seed':42,'fit_seed':42,'dataset_sha256':'synthetic_fixture_only','split_sha256':{'train':'t','validation':'v','test':'e'}}
 (root/'metadata.json').write_text(json.dumps(metadata))
 for part,offset in [('validation',0),('test',1000)]:
  base=np.r_[np.zeros(10,int),np.ones(10,int),np.full(10,2)];y=np.tile(base,4);g=np.repeat(np.arange(4)+offset,30)
  for m in POOLS['six']:
   pred=y.copy()
   if m=='rf_no_host':pred[np.where(y==0)[0][::2]]=1
   else:pred[y==1]=2;pred[y==2]=1
   prob=np.full((len(y),3),.05);prob[np.arange(len(y)),pred]=.9
   np.savez(root/f'{m}__{part}.npz',row_id=np.arange(len(y))+offset,group_id=g,y_true=y,y_pred=pred,proba=prob)
 reference=tmp_path/'reference.json';reference.write_text(json.dumps({'confusion_matrix_validation':{'labels':['B','Normal','A'],'matrix':[[30,0,0],[0,10,0],[0,0,10]]}}))
 script=Path(__file__).resolve().parents[1]/'paired_analysis.py'
 def run(out):subprocess.run([sys.executable,str(script),'--input',str(root),'--out',str(out),'--reps','30','--q-reference',str(reference)],check=True,capture_output=True)
 run(first)
 assert json.loads((first/'decision_plan.json').read_text())['q_by_label']=={'A':.25,'B':.75}
 rows=list(csv.DictReader((first/'fixed_cost_vs_f1.csv').open()));six=[z for z in rows if z['pool']=='six']
 assert len(six)==9 and all(z['comparator_model']=='rf_no_host' for z in six)
 assert all(float(z['delta_percent'])==-100 for z in six)
 assert all(float(z['conditional_q975'])<0 for z in six)
 # Change Test predictions/scores only. Selection must remain byte-identical.
 for f in root.glob('*__test.npz'):
  with np.load(f) as a:z={k:a[k] for k in a.files}
  z['y_pred']=np.zeros_like(z['y_true']);z['proba']=np.tile([.9,.05,.05],(len(z['y_true']),1));np.savez(f,**z)
 run(second)
 assert (first/'decision_plan.json').read_bytes()==(second/'decision_plan.json').read_bytes()
 from summarize_runs import summarize
 with pytest.raises(ValueError,match='Duplicate'):summarize(first.parent,tmp_path/'summary')

def test_campaign_plan_contains_one_anchor_and_five_new_splits(tmp_path):
 import json,subprocess
 script=Path(__file__).resolve().parents[1]/'run_campaign.py'
 def commands(phase):
  z=subprocess.run([sys.executable,str(script),'--csv','unread_fake.csv','--out',str(tmp_path),'--phase',phase,'--plan-only'],check=True,capture_output=True,text=True)
  return [json.loads(x) for x in z.stdout.splitlines() if x.startswith('{')]
 pilot=commands('pilot');remaining=commands('remaining')
 assert [x['run'] for x in pilot]==['split42_fit42']
 assert len(remaining)==5
 for x in pilot+remaining:
  assert '--q-reference' in x['commands'][1]
  assert x['commands'][0][x['commands'][0].index('--fit-seed')+1]=='42'

def test_summary_separates_anchor_and_new_partitions(tmp_path):
 import json
 from summarize_runs import summarize,write
 root=tmp_path/'analyses'
 for seed,delta in [(42,-2),(101,-1),(202,1)]:
  p=root/f'run{seed}';p.mkdir(parents=True)
  source={'dataset_sha256':'synthetic','grouping':'synthetic','fit_seed':42,'split_seed':seed,'labels':['Normal','A'],'split_sha256':{'test':str(seed)}}
  scope={'analysis_version':'RISK05-v1','code_sha256':'fixture','source_metadata':source,'eta':0,'q_policy':'fixed synthetic','test_bootstrap':{'invalid_fraction':.1}}
  (p/'scope.json').write_text(json.dumps(scope))
  write(p/'fixed_cost_vs_f1.csv',[dict(pool='six',scenario=0,r=.1,selected_model='rf',comparator_model='rf_no_host',delta_cost_100k=delta,delta_percent=delta*2,conditional_q025=delta-.2,conditional_q975=delta+.2,invalid_fraction=.1)])
  write(p/'pairwise_reversals.csv',[dict(pool='six',scenario=0,point_reversal=delta>0)])
  write(p/'paired_group_radius.csv',[dict(pool='six',r=.1,observed=.2)])
 rows=summarize(root,tmp_path/'summary');new=[z for z in rows if z['role']=='new_splits'][0]
 assert new['n_runs']==new['n_distinct_partitions']==2
 assert new['cost_above_f1_count']==new['point_reversal_vs_any_competitor_count']==1
 status=json.loads((tmp_path/'summary/summary_status.json').read_text())
 assert status['missing_planned_seeds']==[303,404,505]
 assert status['all_planned_runs_present'] is False
