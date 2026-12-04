"""Score-based threshold selection and paired group resampling.

Requires observed row-level artifacts. It never reconstructs scores from a confusion
matrix. Intervals are conditional on the fitted models and selected decision rules.
"""
from pathlib import Path
import argparse,csv,json
import numpy as np

def validate(arr,classes):
 required={'row_id','group_id','y_true','y_pred','proba'}
 if not required.issubset(arr):raise ValueError('Missing row-level arrays: '+str(required-set(arr)))
 n=len(arr['row_id']);p=np.asarray(arr['proba']);y=np.asarray(arr['y_true']);pred=np.asarray(arr['y_pred'])
 if n==0 or any(len(arr[k])!=n for k in required):raise ValueError('Unequal/empty row arrays')
 if len(np.unique(arr['row_id']))!=n:raise ValueError('Duplicate row_id')
 if p.shape!=(n,classes) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(1),1,atol=1e-5):raise ValueError('Invalid probabilities')
 if y.dtype.kind not in 'iu' or pred.dtype.kind not in 'iu' or (y<0).any() or (y>=classes).any() or (pred<0).any() or (pred>=classes).any():raise ValueError('Invalid integer labels')
 return arr

def align(arr,ref):
 order=np.argsort(arr['row_id']); rr=np.argsort(ref['row_id']); a={k:v[order] for k,v in arr.items()}; r={k:v[rr] for k,v in ref.items()}
 if not all(np.array_equal(a[k],r[k]) for k in ['row_id','group_id','y_true']):raise ValueError('Predictions are not paired on identical observations/groups/labels')
 return a

def coeff(y,alert,q,benign,nclasses,weight=None):
 weight=np.ones(len(y)) if weight is None else weight
 n=np.bincount(y,weights=weight,minlength=nclasses); ids=[i for i in range(nclasses) if i!=benign]
 if np.any(n<=0):return np.nan,np.nan
 missed=np.bincount(y,weights=weight*(~alert),minlength=nclasses)
 return float(np.dot(q,missed[ids]/n[ids])),float(weight[(y==benign)&alert].sum()/n[benign])

def macro_f1(y,pred,nclasses):
 n=np.bincount(y,minlength=nclasses);p=np.bincount(pred,minlength=nclasses)
 correct=np.bincount(y[y==pred],minlength=nclasses)
 return np.divide(2*correct,n+p,out=np.zeros(nclasses,dtype=float),where=n+p>0).mean()

def threshold(y,score,q,benign,nclasses,r,eta=0):
 """All distinct Validation score thresholds, including both constant decisions.
 Rule: alert iff score >= threshold. Equal-score blocks are never split.
 Tie: minimum cost, then maximum threshold. No Test input is accepted.
 """
 if not 0<=eta<=1 or r<0:raise ValueError('Invalid eta/r')
 n=np.bincount(y,minlength=nclasses);ids=[i for i in range(nclasses) if i!=benign]
 if (n==0).any():raise ValueError('Each true class must be represented')
 order=np.argsort(-score,kind='stable');s=score[order]; yy=y[order]
 miss_weight=np.zeros(nclasses);miss_weight[ids]=q/n[ids]
 recovered=np.cumsum(miss_weight[yy]);fa=np.cumsum(yy==benign)/n[benign]
 ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
 t=np.r_[np.nextafter(1.0,2.0),s[ends]];A=np.r_[1.0,1-recovered[ends]];B=np.r_[0.,fa[ends]]
 A=np.clip(A,0,1);valid=1-A>=eta-1e-12
 cand=np.flatnonzero(valid);cost=r*A+B
 j=min(cand,key=lambda j:(cost[j],-t[j]))
 return float(t[j]),float(A[j]),float(B[j])

def paired_group_cost(y,alerts,groups,q,benign,nclasses,r,reps=2000,seed=20261122):
 """One group draw shared across all candidates; no row-level IID substitution."""
 g,inv=np.unique(groups,return_inverse=True);ng=len(g);ids=[i for i in range(nclasses) if i!=benign]
 support=np.zeros((ng,nclasses),dtype=np.int64);np.add.at(support,(inv,y),1)
 mats=[]
 for a in alerts:
  err=np.zeros((ng,nclasses),dtype=np.int64)
  flags=np.where(y==benign,a,~a);np.add.at(err,(inv,y),flags)
  mats.append(err)
 mats=np.asarray(mats); rng=np.random.default_rng(seed); result=np.full((reps,len(alerts)),np.nan)
 for j in range(reps):
  w=rng.multinomial(ng,np.full(ng,1/ng));ns=w@support
  if (ns==0).any():continue
  e=np.einsum('g,mgc->mc',w,mats); result[j]=r*((e[:,ids]/ns[ids])@q)+e[:,benign]/ns[benign]
 return result

def paired_group_radius(y,predictions,groups,q,benign,nclasses,rs,reps=2000,seed=20261122):
 """Radius of each original nominal winner in the full fixed-label pool.
 All models share each group draw. q and the original winners stay fixed.
 Lost nominal optimality gives zero; missing class support gives NaN.
 Ties use input model order. This is a conditional cluster diagnostic.
 """
 gs,inv=np.unique(groups,return_inverse=True);ng=len(gs)
 ids=np.array([i for i in range(nclasses) if i!=benign]);J=len(ids);M=len(predictions)
 support=np.zeros((ng,nclasses),dtype=np.int64);np.add.at(support,(inv,y),1)
 errors=np.zeros((M,ng,2*J),dtype=np.int64)
 for m,pred in enumerate(predictions):
  for j,c in enumerate(ids):
   np.add.at(errors[m,:,j],inv,(y==c)&(pred==benign))
   np.add.at(errors[m,:,J+j],inv,(y==benign)&(pred==c))
 def vectors(e,n):return np.concatenate([e[:,:J]/n[ids]*q,e[:,J:]/n[benign]],axis=1)
 ns=support.sum(0)
 if (ns<=0).any():raise ValueError('Missing original class support')
 point=vectors(errors.sum(1),ns);weights=np.array([[r]*J+[1.]*J for r in rs])
 chosen=np.argmin(point@weights.T,axis=0)
 def radii(v):
  result=[]
  for w,m in zip(weights,chosen):
   diff=v[m]-v;a=diff@w;b=np.abs(diff)@w
   rr=np.divide(-a,b,out=np.ones(M),where=b>0)
   result.append(0. if np.any(a>1e-14) else np.clip(rr.min(),0,1))
  return np.array(result)
 result=np.full((reps,len(rs)),np.nan);rng=np.random.default_rng(seed)
 for j in range(reps):
  counts=rng.multinomial(ng,np.full(ng,1/ng));n=counts@support
  if (n==0).any():continue
  result[j]=radii(vectors(np.einsum('g,mgc->mc',counts,errors),n))
 return chosen,radii(point),result

MODEL_ORDER=['lgbm','xgb','rf','logreg','rf_no_host','logreg_no_host']
POOLS={'three':['rf','xgb','lgbm'],'six':['rf','xgb','lgbm','logreg','rf_no_host','logreg_no_host']}
SCENARIOS=[(p,l) for p in [.001,.01,.1] for l in [1,10,100]]

def build_decisions(validation,q,benign,nclasses,pools=('three','six'),eta=0):
 """Selection is a pure Validation-only operation; no Test argument exists."""
 f1={m:macro_f1(a['y_true'],a['y_pred'],nclasses) for m,a in validation.items()}
 def rank(m):return (-f1[m],MODEL_ORDER.index(m))
 fixed={m:coeff(a['y_true'],a['y_pred']!=benign,q,benign,nclasses) for m,a in validation.items()}
 rules={f'fixed:{m}':dict(model=m,rule='fixed',threshold=None,A=ab[0],B=ab[1]) for m,ab in fixed.items()}
 plans=[]
 for j,(pi,lam) in enumerate(SCENARIOS):
  r=pi*lam/(1-pi)
  for m,a in validation.items():
   cut,A,B=threshold(a['y_true'],1-a['proba'][:,benign],q,benign,nclasses,r,eta)
   rules[f'threshold:{m}:{j}']=dict(model=m,rule='threshold',threshold=cut,A=A,B=B)
  for poolname in pools:
   models=sorted(POOLS[poolname],key=rank)
   if any(m not in validation for m in models):raise ValueError('Missing model in pool '+poolname)
   feasible=[m for m in models if 1-fixed[m][0]>=eta-1e-12]
   if not feasible:raise ValueError('No feasible fixed rule in '+poolname+'; do not change comparator silently')
   fc=min(feasible,key=lambda m:(r*fixed[m][0]+fixed[m][1],rank(m)))
   fm=min(feasible,key=rank)
   rr=[f'fixed:{m}' for m in feasible]+[f'threshold:{m}:{j}' for m in models]
   def rulekey(uid):
    z=rules[uid];return (r*z['A']+z['B'],rank(z['model']),z['rule'])
   best=min(rr,key=rulekey)
   plans.append(dict(pool=poolname,scenario=j,pi=pi,lam=lam,r=r,eta=eta,fixed_cost=f'fixed:{fc}',macro_f1=f'fixed:{fm}',best_rule=best,models=models))
 return plans,rules,f1

def paired_group_coefficients(y,alerts,groups,q,benign,nclasses,reps=2000,seed=20261122):
 """Shared group weights for every rule and every later cost ratio.

 Returns A/B draws and an explicit accounting of missing-class draws. No redraws.
 """
 gs,inv=np.unique(groups,return_inverse=True);ng=len(gs);ids=[i for i in range(nclasses) if i!=benign]
 support=np.zeros((ng,nclasses),dtype=float);np.add.at(support,(inv,y),1)
 if (support.sum(0)==0).any():raise ValueError('Missing class in observed part')
 err=np.zeros((ng,len(alerts),nclasses),dtype=float)
 for m,a in enumerate(alerts):np.add.at(err[:,m,:],(inv,y),np.where(y==benign,a,~a))
 flat=err.reshape(ng,-1);rng=np.random.default_rng(seed);draws=np.full((reps,len(alerts),2),np.nan);missing=np.zeros(nclasses,dtype=int)
 # Small batches bound memory while moving expensive sums to BLAS.
 for start in range(0,reps,16):
  end=min(start+16,reps);w=rng.multinomial(ng,np.full(ng,1/ng),size=end-start).astype(float)
  ns=w@support;missing+=(ns==0).sum(0);good=np.all(ns>0,axis=1)
  e=(w@flat).reshape(end-start,len(alerts),nclasses)
  with np.errstate(divide='ignore',invalid='ignore'):
   a=np.sum((e[:,:,ids]/ns[:,None,ids])*q,axis=2);b=e[:,:,benign]/ns[:,None,benign]
  draws[start:end,:,0]=np.where(good[:,None],a,np.nan);draws[start:end,:,1]=np.where(good[:,None],b,np.nan)
 valid=np.isfinite(draws[:,0,0]);diag=dict(attempted_draws=reps,valid_draws=int(valid.sum()),invalid_draws=int((~valid).sum()),invalid_fraction=float((~valid).mean()),missing_class_draws=missing.tolist(),groups=ng,redraws=0)
 return draws,diag

def contrast(pi,r,left,right,left_draws,right_draws):
 scale=(1-pi)*100000;lc=scale*(r*left[0]+left[1]);rc=scale*(r*right[0]+right[1])
 ls=scale*(r*left_draws[:,0]+left_draws[:,1]);rs=scale*(r*right_draws[:,0]+right_draws[:,1]);d=ls-rs
 valid=np.isfinite(d);ratio_valid=valid&(rs>0)
 def qs(a,ok):return [float(x) for x in np.quantile(a[ok],[.025,.975])] if ok.any() else [None,None]
 lo,hi=qs(d,valid)
 pct=np.full(len(d),np.nan);pct[ratio_valid]=100*d[ratio_valid]/rs[ratio_valid];plo,phi=qs(pct,ratio_valid)
 return dict(selected_test_cost_100k=lc,comparator_test_cost_100k=rc,delta_cost_100k=lc-rc,delta_percent=100*(lc-rc)/rc if rc>0 else None,
   conditional_q025=lo,conditional_q975=hi,conditional_percent_q025=plo,conditional_percent_q975=phi,
   fraction_positive=float(np.mean(d[valid]>0)) if valid.any() else None,attempted_draws=len(d),valid_draws=int(valid.sum()),invalid_draws=int((~valid).sum()),invalid_fraction=float((~valid).mean()),
   valid_percent_draws=int(ratio_valid.sum()),undefined_percent_draws=int((valid&~ratio_valid).sum()),
   interval_scope='pointwise conditional on fits and Validation decisions; valid group draws only',status='no_valid_draws' if not valid.any() else 'few_valid_draws' if valid.sum()<100 else 'conditional_interval')

def write_csv(path,rows):
 if not rows:raise ValueError('No rows for '+str(path))
 with Path(path).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 import hashlib
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--reps',type=int,default=2000);ap.add_argument('--eta',type=float,default=0.0);ap.add_argument('--pools',nargs='+',choices=['three','six'],default=['three','six'])
 ap.add_argument('--bootstrap-seed',type=int,default=20261122);ap.add_argument('--q-reference',type=Path,help='Historical metrics JSON: freeze the Validation attack mixture across runs');args=ap.parse_args()
 if args.reps<2:raise ValueError('At least two draws required')
 if args.out.exists() and any(args.out.iterdir()):raise ValueError('Output must be new/empty')
 meta=json.loads((args.input/'metadata.json').read_text());labels=meta['labels'];ib=labels.index(meta['benign']);K=len(labels);data={};hashes={}
 if len(set(labels))!=K:raise ValueError('Duplicate class labels')
 required=set(m for pool in args.pools for m in POOLS[pool])
 for f in sorted(args.input.glob('*__*.npz')):
  name,part=f.stem.rsplit('__',1)
  if part not in ['validation','test'] or name not in required:continue
  with np.load(f,allow_pickle=False) as z:data[name,part]=validate({k:z[k] for k in z.files},K)
  hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
 if any((m,p) not in data for m in required for p in ['validation','test']):raise ValueError('All models and both parts required for the requested pools')
 models=sorted(required,key=MODEL_ORDER.index)
 for part in ['validation','test']:
  ref=data[models[0],part]
  for m in models:data[m,part]=align(data[m,part],ref)
 v=data[models[0],'validation'];t=data[models[0],'test'];ids=[i for i in range(K) if i!=ib]
 if np.intersect1d(v['row_id'],t['row_id']).size or np.intersect1d(v['group_id'],t['group_id']).size:raise ValueError('Validation/Test overlap')
 ns=np.bincount(v['y_true'],minlength=K)
 if (ns==0).any():raise ValueError('Missing Validation class')
 q=ns[ids]/ns[ids].sum();q_source=None
 if args.q_reference:
  ref=json.loads(args.q_reference.read_text())['confusion_matrix_validation'];rl=ref['labels'];cm=np.asarray(ref['matrix'])
  if len(rl)!=K or len(set(rl))!=K or set(rl)!=set(labels) or cm.shape!=(K,K) or cm.dtype.kind not in 'iu' or (cm<0).any():raise ValueError('Invalid reference mixture matrix/labels')
  supports=cm.sum(1);q=np.array([supports[rl.index(labels[i])] for i in ids],dtype=float)
  if (q<=0).any():raise ValueError('Missing attack class in reference mixture')
  q/=q.sum();q_source=hashlib.sha256(args.q_reference.read_bytes()).hexdigest()
 validation={m:data[m,'validation'] for m in models}
 plans,rules,f1=build_decisions(validation,q,ib,K,args.pools,args.eta)
 used=sorted(set([f'fixed:{m}' for m in models]+[p['best_rule'] for p in plans]));index={uid:i for i,uid in enumerate(used)}
 alerts=[];point={}
 for uid in used:
  z=rules[uid];at=data[z['model'],'test'];a=(at['y_pred']!=ib) if z['rule']=='fixed' else (1-at['proba'][:,ib]>=z['threshold'])
  alerts.append(a);point[uid]=coeff(t['y_true'],a,q,ib,K)
 test_samples,test_diag=paired_group_coefficients(t['y_true'],alerts,t['group_id'],q,ib,K,args.reps,args.bootstrap_seed)
 args.out.mkdir(parents=True,exist_ok=True)
 primary=[];threshold_rows=[];pair_rows=[];rule_rows=[]
 for p in plans:
  base={k:p[k] for k in ['pool','scenario','pi','lam','r','eta']}
  comparisons=[('fixed_cost_vs_f1',p['fixed_cost'],p['macro_f1']),('selected_rule_vs_fixed_cost',p['best_rule'],p['fixed_cost']),('selected_rule_vs_f1',p['best_rule'],p['macro_f1'])]
  for label,left,right in comparisons:
   z=dict(**base,comparison=label,selected_model=rules[left]['model'],selected_rule=rules[left]['rule'],threshold=rules[left]['threshold'],comparator_model=rules[right]['model'])
   z['validation_delta_cost_100k']=(1-p['pi'])*100000*(p['r']*(rules[left]['A']-rules[right]['A'])+rules[left]['B']-rules[right]['B'])
   z.update(contrast(p['pi'],p['r'],point[left],point[right],test_samples[:,index[left]],test_samples[:,index[right]]))
   (primary if label=='fixed_cost_vs_f1' else threshold_rows).append(z)
  for k in p['models']:
   left=p['fixed_cost'];right=f'fixed:{k}'
   if right==left:continue
   dl=p['r']*(rules[left]['A']-rules[right]['A'])+rules[left]['B']-rules[right]['B']
   dt=p['r']*(point[left][0]-point[right][0])+point[left][1]-point[right][1]
   z=dict(**base,selected_model=rules[left]['model'],competitor=k,validation_margin=-dl,observed_test_gap=dt,strict_validation_advantage=bool(dl<-1e-12),point_reversal=bool(dl<-1e-12 and dt>1e-12))
   z.update(contrast(p['pi'],p['r'],point[left],point[right],test_samples[:,index[left]],test_samples[:,index[right]]));pair_rows.append(z)
  for m in p['models']:
   uid=f'fixed:{m}';A,B=point[uid]
   rule_rows.append(dict(**base,model=m,validation_macro_f1=f1[m],A_validation=rules[uid]['A'],B_validation=rules[uid]['B'],A_test=A,B_test=B))
 write_csv(args.out/'fixed_cost_vs_f1.csv',primary);write_csv(args.out/'threshold_comparisons.csv',threshold_rows)
 write_csv(args.out/'pairwise_reversals.csv',pair_rows);write_csv(args.out/'fixed_coefficients.csv',rule_rows)
 radius_rows=[];arrays={'test_AB':test_samples,'test_rule_ids':np.array(used)};radius_diag={}
 for poolname in args.pools:
  mm=sorted(POOLS[poolname],key=lambda m:(-f1[m],MODEL_ORDER.index(m)))
  rs=[p['r'] for p in plans if p['pool']==poolname]
  chosen,obs,sim=paired_group_radius(v['y_true'],[data[m,'validation']['y_pred'] for m in mm],v['group_id'],q,ib,K,rs,args.reps,args.bootstrap_seed)
  arrays['radius_'+poolname]=sim
  for j,r in enumerate(rs):
   valid=np.isfinite(sim[:,j]);qq=np.quantile(sim[valid,j],[.025,.5,.975]) if valid.any() else [None]*3
   radius_rows.append(dict(pool=poolname,r=r,model=mm[chosen[j]],observed=obs[j],q025=qq[0],median=qq[1],q975=qq[2],attempted_draws=args.reps,valid_draws=int(valid.sum()),invalid_draws=int((~valid).sum()),invalid_fraction=float((~valid).mean()),zero_fraction=float(np.mean(sim[valid,j]==0)) if valid.any() else None,scope='full fixed-rule pool, no recall restriction; original winner fixed; loss of nominal optimum gives zero'))
  radius_diag[poolname]={'attempted':args.reps,'invalid':int(np.isnan(sim[:,0]).sum()),'invalid_fraction':float(np.isnan(sim[:,0]).mean())}
 write_csv(args.out/'paired_group_radius.csv',radius_rows);np.savez_compressed(args.out/'paired_draws.npz',**arrays)
 supports=[]
 for part,a in [('validation',v),('test',t)]:
  for j,label in enumerate(labels):
   mask=a['y_true']==j;supports.append(dict(part=part,label=label,rows=int(mask.sum()),groups=int(np.unique(a['group_id'][mask]).size),total_groups=int(np.unique(a['group_id']).size),zero_support_draws_test=test_diag['missing_class_draws'][j] if part=='test' else '',zero_support_fraction_test=test_diag['missing_class_draws'][j]/args.reps if part=='test' else ''))
 write_csv(args.out/'group_support.csv',supports)
 (args.out/'decision_plan.json').write_text(json.dumps({'plans':plans,'used_rules':{k:rules[k] for k in used},'q_by_label':dict(zip([labels[i] for i in ids],map(float,q)))},indent=2))
 scope={'analysis_version':'RISK05-v1','input':str(args.input),'input_sha256':hashes,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reps':args.reps,'bootstrap_seed':args.bootstrap_seed,'eta':args.eta,'pools':args.pools,'q_policy':'fixed historical Validation mixture across runs' if q_source else 'Validation mixture of this run, fixed across both parts and all resamples','q_reference_sha256':q_source,'grouping':meta.get('grouping'),'source_metadata':meta,'test_bootstrap':test_diag,'validation_radius':radius_diag,'interpretation':'Conditional pointwise group percentile intervals; no refitting or re-selection inside bootstrap. Invalid missing-class draws retained as NaN; quantiles condition on valid draws. Shared weights across models/rules/r. Not independent captures, not simultaneous bands, not proof of equivalence.'}
 (args.out/'scope.json').write_text(json.dumps(scope,indent=2));print('Saved',args.out,flush=True)
if __name__=='__main__':main()
