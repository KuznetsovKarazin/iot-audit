"""Explicit NEW X-IIoTID runs with paired rows, scores, groups, and provenance.
No archived result is overwritten. New runs must not be described as recovered
historical predictions. Expected dataset SHA-256 is checked before any fitting.
"""
from pathlib import Path
import argparse,hashlib,json,platform,sys,importlib.metadata,datetime
import numpy as np
ROOT=Path(__file__).resolve().parents[1];REP=ROOT/'reproducibility'
sys.path[:0]=[str(REP/'src'),str(REP/'scripts')]
from iot_audit import xiiotid as x
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix

def make_parts(df,groups,seed):
 total=df[x.TARGET].value_counts();allidx=np.arange(len(df))
 def cut(idx,folds):
  cv=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed)
  def coverage(pair):
   return min((df[x.TARGET].iloc[idx[s]].value_counts().reindex(total.index,fill_value=0)/total).min() for s in pair)
  return max(cv.split(idx,df[x.TARGET].iloc[idx],groups[idx]),key=coverage)
 rest,test=cut(allidx,5);tr,va=cut(rest,4)
 parts={'train':np.sort(rest[tr]),'validation':np.sort(rest[va]),'test':np.sort(test)}
 for p,idx in parts.items():
  if set(df[x.TARGET].iloc[idx])!=set(total.index):raise ValueError('Missing class in '+p)
 for a,b in [('train','validation'),('train','test'),('validation','test')]:
  assert not np.intersect1d(groups[parts[a]],groups[parts[b]]).size
 return parts

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--csv',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--split-seed',type=int,default=42);ap.add_argument('--fit-seed',type=int,default=42)
 ap.add_argument('--grouping',choices=['inferred-runs','global-host'],default='inferred-runs')
 ap.add_argument('--models',nargs='+',default=['rf','xgb','lgbm','rf_no_host','logreg','logreg_no_host'])
 args=ap.parse_args();allowed={'rf','xgb','lgbm','rf_no_host','logreg','logreg_no_host'}
 if not set(args.models)<=allowed:raise ValueError('Unknown model')
 if args.out.exists() and any(args.out.iterdir()):raise ValueError('Output must be new/empty; historical runs are never overwritten')
 expected=json.loads((REP/'reports_xiiot/metrics_rf.json').read_text())['provenance']['dataset_sha256'];actual=x.sha256(args.csv)
 if actual!=expected:raise ValueError('Dataset SHA-256 differs from archived input; register a separate protocol before using this file')
 import train_xiiotid_baseline as train
 df=x.load(str(args.csv))
 if args.grouping=='inferred-runs':groups=x.window_groups(df)
 else:
  # Identical host vectors anywhere in the file stay together, including noncontiguous runs.
  import pandas as pd
  vectors=df[x.resource_columns(df)].astype(str).agg('|'.join,axis=1);groups=pd.factorize(vectors,sort=False)[0]
 parts=make_parts(df,groups,args.split_seed);labels=sorted(df[x.TARGET].unique());encoder=LabelEncoder().fit(labels)
 if args.split_seed==42 and args.grouping=='inferred-runs':
  frozen=json.loads((REP/'reports_xiiot/metrics_rf.json').read_text())['provenance']
  for name,idx in parts.items():
   h=x.split_fingerprint(idx)
   if h!=frozen['index_sha256'][name]:raise ValueError('Frozen split mismatch; inspect library versions before claiming comparability')
 args.out.mkdir(parents=True,exist_ok=True)
 meta={'status':'new run; not recovered historical predictions','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'labels':labels,'benign':'Normal','grouping':args.grouping,'split_seed':args.split_seed,'fit_seed':args.fit_seed,'dataset_sha256':actual,'split_sha256':{n:x.split_fingerprint(i) for n,i in parts.items()},'versions':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','xgboost','lightgbm']},'python':platform.python_version(),'platform':platform.platform(),'processor':platform.processor(),'exporter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'source_sha256':{str(p.relative_to(REP)):x.sha256(p) for p in [REP/'src/iot_audit/xiiotid.py',REP/'scripts/train_xiiotid_baseline.py']},'models':{}}
 for name in args.models:
  family=name.replace('_no_host','');cols=x.feature_columns(df,parts['train'],name.endswith('_no_host'));X,numeric,categorical=x.clean(df,cols['features'],parts['train']);pre=x.build_preprocessor(numeric,categorical,scale=train.SCALE[family])
  Xt=pre.fit_transform(X.iloc[parts['train']]);model=train.MODELS[family]()
  if 'random_state' in model.get_params():model.set_params(random_state=args.fit_seed)
  model.fit(Xt,encoder.transform(df[x.TARGET].iloc[parts['train']]))
  match={}
  for part in ['validation','test']:
   idx=parts[part];Xp=pre.transform(X.iloc[idx]);proba=model.predict_proba(Xp)
   assert np.array_equal(model.classes_,np.arange(len(labels)))
   truth=encoder.transform(df[x.TARGET].iloc[idx]);pred=model.predict(Xp).astype(np.int64)
   np.savez_compressed(args.out/f'{name}__{part}.npz',row_id=idx,group_id=groups[idx],y_true=truth,y_pred=pred,proba=proba)
   matrix=confusion_matrix(truth,pred,labels=np.arange(len(labels))).tolist()
   (args.out/f'{name}_{part}_matrix.json').write_text(json.dumps({'labels':labels,'matrix':matrix},indent=2))
   old=json.loads((REP/f'reports_xiiot/metrics_{name}.json').read_text());key='confusion_matrix_validation' if part=='validation' else 'confusion_matrix';match[part]=matrix==old[key]['matrix']
  meta['models'][name]={'configuration':model.get_params(),'features':cols['features'],'historical_matrices_match':match}
  (args.out/'metadata.json').write_text(json.dumps(meta,indent=2,default=str));print('Exported',name,flush=True)
if __name__=='__main__':main()
