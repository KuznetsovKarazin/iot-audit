"""Sequential launcher: pilot first, then all five follow-up splits, no cherry-picking."""
from pathlib import Path
import argparse,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
MODELS=['rf','xgb','lgbm','logreg','rf_no_host','logreg_no_host']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--csv',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--phase',choices=['pilot','remaining'],default='pilot');ap.add_argument('--reps',type=int,default=2000);ap.add_argument('--plan-only',action='store_true');args=ap.parse_args()
 seeds=[42] if args.phase=='pilot' else [101,202,303,404,505]
 if args.phase=='remaining' and not args.plan_only:
  if not (args.out/'analyses/split42_fit42/scope.json').exists():raise ValueError('Complete and inspect the pilot first')
 for seed in seeds:
  name=f'split{seed}_fit42';run=args.out/'runs'/name;analysis=args.out/'analyses'/name
  export=[sys.executable,str(ROOT/'next_experiment/export_predictions.py'),'--csv',str(args.csv),'--out',str(run),'--split-seed',str(seed),'--fit-seed','42','--models',*MODELS]
  analyse=[sys.executable,str(ROOT/'next_experiment/paired_analysis.py'),'--input',str(run),'--out',str(analysis),'--reps',str(args.reps),'--q-reference',str(ROOT/'reproducibility/reports_xiiot/metrics_rf.json')]
  if args.plan_only:
   print(json.dumps({'run':name,'commands':[export,analyse]},ensure_ascii=False));continue
  logs=args.out/'logs';logs.mkdir(parents=True,exist_ok=True)
  for stage,cmd,target in [('export',export,run),('analysis',analyse,analysis)]:
   if target.exists() and any(target.iterdir()):raise ValueError(f'{target} already contains results. Preserve them. Re-run analysis manually or select a fresh campaign folder; never overwrite or retrain to replace an unfavorable result.')
   start=time.monotonic();print(name,stage,'log:',logs/f'{name}_{stage}.txt',flush=True)
   with (logs/f'{name}_{stage}.txt').open('w') as log:
    completed=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
   record={'run':name,'stage':stage,'command':cmd,'seconds':time.monotonic()-start,'returncode':completed.returncode}
   with (logs/'timings.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
   if completed.returncode:raise SystemExit(f'{name} {stage} failed; inspect the saved log before proceeding')
 print('Phase completed. Preserve every run and log.',flush=True)
if __name__=='__main__':main()
