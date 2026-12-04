"""Descriptive split summary; overlapping splits are not independent captures."""
from pathlib import Path
import argparse,csv,json,hashlib,statistics

def read(path):
 with Path(path).open() as f:return list(csv.DictReader(f))
def write(path,rows):
 with Path(path).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(root,out):
 root=Path(root);out=Path(out)
 if out.exists() and any(out.iterdir()):raise ValueError('Summary output must be new/empty')
 sources=sorted(root.glob('*/scope.json'))
 if not sources:raise ValueError('No analysis folders with scope.json')
 settings=None;seen=set();flat=[];pairwise=[];radius=[];runinfo=[]
 for source in sources:
  s=json.loads(source.read_text());m=s['source_metadata'];seed=m['split_seed'];run=source.parent.name
  key=(m['dataset_sha256'],m['grouping'],m['fit_seed'],seed)
  if key in seen:raise ValueError('Duplicate analysis of the same split/fit; cannot count it as another run')
  seen.add(key)
  compare=(s['analysis_version'],s['code_sha256'],m['dataset_sha256'],m['grouping'],m['fit_seed'],s['eta'],s['q_policy'],s.get('q_reference_sha256'),tuple(m['labels']),json.dumps(m.get('versions',{}),sort_keys=True))
  if settings is None:settings=compare
  if settings!=compare:raise ValueError('Different protocols/data/grouping/fit seeds/software/analysis code; summarize separately')
  role='anchor42' if seed==42 else 'new_splits'
  signature=hashlib.sha256(json.dumps(m.get('split_sha256',{}),sort_keys=True).encode()).hexdigest()
  info=dict(run=run,role=role,split_seed=seed,fit_seed=m['fit_seed'],partition_signature=signature)
  runinfo.append(dict(**info,source=str(source),test_invalid_fraction=s['test_bootstrap']['invalid_fraction'],q_policy=s['q_policy']))
  for filename,dest in [('fixed_cost_vs_f1.csv',flat),('pairwise_reversals.csv',pairwise),('paired_group_radius.csv',radius)]:
   for row in read(source.parent/filename):dest.append(dict(**info,**row))
 groups={}
 for row in flat:groups.setdefault((row['role'],row['pool'],row['scenario']),[]).append(row)
 summaries=[]
 for (role,pool,scenario),rows in sorted(groups.items()):
  delta=[float(z['delta_cost_100k']) for z in rows];pct=[float(z['delta_percent']) for z in rows if z['delta_percent']!='']
  beat=[]
  for row in rows:
   pairs=[z for z in pairwise if z['run']==row['run'] and z['pool']==pool and z['scenario']==scenario]
   beat.append(any(z['point_reversal']=='True' for z in pairs))
  summaries.append(dict(role=role,pool=pool,scenario=scenario,r=rows[0]['r'],n_runs=len(rows),n_distinct_partitions=len({z['partition_signature'] for z in rows}),cost_choice_models=';'.join(z['selected_model'] for z in rows),f1_choice_models=';'.join(z['comparator_model'] for z in rows),delta_cost_mean=statistics.mean(delta),delta_cost_median=statistics.median(delta),delta_cost_min=min(delta),delta_cost_max=max(delta),delta_percent_median=statistics.median(pct) if pct else '',cost_above_f1_count=sum(d>1e-12 for d in delta),cost_below_f1_count=sum(d<-1e-12 for d in delta),same_point_cost_count=sum(abs(d)<=1e-12 for d in delta),point_reversal_vs_any_competitor_count=sum(beat),conditional_interval_above_zero_count=sum(z['conditional_q025']!='' and float(z['conditional_q025'])>0 for z in rows),conditional_interval_below_zero_count=sum(z['conditional_q975']!='' and float(z['conditional_q975'])<0 for z in rows),test_invalid_fraction_max=max(float(z['invalid_fraction']) for z in rows)))
 out.mkdir(parents=True,exist_ok=True)
 for name,rows in [('runs.csv',runinfo),('all_fixed_cost_vs_f1.csv',flat),('all_pairwise_reversals.csv',pairwise),('all_radii.csv',radius),('split_summary.csv',summaries)]:write(out/name,rows)
 observed=sorted({z['split_seed'] for z in runinfo});expected={42,101,202,303,404,505}
 (out/'summary_status.json').write_text(json.dumps({'observed_split_seeds':observed,'missing_planned_seeds':sorted(expected-set(observed)),'unexpected_seeds':sorted(set(observed)-expected),'all_planned_runs_present':set(observed)==expected,'independent_captures':False,'frequency_scope':'descriptive overlapping partitions'},indent=2))
 (out/'interpretation.txt').write_text('Anchor split 42 is separate from the five follow-up splits. Split summaries are descriptive; partitions overlap and are not independent captures. No pooled-row bootstrap, binomial confidence interval for reversal frequency, or t-test over splits is calculated. q follows the recorded common policy; the RISK05 campaign fixes it from historical Validation across all runs. Pointwise conditional bootstrap intervals are not simultaneous bands. Invalid draws and class/group support must accompany reported intervals.\n')
 return summaries
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--analysis-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();summarize(a.analysis_root,a.out);print('Saved',a.out)
