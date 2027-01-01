#!/usr/bin/env python3
"""GT-blind per-sequence ROI matching for Conservative, Confidence and Full ETUR.

Stage A: obtain unlimited ROI call counts per video and method, optionally from
         an existing verified `budget_by_sequence.csv` for budget=1.0.
Stage B: allocate per-video K=floor(fraction * minimum unlimited count).
Stage C: rerun every method causally using its first K eligible ROI triggers,
         then prohibit further ROI. Assert observed calls == K for EACH video.
Stage D: score each replay with ground truth and paired-bootstrap F1 differences.

Important: GT-blind pilot counts nevertheless use the evaluation videos to set
quotas. It is a RETROSPECTIVE matched-CALL diagnostic, not an independently
calibrated online budget policy. Equal count != equal hardware latency.
"""
from __future__ import annotations
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from etur_core_budget import ETUR as UnlimitedETUR, ETURConfig
from etur_core_exact_quota import ExactQuotaETUR
from run_etur_unified_gap import selected_sequences, rows_for_sequence, gtbox, score

METHODS = ('confidence_only','conservative_etur','full_uncertainty')
COUNTS = ('frames','TP','FP','FN','TN','roi_calls','roi_accepted')


def cli():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model',required=True)
    p.add_argument('--prepared-root',required=True)
    p.add_argument('--out-dir',required=True)
    p.add_argument('--baseline-csv',default=None,
                   help='Optional existing budget_by_sequence.csv, with unrestricted budget=1.0 for EXACT same model, data and configuration')
    p.add_argument('--fractions',nargs='+',type=float,default=[0.5,1.0],
                   help='Predefined fractions of per-video minimum unlimited ROI count')
    p.add_argument('--reset-on-frame-gaps',action='store_true')
    p.add_argument('--include-seqs',nargs='+',default=None)
    p.add_argument('--max-sequences',type=int,default=0)
    p.add_argument('--max-frames-per-seq',type=int,default=0)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--device',default='0')
    p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--roi-conf',type=float,default=.20)
    p.add_argument('--low-conf',type=float,default=.35)
    p.add_argument('--iou-gate',type=float,default=.10)
    p.add_argument('--iou',type=float,default=.50)
    p.add_argument('--max-age',type=int,default=3)
    p.add_argument('--full-fallback-after',type=int,default=3)
    p.add_argument('--roi-base-scale',type=float,default=4.)
    p.add_argument('--roi-lost-scale',type=float,default=2.)
    p.add_argument('--roi-max-scale',type=float,default=10.)
    p.add_argument('--safe-roi-conf',type=float,default=.45)
    p.add_argument('--safe-roi-iou',type=float,default=.10)
    p.add_argument('--bootstrap-reps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=42)
    return p.parse_args()


def frame_iter(seq,a):
    prev=None
    for row,path in rows_for_sequence(seq,a):
        idx=int(row['frame_idx'])
        gap=prev is not None and idx!=prev+1
        if gap and not a.reset_on_frame_gaps:
            raise RuntimeError(f'Frame gap in {seq.name}: {prev}->{idx}; pass --reset-on-frame-gaps')
        prev=idx
        image=cv2.imread(str(path))
        if image is None:raise RuntimeError(f'Cannot decode image: {path}')
        yield row,image,gap


def collect_pilot(a,seqs,model,config):
    out=[]
    for i,seq in enumerate(seqs,1):
        print(f'[GT-blind pilot {i}/{len(seqs)}] {seq.name}',flush=True)
        runners={m:UnlimitedETUR(model,config,m,roi_budget_rate=1.0,burst_capacity=5.0) for m in METHODS}
        counts={m:0 for m in METHODS};frames=0
        for row,img,gap in frame_iter(seq,a):
            if gap:
                for runner in runners.values():runner.reset()
            frames+=1
            for method,runner in runners.items():
                output=runner.step(img)
                counts[method]+=int(output['roi_call'])
        for method in METHODS:
            out.append({'sequence':seq.name,'method':method,'frames':frames,'roi_calls':counts[method]})
    return pd.DataFrame(out)


def load_pilot(path,seqs,a):
    d=pd.read_csv(path)
    needed={'sequence','method','frames','roi_calls','budget'}
    if not needed.issubset(d.columns):raise ValueError(f'Baseline CSV missing columns {needed-set(d.columns)}')
    d=d[np.isclose(d.budget.astype(float),1.0)].copy()
    if d.empty:raise ValueError('No unrestricted budget=1.0 baseline rows')
    d=d[['sequence','method','frames','roi_calls']]
    if d.duplicated(['sequence','method']).any():raise ValueError('Duplicate unrestricted baseline sequence/method rows')
    expected={(s.name,m) for s in seqs for m in METHODS}
    got=set(map(tuple,d[['sequence','method']].itertuples(index=False,name=None)))
    if expected!=got:raise ValueError(f'Baseline sequences/methods mismatch: missing {expected-got}; extra {got-expected}')
    for r in d.itertuples(index=False):
        if int(r.frames)<=0 or int(r.roi_calls)<0 or int(r.roi_calls)>int(r.frames):
            raise ValueError(f'Invalid baseline row {r}')
    return d.reset_index(drop=True)


def f1(tp,fp,fn):
    den=2*tp+fp+fn
    return float(2*tp/den) if den else 0.0


def summarize(per_seq):
    rows=[]
    for (fraction,method),g in per_seq.groupby(['fraction','method'],sort=True):
        z=g[list(COUNTS)].sum();tp,fp,fn=(int(z[k]) for k in ('TP','FP','FN'))
        frames=int(z['frames']);roi=int(z['roi_calls'])
        rows.append({'fraction':fraction,'method':method,'sequences':len(g),'frames':frames,
                     'TP':tp,'FP':fp,'FN':fn,'TN':int(z['TN']),
                     'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),
                     'f1':f1(tp,fp,fn),'roi_calls':roi,'roi_call_ratio':roi/max(1,frames),
                     'roi_accepted':int(z['roi_accepted'])})
    return pd.DataFrame(rows)


def pair_bootstrap(per_seq,reps,seed):
    rows=[]
    if reps<=0:return pd.DataFrame()
    for fraction,g in per_seq.groupby('fraction'):
        seqs=sorted(g.sequence.unique());n=len(seqs)
        arrays={}
        for method in METHODS:
            x=g[g.method==method].set_index('sequence').reindex(seqs)
            if x[['TP','FP','FN']].isna().any().any():raise ValueError('Incomplete paired sequence records')
            arrays[method]=x[['TP','FP','FN']].to_numpy(dtype=int)
        draws=np.random.default_rng(seed).integers(n,size=(reps,n))
        for method,reference in [('conservative_etur','full_uncertainty'),
                                 ('conservative_etur','confidence_only'),
                                 ('full_uncertainty','confidence_only')]:
            a=arrays[method];b=arrays[reference]
            a_s=a[draws].sum(axis=1);b_s=b[draws].sum(axis=1)
            aval=np.divide(2*a_s[:,0],2*a_s[:,0]+a_s[:,1]+a_s[:,2],out=np.zeros(reps),where=(2*a_s[:,0]+a_s[:,1]+a_s[:,2])>0)
            bval=np.divide(2*b_s[:,0],2*b_s[:,0]+b_s[:,1]+b_s[:,2],out=np.zeros(reps),where=(2*b_s[:,0]+b_s[:,1]+b_s[:,2])>0)
            delta=aval-bval
            observed=f1(*a.sum(axis=0))-f1(*b.sum(axis=0))
            rows.append({'fraction':fraction,'method':method,'reference':reference,'delta_f1':observed,
                         'ci95_low':float(np.percentile(delta,2.5)),
                         'ci95_high':float(np.percentile(delta,97.5)),
                         'sequences':n,'bootstrap_reps':reps})
    return pd.DataFrame(rows)


def main():
    a=cli()
    if any(not 0<=q<=1 for q in a.fractions) or len(a.fractions)!=len(set(a.fractions)):
        raise ValueError('--fractions must be unique values from 0 to 1')
    if a.max_sequences<0 or a.max_frames_per_seq<0:raise ValueError('max counts must be nonnegative')
    checkpoint=Path(a.model).resolve()
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    seqs=selected_sequences(a)
    outdir=Path(a.out_dir)
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError('Output directory must be new or empty: '+str(outdir))
    outdir.mkdir(parents=True,exist_ok=True)
    config=ETURConfig(**{k:v for k,v in vars(a).items() if k in ETURConfig.__dataclass_fields__})
    model=YOLO(str(checkpoint))
    if a.baseline_csv:
        print('Using precomputed UNRESTRICTED GT-blind ROI call profile:',a.baseline_csv,flush=True)
        pilot=load_pilot(a.baseline_csv,seqs,a)
    else:
        pilot=collect_pilot(a,seqs,model,config)
    pilot.to_csv(outdir/'unrestricted_roi_profile.csv',index=False)
    nframes={s.name:sum(1 for _ in rows_for_sequence(s,a)) for s in seqs}
    for r in pilot.itertuples(index=False):
        if int(r.frames)!=nframes[r.sequence]:
            raise ValueError(f'Baseline profile frame count mismatch in {r.sequence} (expected {nframes[r.sequence]}, got {r.frames})')
    base_min=pilot.groupby('sequence')['roi_calls'].min().astype(int)
    plan=[]
    for fraction in sorted(a.fractions):
        for seq in seqs:
            k=int(np.floor(fraction*base_min[seq.name]+1e-9))
            plan.append({'fraction':float(fraction),'sequence':seq.name,
                         'quota':k,'unrestricted_min_roi':int(base_min[seq.name]),
                         'frames':int(nframes[seq.name])})
    allocations=pd.DataFrame(plan)
    allocations.to_csv(outdir/'exact_roi_quota_plan.csv',index=False)
    print('\nPredeclared quotas (same K per method and video):')
    print(allocations.groupby('fraction').agg(total_roi=('quota','sum'),total_frames=('frames','sum')).to_string())

    results=[]
    for fraction in sorted(a.fractions):
        for seqidx,seq in enumerate(seqs,1):
            quota=int(allocations[(allocations.fraction==fraction)&(allocations.sequence==seq.name)].quota.iloc[0])
            print(f'[matched {fraction:.0%}, {seqidx}/{len(seqs)}] {seq.name}: K={quota}',flush=True)
            runners={m:ExactQuotaETUR(model,config,m,quota) for m in METHODS}
            counts={m:{k:0 for k in COUNTS} for m in METHODS}
            for row,img,gap in frame_iter(seq,a):
                if gap:
                    for runner in runners.values():runner.gap_reset()
                gt=gtbox(row);exists=int(row['exists'])==1
                for method,runner in runners.items():
                    output=runner.step(img)
                    tp,fp,fn,tn,_=score(output['pred'],gt,exists,a.iou)
                    c=counts[method]
                    c['frames']+=1;c['TP']+=tp;c['FP']+=fp;c['FN']+=fn;c['TN']+=tn
                    c['roi_calls']+=int(output['roi_call']);c['roi_accepted']+=int(output['roi_accepted'])
            for method,c in counts.items():
                if c['roi_calls']!=quota or runners[method].used!=quota:
                    raise RuntimeError(f'Exact ROI match FAILED on {seq.name}/{method}: target {quota}, got {c["roi_calls"]}. '
                                       'Check baseline checkpoint/config, deterministic inference, and frame gap handling; do NOT report as matched.')
                results.append({'fraction':float(fraction),'sequence':seq.name,'method':method,'quota':quota,**c})
    by=pd.DataFrame(results)
    for (fraction,seq),g in by.groupby(['fraction','sequence']):
        if len(g)!=len(METHODS) or g.roi_calls.nunique()!=1:
            raise RuntimeError(f'Unmatched ROI calls for {seq}, fraction={fraction}')
    summary=summarize(by);ci=pair_bootstrap(by,a.bootstrap_reps,a.seed)
    by.to_csv(outdir/'exact_roi_by_sequence.csv',index=False)
    summary.to_csv(outdir/'exact_roi_summary.csv',index=False)
    ci.to_csv(outdir/'exact_roi_bootstrap.csv',index=False)
    (outdir/'experiment_config.json').write_text(json.dumps({**vars(a),'model':str(checkpoint),
        'method_config':asdict(config),'matched_cost_definition':'Exact ROI inference COUNT per original video and policy; full-frame YOLO every frame.',
        'quota_selection':'K_s=floor(fraction*min_m unrestricted ROI calls for sequence s). GT-blind, retrospectively derived from evaluation video policy replays.',
        'scheduler':'First K eligible triggered ROI calls, then no additional ROI calls for remainder of video; frame gaps reset tracker but not video-wide K.',
        'limits':['Offline test-video-derived quota, not deployable pre-calibration','First-K scheduling changes temporal allocation and can favor early events',
                  'Equal number of ROI forwards does not imply matched time or energy','No frame labels used to determine K, but labels used to report F1',
                  'No new ROI call if tracker lacks valid region','Multiple tested fractions are exploratory']},indent=2))
    print('\nEXACT MATCH VERIFIED: same ROI calls in every original sequence for every policy.')
    print(summary[['fraction','method','frames','f1','roi_calls','roi_call_ratio']].to_string(index=False))
    if not ci.empty:print('\nPaired bootstrap:\n'+ci.to_string(index=False))
    print('\nSaved:',outdir.resolve())


if __name__=='__main__':main()
