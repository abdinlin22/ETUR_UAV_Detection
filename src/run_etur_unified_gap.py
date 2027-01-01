#!/usr/bin/env python3
"""One ETUR online implementation for BOTH accuracy and actual latency.

Usage: python src/run_etur_unified_gap.py --model best.pt --mode both --max-sequences 1
Requires: etur_core.py, common.py, tracker_baseline.py, heuristic_refiner.py in src/.
Accuracy and latency are measured from the SAME per-frame call ETUR.step().
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from etur_core import ETUR, ETURConfig, valid_box
from common import xyxy_iou


def cli():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model',required=True)
    p.add_argument('--prepared-root',default='datasets/anti_uav_tracking/prepared')
    p.add_argument('--out-dir',default='outputs/etur_unified')
    p.add_argument('--mode',choices=['accuracy','benchmark','both'],default='both')
    p.add_argument('--methods',nargs='+',choices=ETUR.MODES,
                   default=['yolo_only','no_roi','conservative_etur','confidence_only','full_uncertainty'])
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
    p.add_argument('--reset-on-frame-gaps',action='store_true',
                   help='Reset all per-method tracker states at nonconsecutive source frame_idx (required for MAV-VID gap sequences)')
    p.add_argument('--warmup',type=int,default=20,help='Only for benchmark: untimed model warmup with no tracker contamination')
    p.add_argument('--bootstrap-reps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=42)
    return p.parse_args()


def selected_sequences(args):
    root=Path(args.prepared_root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    seqs=sorted(s for s in root.iterdir() if s.is_dir() and (s/'gt.csv').is_file())
    if args.include_seqs:
        requested=set(args.include_seqs)
        unknown=requested-{s.name for s in seqs}
        if unknown:raise ValueError(f'Unknown sequences: {sorted(unknown)}')
        seqs=[s for s in seqs if s.name in requested]
    if args.max_sequences:seqs=seqs[:args.max_sequences]
    if not seqs:raise RuntimeError('No sequences available')
    return seqs


def rows_for_sequence(seq,args):
    gt=pd.read_csv(seq/'gt.csv')
    needed={'frame_idx','image_path','exists'}
    if not needed.issubset(gt.columns):
        raise ValueError(f'{seq}: missing {sorted(needed-set(gt.columns))}')
    if gt.frame_idx.duplicated().any():raise ValueError(f'{seq}: duplicate frame_idx')
    gt=gt.sort_values('frame_idx')
    if args.max_frames_per_seq:gt=gt.head(args.max_frames_per_seq)
    for _,row in gt.iterrows():
        rel=Path(str(row['image_path']))
        if rel.is_absolute() or '..' in rel.parts or str(rel) in ('nan',''):
            raise ValueError(f'Unsafe/missing image path: {rel}')
        path=seq/rel
        if not path.is_file():raise FileNotFoundError(path)
        yield row,path


def gtbox(row):
    if int(row['exists'])==0:return None
    for fields,xywh in [(['x','y','w','h'],True),(['gt_x','gt_y','gt_w','gt_h'],True),
                        (['x1','y1','x2','y2'],False),(['gt_x1','gt_y1','gt_x2','gt_y2'],False)]:
        if set(fields).issubset(row.index):
            z=[float(row[f]) for f in fields]
            box=[z[0],z[1],z[0]+z[2],z[1]+z[3]] if xywh else z
            if valid_box(box):return box
    raise ValueError(f'GT exists but bbox missing/invalid at frame {row["frame_idx"]}')


def sync_if_cuda(device):
    if str(device).lower()=='cpu':return
    try:
        import torch
        if torch.cuda.is_available():torch.cuda.synchronize()
    except ImportError:pass


def score(pred,gt,exists,iou_thr):
    overlap=xyxy_iou(pred,gt) if valid_box(pred) and exists else 0.
    tp=int(exists and valid_box(pred) and overlap>=iou_thr)
    fn=int(exists and not tp)
    fp=int(valid_box(pred) and not tp)
    tn=int(not exists and not valid_box(pred))
    return tp,fp,fn,tn,overlap


def summarize(df):
    result=[]
    for (method,seq),g in df.groupby(['method','sequence']):
        tp,fp,fn,tn=(int(g[k].sum()) for k in ('TP','FP','FN','TN'))
        result.append({'method':method,'sequence':seq,'frames':len(g),'TP':tp,'FP':fp,'FN':fn,'TN':tn,
                       'roi_calls':int(g.roi_call.sum()),'roi_accepted':int(g.roi_accepted.sum())})
    by=pd.DataFrame(result)
    def metrics(g):
        s=g[['frames','TP','FP','FN','TN','roi_calls','roi_accepted']].sum()
        p=float(s.TP/max(1,s.TP+s.FP));r=float(s.TP/max(1,s.TP+s.FN))
        return pd.Series({**{k:int(s[k]) for k in s.index},'precision':p,'recall':r,
                          'f1':2*p*r/max(1e-12,p+r),'fp_per_frame':s.FP/max(1,s.frames),
                          'roi_call_ratio':s.roi_calls/max(1,s.frames)})
    overall=by.groupby('method',sort=False).apply(metrics,include_groups=False).reset_index()
    return overall,by


def bootstrap(by,reps,seed):
    if reps<=0:return pd.DataFrame()
    seqs=sorted(by.sequence.unique());n=len(seqs)
    d={}
    for m,g in by.groupby('method'):
        g=g.set_index('sequence').reindex(seqs)
        d[m]=g[['TP','FP','FN']].to_numpy(dtype=float)
    draws=np.random.default_rng(seed).integers(n,size=(reps,n))
    def f1(a):
        den=2*a[...,0]+a[...,1]+a[...,2]
        return np.divide(2*a[...,0],den,out=np.zeros_like(den),where=den>0)
    out=[]
    for reference in ('yolo_only','no_roi','confidence_only'):
        if reference not in d:continue
        for method in d:
            if method==reference:continue
            dif=f1(d[method][draws].sum(axis=1))-f1(d[reference][draws].sum(axis=1))
            obs=f1(d[method].sum(axis=0))-f1(d[reference].sum(axis=0))
            out.append({'method':method,'reference':reference,'delta_f1':float(obs),
                        'ci95_low':float(np.percentile(dif,2.5)),
                        'ci95_high':float(np.percentile(dif,97.5)),
                        'sequences':n,'bootstrap_reps':reps})
    return pd.DataFrame(out)


def run(args, mode,seqs,model,config,output):
    records=[]
    runner={m:ETUR(model,config,m) for m in args.methods}
    if mode=='benchmark' and args.warmup:
        # This is NOT counted and is run before sequence resets.
        first=next(rows_for_sequence(seqs[0],args))[1]
        frame=cv2.imread(str(first))
        for _ in range(args.warmup):
            for r in runner.values():r.step(frame)
        sync_if_cuda(args.device)
    for i,seq in enumerate(seqs,1):
        print(f'[{mode} {i}/{len(seqs)}] {seq.name}',flush=True)
        for r in runner.values():r.reset()
        prev_frame_idx=None
        gap_reset_count=0
        for gt_row,path in rows_for_sequence(seq,args):
            current_idx=int(gt_row['frame_idx'])
            gap_detected=prev_frame_idx is not None and current_idx != prev_frame_idx+1
            if gap_detected:
                if not args.reset_on_frame_gaps:
                    raise RuntimeError(f'{seq.name}: nonconsecutive frame indices {prev_frame_idx} -> {current_idx}; '+
                                       'rerun with --reset-on-frame-gaps to avoid tracker state crossing missing frames.')
                for r in runner.values():r.reset()
                gap_reset_count+=1
            prev_frame_idx=current_idx
            image=cv2.imread(str(path))
            if image is None:raise RuntimeError(f'Could not decode {path}')
            for method,r in runner.items():
                # ONLY ETUR.step() is timed. Image decode and metric scoring excluded.
                if mode=='benchmark':sync_if_cuda(args.device)
                start=time.perf_counter()
                out=r.step(image)
                if mode=='benchmark':sync_if_cuda(args.device)
                duration_ms=(time.perf_counter()-start)*1000.
                rec={'sequence':seq.name,'frame_idx':current_idx,
                     'gap_reset_before_frame':int(gap_detected),
                     'method':method,'roi_call':int(out['roi_call']),
                     'roi_accepted':int(out['roi_accepted']),
                     'triggered':int(out['triggered']),
                     'latency_ms':duration_ms,'pred_exists':int(valid_box(out['pred'])),
                     'yolo_conf':out['yolo_conf'],'action':out['action'],'reason':out['reason']}
                if mode=='accuracy':
                    gt=gtbox(gt_row);exists=int(gt_row['exists'])==1
                    tp,fp,fn,tn,overlap=score(out['pred'],gt,exists,args.iou)
                    rec.update({'gt_exists':int(exists),'TP':tp,'FP':fp,'FN':fn,'TN':tn,'iou':overlap})
                records.append(rec)
        if gap_reset_count:
            print(f'  [GAPS] {seq.name}: reset all trackers at {gap_reset_count} frame-index discontinuities',flush=True)
    df=pd.DataFrame(records)
    df.to_csv(output / f'{mode}_frame_level.csv',index=False)
    if mode=='accuracy':
        summ,by=summarize(df)
        summ.to_csv(output/'accuracy_summary.csv',index=False)
        by.to_csv(output/'accuracy_by_sequence.csv',index=False)
        ci=bootstrap(by,args.bootstrap_reps,args.seed)
        ci.to_csv(output/'accuracy_bootstrap.csv',index=False)
        print(summ[['method','TP','FP','FN','precision','recall','f1','roi_calls','roi_call_ratio']].to_string(index=False))
    else:
        out=[]
        for method,g in df.groupby('method',sort=False):
            latency=g.latency_ms.to_numpy(dtype=float)
            avg=float(latency.mean())
            out.append({'method':method,'frames':len(g),'roi_calls':int(g.roi_call.sum()),
                        'roi_call_ratio':float(g.roi_call.mean()),
                        'fps_total':float(1000./avg),
                        'mean_ms':avg,'p50_ms':float(np.percentile(latency,50)),
                        'p95_ms':float(np.percentile(latency,95)),
                        'p99_ms':float(np.percentile(latency,99)),
                        'max_ms':float(latency.max())})
        bench=pd.DataFrame(out)
        bench.to_csv(output/'benchmark_summary.csv',index=False)
        print(bench.to_string(index=False))
    return df


def main():
    a=cli()
    if a.max_sequences<0 or a.max_frames_per_seq<0 or a.warmup<0:
        raise ValueError('Counts must be nonnegative')
    seqs=selected_sequences(a)
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    fields=set(ETURConfig.__dataclass_fields__)
    config=ETURConfig(**{k:v for k,v in vars(a).items() if k in fields})
    (out/'experiment_config.json').write_text(json.dumps({**vars(a),'canonical_core':'etur_core.py',
       'config':asdict(config),'sequences':[s.name for s in seqs],
       'limitations':['Existing development videos are not an independent held-out test.',
                      'Benchmark FPS is newly measured; do not reuse legacy 68.50 FPS.',
                      'No disk-decoding or GT scoring time included in latency.',
                      'GPU benchmark host, precision, engine must be reported.',
                      'Each method is evaluated in independent sequential inference, not one combined pipeline.',
                      'This is a heuristic structured refiner, NOT an LLM inference system.',
                      'With --reset-on-frame-gaps, temporal state resets at every source-frame discontinuity; gaps are not interpolated.']},indent=2))
    model=YOLO(a.model)
    for mode in (('accuracy','benchmark') if a.mode=='both' else (a.mode,)):
        run(a,mode,seqs,model,config,out)

if __name__=='__main__':main()
