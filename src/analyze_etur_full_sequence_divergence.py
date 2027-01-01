#!/usr/bin/env python3
"""Full-sequence state-divergence audit of confidence_only vs full_uncertainty.

Runs the canonical etur_core.ETUR.step for BOTH policies from a reset at each
sequence start and frame-index gap, with identical configuration and model.
Tracks first state/output divergence and downstream contiguous divergence
segments, and verifies every evaluated frame against a previous reference CSV.
Ground truth is used ONLY to score and interpret outputs.

This is a longitudinal policy rollout diagnostic, NOT identification of the
independent causal effect of any individual uncertainty feature; the two policy
trajectories naturally acquire different tracker states.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from etur_core import ETUR, ETURConfig, valid_box
from run_etur_unified_gap import rows_for_sequence, gtbox, score, selected_sequences

METHODS = ('confidence_only', 'full_uncertainty')


def cli():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model',required=True)
    p.add_argument('--prepared-root',default='datasets/mavvid_etur/prepared')
    p.add_argument('--reference-csv',required=True)
    p.add_argument('--out-dir',default='outputs/etur_full_sequence_divergence')
    p.add_argument('--sequences',nargs='+',default=['mavvid_1','mavvid_4'])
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
    p.add_argument('--state-tolerance',type=float,default=1e-4)
    p.add_argument('--progress-every',type=int,default=500)
    p.add_argument('--skip-reference-check',action='store_true',help='Exploration only; do NOT use for confirmed paper figures')
    return p.parse_args()


def state_snapshot(tracker):
    def box(x):
        if x is None:return None
        return [float(v) for v in x]
    return {'last_box':box(tracker.last_box),
            'prev_center':box(tracker.prev_center),
            'velocity':box(tracker.velocity),
            'lost_count':int(tracker.lost_count),
            'active':bool(tracker.active)}


def equal_optional(x,y,tol):
    if x is None or y is None:return x is None and y is None
    return len(x)==len(y) and all(math.isclose(float(a),float(b),abs_tol=tol,rel_tol=0) for a,b in zip(x,y))


def same_state(a,b,tol):
    return (a['lost_count']==b['lost_count'] and a['active']==b['active']
            and all(equal_optional(a[key],b[key],tol) for key in ('last_box','prev_center','velocity')))


def serialize_box(value):
    return json.dumps([round(float(v),4) for v in value]) if value is not None else ''


def metrics(tp,fp,fn):
    tp=int(tp);fp=int(fp);fn=int(fn)
    return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.


def causal_label(conf,full,pre_equal,post_equal,pred_equal,tol):
    if pre_equal and not post_equal:
        if int(full['roi_call']) and not int(conf['roi_call']):return 'first_divergence_full_extra_roi'
        if int(conf['roi_call']) and not int(full['roi_call']):return 'first_divergence_conf_extra_roi'
        if int(full['roi_accepted'])!=int(conf['roi_accepted']):return 'first_divergence_roi_acceptance'
        return 'first_divergence_other'
    if not pre_equal and not post_equal:return 'different_prior_state_persists'
    if not pre_equal and post_equal:return 'prior_state_reconverged'
    if pre_equal and post_equal and not pred_equal:return 'different_predictions_same_state_after_update'
    return 'same_state'


def read_reference(path,seqs):
    df=pd.read_csv(path)
    needed={'sequence','frame_idx','method','TP','FP','FN','roi_call','roi_accepted'}
    if not needed.issubset(df.columns):raise ValueError(f'Reference missing {needed-set(df.columns)}')
    df=df[df.sequence.isin(seqs) & df.method.isin(METHODS)].copy()
    if df.duplicated(['sequence','frame_idx','method']).any():raise ValueError('Duplicate reference keys')
    return df.set_index(['sequence','frame_idx','method'])


def episodes_from_trace(df):
    episodes=[]
    for seq,g in df.groupby('sequence',sort=False):
        g=g.sort_values('frame_idx')
        active=None
        previous_idx=None
        for rec in g.to_dict('records'):
            idx=int(rec['frame_idx']); gap=bool(rec['gap_reset_before_frame'])
            state_diverged=not bool(rec['same_post_state'])
            if active is not None and (gap or not state_diverged):
                episodes.append(active)
                active=None
            if state_diverged:
                if active is None:
                    active={'sequence':seq,'start_frame':idx,'end_frame':idx,'frames':0,
                            'onset_type':rec['divergence_type'],'onset_conf_roi_call':int(rec['conf_roi_call']),
                            'onset_full_roi_call':int(rec['full_roi_call']),
                            'onset_conf_roi_accepted':int(rec['conf_roi_accepted']),
                            'onset_full_roi_accepted':int(rec['full_roi_accepted']),
                            'onset_conf_TP':int(rec['conf_TP']),'onset_full_TP':int(rec['full_TP']),
                            'conf_tp':0,'full_tp':0,'conf_fp':0,'full_fp':0,'conf_fn':0,'full_fn':0,
                            'conf_roi_calls':0,'full_roi_calls':0,
                            'full_win_frames':0,'full_loss_frames':0,
                            'frames_before_first_tp_difference':None,
                            'first_tp_difference_frame':None}
                active['end_frame']=idx
                active['frames']+=1
                for key in ('tp','fp','fn'):
                    active['conf_'+key]+=int(rec['conf_'+key.upper()])
                    active['full_'+key]+=int(rec['full_'+key.upper()])
                active['conf_roi_calls']+=int(rec['conf_roi_call'])
                active['full_roi_calls']+=int(rec['full_roi_call'])
                d=int(rec['full_TP'])-int(rec['conf_TP'])
                active['full_win_frames']+=int(d>0)
                active['full_loss_frames']+=int(d<0)
                if d and active['first_tp_difference_frame'] is None:
                    active['first_tp_difference_frame']=idx
                    active['frames_before_first_tp_difference']=active['frames']-1
            previous_idx=idx
        if active is not None:episodes.append(active)
    for a in episodes:
        a['delta_tp']=a['full_tp']-a['conf_tp']
        a['delta_fp']=a['full_fp']-a['conf_fp']
        a['delta_roi_calls']=a['full_roi_calls']-a['conf_roi_calls']
        a['delta_f1_within_episode']=metrics(a['full_tp'],a['full_fp'],a['full_fn'])-metrics(a['conf_tp'],a['conf_fp'],a['conf_fn'])
    return pd.DataFrame(episodes)


def main():
    args=cli();outdir=Path(args.out_dir);outdir.mkdir(parents=True,exist_ok=True)
    c=ETURConfig(imgsz=args.imgsz,device=args.device,conf=args.conf,roi_conf=args.roi_conf,
                 low_conf=args.low_conf,iou_gate=args.iou_gate,max_age=args.max_age,
                 full_fallback_after=args.full_fallback_after,roi_base_scale=args.roi_base_scale,
                 roi_lost_scale=args.roi_lost_scale,roi_max_scale=args.roi_max_scale,
                 safe_roi_conf=args.safe_roi_conf,safe_roi_iou=args.safe_roi_iou)
    # row reader in run_etur_unified_gap only reads these from args
    args.include_seqs=args.sequences
    args.max_sequences=0
    args.max_frames_per_seq=0
    seqs=selected_sequences(args)
    reference=read_reference(args.reference_csv,[s.name for s in seqs])
    model=YOLO(args.model)
    trace=[];mismatches=[];nreference=0
    for s in seqs:
        print(f'[ROLLOUT] {s.name}',flush=True)
        runners={m:ETUR(model,c,m) for m in METHODS}
        previous=None
        for i,(gtrow,imgpath) in enumerate(rows_for_sequence(s,args)):
            frame_idx=int(gtrow['frame_idx'])
            gap=previous is not None and frame_idx!=previous+1
            if gap:
                for r in runners.values():r.reset()
            previous=frame_idx
            img=cv2.imread(str(imgpath))
            if img is None:raise RuntimeError(f'Cannot decode {imgpath}')
            pre={m:state_snapshot(r.tracker) for m,r in runners.items()}
            result={m:r.step(img) for m,r in runners.items()}
            post={m:state_snapshot(r.tracker) for m,r in runners.items()}
            gt=gtbox(gtrow);exists=int(gtrow['exists'])==1
            scored={m:score(result[m]['pred'],gt,exists,args.iou) for m in METHODS}
            # Run all reference checks before interpreting causal trajectory.
            for m in METHODS:
                key=(s.name,frame_idx,m)
                if key not in reference.index:
                    mismatches.append({'sequence':s.name,'frame_idx':frame_idx,'method':m,
                                       'field':'MISSING_REFERENCE','expected':'','actual':''})
                    continue
                nreference+=1
                ref=reference.loc[key]
                for field,actual in [('TP',scored[m][0]),('FP',scored[m][1]),('FN',scored[m][2]),
                                     ('roi_call',int(result[m]['roi_call'])),('roi_accepted',int(result[m]['roi_accepted']))]:
                    if int(ref[field])!=int(actual):
                        mismatches.append({'sequence':s.name,'frame_idx':frame_idx,'method':m,
                                           'field':field,'expected':int(ref[field]),'actual':int(actual)})
            conf=result['confidence_only'];full=result['full_uncertainty']
            preeq=same_state(pre['confidence_only'],pre['full_uncertainty'],args.state_tolerance)
            posteq=same_state(post['confidence_only'],post['full_uncertainty'],args.state_tolerance)
            predeq=equal_optional(conf['pred'],full['pred'],args.state_tolerance)
            rec={'sequence':s.name,'frame_idx':frame_idx,'gap_reset_before_frame':int(gap),
                 'same_pre_state':int(preeq),'same_post_state':int(posteq),
                 'same_prediction':int(predeq),
                 'divergence_type':causal_label(conf,full,preeq,posteq,predeq,args.state_tolerance),
                 'yolo_conf':float(full['yolo_conf']),
                 'flag_low_conf':int(full['flag_low_conf']),
                 'flag_tracker_mismatch':int(full['flag_tracker_mismatch']),
                 'flag_lost_count':int(full['flag_lost_count']),
                 'conf_triggered':int(conf['triggered']),'full_triggered':int(full['triggered'])}
            for m,alias in [('confidence_only','conf'),('full_uncertainty','full')]:
                out=result[m];tp,fp,fn,tn,iou=scored[m]
                rec.update({alias+'_TP':tp,alias+'_FP':fp,alias+'_FN':fn,alias+'_TN':tn,
                            alias+'_iou':iou,alias+'_roi_call':int(out['roi_call']),
                            alias+'_roi_accepted':int(out['roi_accepted']),
                            alias+'_reason':out['reason'],alias+'_action':out['action'],
                            alias+'_lost_before':int(out['lost_before']),
                            alias+'_pred':serialize_box(out['pred']),
                            alias+'_roi_region':serialize_box(out['roi_region']),
                            alias+'_roi_box':serialize_box(out['roi_box']),
                            alias+'_state_before':json.dumps(pre[m],separators=(',',':')),
                            alias+'_state_after':json.dumps(post[m],separators=(',',':'))})
            trace.append(rec)
            if args.progress_every and (i+1)%args.progress_every==0:
                print(f'  {i+1} frames; mismatches={len(mismatches)}',flush=True)
    trace_df=pd.DataFrame(trace)
    trace_df.to_csv(outdir/'full_sequence_frame_trace.csv',index=False)
    mis=pd.DataFrame(mismatches,columns=['sequence','frame_idx','method','field','expected','actual'])
    mis.to_csv(outdir/'replay_mismatches.csv',index=False)
    ep=episodes_from_trace(trace_df)
    ep.to_csv(outdir/'divergence_episodes.csv',index=False)
    summaries=[]
    for seq,g in trace_df.groupby('sequence',sort=False):
        episodes=ep[ep.sequence==seq] if not ep.empty else pd.DataFrame()
        ctp=int(g.conf_TP.sum());cfp=int(g.conf_FP.sum());cfn=int(g.conf_FN.sum())
        ftp=int(g.full_TP.sum());ffp=int(g.full_FP.sum());ffn=int(g.full_FN.sum())
        onsets=g[(g.same_pre_state==1)&(g.same_post_state==0)]
        summaries.append({'sequence':seq,'frames':len(g),'conf_F1':metrics(ctp,cfp,cfn),
                          'full_F1':metrics(ftp,ffp,ffn),'delta_F1':metrics(ftp,ffp,ffn)-metrics(ctp,cfp,cfn),
                          'conf_TP':ctp,'full_TP':ftp,'delta_TP':ftp-ctp,
                          'conf_FP':cfp,'full_FP':ffp,'delta_FP':ffp-cfp,
                          'conf_ROI_calls':int(g.conf_roi_call.sum()),'full_ROI_calls':int(g.full_roi_call.sum()),
                          'first_output_divergence_frame':int(g[g.same_prediction==0].frame_idx.iloc[0]) if (g.same_prediction==0).any() else '',
                          'first_state_divergence_frame':int(g[g.same_post_state==0].frame_idx.iloc[0]) if (g.same_post_state==0).any() else '',
                          'state_divergence_episodes':len(episodes),
                          'first_divergence_onsets':len(onsets),
                          'onsets_full_extra_roi':int((onsets.divergence_type=='first_divergence_full_extra_roi').sum()),
                          'onsets_conf_extra_roi':int((onsets.divergence_type=='first_divergence_conf_extra_roi').sum()),
                          'frames_with_different_prior_state':int((g.same_pre_state==0).sum()),
                          'full_win_frames':int(((g.full_TP==1)&(g.conf_TP==0)).sum()),
                          'full_loss_frames':int(((g.full_TP==0)&(g.conf_TP==1)).sum()),
                          'gap_resets':int(g.gap_reset_before_frame.sum())})
    sm=pd.DataFrame(summaries)
    sm.to_csv(outdir/'sequence_rollout_summary.csv',index=False)
    json.dump({'model':args.model,'prepared_root':args.prepared_root,'reference_csv':args.reference_csv,
               'methods':list(METHODS),'iou':args.iou,'state_tolerance':args.state_tolerance,
               'config':c.__dict__,'reference_records_checked':nreference,
               'reference_mismatches':len(mis),'warning':'Observed trajectory attribution is not a pure feature causal decomposition.'},
              (outdir/'run_config.json').open('w'),indent=2)
    print('\n[ROLLOUT SUMMARY]\n'+sm.to_string(index=False),flush=True)
    print(f'\nReference mismatches={len(mis)}; state divergence episodes={len(ep)}; output={outdir}',flush=True)
    if len(mis) and not args.skip_reference_check:
        raise RuntimeError(f'{len(mis)} discrepancies vs reference; inspect {outdir}/replay_mismatches.csv before interpreting conclusions')

if __name__=='__main__':main()
