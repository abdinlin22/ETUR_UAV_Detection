#!/usr/bin/env python3
"""ETUR temporal trigger attribution: observed outcomes + same-state one-step intervention.

CSV analysis requires only pandas; replay additionally needs Ultralytics, OpenCV and local ETUR code.
In replay, both normal mode trajectories are causal, independent and are NEVER interrupted:
we clone each mode's tracker BEFORE the target frame and run the other trigger mode on
that clone, leaving all later history unchanged. Hence the intervention estimates only
one-step same-state effects, not the entire long-horizon effect of changing policies.

Example offline:
 python src/analyze_etur_temporal_attribution.py --mode csv \\
  --reference-csv outputs/etur_external_mavvid_9seq/accuracy_frame_level.csv \\
  --out-dir outputs/etur_temporal_attribution

Example causal replay:
 python src/analyze_etur_temporal_attribution.py --mode replay \\
  --reference-csv outputs/etur_external_mavvid_9seq/accuracy_frame_level.csv \\
  --prepared-root datasets/mavvid_etur/prepared \\
  --model runs/detect/outputs/runs/yolo11n_anti_uav/weights/best.pt \\
  --out-dir outputs/etur_temporal_attribution --device 0
"""
from __future__ import annotations
import argparse, copy, json
from pathlib import Path
import pandas as pd

def cli():
    p=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--mode',choices=['csv','replay'],default='csv')
    p.add_argument('--reference-csv',default='outputs/etur_external_mavvid_9seq/accuracy_frame_level.csv')
    p.add_argument('--prepared-root',default='datasets/mavvid_etur/prepared')
    p.add_argument('--out-dir',default='outputs/etur_temporal_attribution')
    p.add_argument('--model',default=None)
    p.add_argument('--sequences',nargs='+',default=['mavvid_1','mavvid_4'])
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--device',default='0')
    p.add_argument('--iou',type=float,default=.5)
    p.add_argument('--verbose-every',type=int,default=500)
    return p.parse_args()

def observed(df, outdir):
    needed={'sequence','frame_idx','method','TP','FP','FN','roi_call','roi_accepted','triggered','iou'}
    assert needed.issubset(df.columns),f'Missing columns: {needed-set(df.columns)}'
    df=df[df.method.isin(['confidence_only','full_uncertainty'])].copy()
    dupe=df.duplicated(['sequence','frame_idx','method'])
    if dupe.any():raise ValueError('Duplicated sequence/frame/method records')
    pairs=df.pivot(index=['sequence','frame_idx'],columns='method',values=['TP','FP','FN','roi_call','roi_accepted','triggered','iou','yolo_conf'])
    if pairs.isna().any().any():raise ValueError('Some methods/frames have missing records')
    records=[]
    for (seq,idx),r in pairs.iterrows():
        def v(col,m):return r[(col,m)]
        ctp=int(v('TP','confidence_only'));ftp=int(v('TP','full_uncertainty'))
        cc=int(v('roi_call','confidence_only'));fc=int(v('roi_call','full_uncertainty'))
        ca=int(v('roi_accepted','confidence_only'));fa=int(v('roi_accepted','full_uncertainty'))
        if ftp>ctp: outcome='full_win'
        elif ftp<ctp:outcome='full_loss'
        else:outcome='same_TP'
        if cc==0 and fc==1:call_pattern='full_only_roi'
        elif cc==1 and fc==0:call_pattern='confidence_only_roi'
        elif cc==1 and fc==1:call_pattern='both_roi'
        else:call_pattern='neither_roi'
        records.append({'sequence':seq,'frame_idx':int(idx),'outcome':outcome,'call_pattern':call_pattern,
                        'conf_TP':ctp,'full_TP':ftp,'conf_FP':int(v('FP','confidence_only')),
                        'full_FP':int(v('FP','full_uncertainty')),
                        'conf_FN':int(v('FN','confidence_only')),'full_FN':int(v('FN','full_uncertainty')),
                        'conf_roi_call':cc,'full_roi_call':fc,'conf_roi_accepted':ca,'full_roi_accepted':fa,
                        'conf_triggered':int(v('triggered','confidence_only')),
                        'full_triggered':int(v('triggered','full_uncertainty')),
                        'conf_iou':float(v('iou','confidence_only')),'full_iou':float(v('iou','full_uncertainty')),
                        'yolo_conf':float(v('yolo_conf','full_uncertainty'))})
    detail=pd.DataFrame(records)
    detail.to_csv(outdir/'observed_all_frames.csv',index=False)
    changed=detail[detail.outcome!='same_TP'].copy()
    changed.to_csv(outdir/'observed_tp_changes.csv',index=False)
    counts=(changed.groupby(['sequence','outcome','call_pattern'],dropna=False)
                .agg(frames=('frame_idx','count'),full_roi_accepted=('full_roi_accepted','sum'),
                     conf_roi_accepted=('conf_roi_accepted','sum')).reset_index())
    counts.to_csv(outdir/'observed_attribution_summary.csv',index=False)
    print('\n[OBSERVED CHANGE COUNTS]')
    print(counts.to_string(index=False))
    print(f'All frames={len(detail)}; full wins={sum(changed.outcome=="full_win")}; full losses={sum(changed.outcome=="full_loss")}')
    return changed

def as_json_box(b):
    if b is None:return ''
    return json.dumps([round(float(x),3) for x in b],separators=(',',':'))

def score(out, gt, iou_threshold):
    from etur_core import valid_box
    from common import xyxy_iou
    pb=out.get('pred')
    iou=float(xyxy_iou(pb,gt)) if valid_box(pb) and valid_box(gt) else 0.
    return int(valid_box(gt) and valid_box(pb) and iou>=iou_threshold),iou

def replay(args,reference,changed,outdir):
    from ultralytics import YOLO
    import cv2
    from etur_core import ETUR,ETURConfig,valid_box
    methods=['confidence_only','full_uncertainty']
    targets=changed[changed.sequence.isin(args.sequences)]
    if targets.empty:raise ValueError('No differential TP frames found in --sequences')
    ref=reference.set_index(['sequence','frame_idx','method'],verify_integrity=True)
    model=YOLO(args.model)
    config=ETURConfig(imgsz=args.imgsz,device=args.device)
    rows=[];mismatches=[]
    for seq in args.sequences:
        selected=set(targets.loc[targets.sequence==seq,'frame_idx'].astype(int))
        if not selected:continue
        tab=pd.read_csv(Path(args.prepared_root)/seq/'gt.csv')
        tab=tab.sort_values('frame_idx')
        runners={m:ETUR(model,config,m) for m in methods}
        previous=None
        print(f'[REPLAY] {seq}: {len(selected)} changed TP frames, up to {max(selected)}',flush=True)
        for j,row in enumerate(tab.itertuples(index=False),start=1):
            idx=int(row.frame_idx)
            if idx>max(selected):break
            if previous is not None and idx!=previous+1:
                for r in runners.values():r.reset()
            previous=idx
            img=cv2.imread(str(Path(args.prepared_root)/seq/str(row.image_path)))
            if img is None:raise FileNotFoundError(f'{seq} frame={idx} image={row.image_path}')
            gt=None
            if int(row.exists):
                gt=[float(row.x),float(row.y),float(row.x)+float(row.w),float(row.y)+float(row.h)]
                if not valid_box(gt):raise ValueError(f'Invalid GT {seq} {idx}: {gt}')
            target=idx in selected
            # Clone the pre-step state; alternatives run on the same state as their real method.
            if target:
                pre={m:{'lost_before':r.tracker.lost_count,
                         'last_box':as_json_box(r.tracker.last_box),
                         'anchor':as_json_box(r.tracker.predict(img.shape[1],img.shape[0]) if r.tracker.lost_count<=config.max_age else None),
                         'tracker':copy.deepcopy(r.tracker)} for m,r in runners.items()}
            actual={m:r.step(img) for m,r in runners.items()}
            if not target:
                if args.verbose_every and j%args.verbose_every==0:print(' ',seq,'processed',j,flush=True)
                continue
            for m in methods:
                a=actual[m];tp,iou=score(a,gt,args.iou)
                expected=ref.loc[(seq,idx,m)]
                for key,actual_value in [('TP',tp),('roi_call',int(a['roi_call'])),('roi_accepted',int(a['roi_accepted']))]:
                    if int(expected[key])!=int(actual_value):
                        mismatches.append({'sequence':seq,'frame_idx':idx,'method':m,
                                           'field':key,'expected':int(expected[key]),'replayed':int(actual_value)})
                alternate='full_uncertainty' if m=='confidence_only' else 'confidence_only'
                # An intervention is local to this frame; independent real states remain intact.
                shadow=ETUR(model,config,alternate)
                shadow.tracker=pre[m]['tracker']
                counterfactual=shadow.step(img)
                ctp,ciou=score(counterfactual,gt,args.iou)
                rows.append({'sequence':seq,'frame_idx':idx,'original_mode':m,'alternate_trigger_mode':alternate,
                             'original_TP':tp,'counterfactual_TP':ctp,'delta_TP':ctp-tp,
                             'original_iou':iou,'counterfactual_iou':ciou,
                             'original_roi_call':int(a['roi_call']),
                             'counterfactual_roi_call':int(counterfactual['roi_call']),
                             'original_roi_accepted':int(a['roi_accepted']),
                             'counterfactual_roi_accepted':int(counterfactual['roi_accepted']),
                             'original_triggered':int(a['triggered']),
                             'counterfactual_triggered':int(counterfactual['triggered']),
                             'original_reason':a['reason'],'counterfactual_reason':counterfactual['reason'],
                             'original_anchor':pre[m]['anchor'], 'original_last_box':pre[m]['last_box'],
                             'original_lost_before':pre[m]['lost_before'],
                             'original_pred':as_json_box(a['pred']),'counterfactual_pred':as_json_box(counterfactual['pred']),
                             'original_roi_region':as_json_box(a['roi_region']),
                             'counterfactual_roi_region':as_json_box(counterfactual['roi_region']),
                             'original_roi_box':as_json_box(a['roi_box']),
                             'counterfactual_roi_box':as_json_box(counterfactual['roi_box']),
                             'flag_low_conf':int(a['flag_low_conf']),
                             'flag_tracker_mismatch':int(a['flag_tracker_mismatch']),
                             'flag_lost_count':int(a['flag_lost_count'])})
            print(f'  [FRAME] {seq}/{idx}: conf TP={score(actual["confidence_only"],gt,args.iou)[0]} full TP={score(actual["full_uncertainty"],gt,args.iou)[0]}',flush=True)
    detail=pd.DataFrame(rows)
    detail.to_csv(outdir/'same_state_counterfactual.csv',index=False)
    mis=pd.DataFrame(mismatches,columns=['sequence','frame_idx','method','field','expected','replayed'])
    mis.to_csv(outdir/'replay_mismatches.csv',index=False)
    if not detail.empty:
        summary=(detail.groupby(['sequence','original_mode','alternate_trigger_mode'])
                 .agg(cases=('frame_idx','count'),counterfactual_tp_gain=('delta_TP',lambda x:int((x>0).sum())),
                      counterfactual_tp_loss=('delta_TP',lambda x:int((x<0).sum())),
                      original_roi_calls=('original_roi_call','sum'),
                      counterfactual_roi_calls=('counterfactual_roi_call','sum')).reset_index())
        summary.to_csv(outdir/'counterfactual_summary.csv',index=False)
        print('\n[SAME-STATE ONE-STEP COUNTERFACTUAL]')
        print(summary.to_string(index=False))
    print(f'Completed {len(rows)} same-state interventions; replay discrepancies={len(mis)}')
    if len(mis):print('WARNING: Replay differs from original reference. Do not use causal conclusions until resolved.')
    print('A one-step intervention does not measure long-run policy effect. Tracking feedback requires separate rollout experiment.')

def main():
    args=cli();outdir=Path(args.out_dir);outdir.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(args.reference_csv)
    changed=observed(d,outdir)
    if args.mode=='replay':
        if not args.model:raise ValueError('--model required for replay')
        replay(args,d,changed,outdir)

if __name__=='__main__': main()
