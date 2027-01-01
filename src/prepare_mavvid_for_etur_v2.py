#!/usr/bin/env python3
"""Convert MAV-VID's official validation RGB images with YOLO labels to ETUR.

The original MAV-VID benchmark uses <video_id>_<frame_no>.jpg, same-stem
YOLO <class cx cy w h> .txt, and optionally .shape (height width channels).
Only --split (default val) is read. Never infer negative GT from missing label.

Usage:
  python src/prepare_mavvid_for_etur.py --source-root datasets/mavvid_raw --inspect-only
  python src/prepare_mavvid_for_etur.py --source-root datasets/mavvid_raw --out-root datasets/mavvid_etur/prepared
"""
from __future__ import annotations
import argparse, csv, json, math, os, re, shutil
from collections import defaultdict
from pathlib import Path
import cv2

EXT={'.jpg','.jpeg','.png','.bmp','.webp'}

def args_cli():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--source-root',required=True,help='MAV-VID extracted root (must contain a val directory)')
    p.add_argument('--split',default='val',choices=['val','train'])
    p.add_argument('--out-root',default='datasets/mavvid_etur/prepared')
    p.add_argument('--inspect-only',action='store_true',help='Audit source, labels, and video IDs without writing frames')
    p.add_argument('--min-frames',type=int,default=10)
    p.add_argument('--storage',choices=['symlink','copy'],default='symlink')
    p.add_argument('--preview-count',type=int,default=5)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--allow-frame-gaps',action='store_true',help='Permit gaps in source frame indices; evaluator MUST use --reset-on-frame-gaps')
    return p.parse_args()

def parse_video_frame(stem):
    match=re.fullmatch(r'(.+?)_(\d+)',stem)
    return (match.group(1),int(match.group(2))) if match else None

def select_split(root,split):
    if root.name.lower()==split: return root
    direct=root/split
    if direct.is_dir():return direct
    dirs=[p for p in root.rglob('*') if p.is_dir() and p.name.lower()==split and len(p.relative_to(root).parts)<=4]
    if len(dirs)!=1:raise ValueError(f'Expected one {split}/ directory under {root}; found {len(dirs)}: {dirs[:10]}')
    return dirs[0]

def resolve_label(image,split_dir):
    candidates=[image.with_suffix('.txt'), image.parent.parent/'labels'/(image.stem+'.txt'),
                split_dir/'labels'/(image.stem+'.txt'), split_dir/(image.stem+'.txt')]
    found=[p for p in candidates if p.is_file()]
    if found:return found[0]
    return None

def parse_label(path,width,height):
    if path is None:raise ValueError('MISSING_LABEL')
    text=path.read_text(encoding='utf-8-sig').strip()
    if not text:return []
    boxes=[]
    for i,line in enumerate(text.splitlines(),1):
        cols=line.split()
        if len(cols)!=5:raise ValueError(f'{path}:{i}: expected class cx cy w h, found {len(cols)} items')
        cl,cx,cy,bw,bh=map(float,cols)
        if not all(map(math.isfinite,(cl,cx,cy,bw,bh))):raise ValueError(f'{path}:{i}: non-finite values')
        if cl!=0:raise ValueError(f'{path}:{i}: class {cl} != drone class 0')
        if bw<=0 or bh<=0:raise ValueError(f'{path}:{i}: non-positive size')
        x1=max(0.,min(float(width),(cx-bw/2)*width));x2=max(0.,min(float(width),(cx+bw/2)*width))
        y1=max(0.,min(float(height),(cy-bh/2)*height));y2=max(0.,min(float(height),(cy+bh/2)*height))
        if x2-x1<=0 or y2-y1<=0:raise ValueError(f'{path}:{i}: clipped box outside image')
        boxes.append((x1,y1,x2-x1,y2-y1))
    return boxes

def make_preview(rows,seq_dir,n):
    if n<=0:return
    candidates=[r for r in rows if r['exists']==1]
    if not candidates:return
    ids=sorted(set(round(j*(len(candidates)-1)/max(1,n-1)) for j in range(min(n,len(candidates)))))
    thumbs=[]
    for j in ids:
        row=candidates[j]
        im=cv2.imread(str(seq_dir/row['image_path']))
        if im is None:continue
        x,y,w,h=[float(row[k]) for k in ('x','y','w','h')]
        cv2.rectangle(im,(round(x),round(y)),(round(x+w),round(y+h)),(0,255,0),3)
        height,width=im.shape[:2]
        scale=min(640/max(1,width),360/max(1,height))
        thumbnail=cv2.resize(im,(round(width*scale),round(height*scale)))
        canvas=255*__import__('numpy').ones((390,660,3),dtype='uint8')
        canvas[:thumbnail.shape[0],:thumbnail.shape[1]]=thumbnail
        cv2.putText(canvas,f"frame {row['frame_idx']}",(12,376),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),2)
        thumbs.append(canvas)
    if thumbs:cv2.imwrite(str(seq_dir/'gt_preview.jpg'),__import__('numpy').concatenate(thumbs,axis=0))

def main():
    a=args_cli();root=Path(a.source_root).expanduser().resolve()
    if not root.is_dir():raise SystemExit(f'Source not found: {root}')
    split_dir=select_split(root,a.split)
    images=sorted((p for p in split_dir.rglob('*') if p.is_file() and p.suffix.lower() in EXT),key=lambda p:str(p))
    if not images:raise SystemExit(f'No RGB images in {split_dir}; inspect extracted MAV-VID layout.')
    groups=defaultdict(list);invalid=[]
    for p in images:
        v=parse_video_frame(p.stem)
        if v is None:invalid.append(str(p.relative_to(split_dir)));continue
        groups[v[0]].append((v[1],p))
    manifest={'source_root':str(root),'split_root':str(split_dir),'split':a.split,'images':len(images),
              'unrecognized_filenames':invalid[:20],'sequence_reports':[],'ready_count':0,
              'warning':'Gap-containing sequences require --reset-on-frame-gaps in run_etur_unified_gap.py. No GT is inferred for missing frames. Validation split is not untouched after tuning.'}
    print(f'[INFO] Source: {split_dir}; images={len(images)}; parsed videos={len(groups)}; unmatched={len(invalid)}',flush=True)
    out=Path(a.out_root).expanduser().resolve()
    if not a.inspect_only:out.mkdir(parents=True,exist_ok=True)
    for video in sorted(groups):
        frames=sorted(groups[video]);frame_ids=[z[0] for z in frames]
        problems=[];records=[];positive=negative=0
        if len(frame_ids)!=len(set(frame_ids)):problems.append('DUPLICATE_FRAME_NUMBERS')
        if len(frames)<a.min_frames:problems.append('TOO_FEW_FRAMES')
        gaps=[(left,right,right-left-1) for left,right in zip(frame_ids,frame_ids[1:]) if right>left+1]
        if gaps and not a.allow_frame_gaps:problems.append('NONCONTIGUOUS_FRAMES')
        for num,image in frames:
            label=resolve_label(image,split_dir)
            if label is None:problems.append(f'MISSING_LABEL:{image.name}');continue
            im=cv2.imread(str(image))
            if im is None:problems.append(f'UNREADABLE_IMAGE:{image.name}');continue
            h,w=im.shape[:2]
            try:boxes=parse_label(label,w,h)
            except Exception as exc:problems.append(str(exc));continue
            if len(boxes)>1:problems.append(f'MULTIPLE_DRONES:{image.name}:{len(boxes)}');continue
            exists=int(bool(boxes));positive+=exists;negative+=1-exists
            x,y,bw,bh=boxes[0] if boxes else ('','','','')
            records.append({'frame_idx':num,'image_path':f'frames/{image.name}','exists':exists,
                            'x':x,'y':y,'w':bw,'h':bh,'original_image':str(image)})
        rec={'sequence':f'mavvid_{video}','source_video_id':video,'frames_found':len(frames),
             'valid_frames':len(records),'positive_frames':positive,'negative_frames':negative,
             'frame_gap_count':len(gaps),'missing_frame_count':sum(x[2] for x in gaps),
             'largest_gap_missing_frames':max((x[2] for x in gaps),default=0),
             'contiguous_segments':len(gaps)+1,
             'frame_gaps_allowed':bool(a.allow_frame_gaps),
             'problems':problems[:15],'status':'READY' if not problems else 'SKIPPED'}
        if not a.inspect_only and not problems:
            seq=out/rec['sequence'];frames_dir=seq/'frames'
            if seq.exists():
                if not a.overwrite:
                    rec['status']='EXISTS_NOT_OVERWRITTEN'
                    manifest['ready_count']+=1
                    manifest['sequence_reports'].append(rec)
                    print(json.dumps(rec),flush=True);continue
                shutil.rmtree(seq)
            frames_dir.mkdir(parents=True)
            for row in records:
                dst=seq/row['image_path'];src=Path(row['original_image'])
                if a.storage=='symlink':dst.symlink_to(src.resolve())
                else:shutil.copy2(src,dst)
            with (seq/'gt.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['frame_idx','image_path','exists','x','y','w','h'])
                writer.writeheader();writer.writerows([{k:r[k] for k in writer.fieldnames} for r in records])
            make_preview(records,seq,a.preview_count)
            manifest['ready_count']+=1
        elif a.inspect_only and not problems:manifest['ready_count']+=1
        manifest['sequence_reports'].append(rec)
        print(json.dumps(rec),flush=True)
    if not a.inspect_only:
        (out/'mavvid_conversion_report.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f"READY={manifest['ready_count']}/{len(groups)}; inspect_only={a.inspect_only}")
    if not groups or manifest['ready_count']==0:raise SystemExit('No eligible sequences; inspect reported problems.')

if __name__=='__main__':main()
