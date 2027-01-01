#!/usr/bin/env python3
"""Independently verify that an exact-ROI experiment REALLY matched calls."""
import argparse
from pathlib import Path
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument('result_dir')
a=p.parse_args()
root=Path(a.result_dir)
d=pd.read_csv(root/'exact_roi_by_sequence.csv')
methods={'confidence_only','conservative_etur','full_uncertainty'}
violations=[]
for (fraction,seq),g in d.groupby(['fraction','sequence']):
    if set(g.method)!=methods:
        violations.append(f'{fraction} {seq}: methods {set(g.method)}')
    if g.roi_calls.nunique()!=1 or any(g.roi_calls!=g.quota):
        violations.append(f'{fraction} {seq}: ROI counts {g.roi_calls.tolist()} vs quotas {g.quota.tolist()}')
    if g.frames.nunique()!=1:
        violations.append(f'{fraction} {seq}: unequal frame counts')
if violations:
    print('\n'.join(violations))
    raise SystemExit('FAILED: actual ROI calls are NOT matched')
print('PASS: identical ROI call counts PER VIDEO and fraction across all three policies')
print('Source videos:',d.sequence.nunique())
print(pd.read_csv(root/'exact_roi_summary.csv')[['fraction','method','frames','f1','roi_calls','roi_call_ratio']].to_string(index=False))
print('\nPaired confidence intervals:')
ci=pd.read_csv(root/'exact_roi_bootstrap.csv')
print(ci[ci.method.eq('conservative_etur') & ci.reference.eq('full_uncertainty')].to_string(index=False))
