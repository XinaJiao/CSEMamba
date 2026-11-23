"""Dataset settings, preprocessing and train-only input preparation."""
# config.py
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMON = dict(pred_len=1, d_model=16, d_ff=32, n_heads=8, max_epochs=200,
              patience=30, min_delta=1e-5, lambda_scale=.01,
              gradient_clip=.2, weight_decay=0., rul_consecutive=1,
              block_size=40, sigma=2., scales=(1, 2, 4),
              optimizer='adam', reduce_on_plateau_patience=1000,
              reduce_on_plateau_factor=.5)
DATASETS = {
    'NASA': dict(names=['B0005','B0006','B0007','B0018'], test_battery='B0005',
                 val_battery='B0018', train_batteries=['B0006','B0007'],
                 rated=2., sp=50, seq_len=32, e_layers=1, dropout=.10,
                 patch_len=4, batch_size=32, learning_rate=.001),
    'CALCE': dict(names=['CS2_35','CS2_36','CS2_37','CS2_38'], test_battery='CS2_35',
                  val_battery='CS2_38', train_batteries=['CS2_36','CS2_37'],
                  rated=1.1, sp=300, seq_len=64, e_layers=1, dropout=.08,
                  patch_len=8, batch_size=128, learning_rate=.001),
    'TJU': dict(names=['CY25_1','CY25_2','CY25_3'], test_battery='CY25_1',
                val_battery='CY25_3', train_batteries=['CY25_2'],
                rated=2.5, sp=200, seq_len=32, e_layers=2, dropout=.03,
                patch_len=8, batch_size=128, learning_rate=.0003),
}

def configuration(dataset, **overrides):
    cfg = dict(deepcopy(COMMON), **deepcopy(DATASETS[dataset]), dataset=dataset)
    cfg.update({k:v for k,v in overrides.items() if v is not None})
    for key in ('pred_len','seq_len','max_epochs','patience','batch_size'):
        if cfg[key]<1: raise ValueError(key+' must be >= 1')
    return cfg


# preprocessing/physical_features.py
import json
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.signal import find_peaks, savgol_filter
from sklearn.isotonic import IsotonicRegression

def clean_curve(t, v, current):
    """Remove physically impossible samples; never reorder a nonmonotonic trace."""
    t,v,current = [np.asarray(a,dtype=float) for a in (t,v,current)]
    if not (len(t)==len(v)==len(current)):
        raise ValueError('Curve sample lengths differ')
    valid = np.isfinite(t)&np.isfinite(v)&np.isfinite(current)&(v>=.5)&(v<=4.5)&(np.abs(current)<=10)
    removed=int((~valid).sum())
    t,v,current=t[valid],v[valid],current[valid]
    if len(t)<2 or np.any(np.diff(t)<=0):
        return None, dict(removed_samples=removed,valid=False,reason='insufficient_or_nonmonotonic_samples')
    return (t,v,current),dict(removed_samples=removed,valid=True,reason='')

def integrate_ah(t, current):
    """All intervals, including the final interval, in Ah."""
    t,current=np.asarray(t,float),np.asarray(current,float)
    if len(t)<2 or len(t)!=len(current) or not np.isfinite(t).all() or not np.isfinite(current).all() or np.any(np.diff(t)<=0):
        return np.nan
    return float((np.trapezoid(current,t) if hasattr(np, "trapezoid") else np.trapz(current,t))/3600)

def crossing_time(t, voltage, level, rising=True):
    """A measured threshold crossing; starting beyond the threshold is missing."""
    t,voltage=np.asarray(t,float),np.asarray(voltage,float)
    if len(t)<2 or (voltage[0]>level if rising else voltage[0]<level):
        return np.nan
    if voltage[0]==level:
        return float(t[0])
    mask=(voltage[:-1]<level)&(voltage[1:]>=level) if rising else (voltage[:-1]>level)&(voltage[1:]<=level)
    ids=np.flatnonzero(mask)
    if not len(ids):return np.nan
    i=int(ids[0]);fraction=(level-voltage[i])/(voltage[i+1]-voltage[i])
    return float(t[i]+fraction*(t[i+1]-t[i]))

IC_SETTINGS=dict(voltage_min=3.8,voltage_max=4.1,voltage_step=.005,
    smoothing_window=11,smoothing_order=3,max_voltage_gap=.03,max_voltage_reversal=.03,
    minimum_samples=8,relative_prominence=.02)


def ic_peak(cc):
    """CC cumulative Ah -> monotonic voltage grid -> maximum dQ/dV in 3.8-4.1V.

The search domain and smoothing are fixed across batteries/datasets. Incomplete
    coverage and large reversals/gaps remain missing. Boundary maxima are valid
    band maxima but explicitly flagged; they are not a resolved global IC peak.
"""
    missing=(np.nan,np.nan)
    quality=dict(valid=False,settings=IC_SETTINGS)
    if cc is None:return *missing,dict(quality,reason='missing_cc')
    t,v,current=[np.asarray(x,float) for x in cc]
    s=IC_SETTINGS
    if len(t)<s['minimum_samples'] or not all(np.isfinite(a).all() for a in (t,v,current)) or np.any(np.diff(t)<=0) or np.any(current<=0):
        return *missing,dict(quality,reason='invalid_cc_samples')
    if np.max(np.maximum.accumulate(v)-v)>s['max_voltage_reversal']:
        return *missing,dict(quality,reason='large_voltage_reversal')
    charge=cumulative_trapezoid(current,t,initial=0)/3600
    monotonic=IsotonicRegression(increasing=True).fit_transform(t,v)
    # Mean cumulative Q of an isotonic plateau; never differentiate raw dv noise.
    levels,inverse=np.unique(monotonic,return_inverse=True)
    q=np.bincount(inverse,weights=charge)/np.bincount(inverse)
    lo,hi=s['voltage_min'],s['voltage_max']
    if len(levels)<s['minimum_samples'] or levels[0]>lo or levels[-1]<hi:
        return *missing,dict(quality,reason='incomplete_voltage_coverage')
    span=(levels[:-1]<hi)&(levels[1:]>lo)
    if np.max(np.diff(levels)[span])>s['max_voltage_gap']:
        return *missing,dict(quality,reason='large_unobserved_voltage_gap')
    if ((v>=lo)&(v<=hi)).sum()<s['minimum_samples']:
        return *missing,dict(quality,reason='insufficient_observed_samples_in_domain')
    grid=np.linspace(lo,hi,int(round((hi-lo)/s['voltage_step']))+1)
    q_grid=np.interp(grid,levels,q)
    q_smooth=savgol_filter(q_grid,s['smoothing_window'],s['smoothing_order'],mode='interp')
    ic=np.gradient(q_smooth,grid,edge_order=2)
    prominence=max(float(np.max(ic)) * s['relative_prominence'],1e-8)
    peaks,_=find_peaks(ic,prominence=prominence)
    i=int(np.argmax(ic))
    if ic[i]<=0:return *missing,dict(quality,reason='nonpositive_ic')
    return float(ic[i]),float(grid[i]),dict(quality,valid=True,reason='',
        observed_samples=len(t),resolved_peaks=len(peaks),boundary_maximum=bool(i in (0,len(grid)-1)),
        definition='maximum smoothed dQ/dV inside observed 3.8-4.1V band, not full-curve global peak')

def _phase_values(phase):
    if phase is None or len(phase[0])<2:return np.nan,np.nan
    t,_,current=phase
    if np.any(np.diff(t)<=0) or np.median(current)<=0:return np.nan,np.nan
    return float(t[-1]-t[0]),integrate_ah(t,np.maximum(current,0))

def _interval(curve,low,high,rising):
    if curve is None:return np.nan
    t,v,_=curve
    first,second=crossing_time(t,v,low,rising),crossing_time(t,v,high,rising)
    return float(second-first) if np.isfinite(first) and np.isfinite(second) and second>first else np.nan

def active_discharge(curve):
    """Longest observed contiguous load-on interval; exclude post-discharge rest."""
    if curve is None:return None,dict(valid=False,reason='missing_discharge')
    t,v,current=curve
    active=current<-.1
    starts=np.flatnonzero(active&~np.r_[False,active[:-1]])
    ends=np.flatnonzero(active&~np.r_[active[1:],False])+1
    runs=[(int(a),int(b)) for a,b in zip(starts,ends) if b-a>=2]
    if not runs:return None,dict(valid=False,reason='no_observed_load_interval')
    a,b=max(runs,key=lambda p:t[p[1]-1]-t[p[0]])
    return (t[a:b],v[a:b],current[a:b]),dict(valid=True,load_runs=len(runs),
        selected_samples=b-a,reason='longest_load_interval' if len(runs)>1 else '')

def descriptors(cc,cv,discharge):
    tcc,qcc=_phase_values(cc);tcv,qcv=_phase_values(cv)
    total=tcc+tcv
    d,d_quality=active_discharge(discharge)
    peak,voltage,ic_quality=ic_peak(cc)
    row=dict(t_cc=tcc,t_cv=tcv,p=float(tcc/total) if np.isfinite(total) and total>0 else np.nan,
        t_Rise=_interval(cc,3.8,4.1,True),t_Drop=_interval(d,3.8,3.4,False),
        t_D_total=float(d[0][-1]-d[0][0]) if d is not None else np.nan,
        A_Charge=qcc+qcv,A_CC=qcc,A_CV=qcv,I_Peak=peak,V_Peak=voltage)
    return row,dict(ic=ic_quality,discharge=d_quality)

def nasa_phases(data):
    curve,quality=clean_curve(*[data[k][0] for k in ['Time','Voltage_measured','Current_measured']])
    if curve is None:return None,None,quality
    t,v,current=curve
    # Stable 1.5A CC start and first sustained near-4.2V current taper.
    def sustained(mask):
        return np.flatnonzero(np.convolve(mask.astype(int),np.ones(3,dtype=int),'valid')==3) if len(mask)>=3 else []
    starts=sustained(current>=1.4)
    taper=sustained((v>=4.15)&(current<1.425)&(current>=0))
    split=int(taper[0]) if len(taper) else None
    begin=int(starts[0]) if len(starts) else None
    # Shared boundary sample partitions adjacent intervals; no interval double-count.
    cc_end=split if split is not None else len(t)-1
    cc=(t[begin:cc_end+1],v[begin:cc_end+1],current[begin:cc_end+1]) if begin is not None and cc_end>begin else None
    cv=None
    if split is not None:
        cutoff=sustained(current[split:]<=.02)
        end=split+int(cutoff[0]) if len(cutoff) else len(t)-1
        if end>split:cv=(t[split:end+1],v[split:end+1],current[split:end+1])
        quality.update(cv_end_sample=end,cv_cutoff_observed=bool(len(cutoff)))
    quality.update(cc_start_sample=begin,cc_cv_boundary_sample=split,
        phase_definition='stable 1.5A CC, sustained taper near4.2V, CV through first sustained <=20mA; boundary sample shared')
    return cc,cv,quality

def _mat_curve(data):
    return clean_curve(*[data[k][0] for k in ['Time','Voltage_measured','Current_measured']])

def _excel_curve(frame):
    return clean_curve(*[frame[k].to_numpy() for k in ['Test_Time(s)','Voltage(V)','Current(A)']])


# preprocessing/raw.py
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

FEATURES11 = ['t_cc','t_cv','p','t_Rise','t_Drop','t_D_total',
              'A_Charge','A_CC','A_CV','I_Peak','V_Peak']
TJU_FEATURES = ['voltage mean','voltage std','voltage kurtosis','voltage skewness',
    'CC Q','CC charge time','voltage slope','voltage entropy','current mean',
    'current std','current kurtosis','current skewness','CV Q','CV charge time',
    'current slope','current entropy']

def extract_nasa(directory, names):
    result = {}
    for name in names:
        path = Path(directory)/f'{name}.mat'
        events = loadmat(path)[name][0,0]['cycle'][0]
        rows=[]; pending=None; number=0
        for event_id,event in enumerate(events):
            kind=event['type'][0]
            if kind=='charge': pending=event_id
            elif kind=='discharge':
                number+=1; data=event['data'][0,0]; cc=cv=d=None; quality={}
                try: capacity=float(data['Capacity'][0,0])
                except (ValueError,IndexError,KeyError,TypeError): capacity=np.nan
                try:
                    if pending is not None: cc,cv,quality['charge']=nasa_phases(events[pending]['data'][0,0])
                    d,quality['discharge']=_mat_curve(data)
                    features,q=descriptors(cc,cv,d);quality.update(q)
                except (ValueError,IndexError,KeyError,TypeError) as exc:
                    features=dict.fromkeys(FEATURES11,np.nan);quality['error']=str(exc)
                rows.append(dict(BatteryName=name,Cycle=number,Capacity=capacity,
                    capacity_valid=bool(np.isfinite(capacity) and capacity>0),
                    source_file=path.name,source_cycle=number,source_event=event_id,
                    source_charge_event=pending if pending is not None else -1,
                    feature_quality=json.dumps(quality),**features))
                pending=None
        result[name]=pd.DataFrame(rows)
        print(f'Extracted NASA {name}: {len(rows)}',flush=True)
    return result

def extract_calce(directory, names):
    result={}
    for name in names:
        files=[]
        for path in sorted((Path(directory)/name).glob('*.xlsx')):
            # Only keep one workbook in memory at a time during feature extraction.
            times=pd.read_excel(path,sheet_name=1,usecols=['Date_Time'])['Date_Time']
            start=pd.to_datetime(times,errors='coerce').min()
            if pd.isna(start):raise ValueError(f'No valid Date_Time in {path}')
            files.append((start,path.name,path))
        if not files: raise FileNotFoundError(f'No CALCE xlsx in {Path(directory)/name}')
        rows=[];number=0
        for _,_,path in sorted(files):
            raw=pd.read_excel(path,sheet_name=1)
            for local,block in raw.groupby('Cycle_Index',sort=True):
                discharge=block.loc[block.Step_Index==7]
                if len(discharge)<2:continue
                number+=1;cc=cv=d=None;quality={}
                try:
                    d,quality['discharge']=_excel_curve(discharge)
                    capacity=(-integrate_ah(d[0],d[2]) if d is not None and
                              quality['discharge']['removed_samples']==0 else np.nan)
                except (ValueError,IndexError,KeyError,TypeError): capacity=np.nan
                try:
                    cc,quality['cc']=_excel_curve(block.loc[block.Step_Index==2])
                    cv,quality['cv']=_excel_curve(block.loc[block.Step_Index==4])
                    features,q=descriptors(cc,cv,d);quality.update(q)
                except (ValueError,IndexError,KeyError,TypeError) as exc:
                    features=dict.fromkeys(FEATURES11,np.nan);quality['error']=str(exc)
                rows.append(dict(BatteryName=name,Cycle=number,Capacity=capacity,
                    capacity_valid=bool(np.isfinite(capacity) and capacity>0),source_file=path.name,
                    source_cycle=int(local),feature_quality=json.dumps(quality),**features))
            print(f'Extracted CALCE {name}/{path.name}',flush=True)
        result[name]=pd.DataFrame(rows)
    return result

def extract_tju(directory, names):
    result={}
    for name in names:
        index=int(name.rsplit('_',1)[1]);path=Path(directory)/f'CY25-05_1-#{index}.csv'
        raw=pd.read_csv(path)
        frame=raw[TJU_FEATURES].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
        frame['Capacity']=pd.to_numeric(raw['capacity'],errors='coerce')
        frame['Cycle']=np.arange(1,len(frame)+1);frame['BatteryName']=name
        frame['source_file']=path.name;frame['source_cycle']=frame.Cycle
        frame['capacity_valid']=np.isfinite(frame.Capacity)&(frame.Capacity>0)
        result[name]=frame
    return result


# preprocessing/process.py
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

POLICY=dict(block_size=40,sigma=2.,side='both',ddof=0,inclusive=True,
            max_consecutive_removed=None,capacity_smoothing=False,causal=False,
            first_and_partial_blocks='process',constant_blocks='retain',
            window_axis='retained record ordinal',evaluation_axis='original_cycle')

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def features(dataset): return TJU_FEATURES.copy() if dataset=='TJU' else FEATURES11.copy()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def sigma_mask(values):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError('Sigma filter requires finite positive capacity labels')
    keep=np.ones(len(values),bool)
    for start in range(0,len(values),40):
        block=values[start:start+40]; sd=block.std(ddof=0)
        if sd>0:keep[start:start+len(block)]=np.abs(block-block.mean())<=2*sd
    return keep

def process(dataset, data_dir=None, source=None, raw_root=None, from_raw=False, rebuild=False):
    dest=Path(data_dir) if data_dir else ROOT/'datasets'/dataset
    dest.mkdir(parents=True,exist_ok=True)
    source_copy=dest/f'{dataset}_Source.npy'
    cache=dest/f'{dataset}_Data.npy';manifest=cache.with_suffix('.json')
    if from_raw:
        if cache.exists() and not rebuild:raise FileExistsError('Use --rebuild with --from-raw to replace cache')
        base=Path(raw_root) if raw_root else ROOT/'raw_data'
        directory={'NASA':base/'NASA data','CALCE':base/'CALCE data',
                   'TJU':base/'TJU data/Dataset_3_NCM_NCA_battery'}[dataset]
        extractor={'NASA':extract_nasa,'CALCE':extract_calce,'TJU':extract_tju}[dataset]
        raw=extractor(directory,DATASETS[dataset]['names'])
        np.save(source_copy,raw,allow_pickle=True)
        provenance=dict(mode='raw extraction',path=str(directory.resolve()))
    else:
        selected=Path(source) if source else (source_copy if source_copy.exists() else source_copy)
        if not selected.exists():raise FileNotFoundError(f'{selected}; supply --source or --from-raw --raw-root')
        raw=np.load(selected,allow_pickle=True).item()
        provenance=dict(mode='unfiltered cache import',path=str(selected.resolve()),sha256=sha(selected))
        if selected.resolve()!=source_copy.resolve():
            if cache.exists() and not rebuild:
                previous=json.loads(manifest.read_text(encoding='utf-8'))
                if previous['source_sha256']!=sha(selected):raise ValueError('Source changed; use --rebuild')
            source_copy.write_bytes(selected.read_bytes())
    source_hash=sha(source_copy)
    if cache.exists() and not rebuild:
        meta=json.loads(manifest.read_text(encoding='utf-8'))
        if meta['policy']!=POLICY or meta['source_sha256']!=source_hash or meta['cache_sha256']!=sha(cache):
            raise ValueError('Cache, source or policy mismatch; use --rebuild')
        return cache
    filtered={};summaries={};all_flags=[]
    for name,frame in raw.items():
        # A prefiltered cache would silently apply sigma twice; reject it.
        if 'original_cycle' in frame or 'retained_cycle' in frame:
            raise ValueError('Expected unfiltered source cache, not already compressed data')
        missing=set(features(dataset)+['Cycle','Capacity'])-set(frame.columns)
        if missing:raise ValueError(f'{name}: missing {missing}')
        frame=frame.sort_values('Cycle',kind='stable').reset_index(drop=True).copy()
        if frame.Cycle.duplicated().any():raise ValueError('Source coordinate must be unique; do not deduplicate CALCE')
        valid=np.isfinite(frame.Capacity)&(frame.Capacity>0)
        if 'capacity_valid' in frame:valid&=frame.capacity_valid.astype(bool)
        valid_frame=frame.loc[valid].copy();keep=sigma_mask(valid_frame.Capacity)
        selected=valid_frame.loc[keep].reset_index(drop=True).copy()
        selected['original_cycle']=selected.Cycle.astype(int)
        selected['retained_cycle']=np.arange(1,len(selected)+1)
        selected['Cycle']=selected.retained_cycle
        selected.attrs=dict(features=features(dataset),policy=POLICY,
            duplicate_removal=False if dataset=='CALCE' else None)
        filtered[name]=selected
        flags=frame[['Cycle','Capacity']+[c for c in ['source_file','source_cycle'] if c in frame]].copy()
        flags['battery']=name;flags['valid_capacity']=np.asarray(valid)
        flags['keep']=False;flags.loc[valid_frame.index,'keep']=keep
        flags.to_csv(dest/f'{name}_filter_flags.csv',index=False);all_flags.append(flags)
        summaries[name]=dict(source_rows=len(frame),valid_before_filter=len(valid_frame),
            retained=len(selected),sigma_removed=int((~keep).sum()),
            removed_original_cycles=valid_frame.loc[~keep,'Cycle'].astype(int).tolist())
    np.save(cache,filtered,allow_pickle=True)
    pd.concat(all_flags,ignore_index=True).to_csv(dest/'filter_flags.csv',index=False)
    write_json(manifest,dict(dataset=dataset,policy=POLICY,source=str(source_copy.resolve()),
        source_sha256=source_hash,source_provenance=provenance,cache_sha256=sha(cache),
        features=features(dataset),duplicate_removal=False,batteries=summaries))
    print(f'{dataset}: saved {cache}',flush=True)
    return cache

# data.py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

def impute(frame, columns, medians):
    frame=frame.copy()
    for column in columns:
        values=pd.to_numeric(frame[column],errors='coerce').replace([np.inf,-np.inf],np.nan)
        age=frame.original_cycle-frame.original_cycle.where(values.notna()).ffill()
        frame[column]=values.fillna(values.ffill().where(age<=3)).fillna(medians[column])
    return frame

class BatteryWindows(Dataset):
    def __init__(self, frame, cfg, first=None):
        self.frame=frame;self.seq_len=cfg['seq_len'];self.pred_len=cfg['pred_len']
        self.values=torch.from_numpy(frame[features(cfg['dataset'])+['target']].to_numpy(dtype=np.float32))
        self.targets=torch.from_numpy(frame.target.to_numpy(dtype=np.float32))
        self.cycles=frame.original_cycle.to_numpy(dtype=np.int64)
        self.starts=np.arange(max(self.seq_len,first or 0),len(frame)-self.pred_len+1,dtype=np.int64)
        if not len(self.starts):raise ValueError('Not enough retained records for seq_len + pred_len')
    def __len__(self): return len(self.starts)
    def __getitem__(self,index):
        start=int(self.starts[index])
        return self.values[start-self.seq_len:start],self.targets[start:start+self.pred_len]

def prepare(cfg, data_dir=None, fitted=None):
    cache=process(cfg['dataset'],data_dir=data_dir)
    raw=np.load(cache,allow_pickle=True).item();cols=features(cfg['dataset'])
    train_names=cfg['train_batteries']
    if fitted is None:
        medians=pd.concat([raw[n][cols] for n in train_names],ignore_index=True).median().fillna(0.).to_dict()
    else: medians=fitted['medians']
    frames={n:impute(f,cols,medians) for n,f in raw.items()}
    if fitted is None:
        training=pd.concat([frames[n] for n in train_names],ignore_index=True)
        ex=StandardScaler().fit(training[cols].to_numpy())
        cap=StandardScaler().fit(training[['Capacity']].to_numpy()/cfg['rated'])
        fitted=dict(medians=medians,exo_mean=ex.mean_.tolist(),exo_scale=ex.scale_.tolist(),
                    capacity_center=float(cap.mean_[0]),capacity_scale=float(cap.scale_[0]),features=cols)
    if fitted['features']!=cols:raise ValueError('Checkpoint feature order differs from cache')
    for frame in frames.values():
        frame[cols]=(frame[cols].to_numpy()-np.asarray(fitted['exo_mean']))/np.asarray(fitted['exo_scale'])
        frame['target']=frame.Capacity/cfg['rated']
    train=[BatteryWindows(frames[n],cfg) for n in train_names]
    val=BatteryWindows(frames[cfg['val_battery']],cfg)
    full=frames[cfg['test_battery']]
    eligible=np.flatnonzero(full.original_cycle.to_numpy()>=cfg['sp'])
    if not len(eligible):raise ValueError('No test cycles at or after SP')
    first=int(eligible[0])
    if first<cfg['seq_len']:raise ValueError('Insufficient retained history before SP')
    test=BatteryWindows(full,cfg,first=first)
    from utils import eol
    truth=full.loc[full.original_cycle>=cfg['sp']]
    meta=dict(cache=str(cache.resolve()),cache_sha256=sha(cache),
        true_eol_cycle=eol(truth.Capacity,truth.original_cycle,.7*cfg['rated']),
        test_battery=cfg['test_battery'],train_batteries=train_names,val_battery=cfg['val_battery'],
        eol_consecutive=1,eol_truth_source='sigma-filtered capacity labels',
        cycle_basis=('file-concatenated record ordinal; duplicates retained' if cfg['dataset']=='CALCE'
                     else 'original observed cycle ordinal'),
        prediction='rolling direct multi-horizon with observed history',
        preprocessing='offline block40 bilateral 2sigma; no capacity smoothing',
        rows={n:len(f) for n,f in frames.items()})
    return train,val,test,fitted,meta

