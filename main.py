"""Train and evaluate CSEMamba on NASA, CALCE and TJU."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from data_utils import ROOT, configuration, prepare, write_json
from model import CSEMamba
from utils import benchmark, synchronize, metrics
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, ConcatDataset

def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)

def loader(dataset,cfg,train=False,seed=42):
    generator=torch.Generator().manual_seed(seed)
    if train and len(dataset)<cfg['batch_size']:
        raise ValueError('Fewer training windows than batch_size with historical drop_last=True')
    return DataLoader(dataset,batch_size=cfg['batch_size'],shuffle=train,drop_last=train,
        num_workers=0,generator=generator)

def state_cpu(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def objective(model,pred,target,cfg):
    loss=(pred-target).abs().mean()
    loss=loss+cfg['lambda_scale']*model.scale_penalty()
    return loss

def fit_stage(model,train,val,cfg,seed,device,max_batches=None):
    seed_everything(seed)
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
        lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',
        factor=cfg['reduce_on_plateau_factor'],patience=cfg['reduce_on_plateau_patience'],
        cooldown=cfg['reduce_on_plateau_patience'],min_lr=1e-5)
    train_loader=loader(train,cfg,train=True,seed=seed);val_loader=loader(val,cfg)
    best=float('inf');early_best=float('inf');stale=0;best_state=None;history=[];best_epoch=None
    synchronize(device);started=time.perf_counter()
    for epoch in range(cfg['max_epochs']):
        tick=time.perf_counter();model.train();train_loss=0.;ntrain=0
        for i,(x,y) in enumerate(train_loader):
            x=x.to(device);y=y.to(device);optimizer.zero_grad(set_to_none=True)
            loss=objective(model,model(x),y,cfg)
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
            optimizer.step();train_loss+=loss.item()*len(x);ntrain+=len(x)
            if max_batches is not None and i+1>=max_batches:break
        model.eval();val_loss=0.;nval=0
        with torch.inference_mode():
            for i,(x,y) in enumerate(val_loader):
                x=x.to(device);y=y.to(device)
                loss=objective(model,model(x),y,cfg)
                val_loss+=loss.item()*len(x);nval+=len(x)
                if max_batches is not None and i+1>=max_batches:break
        val_loss/=nval
        if not np.isfinite(val_loss):raise FloatingPointError('Non-finite validation loss')
        scheduler.step(val_loss)
        if val_loss<best:best=val_loss;best_state=state_cpu(model);best_epoch=epoch+1
        if val_loss<early_best-cfg['min_delta']:early_best=val_loss;stale=0
        else:stale+=1
        synchronize(device)
        record=dict(epoch=epoch+1,train_loss=train_loss/ntrain,val_loss=val_loss,
                    seconds=time.perf_counter()-tick,learning_rate=optimizer.param_groups[0]['lr'])
        history.append(record)
        print(f"  epoch {epoch+1}/{cfg['max_epochs']} train={record['train_loss']:.6f} "
              f"val={val_loss:.6f} time={record['seconds']:.2f}s",flush=True)
        if stale>=cfg['patience']:break
    synchronize(device);elapsed=time.perf_counter()-started
    model.load_state_dict(best_state)
    return dict(training_time_s=elapsed,best_val_loss=best,best_epoch=best_epoch,
                epochs=len(history),history=history)

def evaluate(model,test,cfg,meta,device):
    model.eval();actual=[];prediction=[];capacity=[];enhancement=[];forward_time=0.
    with torch.inference_mode():
        for x,y in loader(test,cfg):
            x=x.to(device);synchronize(device);start=time.perf_counter()
            pred,cap,exo=model(x,return_components=True)
            synchronize(device);forward_time+=time.perf_counter()-start
            actual.append(y.numpy());prediction.append(pred.cpu().numpy())
            capacity.append(cap.cpu().numpy());enhancement.append(exo.cpu().numpy())
    # Compute decomposition in float64 so exports have exact additive semantics.
    actual=np.concatenate(actual).astype(np.float64)*cfg['rated']
    prediction=np.concatenate(prediction).astype(np.float64)*cfg['rated']
    capacity=np.concatenate(capacity).astype(np.float64)*cfg['rated']
    enhancement=prediction-capacity
    starts=test.starts;horizons=np.arange(cfg['pred_len'])
    cycles=test.cycles[starts[:,None]+horizons]
    persistence=np.repeat(test.frame.Capacity.to_numpy()[starts-1,None],cfg['pred_len'],axis=1)
    arrays=dict(actual=actual,prediction=prediction,capacity_prediction=capacity,
        exogenous_enhancement=enhancement,persistence=persistence,cycle=cycles,
        retained_cycle=starts[:,None]+horizons+1,
        origin_cycle=test.cycles[starts-1],horizon=np.arange(1,cfg['pred_len']+1))
    per_horizon=[dict(horizon=h+1,**metrics(actual[:,h],prediction[:,h],cycles[:,h],
        cfg['rated'],cfg['sp'],meta['true_eol_cycle'])) for h in range(cfg['pred_len'])]
    main=dict(per_horizon[0]);main.pop('horizon')
    main.update(per_horizon=per_horizon,
        multi_horizon_mae=float(np.abs(actual-prediction).mean()),
        multi_horizon_rmse=float(np.sqrt(np.mean((actual-prediction)**2))),
        primary_metric_horizon=1,test_forward_total_s=forward_time)
    return arrays,main

def export(dest,model,test,cfg,seed,fitted,meta,fit,device,total_time=None):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    arrays,result=evaluate(model,test,cfg,meta,device)
    arrays.update(observed_cycle=test.cycles.copy(),
        observed_capacity=test.frame.Capacity.to_numpy(dtype=np.float64),
        eol_threshold_Ah=np.asarray(.7*cfg['rated']))
    example=test[0][0].unsqueeze(0).to(device)
    efficiency=benchmark(model,example)
    efficiency.update(inference_time_s=result['test_forward_total_s'],
        inference_batch_size=cfg['batch_size'],inference_windows=len(test),
        inference_batches=(len(test)+cfg['batch_size']-1)//cfg['batch_size'],
        inference_repeats=1,inference_warmup=0,
        inference_time_scope='entire test set; sum of synchronized batch forward times; excludes transfers, metrics and file export')
    efficiency.update(training_time_s=total_time if total_time is not None else fit['training_time_s'],
        stage_training_time_s=fit['training_time_s'],training_time_scope='fit including validation and best-state copies; excludes preprocessing, profiling and result export',
        hardware=torch.cuda.get_device_name(device) if torch.device(device).type=='cuda' else 'CPU',
        torch_version=str(torch.__version__))
    result.update(dataset=cfg['dataset'],model='CSEMamba',seed=seed,
        test_battery=cfg['test_battery'],pred_len=cfg['pred_len'],seq_len=cfg['seq_len'],
        best_epoch=fit['best_epoch'],epochs=fit['epochs'],best_val_loss=fit['best_val_loss'],
        smoke_test=cfg.get('smoke_test',False),**efficiency)
    np.savez_compressed(dest/'predictions.npz',**arrays)
    rows=[]
    for i,origin in enumerate(arrays['origin_cycle']):
        for h in range(cfg['pred_len']):
            rows.append(dict(origin_cycle=int(origin),horizon=h+1,
                cycle=int(arrays['cycle'][i,h]),retained_cycle=int(arrays['retained_cycle'][i,h]),
                actual_Ah=arrays['actual'][i,h],prediction_Ah=arrays['prediction'][i,h],
                capacity_prediction_Ah=arrays['capacity_prediction'][i,h],
                exogenous_enhancement_Ah=arrays['exogenous_enhancement'][i,h],
                persistence_Ah=arrays['persistence'][i,h]))
    pd.DataFrame(rows).to_csv(dest/'predictions.csv',index=False)
    pd.DataFrame(dict(cycle=test.cycles,retained_cycle=np.arange(1,len(test.frame)+1),
        capacity_Ah=test.frame.Capacity.to_numpy())).to_csv(dest/'observed_capacity.csv',index=False)
    pd.DataFrame(fit['history']).to_csv(dest/'training_history.csv',index=False)
    pd.DataFrame(result['per_horizon']).to_csv(dest/'metrics_per_horizon.csv',index=False)
    torch.save(dict(model_state=state_cpu(model),config=cfg,
        seed=seed,scalers=fitted,metadata=meta,exogenous_enabled=model.exogenous_enabled),dest/'checkpoint.pt')
    paper_efficiency={'Params/M':efficiency['params_m'],'FLOPs/M':efficiency['flops_m'],
        'Training time/s':efficiency['training_time_s'],'Inference time/s':efficiency['inference_time_s']}
    pd.DataFrame([paper_efficiency]).to_csv(dest/'efficiency.csv',index=False)
    write_json(dest/'metrics.json',result);write_json(dest/'efficiency.json',dict(efficiency,**paper_efficiency))
    write_json(dest/'protocol.json',dict(config=cfg,scalers=fitted,metadata=meta,
        initialization='fresh per-seed full-model initialization',
        evaluation='horizon1 primary; separate metrics per horizon; RE ratio',
        multi_step='direct H retained future records; observed-history rolling windows; not recursive',
        final_branch='capacity + additive exogenous enhancement',
        scale_loss='MAE in SOH + lambda_scale * mean squared scale usage deviation from uniform'))
    return result

def run_one(cfg,seed,dest,data_dir=None,device='cuda',max_batches=None):
    dest=Path(dest)
    if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}; choose a new --output')
    train,val,test,fitted,meta=prepare(cfg,data_dir)
    seed_everything(seed)
    model=CSEMamba(cfg,len(fitted['features']),fitted['capacity_center'],fitted['capacity_scale'])
    model.to(device);model.set_stage('capacity')
    dest.mkdir(parents=True)
    write_json(dest/'STATUS.json',dict(state='training_capacity',seed=seed))
    print(f"{cfg['dataset']} {cfg['test_battery']} seed{seed} capacity stage",flush=True)
    stage1=fit_stage(model,ConcatDataset(train),val,cfg,seed,device,max_batches)
    pd.DataFrame(stage1['history']).to_csv(dest/'capacity_training_history.csv',index=False)
    capacity_before={k:v for k,v in state_cpu(model).items() if k.startswith(
        ('en_embedding.','endo_attention.','encoder.','head.'))}
    model.set_stage('exogenous')
    write_json(dest/'STATUS.json',dict(state='training_exogenous',seed=seed))
    print('  exogenous enhancement stage (capacity frozen)',flush=True)
    stage2=fit_stage(model,ConcatDataset(train),val,cfg,seed,device,max_batches)
    now=state_cpu(model)
    if not all(torch.equal(now[k],v) for k,v in capacity_before.items()):
        raise AssertionError('Frozen capacity parameters changed')
    result=export(dest,model,test,cfg,seed,fitted,meta,stage2,device,
                  total_time=stage1['training_time_s']+stage2['training_time_s'])
    result.update(frozen_capacity_verified=True,capacity_training_time_s=stage1['training_time_s'],
                  enhancement_training_time_s=stage2['training_time_s'])
    write_json(dest/'metrics.json',result)
    write_json(dest/'STATUS.json',dict(state='complete',smoke_test=cfg.get('smoke_test',False)))
    print('  RESULT '+str({k:result[k] for k in ('mae','rmse','r2','ae','re')}),flush=True)
    return result

def load_checkpoint(path,device='cpu'):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    cfg=checkpoint['config'];fitted=checkpoint['scalers']
    model=CSEMamba(cfg,len(fitted['features']),fitted['capacity_center'],fitted['capacity_scale'])
    model.load_state_dict(checkpoint['model_state'])
    model.set_stage('exogenous' if checkpoint['exogenous_enabled'] else 'capacity')
    model.to(device).eval()
    return model,checkpoint

def summarize(root,rows):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    keys=['dataset','test_battery','seed','pred_len','mae','rmse','r2','ae','re',
          'params_m','flops_m','training_time_s','inference_time_s','smoke_test']
    pd.DataFrame([{k:r.get(k) for k in keys} for r in rows]).to_csv(root/'summary.csv',index=False)
    groups={}
    for row in rows:
        key=f"{row['dataset']}/{row['test_battery']}/pred{row['pred_len']}"
        groups.setdefault(key,[]).append(row)
    means=[]
    for group,items in groups.items():
        mean=dict(group=group,n_seeds=len(items),seeds=[r['seed'] for r in items])
        for metric in ('mae','rmse','r2','ae','re','params_m','flops_m','training_time_s','inference_time_s'):
            values=[r[metric] for r in items]
            mean[metric]=float(np.mean(values)) if all(v is not None for v in values) else None
            mean[metric+'_valid_count']=sum(v is not None for v in values)
        means.append(mean)
    write_json(root/'summary.json',dict(runs=rows,means=means))
    pd.DataFrame(means).to_csv(root/'mean_metrics.csv',index=False)


import argparse
import json


def main(dataset=None, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if dataset is None:
        parser.add_argument('--dataset', choices=['NASA', 'CALCE', 'TJU'], required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--pred-len', type=int, default=1)
    parser.add_argument('--d-model', type=int)
    parser.add_argument('--d-ff', type=int)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--smoke-test', action='store_true', help='Two epochs and at most two batches per stage')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args(argv)
    if args.seed < 0 or args.count < 1 or args.pred_len < 1:
        parser.error('seed >= 0, count >= 1 and pred-len >= 1 are required')
    dataset = dataset or args.dataset
    cfg = configuration(dataset, pred_len=args.pred_len, d_model=args.d_model, d_ff=args.d_ff,
                        max_epochs=2 if args.smoke_test else None)
    cfg['smoke_test'] = args.smoke_test
    output = args.output or ROOT/('output_smoke' if args.smoke_test else 'output')/dataset
    seeds = range(args.seed, args.seed + args.count)
    if args.plan_only:
        print(json.dumps(dict(config=cfg, seeds=list(seeds), output=str(output)), indent=2))
        return
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu')
    destinations = [output/cfg['test_battery']/f'pred{args.pred_len}'/f'seed{s}' for s in seeds]
    if any(path.exists() for path in destinations):
        parser.error('A run directory exists; choose a new --output')
    rows = []
    for seed, dest in zip(seeds, destinations):
        rows.append(run_one(cfg, seed, dest, args.data_dir, device,
                            max_batches=2 if args.smoke_test else None))
        summarize(output/'summaries'/f'pred{args.pred_len}_seed{args.seed}_count{args.count}', rows)
    return rows

import sys

def evaluate_checkpoint(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--sp',type=int);p.add_argument('--data-dir',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    args=p.parse_args(argv)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    model,ck=load_checkpoint(args.checkpoint,device)
    cfg=dict(ck['config'])
    if args.sp is not None:cfg['sp']=args.sp
    output=args.output or ROOT/'output_evaluation'/cfg['dataset']/cfg['test_battery']/f"pred{cfg['pred_len']}"/f"seed{ck['seed']}"
    if output.exists():p.error('Output exists; choose a new --output')
    _,_,test,fitted,meta=prepare(cfg,args.data_dir,fitted=ck['scalers'])
    meta.update(source_checkpoint=str(args.checkpoint.resolve()),evaluation_is_heldout=True,
                test_battery_used_in_training_or_selection=False)
    fit=dict(training_time_s=0.,history=[],best_epoch=None,epochs=0,best_val_loss=None)
    result=export(output,model,test,cfg,ck['seed'],fitted,meta,fit,device)
    result.update(evaluation_only=True,evaluation_is_heldout=True,source_checkpoint=str(args.checkpoint.resolve()))
    write_json(output/'metrics.json',result)
    print({k:result[k] for k in ('mae','rmse','r2','ae','re')})

if __name__ == "__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="evaluate":
        evaluate_checkpoint(sys.argv[2:])
    else:
        main()
