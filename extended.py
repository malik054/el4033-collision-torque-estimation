"""Expanded benchmark. All tuning uses development seeds; test seeds stay separate."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns
import platform
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from numpy.lib.stride_tricks import sliding_window_view
from dynamics import simulate, DT
from estimators import gmo, hybrid, train, filtered_external
from streaming import Stream

ROOT=Path(__file__).resolve().parent
GAIN=40
SCENARIOS={
 "nominal": {},
 "mass_minus15": {"mass_scale":.85},
 "mass_plus15": {"mass_scale":1.15},
 "noise3": {"noise_scale":3.},
 "weak": {"torque_range":(.2,.8)},
 "strong": {"torque_range":(3.,5.)},
 "short": {"duration_range":(.01,.025)},
 "half_sine": {"shape":"sine"},
 "joint1_only": {"joint_mode":"joint1"},
 "joint2_only": {"joint_mode":"joint2"},
 "combined_light": {"mass_scale":.85,"noise_scale":3.},
 "combined_heavy": {"mass_scale":1.15,"noise_scale":3.},
 "asymmetric_friction": {"mass_scale":1.1,"mass2_scale":.85,"damping_scale":1.5},
 "unseen_mass25": {"mass_scale":1.25},
}
PERSIST=(1,3,5,8,12)
                                                                                 
BLOCK_FPR=.05
MODEL_SEEDS=(11,22,33)

def generate(seed, opts, collision):
    return simulate(seed, collision=collision, **opts)

def score(x):
    return np.max(np.abs(x),axis=1)

def sustained(s,n):
    return np.r_[np.full(n-1,-np.inf), sliding_window_view(s,n).min(axis=1)]

def calibrate(scores,n,fpr=BLOCK_FPR):
    maxima=np.concatenate([sustained(s,n).reshape(-1,1000).max(axis=1) for s in scores])
    return float(np.quantile(maxima,1-fpr,method="higher"))

def alarm_stats(s,active,n,threshold):
    alarms=sustained(s,n)>threshold
    rising=alarms & ~np.r_[False,alarms[:-1]]
    edges=np.diff(active.astype(int),prepend=0,append=0)
    starts,ends=np.flatnonzero(edges==1),np.flatnonzero(edges==-1)
    delays=[]
                                                                            
    for a,b in zip(starts,ends):
        hits=np.flatnonzero(rising[a:b])
        if len(hits): delays.append(float(hits[0]*DT*1000))
    quiet=~active
    return {"detected":len(delays),"events":len(starts),"delay_ms":delays,
            "outside_alarm_pct":float(100*alarms[quiet].mean()),
            "outside_onsets":int((rising&quiet).sum()),
            "quiet_seconds":float(quiet.sum()*DT),
            "onsets":int(rising.sum()),
            "block_alarm_pct":float(100*alarms.reshape(-1,1000).any(axis=1).mean())}

def eval_one(est,run,clean_est,n,th):
    active=run[:,9].astype(bool)
    ref=filtered_external(run,GAIN)
    e=est[active]-ref[active]
    raw=est[active]-run[active,7:9]
    a=alarm_stats(score(est),active,n,th)
    c=alarm_stats(score(clean_est),np.zeros(len(clean_est),bool),n,th)
    return dict(rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.abs(e).mean()),
                raw_rmse=float(np.sqrt(np.mean(raw**2))),clean_rmse=float(np.sqrt(np.mean(clean_est**2))),
                clean_alarm_pct=c["outside_alarm_pct"],clean_onsets_per_min=c["onsets"]*60/(len(clean_est)*DT),
                clean_block_alarm_pct=c["block_alarm_pct"],**a)

def summary(rows):
    keys=("rmse","mae","raw_rmse","clean_rmse","clean_alarm_pct","clean_onsets_per_min","clean_block_alarm_pct","outside_alarm_pct")
    result={k:{"mean":float(np.mean([r[k] for r in rows])),"sd":float(np.std([r[k] for r in rows],ddof=1))} for k in keys}
    delays=[x for r in rows for x in r["delay_ms"]]
    result.update(detected=sum(r["detected"] for r in rows),events=sum(r["events"] for r in rows),
                  delay_ms=float(np.mean(delays)) if delays else None,
                  outside_onsets_per_min=float(sum(r["outside_onsets"] for r in rows)*60/sum(r["quiet_seconds"] for r in rows)))
    return result

def make_train(seed,i):
                                                                                         
    rng=np.random.default_rng(seed+50000)
    opts=dict(mass_scale=float(rng.uniform(.8,1.2)),noise_scale=float(rng.choice([1.,2.,4.])))
    if i%3==0:
        opts.update(mass2_scale=float(rng.uniform(.8,1.2)),damping_scale=float(rng.uniform(.7,1.4)))
    pulse=[{},{"torque_range":(.25,1.)},{"torque_range":(2.8,4.5)},{"duration_range":(.012,.035)},
           {"shape":"sine"},{"joint_mode":"joint1"},{"joint_mode":"joint2"}]
    opts.update(pulse[i%len(pulse)])
    return opts

def predict(run,model):
    if model is None: return gmo(run,GAIN)
    if isinstance(model,list): return np.mean([hybrid(run,GAIN,m) for m in model],axis=0)
    return hybrid(run,GAIN,model)

def timing(run,model,n,th):
    stream=Stream(GAIN,model)
    times=[]; vals=[]; count=0; late=0
    for row in run:
        start=perf_counter_ns()
        val=stream.step(row[1:7])
        count=count+1 if max(abs(val[0]),abs(val[1]))>th else 0
        alarm=count>=n
        elapsed=(perf_counter_ns()-start)/1000
        times.append(elapsed); vals.append(val)
    expected=predict(run,model)
    max_error=float(np.max(np.abs(np.array(vals)-expected)))
    if max_error>1e-9: raise RuntimeError(f"streaming mismatch {max_error}")
    return dict(median_us=float(np.median(times)),p95_us=float(np.percentile(times,95)),p99_us=float(np.percentile(times,99)),
                max_us=float(max(times)),over_1ms_pct=float(100*np.mean(np.array(times)>1000)),
                max_batch_stream_difference=max_error,samples=len(times))

def main(out,reuse=None):
    out.mkdir(parents=True,exist_ok=True)
    old=joblib.load(ROOT/"baseline/model_seed_11.joblib")
    train_cfg=[(6000+i,make_train(6000+i,i)) for i in range(56)]
    val_cfg=[(7000+i,make_train(7000+i,i)) for i in range(14)]
    training=[generate(s,o,c) for s,o in train_cfg for c in (False,True)] if reuse is None else []
    val=[generate(s,o,c) for s,o in val_cfg for c in (False,True)] if reuse is None else []
    models={"GMO":None,"GMO+MLP V2":old}
    histories={}
                                                                                  
    for seed in MODEL_SEEDS:
        if reuse is None:
            model,history,epoch=train(training,val,GAIN,seed)
        else:
            model=joblib.load(reuse/f"model_v3_seed_{seed}.joblib")
            with (reuse/f"training_seed_{seed}.csv").open() as f:
                history=[(int(r["epoch"]),float(r["train_mse"]),float(r["val_mse"])) for r in csv.DictReader(f)]
            epoch=min(history,key=lambda r:r[2])[0]
        models[f"V3 seed {seed}"]=model
        histories[str(seed)]=history
        joblib.dump(model,out/f"model_v3_seed_{seed}.joblib",compress=3)
        with (out/f"training_seed_{seed}.csv").open("w",newline="",encoding="utf8") as f:
            w=csv.writer(f);w.writerow(["epoch","train_mse","val_mse"]);w.writerows(history)
        print(f"V3 seed {seed}: checkpoint {epoch}",flush=True)
    models["V3 ensemble"]=[models[f"V3 seed {seed}"] for seed in MODEL_SEEDS]
    del training,val
                                                                                             
    cal=[generate(8000+i,{"mass_scale": (.93,1.,1.07)[i%3]},False) for i in range(30)]
    dev={name:[(generate(9000+i,opts,True),generate(9000+i,opts,False)) for i in range(4)] for name,opts in SCENARIOS.items()}
    settings={}; tuning={}; dev_accuracy={}; sweep_thresholds={}
    for label,model in models.items():
        cal_s=[score(predict(r,model)) for r in cal]
                                                                  
        records=[(predict(r,model),r,predict(c,model)) for pairs in dev.values() for r,c in pairs]
        dev_accuracy[label]=float(np.mean([np.sqrt(np.mean((x[r[:,9]>0]-filtered_external(r,GAIN)[r[:,9]>0])**2))+ .25*np.sqrt(np.mean(y*y)) for x,r,y in records]))
        trials=[]
        for n in PERSIST:
            th=calibrate(cal_s,n)
            rows=[eval_one(x,r,c,n,th) for x,r,c in records]
            recall=sum(r["detected"] for r in rows)/sum(r["events"] for r in rows)
                                                                                              
            cost=1-recall+.25*np.mean([r["clean_alarm_pct"]/100 for r in rows])
            trials.append(dict(persistence=n,threshold=th,dev_recall=float(recall),dev_cost=float(cost),
                               dev_clean_alarm_pct=float(np.mean([r["clean_alarm_pct"] for r in rows])),
                               calibration_block_pct=float(np.mean([alarm_stats(s,np.zeros(len(s),bool),n,th)["block_alarm_pct"] for s in cal_s]))))
        settings[label]=min(trials,key=lambda x:(x["dev_cost"],x["persistence"]))
        tuning[label]=trials
        sweep_thresholds[label]={target:calibrate(cal_s,settings[label]["persistence"],target) for target in (.01,.05,.10,.20)}
                                                                                         
    selected=min(("GMO+MLP V2","V3 seed 11","V3 ensemble"),key=dev_accuracy.get)
    print("Development selected:",selected,dev_accuracy,flush=True)
    del dev
    allrows=[]; summaries={}; sweep=[]
                                                                    
    for name,opts in SCENARIOS.items():
        for i in range(8):
            r=generate(11000+i,opts,True); c=generate(11000+i,opts,False)
            for label,model in models.items():
                est=predict(r,model); clean=predict(c,model)
                s=settings[label]
                row=eval_one(est,r,clean,s["persistence"],s["threshold"])
                allrows.append(dict(scenario=name,seed=11000+i,method=label,**row))
                if label in ("GMO",selected):
                    for target in (.01,.05,.10,.20):
                                                                               
                        th=sweep_thresholds[label][target]
                        a=alarm_stats(score(est),r[:,9].astype(bool),s["persistence"],th)
                        b=alarm_stats(score(clean),np.zeros(len(clean),bool),s["persistence"],th)
                        sweep.append(dict(scenario=name,seed=11000+i,method=label,target=target,threshold=th,detected=a["detected"],events=a["events"],clean_block_pct=b["block_alarm_pct"]))
        summaries[name]={label:summary([r for r in allrows if r["scenario"]==name and r["method"]==label]) for label in models}
        print("Tested",name,flush=True)
    test=generate(11000,SCENARIOS["combined_heavy"],True)
    timings={label:timing(test,models[label],settings[label]["persistence"],settings[label]["threshold"]) for label in ("GMO","GMO+MLP V2","V3 seed 11","V3 ensemble")}
    def save_csv(name,rows):
        with (out/name).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save_csv("per_rollout.csv",allrows);save_csv("threshold_sweep.csv",sweep)
    for seed,h in histories.items():
        save_csv(f"training_seed_{seed}.csv",[dict(epoch=a,train_mse=b,val_mse=c) for a,b,c in h])
    result=dict(gain=GAIN,selected=selected,development_accuracy=dev_accuracy,calibration_block_fpr_target=BLOCK_FPR,
                settings=settings,tuning=tuning,summary=summaries,timing=timings,environment=dict(platform=platform.platform(),python=platform.python_version()))
    (out/"metrics_extended.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    (out/"manifest_extended.json").write_text(json.dumps(dict(train=train_cfg,validation=val_cfg,calibration_seeds=list(range(8000,8030)),dev_seeds=list(range(9000,9004)),test_seeds=list(range(11000,11008)),scenarios=SCENARIOS,model_seeds=MODEL_SEEDS),indent=2),encoding="utf8")
    labels=["GMO","GMO+MLP V2","V3 seed 11","V3 ensemble"]
    fig,ax=plt.subplots(1,3,figsize=(13,7),layout="constrained")
    y=np.arange(len(SCENARIOS))
    for i,label in enumerate(labels):
        shift=(i-1.5)*.2
        ax[0].barh(y+shift,[summaries[c][label]["rmse"]["mean"] for c in SCENARIOS],.19,label=label)
        ax[1].barh(y+shift,[100*summaries[c][label]["detected"]/summaries[c][label]["events"] for c in SCENARIOS],.19)
        ax[2].barh(y+shift,[summaries[c][label]["clean_alarm_pct"]["mean"] for c in SCENARIOS],.19)
    for a in ax:
        a.set_yticks(y,list(SCENARIOS));a.invert_yaxis();a.grid(axis="x",alpha=.2)
    ax[0].set_xlabel("Filtered RMSE (N m)");ax[1].set_xlabel("Event detection (%)");ax[2].set_xlabel("Clean alarm occupancy (%)")
    ax[0].legend(fontsize=8);fig.savefig(out/"extended_comparison.png",dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for axis,subset,title in [(axs[0],"nominal","Nominal"),(axs[1],None,"All 14 conditions")]:
        for label in ("GMO",selected):
            xx=[]; yy=[]
            for target in (.01,.05,.10,.20):
                r=[x for x in sweep if x["method"]==label and x["target"]==target and (subset is None or x["scenario"]==subset)]
                xx.append(float(np.mean([x["clean_block_pct"] for x in r])))
                yy.append(100*sum(x["detected"] for x in r)/sum(x["events"] for x in r))
            axis.plot(xx,yy,"o-",label=label)
        axis.set(xlabel="Measured clean blocks with alarm (%)",ylabel="Event detection (%)",title=title)
        axis.grid(alpha=.25);axis.legend(fontsize=8)
    fig.savefig(out/"threshold_tradeoff.png",dpi=180);plt.close(fig)
    print("Extended benchmark complete:",out/"metrics_extended.json",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("outputs/extended"));p.add_argument("--reuse-models",type=Path,help="Reuse saved V3 checkpoints and training histories")
    args=p.parse_args()
    with threadpool_limits(limits=1):main(args.out,args.reuse_models)
