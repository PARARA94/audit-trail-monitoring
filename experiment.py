
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report

SEED=42
FEATURES=['event_count','failed_count','off_hour_ratio','new_device_ratio','unique_devices']
SCENARIOS={0:'Normal',1:'Repeated failures',2:'Unusual access time',3:'New device',4:'Combined deviations'}

def generate(seed=SEED, n_train=100, n_cal=20, n_test=30, days=14, anomaly_rate=.15):
    rng=np.random.default_rng(seed)
    records=[]
    uid=0
    for split, count in [('train',n_train),('calibration',n_cal),('test',n_test)]:
        for _ in range(count):
            uid+=1
            user=f'USR{uid:04d}'
            home=f'DEV{uid:04d}'
            app='Aplikasi-Simulasi-A' if uid%2 else 'Aplikasi-Simulasi-B'
            typical_hour=int(rng.integers(7,12))
            for day in range(days):
                scenario=0
                if split=='test' and rng.random()<anomaly_rate:
                    scenario=int(rng.integers(1,5))
                n=int(rng.integers(3,9))
                hours=np.clip(rng.normal(typical_hour,1.8,n).astype(int),0,23)
                devices=[home]*n
                failed=rng.random(n)<.06
                if scenario==1:
                    n=int(rng.integers(9,16))
                    hours=np.clip(rng.normal(typical_hour,.25,n).astype(int),0,23)
                    devices=[home]*n
                    failed=np.ones(n,dtype=bool)
                elif scenario==2:
                    hours=rng.choice([0,1,2,3],n)
                elif scenario==3:
                    devices=[f'NEW{uid:04d}_{day}']*n
                elif scenario==4:
                    n=int(rng.integers(9,16))
                    hours=rng.choice([0,1,2,3],n)
                    devices=[f'NEW{uid:04d}_{day}']*n
                    failed=rng.random(n)<.8
                for j in range(n):
                    ts=pd.Timestamp('2026-01-01')+pd.Timedelta(days=day,hours=int(hours[j]),minutes=int(rng.integers(60)),seconds=int(rng.integers(60)))
                    records.append(dict(user_id=user, timestamp=ts,device_id=devices[j],
                        registered_device=home, source_app=app, event_type='authentication',
                        auth_status='failed' if failed[j] else 'success',
                        factor_status='simulated_2fa_event',split=split,scenario=scenario))
    df=pd.DataFrame(records).sort_values(['user_id','timestamp']).reset_index(drop=True)
    df.insert(0,'event_id',[f'EVT{i:06d}' for i in range(1,len(df)+1)])
    return df

def features(events):
    d=events.copy()
    d['day']=pd.to_datetime(d.timestamp).dt.floor('D')
    d['failed']=(d.auth_status=='failed').astype(int)
    d['offhour']=((pd.to_datetime(d.timestamp).dt.hour<5)|(pd.to_datetime(d.timestamp).dt.hour>=23)).astype(int)
    d['newdevice']=(d.device_id!=d.registered_device).astype(int)
    keys=['user_id','day','split','scenario']
    f=d.groupby(keys).agg(event_count=('event_id','size'),failed_count=('failed','sum'),
        off_hour_ratio=('offhour','mean'),new_device_ratio=('newdevice','mean'),
        unique_devices=('device_id','nunique')).reset_index()
    f['label']=(f.scenario>0).astype(int)
    return f

def run(events):
    f=features(events)
    train=f[f.split=='train'];cal=f[f.split=='calibration'];test=f[f.split=='test'].copy()
    assert train.label.sum()==0 and cal.label.sum()==0
    assert not (set(train.user_id)&set(test.user_id))
    model=IsolationForest(n_estimators=200,max_samples='auto',random_state=SEED,n_jobs=-1)
    model.fit(train[FEATURES])
    # Higher score = more anomalous. Fixed threshold based only on normal calibration users.
    threshold=float(np.quantile(-model.score_samples(cal[FEATURES]),.95))
    test['anomaly_score']=-model.score_samples(test[FEATURES])
    test['predicted_anomaly']=(test.anomaly_score>threshold).astype(int)
    y=test.label;pred=test.predicted_anomaly
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    metrics={'seed':SEED,'train_windows':len(train),'calibration_windows':len(cal),'test_windows':len(test),
      'test_events':len(events[events.split=='test']),'threshold':threshold,
      'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),
      'f1':f1_score(y,pred,zero_division=0),'false_positive_rate':fp/(fp+tn),
      'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
    per=test.groupby('scenario').apply(lambda g: pd.Series({'windows':len(g),'detected':int(g.predicted_anomaly.sum()),
        'detection_rate':g.predicted_anomaly.mean()}),include_groups=False).reset_index()
    return f,test,metrics,per

if __name__=='__main__':
    out=Path(__file__).resolve().parent/'output';out.mkdir(exist_ok=True)
    events=generate()
    f,test,m,per=run(events)
    events.to_csv(out/'synthetic_audit_trail.csv',index=False)
    f.to_csv(out/'feature_windows.csv',index=False)
    test.to_csv(out/'test_predictions.csv',index=False)
    pd.DataFrame([m]).to_csv(out/'evaluation_metrics.csv',index=False)
    per.to_csv(out/'scenario_evaluation.csv',index=False)
    print(pd.Series(m).to_string())
    print(per.to_string(index=False))
