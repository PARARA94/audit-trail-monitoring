from pathlib import Path
import experiment as e
import pandas as pd
import numpy as np

out=Path(__file__).parent/'output'
rows=[]; scenarios=[]
for seed in range(42,52):
    e.SEED=seed
    events=e.generate(seed=seed)
    features,test,metrics,per=e.run(events)
    rows.append(metrics)
    per['seed']=seed
    scenarios.append(per)
    print(seed, 'P/R/F1/FPR:', *(round(metrics[k],4) for k in ['precision','recall','f1','false_positive_rate']))
metrics=pd.DataFrame(rows)
per=pd.concat(scenarios,ignore_index=True)
cols=['precision','recall','f1','false_positive_rate']
summary=metrics[cols].agg(['mean','std','min','max']).T
summary.index.name='metric'
metrics.to_csv(out/'repeated_metrics_10_seeds.csv',index=False)
per.to_csv(out/'repeated_scenarios_10_seeds.csv',index=False)
summary.to_csv(out/'repeated_metrics_summary.csv')
print('\nSUMMARY\n',summary.to_string())
print('\nSCENARIOS\n',per.groupby('scenario').detection_rate.agg(['mean','std','min','max']).to_string())
print('\nFILES',[(p.name,p.stat().st_size) for p in out.glob('repeated*')])
