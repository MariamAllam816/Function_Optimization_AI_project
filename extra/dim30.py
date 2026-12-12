import sys, time, json
sys.path.insert(0,'.')
from experiments import run_experiments, summarise
from functions import BENCHMARKS
t=time.time()
names=list(BENCHMARKS.keys())
res=run_experiments(names,30,20,100,100000,{}, {}, verbose=False)
rows=summarise(res,30)
json.dump(rows,open('extra/dim30.json','w'),indent=1,default=lambda o: o.tolist() if hasattr(o,'tolist') else str(o))
print(round(time.time()-t),'s'); print(rows[0].keys())
for r in rows: print(r['function'],r['algorithm'],f"{r['mean']:.3g}",f"{r['std']:.3g}",f"{r['success_rate']:.2f}",f"{r['mean_time_s']:.2f}",f"{r['p_value_GA_vs_MA']:.2g}")
