from pathlib import Path
import sys
from copy import deepcopy
from time import perf_counter
import numpy as np
from solver import load_data, save_json, save_csv, solve, environment, plt
from verify import check

SEED = 10214
ROOT=Path(__file__).resolve().parent

def generate_data(factor=1):
    seed=SEED+1000*(factor-1)
    rng=np.random.default_rng(seed)
    servers,jobs=8*factor,15*factor
    capacity=rng.integers(80,101,size=servers)
    fixed=rng.integers(8,16,size=servers)
    demand=rng.integers(6,16,size=jobs)
    cost=rng.integers(25,56,size=(jobs,servers)).astype(float)
    for i in range(jobs):
        cost[i,i%servers]=int(rng.integers(1,7))
        cost[i,(i+3)%servers]=int(rng.integers(11,18))
    return dict(seed=SEED,generation_seed=seed,capacity=capacity.tolist(),fixed_cost=fixed.tolist(),
                demand=demand.tolist(),cost=cost.tolist(),max_active=5*factor,
                generation='default_rng(generation_seed). Ёмкости integers(80,101), фиксированные затраты integers(8,16), нагрузки integers(6,16), тарифы integers(25,56). Для задачи i предпочтительный сервер i mod m имеет тариф integers(1,7), резервный (i+3) mod m тариф integers(11,18).')

def build_model(data,big_m=None):
    demand=np.array(data['demand'],dtype=float);capacity=np.array(data['capacity'],dtype=float)
    jobs,servers=len(demand),len(capacity)
    n=jobs*servers+servers
    matrix=np.zeros((jobs+2*servers+1,n))
    for i in range(jobs): matrix[i,i*servers:(i+1)*servers]=1
    for j in range(servers):
        ids=np.arange(j,jobs*servers,servers)
        matrix[jobs+j,ids]=demand
        matrix[jobs+servers+j,ids]=demand
        matrix[jobs+servers+j,jobs*servers+j]=-(capacity[j] if big_m is None else big_m[j])
    matrix[-1,jobs*servers:]=1
    return dict(cost=np.r_[np.array(data['cost']).ravel(),data['fixed_cost']],matrix=matrix,
                row_lower=np.r_[np.ones(jobs),np.full(2*servers+1,-np.inf)],
                row_upper=np.r_[np.ones(jobs),capacity,np.zeros(servers),data['max_active']],upper=np.ones(n))

def greedy(data):
    start=perf_counter()
    jobs,servers=len(data['demand']),len(data['capacity'])
    x=np.zeros((jobs,servers));y=np.zeros(servers);remaining=np.array(data['capacity'],dtype=float)
    for i in sorted(range(jobs),key=lambda i:(-data['demand'][i],i)):
        choices=[j for j in range(servers) if remaining[j]>=data['demand'][i] and (y[j]>.5 or y.sum()<data['max_active'])]
        if not choices:
            return dict(feasible=False,seconds=perf_counter()-start,x=None,objective=None)
        j=min(choices,key=lambda j:(data['cost'][i][j]+data['fixed_cost'][j]*(1-y[j]),j))
        x[i,j]=1;y[j]=1;remaining[j]-=data['demand'][i]
    objective=float(np.sum(np.array(data['cost'])*x)+np.array(data['fixed_cost'])@y)
    return dict(feasible=True,seconds=perf_counter()-start,x=np.r_[x.ravel(),y].tolist(),objective=objective)

def gap(milp,lp): return 100*(milp-lp)/abs(milp)

def plots(data,results,scaling):
    fig,axes=plt.subplots(1,2,figsize=(11,2.8))
    for scenario,color,offset in [('base','#326b8d',-.25),('deficit','#be9144',0),('stress','#ab5d59',.25)]:
        ns=len(data['capacity']);n=len(data['demand'])*ns
        y=np.array(results[scenario]['milp']['x'])[n:]
        axes[0].bar(np.arange(ns)+offset,y,width=.24,color=color,label={'base':'База','deficit':'Дефицит','stress':'Стресс'}[scenario])
    axes[0].set_xticks(np.arange(8),[f'S{j+1}' for j in range(8)]);axes[0].set_ylabel('Сервер включён',fontsize=12);axes[0].legend(fontsize=11)
    axes[1].plot([s['binary_variables'] for s in scaling],[s['seconds'] for s in scaling],'o-',color='#326b8d',label='Время, с')
    axes[1].set_xlabel('Число бинарных переменных',fontsize=12);axes[1].set_ylabel('Время MILP, с',fontsize=12)
    for ax in axes: ax.tick_params(labelsize=12)
    fig.tight_layout();fig.savefig(ROOT/'results/selected_and_time.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,2.5))
    ax.plot([s['binary_variables'] for s in scaling],[s['integrality_gap_percent'] for s in scaling],'o-',label='MILP против LP, %')
    ax.plot([s['binary_variables'] for s in scaling],[s['branch_gap_percent'] for s in scaling],'s--',label='Зазор ветвления, %')
    ax.set_xlabel('Число бинарных переменных');ax.set_ylabel('Зазор, %');ax.legend();fig.tight_layout()
    fig.savefig(ROOT/'results/gaps.png',dpi=180);plt.close(fig)


def main():
    data=load_data(ROOT/'data.json',generate_data, SEED, '--regenerate' in sys.argv)
    (ROOT/'results').mkdir(exist_ok=True)
    cases={'base':deepcopy(data),'deficit':deepcopy(data),'stress':deepcopy(data)}
    cases['deficit']['max_active']=4
    cases['stress']['max_active']=3
    cases['stress']['demand']=[int(np.ceil(d*1.2)) for d in data['demand']]
    results={};checks={};heuristics={}
    for name,case in cases.items():
        model=build_model(case)
        lp=solve(model,ROOT/f'logs/{name}_lp.log', seed=SEED)
        milp=solve(model,ROOT/f'logs/{name}_milp.log',integer=True, seed=SEED)
        if not (lp['status'] == milp['status'] == 'Optimal'):
            raise ValueError((name, lp['status'], milp['status']))
        results[name]=dict(lp=lp,milp=milp)
        checks[name+'_lp']=check(case,lp['x'],lp['objective'],integer=False)
        checks[name+'_milp']=check(case,milp['x'],milp['objective'])
        heuristic=greedy(case)
        if not heuristic['feasible']:
            raise ValueError("Жадный план нарушает ограничения")
        checks[name+'_greedy']=check(case,heuristic['x'],heuristic['objective'])
        heuristics[name]=heuristic
    large_m=[1e6]*len(data['capacity'])
    model=build_model(data,large_m)
    large=dict(lp=solve(model,ROOT/'logs/large_m_lp.log', seed=SEED),milp=solve(model,ROOT/'logs/large_m_milp.log',integer=True,time_limit=15, seed=SEED))
    checks['large_m_lp']=check(data,large['lp']['x'],large['lp']['objective'],integer=False,big_m=large_m)
    checks['large_m_milp']=check(data,large['milp']['x'],large['milp']['objective'],big_m=large_m)
    if not (large['lp']['objective'] <= results['base']['lp']['objective'] + 1e-07):
        raise ValueError("Увеличение M повысило нижнюю оценку LP")
    scaling=[];scale_inputs={}
    for factor in [1,2,4]:
        case=data if factor==1 else generate_data(factor)
        scale_inputs[str(factor)]=case
        model=build_model(case)
        lp=results['base']['lp'] if factor==1 else solve(model,ROOT/f'logs/scale_{factor}_lp.log', seed=SEED)
        mip=results['base']['milp'] if factor==1 else solve(model,ROOT/f'logs/scale_{factor}_milp.log',integer=True,time_limit=10, seed=SEED)
        if not (lp['status'] == 'Optimal' and mip['x'] is not None):
            raise ValueError("Не найдено решение для проверки масштабирования")
        checks[f'scale_{factor}_lp']=check(case,lp['x'],lp['objective'],integer=False)
        checks[f'scale_{factor}_milp']=check(case,mip['x'],mip['objective'])
        scaling.append(dict(factor=factor,servers=len(case['capacity']),jobs=len(case['demand']),
                            binary_variables=len(mip['x']),status=mip['status'],seconds=mip['seconds'],
                            lp_objective=lp['objective'],milp_objective=mip['objective'],
                            integrality_gap_percent=gap(mip['objective'],lp['objective']),
                            branch_gap_percent=100*mip['branch_gap'],nodes=mip['nodes']))
    labels=[('base','Базовый','K = 5, исходные нагрузки'),('deficit','Дефицитный','K = 4, исходные нагрузки'),('stress','Стрессовый','K = 3, нагрузки +20%')]
    scenarios=[dict(id=key,name=label,conditions=condition,status=results[key]['milp']['status'],
                    objective=results[key]['milp']['objective'],lp_objective=results[key]['lp']['objective'],
                    integrality_gap_percent=gap(results[key]['milp']['objective'],results[key]['lp']['objective']),
                    branch_gap=results[key]['milp']['branch_gap'],seconds=results[key]['milp']['seconds'],
                    selected=', '.join(checks[key+'_milp']['selected'])) for key,label,condition in labels]
    solution=[];servers=[];lp_rows=[]
    for name,case in cases.items():
        ns,nt=len(case['capacity']),len(case['demand'])
        mip_x=np.array(results[name]['milp']['x'][:ns*nt]).reshape(nt,ns)
        for i in range(nt):
            j=int(np.argmax(mip_x[i]))
            solution.append(dict(scenario=name,task=f'J{i+1}',server=f'S{j+1}',demand=case['demand'][i],assignment=mip_x[i,j],cost=case['cost'][i][j]))
        for j in range(ns):
            servers.append(dict(scenario=name,server=f'S{j+1}',active=checks[name+'_milp']['active'][j],load=checks[name+'_milp']['server_load'][j],capacity=case['capacity'][j],fixed_cost=case['fixed_cost'][j]))
        for k,value in enumerate(results[name]['lp']['x']):
            var=f'x_{k//ns+1}_{k%ns+1}' if k<ns*nt else f'y_{k-ns*nt+1}'
            lp_rows.append(dict(scenario=name,variable=var,value=value))
    save_csv(ROOT/'results/solution.csv',solution)
    save_csv(ROOT/'results/servers.csv',servers)
    save_csv(ROOT/'results/lp_solution.csv',lp_rows)
    save_csv(ROOT/'results/scenarios.csv',scenarios)
    save_csv(ROOT/'results/scaling.csv',scaling)
    save_csv(ROOT/'results/heuristic.csv',[dict(scenario=k,objective=v['objective'],seconds=v['seconds'],
             objective_gap_percent=100*(v['objective']-results[k]['milp']['objective'])/results[k]['milp']['objective']) for k,v in heuristics.items()])
    save_json(ROOT/'results/checks.json',checks)
    save_json(ROOT/'results/scenario_inputs.json',cases)
    save_json(ROOT/'results/scaling_inputs.json',scale_inputs)
    save_json(ROOT/'results/heuristic_plans.json',heuristics)
    save_json(ROOT/'results/large_m_comparison.json',large)
    environment(ROOT/'results/environment.json')
    plots(data,results,scaling)
    print('lab3',[(key,value['milp']['objective'],checks[key+'_milp']['selected']) for key,value in results.items()])

if __name__=='__main__': main()
