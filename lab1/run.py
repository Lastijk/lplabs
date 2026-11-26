from pathlib import Path
import sys
import itertools
from copy import deepcopy
import numpy as np
from solver import num, load_data, save_json, save_csv, solve, environment, plt
from verify import check, infeasibility_certificate

SEED = 10214
ROOT=Path(__file__).resolve().parent

def generate_data():
    rng=np.random.default_rng(SEED)
    lengths=[650,800,1050,1200,1450,1700]
    demands=rng.integers(18,30,size=6)
    needed=sum((length+5)*d for length,d in zip(lengths,demands))
    stock_lengths=[3000,3500,4000,4500,5000]
    weights=[.08,.12,.18,.28,.34]
    stock=[dict(id=f'T{k+1}',length_mm=length,available=int(np.ceil(needed*1.18*w/length)))
           for k,(length,w) in enumerate(zip(stock_lengths,weights))]
    return dict(seed=SEED,kerf_mm=5,stock=stock,
                orders=[dict(id=f'P{i+1}',length_mm=length,demand=int(d)) for i,(length,d) in enumerate(zip(lengths,demands))],
                generation='Длины и доли запасов заданы явно. Спрос: default_rng(seed).integers(18,30,6). Запас каждого типа: ceil(1.18*суммарная потребность с пропилом*доля/длина).')

def build_model(data):
    sizes=np.array([o['length_mm'] for o in data['orders']])
    patterns=[]
    for k,stock in enumerate(data['stock']):
        ranges=[range(stock['length_mm']//(length+data['kerf_mm'])+1) for length in sizes]
        for counts in itertools.product(*ranges):
            if sum(counts) and np.dot(sizes+data['kerf_mm'],counts)<=stock['length_mm']:
                patterns.append(dict(id=f'K{len(patterns)+1}',stock_index=k,counts=list(counts),
                                     waste_mm=int(stock['length_mm']-np.dot(sizes,counts))))
    counts=np.array([p['counts'] for p in patterns],dtype=float)
    stock_rows=np.array([[int(p['stock_index']==k) for p in patterns] for k in range(5)])
    demand=np.array([o['demand'] for o in data['orders']],dtype=float)
    model=dict(cost=np.array([p['waste_mm'] for p in patterns]),matrix=np.vstack([counts.T,stock_rows]),
               row_lower=np.r_[demand,[-np.inf]*5],row_upper=np.r_[demand,[s['available'] for s in data['stock']]])
    return model,patterns

def plots(data,patterns,result):
    x=np.asarray(result['x']);positive=np.flatnonzero(x>1e-7)
    fig,ax=plt.subplots(figsize=(10,1.6+.48*len(positive)))
    colors=plt.get_cmap('tab10')
    for row,j in enumerate(positive):
        p=patterns[j];left=0
        for i,count in enumerate(p['counts']):
            for _ in range(count):
                length=data['orders'][i]['length_mm']
                ax.barh(row,length,left=left,color=colors(i),height=.65)
                ax.text(left+length/2,row,f'P{i+1}',ha='center',va='center',fontsize=8)
                left+=length+data['kerf_mm']
        length=data['stock'][p['stock_index']]['length_mm']
        ax.barh(row,max(0,length-left),left=left,color='#dddddd',height=.65)
    ax.set_yticks(range(len(positive)),[f'{patterns[j]["id"]}, x={num(x[j])}' for j in positive])
    ax.set_xlabel('Длина заготовки, мм');ax.invert_yaxis();fig.tight_layout()
    fig.savefig(ROOT/'results/cutting_plan.png',dpi=180);plt.close(fig)


def main():
    data=load_data(ROOT/'data.json',generate_data, SEED, '--regenerate' in sys.argv)
    (ROOT/'results').mkdir(exist_ok=True)
    model,patterns=build_model(data)
    save_csv(ROOT/'results/patterns.csv',[dict(pattern=p['id'],stock=data['stock'][p['stock_index']]['id'],
              **{f'P{i+1}':v for i,v in enumerate(p['counts'])},waste_mm=p['waste_mm']) for p in patterns])
    cases={'base':deepcopy(data),'deficit':deepcopy(data),'stress':deepcopy(data)}
    results={'base':solve(model,ROOT/'logs/base.log', seed=SEED)}
    if results['base']['status'] != 'Optimal':
        raise ValueError("Базовый оптимум не найден")
    stock_prices = results['base']['dual'][len(data['orders']):]
    selected = int(np.argmin(stock_prices))
    cases['deficit']['stock'][selected]['available']*=.8
    for stock in cases['stress']['stock']: stock['available']*=.8
    for order in cases['stress']['orders']: order['demand']*=1.2
    checks={'base':check(data,patterns,results['base']['x'],results['base']['objective'])}
    for name in ['deficit','stress']:
        scenario_model,scenario_patterns=build_model(cases[name])
        results[name]=solve(scenario_model,ROOT/f'logs/{name}.log', seed=SEED)
        if results[name]['x'] is not None:
            checks[name]=check(cases[name],scenario_patterns,results[name]['x'],results[name]['objective'])
        else:
            checks[name]=infeasibility_certificate(cases[name])
            if not checks[name]['proven_infeasible']:
                raise ValueError("Нехватка ресурса не подтверждена")
    if not (results['deficit']['status'] == 'Optimal' and results['stress']['status'] == 'Infeasible'):
        raise ValueError("Неожиданный статус дефицитного или стрессового сценария")
    stock_id = data['stock'][selected]['id']
    shadow_price = stock_prices[selected]
    base_objective = results['base']['objective']
    deficit_delta = cases['deficit']['stock'][selected]['available'] - data['stock'][selected]['available']
    checks['deficit']['shadow_price_comparison'] = dict(
        stock=stock_id, stock_change=deficit_delta, shadow_price=shadow_price,
        predicted_change_mm=shadow_price * deficit_delta,
        actual_change_mm=results['deficit']['objective'] - base_objective,
    )

    probe_delta = 0.01
    probe_data = deepcopy(data)
    probe_data['stock'][selected]['available'] += probe_delta
    probe_model,_=build_model(probe_data)
    probe=solve(probe_model,ROOT/'logs/shadow_probe.log', seed=SEED)
    checks['shadow_probe']=check(probe_data,patterns,probe['x'],probe['objective'])
    checks['shadow_probe']['shadow_price_comparison'] = dict(
        stock=stock_id, stock_change=probe_delta, shadow_price=shadow_price,
        predicted_change_mm=shadow_price * probe_delta,
        actual_change_mm=probe['objective'] - base_objective,
    )
    save_csv(ROOT/'results/solution.csv',[dict(pattern=p['id'],stock=data['stock'][p['stock_index']]['id'],
             **{f'P{i+1}':v for i,v in enumerate(p['counts'])},applications=results['base']['x'][j],waste_mm=p['waste_mm']) for j,p in enumerate(patterns) if results['base']['x'][j]>1e-7])
    labels=[('base','Базовый','исходные данные'),('deficit','Дефицитный',f'запас {data["stock"][selected]["id"]} -20%'),('stress','Стрессовый','все запасы -20%, спрос +20%')]
    scenarios=[dict(id=key,name=label,change=change,status=results[key]['status'],objective=results[key]['objective'],seconds=results[key]['seconds']) for key,label,change in labels]
    save_csv(ROOT/'results/scenarios.csv',scenarios)
    save_json(ROOT/'results/checks.json',checks)
    save_json(ROOT/'results/scenario_inputs.json',cases)
    environment(ROOT/'results/environment.json')
    plots(data,patterns,results['base'])
    print('lab1',results['base']['objective'],results['deficit']['objective'],results['stress']['status'])

if __name__=='__main__': main()
