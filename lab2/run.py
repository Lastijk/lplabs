from pathlib import Path
import sys
from copy import deepcopy
from time import perf_counter
import numpy as np
import networkx as nx
from solver import num, load_data, save_json, save_csv, solve, environment, plt
from verify import check, shortage_certificate

SEED = 10214
ROOT=Path(__file__).resolve().parent

def generate_data():
    rng=np.random.default_rng(SEED)
    cost=np.array([[1,0,12,15,0,8],[4,6,0,9,7,10],[0,8,5,0,11,6],[7,9,8,12,5,0]],dtype=float)
    allowed=cost>0
    cost[allowed]+=np.round(rng.uniform(0,.1,size=int(allowed.sum())),3)
    cap=np.where(allowed,30,0)
    cap[0,0]=12;cap[0,5]=18;cap[1,1]=22;cap[2,2]=17;cap[3,4]=24
    return dict(seed=SEED,supply=[30,35,25,30],demand=[18,22,20,16,24,20],
                cost=cost.tolist(),allowed=allowed.tolist(),capacity=cap.tolist(),
                generation='Запасы, спросы, запреты и ёмкости заданы явно. К разрешённым тарифам прибавлено round(default_rng(seed).uniform(0,0.1),3), в порядке строк. Итого 18 разрешённых дуг.')

def build_model(data):
    matrix=[]
    for i in range(4):
        row=np.zeros((4,6));row[i,:]=1;matrix.append(row.ravel())
    for j in range(6):
        row=np.zeros((4,6));row[:,j]=1;matrix.append(row.ravel())
    rhs=data['supply']+data['demand']
    return dict(cost=np.array(data['cost']).ravel(),matrix=np.array(matrix),row_lower=rhs,row_upper=rhs,
                upper=np.where(data['allowed'],data['capacity'],0).ravel())

def greedy(data):
    start=perf_counter()
    supply=np.array(data['supply'],dtype=float);demand=np.array(data['demand'],dtype=float)
    x=np.zeros((4,6))
    arcs=sorted((data['cost'][i][j],i,j) for i in range(4) for j in range(6) if data['allowed'][i][j])
    for cost,i,j in arcs:
        amount=min(supply[i],demand[j],data['capacity'][i][j])
        x[i,j]=amount;supply[i]-=amount;demand[j]-=amount
    feasible=bool(np.max(np.abs(supply))<=1e-7 and np.max(np.abs(demand))<=1e-7)
    return dict(x=x.ravel().tolist(),objective=float(np.sum(x*np.array(data['cost']))),
                feasible=feasible,seconds=perf_counter()-start,unserved=float(demand.sum()))

def draw_network(data,x):
    x=np.array(x).reshape(4,6)
    fig,axes=plt.subplots(2,2,figsize=(12,10))
    for i,ax in enumerate(axes.flat):
        graph=nx.DiGraph();source=f'Д{i+1}';graph.add_node(source)
        pos={source:(0,2.5)}
        for j in range(6):
            node=f'Р{j+1}';graph.add_node(node);pos[node]=(1,5-j)
            if data['allowed'][i][j]: graph.add_edge(source,node)
        nx.draw_networkx_nodes(graph,pos,nodelist=[source],node_color='#b8d4e4',node_size=1000,ax=ax)
        nx.draw_networkx_nodes(graph,pos,nodelist=[f'Р{j+1}' for j in range(6)],node_color='#edf0f2',node_size=850,ax=ax)
        nx.draw_networkx_labels(graph,pos,font_size=14,ax=ax)
        for j in range(6):
            node=f'Р{j+1}'
            if not data['allowed'][i][j]:
                ax.plot([0,1],[2.5,5-j],ls=':',color='#dddddd',lw=.8)
                ax.text(.6,2.5+.6*(2.5-j),'запрет',fontsize=12,color='#888888',bbox=dict(fc='white',ec='none',pad=1))
                continue
            color='#2d6686' if x[i,j]>1e-7 else '#c3c8cc'
            nx.draw_networkx_edges(graph,pos,edgelist=[(source,node)],edge_color=color,
                                   width=2 if x[i,j]>1e-7 else .7,arrowsize=14,node_size=900,ax=ax)
            label=f'{num(x[i,j])} / {data["capacity"][i][j]}\nc={num(data["cost"][i][j])}'
            ax.text(.58,2.5+.58*(2.5-j),label,fontsize=12,ha='center',va='center',
                    color='#1e3d50',bbox=dict(fc='white',ec='none',pad=1))
        ax.set_title(f'{source}, запас {data["supply"][i]} ед.')
        ax.set_xlim(-.2,1.18);ax.set_ylim(-.45,5.45);ax.axis('off')
    fig.suptitle('На дуге: поток / ёмкость, ед. Тариф c, руб./ед.',fontsize=12)
    fig.tight_layout();fig.savefig(ROOT/'results/network.png',dpi=180);plt.close(fig)


def main():
    data=load_data(ROOT/'data.json',generate_data, SEED, '--regenerate' in sys.argv)
    (ROOT/'results').mkdir(exist_ok=True)
    model=build_model(data)
    results={'base':solve(model,ROOT/'logs/base.log', seed=SEED)}
    if results['base']['status'] != 'Optimal':
        raise ValueError("Базовый оптимум не найден")
    x=np.array(results['base']['x']).reshape(4,6)
    allowed=np.array(data['allowed'])
    selected=tuple(map(int,np.unravel_index(np.argmax(np.where(allowed,x,-1)),x.shape)))
    cases={'base':deepcopy(data),'capacity':deepcopy(data),'failure':deepcopy(data),'demand':deepcopy(data)}
    i,j=selected
    cases['capacity']['capacity'][i][j]*=.8
    cases['failure']['capacity'][i][j]=0
    cases['demand']['demand']=[v*1.2 for v in data['demand']]
    checks={'base':check(data,results['base']['x'],results['base']['objective'])}
    for name in ['capacity','failure','demand']:
        results[name]=solve(build_model(cases[name]),ROOT/f'logs/{name}.log', seed=SEED)
        if results[name]['x'] is not None:
            checks[name]=check(cases[name],results[name]['x'],results[name]['objective'])
        else:
            checks[name]=shortage_certificate(cases[name])
            if not checks[name]['proven_infeasible']:
                raise ValueError("Нехватка ресурса не подтверждена")
    if not (results['capacity']['status'] == 'Optimal' and results['failure']['status'] == 'Optimal'):
        raise ValueError("Оптимум после изменения маршрута не найден")
    if not (results['demand']['status'] == 'Infeasible'):
        raise ValueError("Рост спроса должен превышать суммарный запас")
    heuristic=greedy(data)
    if not heuristic['feasible']:
        raise ValueError("Жадный план нарушает ограничения")
    checks['greedy']=check(data,heuristic['x'],heuristic['objective'])
    prices=np.array(results['base']['reduced_cost']).reshape(4,6)
    saturated=allowed & (np.abs(x-np.array(data['capacity']))<=1e-7)
    probe_arc=tuple(map(int,np.unravel_index(np.argmin(np.where(saturated,prices,np.inf)),x.shape)))
    pi,pj=probe_arc
    probe_delta = 0.01
    probe_data = deepcopy(data)
    probe_data['capacity'][pi][pj] += probe_delta
    probe_result=solve(build_model(probe_data),ROOT/'logs/shadow_probe.log', seed=SEED)
    checks['shadow_probe']=check(probe_data,probe_result['x'],probe_result['objective'])
    base_objective = results['base']['objective']
    shadow_price = float(prices[pi, pj])
    checks['shadow_probe']['shadow_price_comparison'] = dict(
        donor=f'Д{pi+1}', recipient=f'Р{pj+1}', capacity_change=probe_delta,
        shadow_price=shadow_price, predicted_cost_change=shadow_price * probe_delta,
        actual_cost_change=probe_result['objective'] - base_objective,
    )
    greedy_gap = heuristic['objective'] - base_objective
    heuristic['objective_gap'] = greedy_gap
    heuristic['objective_gap_percent'] = 100 * greedy_gap / base_objective
    def arcs(plan):
        flow = np.asarray(plan).reshape(4, 6)
        return [dict(donor=f'Д{i+1}', recipient=f'Р{j+1}', allowed=data['allowed'][i][j],
                     cost=data['cost'][i][j], capacity=data['capacity'][i][j], flow=flow[i, j])
                for i in range(4) for j in range(6)]

    optimal_arcs = arcs(results['base']['x'])
    for row, price in zip(optimal_arcs, np.where(saturated, prices, 0).flat):
        row['shadow_upper'] = price
    save_csv(ROOT/'results/solution.csv', optimal_arcs)
    save_csv(ROOT/'results/greedy.csv', arcs(heuristic['x']))
    names=[('base','Базовый','исходные данные'),('capacity','Дефицитный',f'ёмкость Д{i+1} → Р{j+1} -20%'),
           ('failure','Стрессовый',f'отказ Д{i+1} → Р{j+1}'),('demand','Рост спроса','все потребности +20%')]
    scenarios=[dict(id=key,name=label,change=change,status=results[key]['status'],objective=results[key]['objective'],seconds=results[key]['seconds']) for key,label,change in names]
    save_csv(ROOT/'results/scenarios.csv',scenarios)
    save_json(ROOT/'results/checks.json',checks)
    save_json(ROOT/'results/scenario_inputs.json',cases)
    save_json(ROOT/'results/greedy_summary.json',heuristic)
    environment(ROOT/'results/environment.json')
    draw_network(data,results['base']['x'])
    print('lab2',results['base']['objective'],'greedy',heuristic['objective'])

if __name__=='__main__': main()
