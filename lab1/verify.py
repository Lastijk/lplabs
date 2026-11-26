import numpy as np

def check(data, patterns, x, claimed_objective):
    x=np.asarray(x,dtype=float)
    counts=np.asarray([p['counts'] for p in patterns],dtype=float)
    lengths=np.asarray([item['length_mm'] for item in data['orders']])
    demand=np.asarray([item['demand'] for item in data['orders']])
    stock=np.asarray([item['available'] for item in data['stock']])
    types=np.asarray([p['stock_index'] for p in patterns])
    tube_lengths=np.asarray([data['stock'][k]['length_mm'] for k in types])
    if not (counts.shape[1] == len(demand) and np.isfinite(x).all()):
        raise ValueError("Проверьте размер схем раскроя и значения плана")
    produced=counts.T@x
    used=np.bincount(types,weights=x,minlength=len(stock))
    kerf=data['kerf_mm']
    pattern_excess=counts@(lengths+kerf)-tube_lengths
    waste=tube_lengths-counts@lengths
    objective=float(waste@x)
    violations=dict(nonnegative=max(0.,float(-x.min())),
                    demand=float(np.max(np.abs(produced-demand))),
                    stock=max(0.,float(np.max(used-stock))),
                    cutting=max(0.,float(pattern_excess.max())),
                    objective=abs(objective-claimed_objective))
    passed=max(violations.values())<=1e-7
    if not passed:
        raise ValueError(violations)
    return dict(passed=passed,tolerance=1e-7,violations=violations,objective_mm=objective,
                produced=produced.tolist(),used=used.tolist(),zero_variables=int(np.sum(x<=1e-7)),
                variables=len(x),material_balance_mm=float(tube_lengths@x-lengths@produced-objective))

def infeasibility_certificate(data):
    required=sum((o['length_mm']+data['kerf_mm'])*o['demand'] for o in data['orders'])
    available=sum(s['length_mm']*s['available'] for s in data['stock'])
    return dict(required_mm=required,available_mm=available,deficit_mm=required-available,
                proven_infeasible=required>available+1e-7)
