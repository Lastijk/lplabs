import numpy as np

def check(data, vector, claimed_objective, integer=True, big_m=None):
    jobs,servers=len(data['demand']),len(data['capacity'])
    vector=np.asarray(vector,dtype=float)
    if not (len(vector) == jobs * servers + servers and np.isfinite(vector).all()):
        raise ValueError("Неверный размер вектора или нечисловые значения")
    x=vector[:jobs*servers].reshape(jobs,servers);y=vector[jobs*servers:]
    demand=np.asarray(data['demand'],dtype=float);capacity=np.asarray(data['capacity'],dtype=float)
    loads=demand@x
    big_m=capacity if big_m is None else np.asarray(big_m,dtype=float)
    objective=float(np.sum(np.asarray(data['cost'])*x)+np.asarray(data['fixed_cost'])@y)
    violations=dict(lower=max(0.,float(-vector.min())),upper=max(0.,float(vector.max()-1)),
                    assignment=float(np.max(np.abs(x.sum(axis=1)-1))),
                    physical_capacity=max(0.,float(np.max(loads-capacity))),
                    activation=max(0.,float(np.max(loads-big_m*y))),
                    active_count=max(0.,float(y.sum()-data['max_active'])),
                    objective=abs(objective-claimed_objective))
    if integer:
        violations['integrality']=float(np.max(np.abs(vector-np.rint(vector))))
        violations['off_server_load']=max([float(loads[j]) for j in range(servers) if y[j]<.5]+[0.])
    passed=max(violations.values())<=1e-7
    if not passed:
        raise ValueError(violations)
    return dict(passed=passed,tolerance=1e-7,violations=violations,objective=objective,
                server_load=loads.tolist(),active=y.tolist(),
                selected=[f'S{j+1}' for j in range(servers) if y[j]>.5] if integer else [],
                fractional_assignments=int(np.sum(np.abs(x-np.rint(x))>1e-7)),
                fractional_activations=int(np.sum(np.abs(y-np.rint(y))>1e-7)))
