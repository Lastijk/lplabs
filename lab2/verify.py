import numpy as np

def check(data, x, claimed_objective):
    x=np.asarray(x,dtype=float).reshape(4,6)
    supply=np.asarray(data['supply'],dtype=float)
    demand=np.asarray(data['demand'],dtype=float)
    capacity=np.asarray(data['capacity'],dtype=float)
    allowed=np.asarray(data['allowed'],dtype=bool)
    cost=np.asarray(data['cost'],dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Поток содержит недопустимые числовые значения")
    rows=x.sum(axis=1);columns=x.sum(axis=0)
    objective=float(np.sum(cost*x))
    violations=dict(nonnegative=max(0.,float(-x.min())),
                    donor_balance=float(np.max(np.abs(rows-supply))),
                    recipient_balance=float(np.max(np.abs(columns-demand))),
                    capacity=max(0.,float(np.max(x-capacity))),
                    forbidden=float(np.max(np.abs(x[~allowed]))),
                    objective=abs(objective-claimed_objective))
    passed=max(violations.values())<=1e-7
    if not passed:
        raise ValueError(violations)
    return dict(passed=passed,tolerance=1e-7,violations=violations,objective=objective,
                donor_outflow=rows.tolist(),recipient_inflow=columns.tolist(),
                arc_slack=(capacity-x).tolist())

def shortage_certificate(data):
    return dict(total_supply=float(sum(data['supply'])),total_demand=float(sum(data['demand'])),
                deficit=float(sum(data['demand'])-sum(data['supply'])),
                proven_infeasible=sum(data['demand'])>sum(data['supply'])+1e-7)
