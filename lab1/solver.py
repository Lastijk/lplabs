from pathlib import Path
import csv
import json
import platform
from time import perf_counter

import highspy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})

def save_json(path, value):
    def convert(obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.generic): return obj.item()
        raise TypeError(type(obj).__name__)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert, allow_nan=False), encoding='utf-8')

def save_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def load_data(path, generate, expected_seed, regenerate=False):
    if regenerate or not path.exists(): save_json(path, generate())
    data = json.loads(path.read_text(encoding='utf-8'))
    seed = data.get('seed', data.get('meta', {}).get('seed'))
    if seed != expected_seed:
        raise ValueError(f'В данных указан seed {seed}, ожидался {expected_seed}')
    return data

def solve(model, log_path, *, seed, integer=False, time_limit=30):
    cost, matrix = np.asarray(model['cost'], dtype=float), np.asarray(model['matrix'], dtype=float)
    nrows, ncols = matrix.shape
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = ncols, nrows
    lp.col_cost_ = cost
    lp.col_lower_ = np.asarray(model.get('lower', np.zeros(ncols)), dtype=float)
    lp.col_upper_ = np.asarray(model.get('upper', np.full(ncols, np.inf)), dtype=float)
    lp.row_lower_ = np.asarray(model['row_lower'], dtype=float)
    lp.row_upper_ = np.asarray(model['row_upper'], dtype=float)
    row_ids, col_ids = np.nonzero(matrix)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.r_[0, np.cumsum(np.bincount(row_ids, minlength=nrows))].astype(np.int32)
    lp.a_matrix_.index_ = col_ids.astype(np.int32)
    lp.a_matrix_.value_ = matrix[row_ids, col_ids]
    if integer: lp.integrality_ = [highspy.HighsVarType.kInteger]*ncols
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text('', encoding='utf-8')
    h = highspy.Highs()
    options = {'log_to_console': False, 'output_flag': True,
               'presolve': 'on', 'threads': 1, 'random_seed': seed,
               'time_limit': float(time_limit), 'primal_feasibility_tolerance': 1e-9,
               'dual_feasibility_tolerance': 1e-9, 'mip_feasibility_tolerance': 1e-9,
               'mip_rel_gap': 1e-8}
    if not integer: options['solver'] = 'simplex'
    if h.setOptionValue('log_file', str(log_path)) != highspy.HighsStatus.kOk:
        raise RuntimeError('HiGHS не открыл файл лога')
    for key, value in options.items():
        if h.setOptionValue(key, value) != highspy.HighsStatus.kOk:
            raise ValueError(f'HiGHS отклонил параметр {key}={value}')
    if h.passModel(lp) != highspy.HighsStatus.kOk:
        raise ValueError('HiGHS отклонил модель')
    start = perf_counter()
    if h.run() == highspy.HighsStatus.kError:
        raise RuntimeError('Ошибка при решении модели HiGHS')
    seconds = perf_counter()-start
    status = h.modelStatusToString(h.getModelStatus())
    info, solution = h.getInfo(), h.getSolution()
    feasible = bool(solution.value_valid) and info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
    result = dict(status=status, seconds=seconds, solver_seconds=h.getRunTime(),
                  objective=float(info.objective_function_value) if feasible else None,
                  x=list(solution.col_value) if feasible else None,
                  dual=list(solution.row_dual) if feasible and not integer else None,
                  reduced_cost=list(solution.col_dual) if feasible and not integer else None,
                  iterations=int(info.simplex_iteration_count),
                  branch_gap=float(info.mip_gap) if integer and feasible and np.isfinite(info.mip_gap) else None,
                  dual_bound=float(info.mip_dual_bound) if integer and feasible and np.isfinite(info.mip_dual_bound) else None,
                  nodes=int(info.mip_node_count) if integer else None,
                  variables=ncols, constraints=nrows,
                  options={**options, 'log_file': f'logs/{log_path.name}'})
    save_json(log_path.with_suffix('.json'), result)
    return result

def environment(path):
    import importlib.metadata
    packages = {name: importlib.metadata.version(name) for name in ['highspy','numpy','matplotlib','networkx']}
    save_json(path, dict(python=platform.python_version(), platform=platform.platform(),
                         highs=highspy.Highs().version(), packages=packages))

def num(value, digits=3):
    if value is None: return 'нет решения'
    if abs(float(value)) < .5*10**(-digits): value=0
    return f'{float(value):.{digits}f}'.rstrip('0').rstrip('.').replace('.', ',')
