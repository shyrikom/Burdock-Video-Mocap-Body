"""Exact finite-difference sampling for per-frame constraints on short windows.

Each row depends on consecutive frames. Perturb columns with disjoint
support together and discard explicit zero entries before LSMR. Do not
change residuals, variable scales, bounds, trust region or tolerances.
"""
import numpy as np
from scipy.optimize import least_squares as _fit
from scipy.sparse import csr_matrix


def temporal_jacobian(fun, initial, pattern, bounds):
    # The maximum span in columns is a valid coloring period: no two
    # columns in one residual row can have the same index modulo span.
    layout = pattern.tocsr(copy=True)
    layout.sum_duplicates()
    layout.sort_indices()
    columns, offsets = layout.indices, layout.indptr
    first = offsets[:-1][np.diff(offsets)>0]
    last = offsets[1:][np.diff(offsets)>0]-1
    period = int((columns[last]-columns[first]).max(initial=0))+1
    if period>96:
        return None
    colors = columns % period
    rows = np.repeat(np.arange(layout.shape[0],dtype=np.int32),np.diff(offsets))
    group = np.argsort(colors, kind='stable')
    edges = np.cumsum(np.bincount(colors,minlength=period))
    selectors = [group[a:b] for a,b in zip([0,*edges[:-1]],edges)]
    lo,hi = np.broadcast_arrays(*bounds, initial)[:2]
    eps = np.sqrt(np.finfo(float).eps)

    def jac(x):
        base = fun(x)
        # Match ordinary two-point differences including the step sign
        # at zero and direction reversal at the box bounds.
        step = eps*np.where(x>=0.,1.,-1.)*np.maximum(1.,np.abs(x))
        invalid = (x+step<lo)|(x+step>hi)
        step[invalid] *= -1.
        step = np.clip(x+step,lo,hi)-x
        if np.any(step==0.):
            raise ValueError('Motion solver needs non-degenerate bounds.')
        values = np.empty(len(columns),dtype=float)
        trial = x.copy()
        for j,at in enumerate(selectors):
            if not len(at):
                continue
            block = slice(j,None,period)
            trial[block] += step[block]
            shift = fun(trial)-base
            values[at] = shift[rows[at]]
            trial[block] = x[block]
        values /= step[columns]
        mat = csr_matrix((values,columns.copy(),offsets.copy()),shape=layout.shape)
        mat.eliminate_zeros()
        return mat
    return jac


def fit_frames(fun, x0, *, jac_sparsity, bounds=(-np.inf,np.inf), max_nfev, ftol):
    kw = dict(max_nfev=max_nfev,ftol=ftol)
    jac = temporal_jacobian(fun,np.asarray(x0),jac_sparsity,bounds)
    if jac is None:
        return _fit(fun,x0,jac_sparsity=jac_sparsity,bounds=bounds,**kw)
    return _fit(fun,x0,jac=jac,bounds=bounds,**kw)
