"""Bounded long-only ICIR allocation using only realized weekly labels."""
import warnings

import numpy as np
from scipy.optimize import minimize


def weights_from_history(history,t,columns,window,prior,eta,gamma):
    known=[item for item in history if item[0]<t][-window:]
    if len(known)<window:
        return np.full(len(columns),1/len(columns)),False
    estimates=np.asarray([ic[columns] for _,ic,_ in known])
    if not np.isfinite(estimates).all():
        return prior.copy(),True
    mu=np.clip(estimates.mean(axis=0)/(estimates.std(axis=0,ddof=1)+1e-8),-1,1)
    corr=.85*np.mean([matrix[np.ix_(columns,columns)] for _,_,matrix in known],axis=0)+.15*np.eye(len(columns))
    def objective(w):
        return -w@mu+eta*(w@corr@w)+gamma*np.sum((w-prior)**2)
    def gradient(w):
        return -mu+2*eta*(corr@w)+2*gamma*(w-prior)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Values in x were outside bounds during a minimize step",
                                category=RuntimeWarning,module=r"scipy\.optimize\._slsqp_py")
        solution=minimize(objective,prior,jac=gradient,bounds=[(.05,.50)]*len(columns),
                          constraints={"type":"eq","fun":lambda w:w.sum()-1,
                                       "jac":lambda w:np.ones(len(w))},
                          method="SLSQP",options={"ftol":1e-9,"maxiter":80})
    w=solution.x
    if not solution.success or abs(w.sum()-1)>1e-7 or np.any(w<.05-1e-7) or np.any(w>.5+1e-7):
        return prior.copy(),True
    return w,False
