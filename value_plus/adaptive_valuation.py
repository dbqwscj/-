"""Cross-domain shrinkage and robust joint slopes."""
import numpy as np


def huber_residual(y, x):
    design=np.column_stack([np.ones(len(x)),(x-x.mean())/x.std()])
    beta=np.linalg.lstsq(design,y,rcond=None)[0]
    for _ in range(8):
        err=y-design@beta
        scale=1.4826*np.median(np.abs(err-np.median(err)))
        if scale<=1e-9:
            break
        weights=np.sqrt(np.minimum(1,1.345*scale/np.maximum(np.abs(err),1e-12)))
        fitted=np.linalg.lstsq(design*weights[:,None],y*weights,rcond=None)[0]
        if np.linalg.norm(fitted-beta)<1e-6:
            beta=fitted
            break
        beta=fitted
    return y-design@beta


def shrink_domains(y, roe, categories, base, independent, min_domain, kappa):
    """Shrink first-stage residuals before common industry/size neutralization."""
    weights=np.zeros(len(y))
    count=np.zeros(len(y),dtype=int)
    robust=base.copy()
    for _,idx in categories.groupby(categories,sort=False).groups.items():
        i=np.asarray(idx,dtype=int)
        count[i]=len(i)
        if len(i)>=min_domain and roe[i].std()>1e-9:
            weights[i]=len(i)/(len(i)+kappa)
            robust[i]=huber_residual(y[i],roe[i])
    blend=base+weights*(independent-base)
    stable=base+weights*(robust-base)
    return blend,stable,weights,count
