"""Deterministic point models and train-only direct risk heads for P12."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp

from batch3.model_features import CONTEXT
from batch5.pointfit import Spec, fit
from batch8b.portable import PortablePrefix


TECH = ("x_ace_rate_w10_delta", "x_non_ace_winner_rate_w10_delta",
        "x_unforced_error_rate_w10_delta", "x_net_approach_rate_w10_delta")


def windows_error(e, t):
    """Completed points [:t]. Short permits partial history. Disjoint long needs 40."""
    last = np.asarray([np.mean(e[max(0,i-10):i]) if i else 0. for i in t])
    early = np.asarray([np.mean(e[i-40:i-10]) if i>=40 else 0. for i in t])
    return last, early


def nonlinear(z):
    a,b,c,_,v = np.asarray(z).T
    return np.c_[b*abs(b), c*abs(b), v*abs(a)]


def point_features(g, model):
    z = g.z[g.position[:-1]]
    if model == "M0_nonlinear":
        return np.c_[z, nonlinear(z)]
    if model == "dual_point":
        e = g.y-expit(g.base[g.position[:-1]])
        return np.c_[z, *windows_error(e, np.arange(len(g.y)))]
    raise ValueError(model)


def ridge_fit(x, y, offset, penalty, *, scale=True):
    """Average Bernoulli cross-entropy and L2; scaler computed only on fit inputs."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    offset = np.broadcast_to(offset, y.shape).astype(float)
    if len(y) < 2 or len(np.unique(y)) != 2 or not np.isfinite(offset).all():
        raise ValueError("Binary fit has no identified two-class target or invalid offset.")
    rms = np.maximum(np.sqrt(np.mean(x*x, axis=0)), 1e-8) if scale else np.ones(x.shape[1])
    z = x/rms

    def cost(w):
        eta = offset+z@w
        return (float(np.mean(np.logaddexp(0,eta)-y*eta)+penalty*(w@w)/2),
                z.T@(expit(eta)-y)/len(y)+penalty*w)

    opt = minimize(cost, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 400, "gtol": 3e-8, "ftol": 1e-14})
    value, grad = cost(opt.x)
    maximum = float(np.max(abs(grad), initial=0.))
    return dict(coef=(opt.x/rms).tolist(), scaled_coef=opt.x.tolist(), rms=rms.tolist(),
                loss=value, gradient=maximum, calls=int(opt.nfev), status=str(opt.message),
                ok=bool(np.isfinite(value) and maximum < 2e-6))


class Prefix(PortablePrefix):
    def __init__(self, game, pars):
        if "custom_model" not in pars:
            super().__init__(game, pars)
            return
        self.game = game
        name = pars["custom_model"]
        w = np.asarray(pars["coef"])
        dual = name == "dual_point"
        self.spec = Spec(name, 0., 1, 3 if dual else -1)
        self.theta = np.zeros(8)
        self.theta[:5] = w[:5]
        self.offset = game.base+game.z@w[:5]
        self.m = np.zeros(len(game.y)+1)
        self.resid = game.y-expit(game.base[game.position[:-1]])
        if dual:
            self.theta[5:7] = w[5:7]
            self.m[:] = np.column_stack(windows_error(self.resid, np.arange(len(game.y)+1)))@w[5:7]
        else:
            self.offset += nonlinear(game.z)@w[5:]
        self.eta = self.offset[game.position[:-1]]+self.m[:-1]


FIX = dict(spec=dict(name="H1", phi=0., length=1, family=-1), theta=[0.]*5,
           zrms=[1.]*5, xrms=[1.]*2, ok=True)


def fit_point(games, frame, model, spec, penalty=0.002):
    if model == "H1":
        return FIX.copy()
    if model not in ("M0_nonlinear", "dual_point"):
        return fit(frame,spec)
    x = np.concatenate([point_features(g,model) for g in games])
    base = np.concatenate([g.base[g.position[:-1]] for g in games])
    y = np.concatenate([g.y for g in games])
    return ridge_fit(x,y,base,penalty) | {"custom_model":model,"average_ridge":penalty}


def point_frame(game):
    pos = game.position[:-1]
    import pandas as pd
    tab = pd.DataFrame(game.z[pos], columns=CONTEXT)
    tab["match_id"] = game.key
    tab["point_no"] = np.arange(1,len(pos)+1)
    tab["server"] = game.s+1
    tab["y"] = game.y
    tab["eta_base"] = game.base[pos]
    tab["x_streak"] = game.streak
    tab["x_break_signed_10"] = [np.mean(game.breaks[max(0,t-9):t+1]) for t in range(len(pos))]
    return tab


@dataclass
class Features:
    base: np.ndarray
    old: np.ndarray
    dual: np.ndarray
    tech: np.ndarray
    quadratic: np.ndarray


def features(game, q, tech):
    """Anchor-align P1 signed features and use pre-point legal score information."""
    t = q.prediction_origin.to_numpy(int)
    d = q.origin_direction.to_numpy()
    e = game.y-expit(game.base[game.position[:-1]])
    short,long = windows_error(e,t)
    last = np.column_stack([[np.mean(e[max(0,i-w):i]) for i in t] for w in (5,10,20)])*d[:,None]
    dual = np.c_[d*short,d*long,(t>=40).astype(float),d*(short-long)*(t>=40)]
    _,_,_,srv,_,_ = __import__("batch8b.portable",fromlist=["score_graph"]).score_graph(game.rule)
    loc = game.position[t]
    signed_score = game.z[loc]*d[:,None]
    history = d*(expit(game.ref[0])+expit(game.ref[1])-1.)
    mag = d*game.contrast[t-1]
    role_margin = (game.op1[t-1]-game.op2[t-1])*d
    aligned_role = (1-2*srv[loc])*d
    drift = np.array([game.contrast[i-1]-game.contrast[i-5] if i>=5 else np.nan for i in t])*d
    root = np.c_[np.ones(len(t)),signed_score,history,mag,np.minimum(game.op1[t-1],game.op2[t-1]),
                 role_margin,aligned_role,np.minimum(q.confirmed_run_count.to_numpy(),20),t/200]
    dynamic = np.c_[d*game.streak[t-1],last]
    tech_aligned = tech[t-1]*d[:,None]
    quadratic = np.c_[np.maximum(mag-.4,0), np.maximum(mag-.6,0), np.maximum(dual[:,0],0),
                      np.maximum(-dual[:,0],0), signed_score[:,2]*dual[:,0],
                      np.nan_to_num(drift), ~np.isfinite(drift)]
    return Features(root,dynamic,dual,tech_aligned,quadratic)


def transform_tech(x):
    valid = np.isfinite(x)
    return np.c_[np.where(valid,x,0.), ~valid]


def x_for(f,name):
    if name == "E1_intercept": return f.base[:,:1]
    if name == "E2_old_residual": return np.c_[f.base[:,:1],f.old[:,1:]]
    if name == "E3_double_scale": return np.c_[f.base[:,:1],f.dual[:,:3]]
    if name == "E4_base": return f.base
    if name == "E4_quadratic": return np.c_[f.base,f.old,f.dual,f.quadratic]
    if name == "E4_base_tech": return np.c_[f.base,transform_tech(f.tech)]
    if name == "E4_dynamic_tech": return np.c_[f.base,f.old,f.dual,transform_tech(f.tech)]
    return np.c_[f.base,f.old,f.dual]


def axis(p):
    q = p[:,:2].sum(1)
    r = np.divide(p[:,0],q,out=np.full(len(q),np.nan),where=q>0)
    return np.where(p[:,2]==0.,1.,np.minimum(q,1.)),r


def conditional_fit(f, status, law, name, penalty):
    q,r = axis(law)
    inside = np.isfinite(r)&(r>0)&(r<1)
    use = np.isin(status,["event","no_event"])&inside
    direct = name == "E4_standalone_conditional"
    return ridge_fit(x_for(f,name)[use],status[use]=="event",
                     0. if direct else logit(r[use]),penalty) | {"train_conditional":int(use.sum())}


def apply_conditional(f, law, name, pars):
    q,r = axis(law)
    inside = np.isfinite(r)&(r>0)&(r<1)
    direct = name == "E4_standalone_conditional"
    r[inside] = expit((0. if direct else logit(r[inside]))+x_for(f,name)[inside]@pars["coef"])
    r = np.nan_to_num(r)
    return np.c_[q*r,q*(1-r),law[:,2]]


def multinomial(f,status,penalty):
    x = x_for(f,"E4_regularized")
    use = np.isin(status,["event","no_event","unknown"])
    x = x[use]
    y = np.c_[status[use]=="event", status[use]=="no_event", status[use]=="unknown"].astype(float)
    rms = np.maximum(np.sqrt(np.mean(x*x,axis=0)),1e-8)
    z = x/rms

    def fun(flat):
        w = flat.reshape(z.shape[1],2)
        eta = np.c_[z@w,np.zeros(len(z))]
        lse = logsumexp(eta,axis=1)
        p = np.exp(eta-lse[:,None])
        val = (lse-np.sum(eta*y,1)).mean()+penalty*(flat@flat)/2
        grad = z.T@(p-y)[:,:2]/len(z)+penalty*w
        return val,grad.ravel()
    ans = minimize(fun,np.zeros(2*z.shape[1]),method="L-BFGS-B",jac=True,
                   options={"maxiter":500,"gtol":3e-8,"ftol":1e-14})
    val,grad = fun(ans.x)
    return dict(coef=(ans.x.reshape(z.shape[1],2)/rms[:,None]).tolist(),rms=rms.tolist(),
                calls=int(ans.nfev),loss=float(val),status=str(ans.message),
                gradient=float(np.max(abs(grad))),ok=bool(np.isfinite(val) and np.max(abs(grad))<2e-6))


def multi_predict(f,pars,support):
    x = x_for(f,"E4_regularized")
    eta = np.c_[x@pars["coef"],np.zeros(len(x))]
    if support is not None:
        eta = np.where(support,eta,-np.inf)
    return np.exp(eta-logsumexp(eta,axis=1)[:,None])


class RolePrefix:
    """Beta-binomial posterior mean using observed P1 wins by server.

    The optional known-score offset is fixed from the current training fold.
    A branch updates counts only for the role that actually served its point.
    """
    def __init__(self,game,kappa,score_fit=None):
        g=game
        self.game=g
        self.spec=Spec("role_beta",0.,1,4)
        self.theta=np.zeros(8)
        self.theta[5]=kappa
        self.offset=Prefix(g,score_fit).offset if score_fit is not None else g.base.copy()
        self.m=np.zeros(len(g.y)+1)
        self.resid=g.y-expit(g.base[g.position[:-1]])
        ns=np.zeros(2,int);ws=np.zeros(2,int)
        self.eta=np.empty(len(g.y))
        for t,(y,s,pos) in enumerate(zip(g.y,g.s,g.position[:-1],strict=True)):
            q=(kappa*expit(g.base[pos])+ws[s])/(kappa+ns[s])
            self.eta[t]=logit(q)+self.offset[pos]-g.base[pos]
            ns[s]+=1
            ws[s]+=y
