"""Falsification suite. Run from the project root with python -m evals.evaluate."""
from pathlib import Path
import csv
from itertools import product
import numpy as np
from scipy.special import xlogy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from study import best, count_value, gain, write

TAU, DELTA, REPS = .03, .05, 5000
SIZES = (32, 128, 512, 2048, 8192, 65536)
# a indexes the conditional probability .5+a*x*z. C1=max(0,.8*a-.16).
SIGNALS = (0., .18, .20, .2125, .235, .2375, .24, .25, .40)
OUT = Path(__file__).resolve().parent / 'results'


def max_stump(scores):
    """Batch form of study.best at depth one for four equally weighted cells."""
    def branch(i,j):
        return (scores[:,i]+scores[:,j]).max(1)
    return np.maximum(branch(0,1)+branch(2,3),branch(0,2)+branch(1,3))/4

def synthetic():
    rng=np.random.default_rng(6242026)
    x,z=np.array(list(product([-1,1],repeat=2))).T
    H=.5+.4*np.column_stack([0*x,x,-x,z,-z])
    out=[]
    for a in SIGNALS:
        eta=.5+a*x*z
        truth=max(0.,round(.8*a-.16,10))
        np.testing.assert_allclose(best(gain(eta,H)/4,H[:,[1,3]]>.5,1)[0], truth, atol=1e-12)
        for n in SIZES:
            p=rng.binomial(n,eta,size=(REPS,4))/n
            scores=(H-.5)*(2*p[:,:,None]-H-.5)
            v=max_stump(scores)
            atom=max_stump(scores+2*abs(H-.5)*np.sqrt(np.log(8/DELTA)/(2*n)))
            # Each fixed rule has independent label contributions of width <= .8.
            radius=.8/np.sqrt(8*n)
            limits={'point':v,'cell_box':atom,
                    'union':v+radius*np.sqrt(np.log(55/DELTA)),
                    'one_sided':v+radius*np.sqrt(np.log(1/DELTA)),
                    'risk_cap':np.full(REPS,.25)}
            for name,u in limits.items():
                u=np.minimum(u,.25)
                stop=u<=TAU
                out.append([a,truth,n,4*n,name,stop.mean(),(u+1e-12<truth).mean(),
                            (u-truth).mean(),np.mean(stop*(truth>TAU)),np.mean(u)])
    write(OUT/'stress.csv','a true_gain per_cell labels method stop_rate undercoverage mean_slack false_stop_rate mean_upper',out)
    fig,axes=plt.subplots(1,3,figsize=(11,3.9),sharey=True,layout='constrained')
    for ax,a in zip(axes,[.18,.2125,.24]):
        for name,color in zip(['point','cell_box','union','one_sided'],['#b74e2a','#627992','#8458ae','#00736a']):
            values=[r[5] for r in out if r[0]==a and r[4]==name]
            ax.plot(range(len(SIZES)),values,'o-',label=name.replace('_',' '),color=color)
        ax.set_xticks(range(len(SIZES)),['32','128','512','2k','8k','66k'])
        ax.set(xlabel='Labels per cell (rounded)',title=f'Gain {max(.8*a-.16,0):.3f}')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Fraction of audits that stop')
    axes[-1].axhline(.05,color='grey',ls=':')
    axes[-1].legend(frameon=False,fontsize=8)
    fig.suptitle('Stopping at 0.03 is wrong in the right panel only')
    fig.savefig(OUT/'stress.png',dpi=160)
    plt.close(fig)
    return out

def kl_upper(p,n):
    """Invert the bounded-mean lower-tail Chernoff inequality."""
    n = count_value(n, "n", 1)
    if not 0 <= p <= 1:
        raise ValueError("Expected a loss in [0, 1] and a positive sample size")
    l,h=p,1.
    for _ in range(60):
        q=(l+h)/2
        if q>=1:
            return 1.
        div=xlogy(p,p/q)+xlogy(1-p,(1-p)/(1-q))
        if n*div>np.log(1/DELTA):
            h=q
        else:
            l=q
    return h

def depth_two(path):
    """Join by task and split, never by file position."""
    selected = {}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if int(row["depth"]) != 2:
                continue
            key = row["task"], int(row["seed"])
            if key in selected:
                raise ValueError(f"Duplicate depth-two audit {key} in {path}")
            selected[key] = row
    return selected


def real_rows(directory):
    audits = depth_two(directory / "audits.csv")
    residuals = depth_two(directory / "residual.csv")
    expected = set(product(("WDBC", "Parity"), range(20)))
    if audits.keys() != expected or residuals.keys() != expected:
        raise ValueError("Expected matching WDBC and Parity audits for seeds 0 through 19")
    rows = []
    for key, row in residuals.items():
        n = int(audits[key]["n"])
        if n <= 0:
            raise ValueError(f"Invalid audit size for {key}")
        cap = float(row["separate_risk_cap"])
        mean = cap - np.sqrt(np.log(1 / DELTA) / (2 * n))
        value = float(row["empirical"])
        original = float(row["upper"])
        test_gain = float(row["test_gain"])
        if not (0 <= value <= original <= 1 and -1 <= test_gain <= 1):
            raise ValueError(f"Invalid residual gains or upper bound for {key}")
        fixed = min(1., value + np.sqrt(2 * np.log(1 / DELTA) / n))
        rows.append([*key, value, original, fixed, cap, kl_upper(mean, n), test_gain])
    return rows


def real():
    rows = real_rows(OUT.parent.parent / "results")
    write(OUT/'referee_real.csv','task seed point original fixed_depth risk_hoeffding risk_kl selected_test_gain',rows)
    for task in ['WDBC','Parity']:
        d=np.array([r[2:] for r in rows if r[0]==task])
        print(task,'means',d.mean(0).round(5),'stops',(d[:,:5]<=TAU).sum(0))

def counterexamples():
    # At a=.18, splitting permits the .4-amplitude interaction but
    # full replacement is worse. An exact line search uses step .45.
    x,z=np.array(list(product([-1,1],repeat=2))).T
    eta=.5+.18*x*z
    f=.5+0*x
    t=.5+.4*x*z
    rows=[]
    for alpha in [0,.25,.45,.5,.75,1]:
        g=f+alpha*(t-f)
        rows.append([alpha,np.mean((f-eta)**2-(g-eta)**2)])
    np.testing.assert_allclose([rows[2][1], rows[-1][1]], [.0324, -.016])
    write(OUT/'line_search.csv','step population_gain',rows)
    # A greedy learner that requires strict improvements cannot start on 3-way parity.
    X=np.array(list(product([-1,1],repeat=3)))
    p=.5+.4*X.prod(1)
    H=np.column_stack([np.full(len(X),.5),.5+.4*X,.5-.4*X])
    values=[best(gain(p,H)/len(X),X>0,k)[0] for k in range(3)]
    np.testing.assert_allclose(values,[0,0,.16],atol=1e-12)
    print('Parity gains',values)


def mixture():
    """Compare the wrong and right targets on fresh audits.
    Independent pilot picks a linearization point for the convex problem.
    """
    rng=np.random.default_rng(248)
    x,z=np.array(list(product([-1,1],repeat=2))).T
    H=.5+.4*np.column_stack([0*x,x,-x,z,-z])
    rows=[]
    for a in (0,.1,.17,.18,.20,.24,.40):
        eta=.5+a*x*z
        for n in SIZES:
            pilot=rng.binomial(n,eta,size=(REPS,4))/n
            p=rng.binomial(n,eta,size=(REPS,4))/n
            est=np.clip(((pilot-.5)*x*z).mean(1),-.4,.4)
            g=.5+est[:,None]*x*z
            rad=.8*np.sqrt(np.log(1/DELTA)/(8*n))
            # R(f)-R(g)+2 E[(Y-g)(t-g)] for every t.
            def bound(center):
                values=(H-.5)*(2*p[:,:,None]-H-.5)+(H-center[:,:,None])**2
                return np.minimum(.25,max_stump(values)+rad)
            pooled=max_stump((H-.5)*(2*((p+pilot)/2)[:,:,None]-H-.5)+(H-.5)**2)+rad/np.sqrt(2)
            wrong=max_stump((H-.5)*(2*p[:,:,None]-H-.5))+rad
            for name,u in [('replacement_only',wrong),('pooled_baseline',np.minimum(.25,pooled)),('baseline_tangent',bound(0*g+.5)),
                           ('pilot_tangent',bound(g))]:
                rows.append([a,n,8*n,name,a*a,u.mean(),(u<=TAU).mean(),
                             (u+1e-12<a*a).mean(),((u<=TAU)&(a*a>TAU)).mean()])
    write(OUT/'mixtures.csv','a per_cell_each_split total_labels method convex_truth mean_upper stop_rate undercoverage false_stop_rate',rows)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    counterexamples()
    real()
    synthetic()
    mixture()


if __name__ == "__main__":
    main()
