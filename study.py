"""Run from the project root. No network calls."""
import csv
from itertools import product
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def write(file, header, rows):
    with open(file,'w',newline='') as stream:
        out=csv.writer(stream,lineterminator='\n')
        out.writerow(header.split())
        out.writerows(rows)

def count_value(value, name, minimum=0):
    """Accept Python and NumPy integer scalars, excluding booleans and durations."""
    if isinstance(value, np.generic):
        if value.dtype.kind not in "iu":
            raise ValueError(f"{name} must be an integer >= {minimum}")
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def tree_counts(leaves, tests, depth):
    """Count syntactic trees, including redundant choices. This is an upper bound."""
    leaves = count_value(leaves, "leaves", 1)
    tests = count_value(tests, "tests")
    depth = count_value(depth, "depth")
    counts = [leaves]
    for _ in range(depth):
        counts.append(leaves + tests * counts[-1] ** 2)
    return counts


def joint_interval(value, n, max_count, delta=0.05):
    """Simultaneous two-sided bound over the largest nested tree class."""
    n = count_value(n, "n", 1)
    max_count = count_value(max_count, "max_count", 1)
    if not 0 < delta < 1 or not 0 <= value <= 1:
        raise ValueError("Expected 0 < delta < 1 and empirical gain in [0, 1]")
    radius = np.sqrt(2 * np.log(2 * max_count / delta) / n)
    return max(0, value - radius), min(1, value + radius)


def best(scores, tests, depth):
    """Maximize sum of row contributions. Return score and a reusable tree."""
    depth = count_value(depth, "depth")
    scores = np.asarray(scores)
    tests = np.asarray(tests)
    if (scores.ndim != 2 or not all(scores.shape)
            or scores.dtype.kind not in "iuf" or not np.isfinite(scores).all()):
        raise ValueError("scores must be a nonempty finite matrix")
    if tests.ndim != 2 or len(tests) != len(scores) or tests.dtype != np.bool_:
        raise ValueError("tests must be a Boolean matrix with one row per example")

    def visit(ids,k):
        values=scores[ids].sum(axis=0)
        h=int(values.argmax())
        winner=(values[h],h)
        if k:
            for j,mask in enumerate(tests.T):
                left,right=ids[~mask[ids]],ids[mask[ids]]
                if len(left) and len(right):
                    a,l=visit(left,k-1)
                    b,r=visit(right,k-1)
                    if a+b>winner[0]:
                        winner=(a+b,(j,l,r))
        return winner
    return visit(np.arange(len(scores)),depth)

def predict(tree,H,tests):
    if isinstance(tree,int):
        return H[:,tree]
    j,l,r=tree
    return np.where(tests[:,j],predict(r,H,tests),predict(l,H,tests))

def gain(p,H):
    f=H[:,[0]]
    return (H-f)*(2*p[:,None]-H-f)

def synthetic():
    x,z=np.array(list(product([-1,1],repeat=2))).T
    H=np.stack([0*x+.5,.5+.4*x,.5-.4*x,.5+.4*z,.5-.4*z],axis=1)
    tests=np.stack([x>0,z>0],axis=1)
    rng=np.random.default_rng(9223)
    rows=[]
    counts=[]
    for name,signal in zip(['main','coin','xor','boundary'],[.4*x,0*x,.4*x*z,.18*x*z]):
        eta=.5+signal
        B=H.copy()
        if name=='main':
            B[:,0]=H[:,1]
            B=np.column_stack([B,.5+0*x])
        for n in [32,512,8192]:
            hits=rng.binomial(n,eta)
            counts.extend((name,n,*a) for a in zip(x,z,eta,hits))
            radius=np.sqrt(np.log(640)/(2*n))
            for k in range(3):
                margin=2*radius*abs(B-B[:,[0]])
                exact=best(gain(eta,B)/4,tests,k)[0]
                L,U=[best((gain(hits/n,B)+s*margin)/4,tests,k)[0] for s in [-1,1]]
                rows.append([name,n,k,exact,L,U])
    write('data/synthetic.csv','group n x z eta hits',counts)
    write('results/synthetic.csv','group n depth truth lower upper',rows)

def run():
    synthetic()
    scores,intervals=[],[]
    for name,loader in [('WDBC',load_breast_cancer),('Parity',load_digits)]:
        data=loader()
        X=data.data
        y=data.target%2
        np.savetxt('data/'+name+'.csv',np.column_stack([X,data.target,y]),delimiter=',',
                   header=','.join([*data.feature_names,'original','binary']),comments='',fmt='%.12g')
        for seed in range(20):
            train,audit,test=np.split(np.random.default_rng(seed).permutation(len(y)),
                                      [len(y)//2,3*len(y)//4])
            models=[DecisionTreeClassifier(max_depth=1,random_state=seed),
                    make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),
                    GradientBoostingClassifier(random_state=seed,n_estimators=50,max_depth=2)]
            P=[m.fit(X[train],y[train]).predict_proba(X)[:,1] for m in models]
            base=np.full(len(y),y[train].mean())
            H=np.column_stack([base,*P])
            tests=np.column_stack([p>.5 for p in P])
            candidates=dict(zip(['constant','stump','logistic','boosting'],H.T))
            counts = tree_counts(H.shape[1], tests.shape[1], 2)
            for k, N in enumerate(counts):
                val,tree=best(gain(y[audit],H[audit])/len(audit),tests[audit],k)
                pred=predict(tree,H,tests)
                candidates['repair'+str(k)]=pred
                # Use a shared maximum-depth count for joint inference below.
                intervals.append([name,seed,k,len(audit),N,val,
                                  np.mean((base[test]-y[test])**2-(pred[test]-y[test])**2),str(tree),
                                  *joint_interval(val, len(audit), counts[-1])])
            for label,p in candidates.items():
                scores.append([name,seed,label,np.mean((p[test]-y[test])**2),
                               np.mean((p[test]>=.5)==y[test])])
    write('results/audits.csv','task seed depth n count empirical test_gain tree lower upper',intervals)
    write('results/scores.csv','task seed model brier accuracy',scores)
    out=[]
    for task in ['WDBC','Parity']:
        for m in candidates:
            a=np.array([r[3:] for r in scores if r[0]==task and r[2]==m])
            out.append([task,m,*a.mean(0),*a.std(0,ddof=1)])
            print(task,m,np.round(a.mean(0),4))
    write('results/summary.csv','task model brier accuracy sd_brier sd_accuracy',out)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for ax,task in zip(axes,['WDBC','Parity']):
        a=[r for r in out if r[0]==task]
        ax.barh([r[1] for r in a],[r[2] for r in a],xerr=[r[4] for r in a],
                color=['#8398ab']*4+['#00776c']*3,capsize=2)
        ax.invert_yaxis()
        ax.set(title=task,xlabel='Test Brier score (lower is better)',xlim=(0,.29))
    fig.savefig('results/comparison.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
