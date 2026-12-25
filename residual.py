"""Audit remaining potential from a fixed trained reference."""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from study import best, gain, predict, tree_counts, write
from threadpoolctl import threadpool_limits

def run():
    rows=[]
    for task,loader in [('WDBC',load_breast_cancer),('Parity',load_digits)]:
        X,y=loader(return_X_y=True)
        y=y%2
        for seed in range(20):
            tr,a,t=np.split(np.random.default_rng(seed).permutation(len(y)),[len(y)//2,3*len(y)//4])
            models=[make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),
                    DecisionTreeClassifier(max_depth=1,random_state=seed),
                    GradientBoostingClassifier(random_state=seed,n_estimators=50,max_depth=2)]
            P=np.column_stack([m.fit(X[tr],y[tr]).predict_proba(X)[:,1] for m in models])
            tests=P>.5
            H=np.column_stack([P,np.full(len(y),y[tr].mean())])
            for k,N in enumerate(tree_counts(H.shape[1], tests.shape[1], 2)):
                v,tree=best(gain(y[a],H[a])/len(a),tests[a],k)
                e=np.sqrt(2*np.log(2*N*3/.05)/len(a))
                pred=predict(tree,H,tests)
                testgain=np.mean((P[t,0]-y[t])**2-(pred[t]-y[t])**2)
                # Any improvement is at most the baseline risk (loss in [0,1]).
                # Standalone 95% alternative, reported separately.
                cap=np.mean((P[a,0]-y[a])**2)+np.sqrt(np.log(20)/(2*len(a)))
                rows.append([task,seed,k,v,max(0,v-e),min(1,v+e),cap,testgain])
    write('results/residual.csv','task seed depth empirical lower upper separate_risk_cap test_gain',rows)
    for name in ['WDBC','Parity']:
        for k in range(3):
            d=np.array([r[3:] for r in rows if r[0]==name and r[2]==k])
            print(name,k,d.mean(0).round(5),sum(d[:,0]<=.03),sum(d[:,2]<=.03),sum(d[:,-1]<0))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
