"""只读校验，不重复训练。"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
root=Path(__file__).resolve().parent
out=root/'results'
data=root/'data'
m=pd.read_csv(out/'metrics.csv')
news=[pd.read_csv(data/f'bbc_{k}.csv') for k in ['train','val','test']]
assert [len(x) for x in news]==[1340,310,413]
assert pd.concat(news).text.nunique()==2063
assert np.loadtxt(data/'ECG5000_TRAIN.txt').shape==(500,141)
for task,truth in [('ecg',np.loadtxt(data/'ECG5000_TEST.txt')[:,0]),('news',news[-1].category)]:
    d=pd.read_csv(out/f'{task}_predictions.csv')
    assert np.array_equal(d.true,truth)
    for k in d.columns[1:]:
        p,r,f,_=precision_recall_fscore_support(truth,d[k],average='macro',zero_division=0)
        vals=m.loc[(m.task==task)&(m.model==k)].iloc[0,2:].to_numpy(dtype=float)
        np.testing.assert_allclose(vals,[accuracy_score(truth,d[k]),p,r,f],atol=1e-10)
        assert (root/'figures'/f'{task}_{k}.png').is_file()
        print(task,k,'OK')
assert len(pd.read_csv(out/'news_history.csv'))==60
assert len(m)==8
