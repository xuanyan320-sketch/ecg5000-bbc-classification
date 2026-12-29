"""在官方训练集内部选模型和调参，最后评估官方测试集。"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, GridSearchCV, cross_val_score
from sklearn.metrics import classification_report,adjusted_rand_score,normalized_mutual_info_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root=Path(__file__).resolve().parent
out=root/'results'
out.mkdir(exist_ok=True)
def load(part):
    z=np.loadtxt(root/'data'/f'ECG5000_{part}.txt')
    assert np.isfinite(z).all()
    return z[:,1:],z[:,0].astype(int)
X,y=load('TRAIN')
Z,u=load('TEST')
models={'KNN':KNeighborsClassifier(),'SVM':SVC(),'RF':RandomForestClassifier(random_state=42)}
models={k:make_pipeline(StandardScaler(),m) for k,m in models.items()}
grid={'KNN':dict(kneighborsclassifier__n_neighbors=[1,3,5,7,11],kneighborsclassifier__weights=['uniform','distance'],kneighborsclassifier__p=[1,2]),
      'SVM':dict(svc__C=[.1,1,3,10,30,100],svc__gamma=['scale',.001,.003,.01],svc__class_weight=[None,'balanced']),
      'RF':dict(randomforestclassifier__n_estimators=[100,250],randomforestclassifier__max_features=['sqrt',.3],randomforestclassifier__class_weight=[None,'balanced','balanced_subsample'])}
cv=list(RepeatedStratifiedKFold(n_splits=2,n_repeats=3,random_state=42).split(X,y))
scores=pd.DataFrame({k:cross_val_score(m,X,y,cv=cv,scoring='f1_macro') for k,m in models.items()})
scores.to_csv(out/'ecg_cv.csv',index=False)
winner=scores.mean().idxmax()
print(scores.mean(),winner)
search=GridSearchCV(models[winner],grid[winner],cv=cv,scoring='f1_macro').fit(X,y)
pd.DataFrame(search.cv_results_).to_csv(out/'ecg_grid.csv',index=False)
print(search.best_params_,search.best_score_)
models[winner+'_opt']=search.best_estimator_
# 每个训练比例均在折内分层取样，保留本折唯一的第5类样本
history=[]
for k,m in models.items():
    for i,(a,b) in enumerate(cv):
        for f in [.2,.4,.6,.8,1.]:
            rng=np.random.default_rng(42+i)
            sub=np.concatenate([rng.permutation(a[y[a]==c])[:max(1,round(f*sum(y[a]==c)))] for c in np.unique(y)])
            h=clone(m).fit(X[sub],y[sub])
            history.append([k,i,f,len(sub),h.score(X[sub],y[sub]),h.score(X[b],y[b])])
pd.DataFrame(history,columns='model fold fraction n train val'.split()).to_csv(out/'ecg_learning.csv',index=False)
pred=pd.DataFrame({'true':u})
for k,m in models.items():
    pred[k]=m.fit(X,y).predict(Z)
# 聚类训练不使用标签；用训练集各簇多数类别解码，允许多个簇对应同一类
s=StandardScaler().fit(X)
km=KMeans(n_clusters=5,n_init=30,random_state=42).fit(s.transform(X))
mapping=np.array([np.bincount(y[km.labels_==i]).argmax() for i in range(5)])
clusters=km.predict(s.transform(Z))
pred['KMeans']=mapping[clusters]
print(mapping,adjusted_rand_score(u,clusters),normalized_mutual_info_score(u,clusters))
pd.DataFrame({'cluster':clusters,'label':u}).to_csv(out/'clusters.csv',index=False)
pd.crosstab(km.labels_,y).to_csv(out/'cluster_train.csv')
# 补充分析：对 KNN 做同样的训练集折内搜索
extra=GridSearchCV(models['KNN'],grid['KNN'],cv=cv,scoring='f1_macro').fit(X,y)
pd.DataFrame(extra.cv_results_).to_csv(out/'knn_grid.csv',index=False)
print(extra.best_params_,extra.best_score_)
pred['KNN_extra']=extra.predict(Z)
pred.to_csv(out/'ecg_predictions.csv',index=False)
for k in pred.columns[1:]:
    report=pd.DataFrame(classification_report(u,pred[k],output_dict=True,zero_division=0)).T
    report.to_csv(out/f'ecg_{k}.csv')
    print(k,report.loc['accuracy','precision'],report.loc['macro avg','f1-score'])

