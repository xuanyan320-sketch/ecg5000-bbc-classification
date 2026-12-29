"""从逐样本预测和训练记录重绘全部图。"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,accuracy_score,precision_recall_fscore_support
root=Path(__file__).resolve().parent
out=root/'results'
fig=root/'figures'
fig.mkdir(exist_ok=True)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
 'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
 'axes.edgecolor':'#abc0c7','text.color':'#163047','axes.labelcolor':'#163047'})
colors=['#20558c','#12857c','#c17129','#834e84','#667886']
def save(n):
    plt.tight_layout()
    plt.savefig(fig/(n+'.png'),dpi=190,bbox_inches='tight',pad_inches=.09)
    plt.close()
z=np.loadtxt(root/'data/ECG5000_TRAIN.txt')
f,ax=plt.subplots(1,2,figsize=(10,3.45))
for i in range(1,6):
    a=z[z[:,0]==i,1:]
    ax[0].plot(a.mean(0),color=colors[i-1],label=str(i))
    ax[1].bar(str(i),len(a),color=colors[i-1])
    ax[1].text(i-1,len(a)+6,str(len(a)),ha='center')
ax[1].set_ylim(0,330)
ax[0].legend(ncol=5,fontsize=9,handlelength=1,columnspacing=.7)
ax[0].set(xlabel='采样点',ylabel='平均幅值')
ax[1].set(xlabel='类别',ylabel='训练样本数')
save('ecg_data')
d=pd.read_csv(out/'ecg_learning.csv')
f,axes=plt.subplots(2,2,figsize=(10,5.3),sharey=True)
for ax,(k,g) in zip(axes.flat,d.groupby('model',sort=False)):
    h=g.groupby('fraction').mean(numeric_only=True)
    for i,j in enumerate(['train','val']):
        ax.plot(h.n,h[j],'.-',color=colors[i],label=['训练','验证'][i])
    ax.set(title=k,xlabel='折内训练样本数',ylabel='准确率')
    ax.legend(loc='lower right',ncol=2,fontsize=9)
save('ecg_learning')
h=pd.read_csv(out/'news_history.csv')
f,axes=plt.subplots(2,2,figsize=(10,5.6))
for i,(model,g) in enumerate(h.groupby('model')):
    for j,m in enumerate(['loss','acc']):
        ax=axes[i,j]
        for l,key in enumerate([m,'val_'+m]):
            ax.plot(g.epoch,g[key],color=colors[l],label=['训练','验证'][l])
        ax.axvline(g.loc[g.val_f1.idxmax(),'epoch'],ls=':',color=colors[2])
        ax.set(title=['基线','优化'][i]+' · '+['交叉熵','准确率'][j],xlabel='训练轮次')
        ax.legend(fontsize=9)
save('news_learning')
rows=[]
for task in ['ecg','news']:
    d=pd.read_csv(out/(task+'_predictions.csv'))
    labels=sorted(d.true.unique())
    ticks=labels if task=='ecg' else ['商业','娱乐','政治','体育','科技']
    for k in d.columns[1:]:
        p,r,s,_=precision_recall_fscore_support(d.true,d[k],average='macro',zero_division=0)
        report=out/f'{task}_{k}.csv'
        detail=pd.read_csv(report,index_col=0)
        detail.loc['accuracy']=[np.nan,np.nan,accuracy_score(d.true,d[k]),len(d)]
        detail.to_csv(report)
        rows.append([task,k,accuracy_score(d.true,d[k]),p,r,s])
        cm=confusion_matrix(d.true,d[k],labels=labels)
        rate=cm/cm.sum(1,keepdims=True)
        print(k,cm)
        f,ax=plt.subplots(figsize=(5,4))
        ax.imshow(rate,cmap='Blues',vmin=0,vmax=1,aspect='auto')
        for (i,j),v in np.ndenumerate(cm):
            ax.text(j,i,str(v),ha='center',va='center',color='white' if rate[i,j]>.55 else '#15354c',fontsize=14)
        ax.set(xticks=range(5),yticks=range(5),xticklabels=ticks,yticklabels=ticks,
               xlabel='预测类别',ylabel='真实类别',title={'base':'TextCNN 基线','tuned':'TextCNN 优化','RF_opt':'随机森林 · 调参后'}.get(k,k))
        save(task+'_'+k)
df=pd.DataFrame(rows,columns=['task','model','accuracy','macro_precision','macro_recall','macro_f1'])
print(df)
df.to_csv(out/'metrics.csv',index=False)
f,ax=plt.subplots(figsize=(11,3.6))
for i,m in enumerate(['accuracy','macro_f1']):
    bars=ax.bar(np.arange(6)+.37*i,df[m][:6],.36,color=colors[i],label=['准确率','宏平均 F1'][i])
    ax.bar_label(bars,fmt='%.3f',fontsize=10)
ax.set(xticks=np.arange(6)+.185,xticklabels=['KNN','SVM','随机森林','调参随机森林','K-Means','KNN 补充'],ylim=(0,1.2))
ax.legend(ncol=2,loc='upper center',frameon=False)
save('ecg_compare')

