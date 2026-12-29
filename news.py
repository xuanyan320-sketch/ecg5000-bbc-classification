"""BBC 数据划分与 TextCNN 训练。常规运行直接读取随附的三个 CSV。"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import re, sys, copy, json
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from sklearn.feature_extraction.text import HashingVectorizer
from scipy.sparse.csgraph import connected_components

root=Path(__file__).resolve().parent
data=root/'data'
out=root/'results'
out.mkdir(exist_ok=True)
seed=42
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)

def split(source):
    df=pd.read_csv(source).drop_duplicates('text').reset_index(drop=True)
    # 固定哈希，不从测试集学习词表。相似文章每个连通分量只留首篇。
    X=HashingVectorizer(binary=True,alternate_sign=False,stop_words='english').transform(df.text)
    S=X@X.T
    _,group=connected_components(S>=0.88,directed=False)
    df=df.loc[~pd.Series(group).duplicated()]
    a,c=train_test_split(df,test_size=.2,stratify=df.category,random_state=seed)
    a,b=train_test_split(a,test_size=.1875,stratify=a.category,random_state=seed)
    for k,x in zip(['train','val','test'],[a,b,c]):
        x.to_csv(data/f'bbc_{k}.csv',index=False)
        print(k,x.category.value_counts())

class TextCNN(nn.Module):
    def __init__(self,size,widths,drop):
        super().__init__()
        self.emb=nn.Embedding(size,64,padding_idx=0)
        self.conv=nn.ModuleList(nn.Conv1d(64,64,k) for k in widths)
        self.head=nn.Sequential(nn.Dropout(drop),nn.Linear(64*len(widths),5))
    def forward(self,x):
        z=self.emb(x).transpose(1,2)
        return self.head(torch.cat([torch.relu(m(z)).amax(2) for m in self.conv],1))

def run():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    frames=[pd.read_csv(data/f'bbc_{k}.csv') for k in ('train','val','test')]
    names=sorted(frames[0].category.unique())
    tokens=[[[w for w in re.findall('[a-z]{2,}',s.lower()) if w not in ENGLISH_STOP_WORDS]
             for s in df.text] for df in frames]
    freq=Counter(w for row in tokens[0] for w in row)
    vocab={w:i+2 for i,w in enumerate(w for w,n in freq.items() if n>=2)}
    def encode(rows,df):
        ids=[[vocab.get(w,1) for w in r[:300]]+[0]*max(0,300-len(r)) for r in rows]
        return torch.tensor(ids,device=device),torch.tensor([names.index(c) for c in df.category],device=device)
    (x,y),(v,t),(q,u)=[encode(r,d) for r,d in zip(tokens,frames)]
    print(device,len(vocab),len(x),len(v),len(q))
    log=[]; saved={}
    for tag,widths,drop,lr in [('base',[3],.5,.001),('tuned',[1,2,3],.3,.003)]:
        torch.manual_seed(seed)
        net=TextCNN(len(vocab)+2,widths,drop).to(device)
        opt=torch.optim.Adam(net.parameters(),lr=lr)
        loss=nn.CrossEntropyLoss()
        best=-1
        for epoch in range(1,31):
            net.train()
            for ix in torch.randperm(len(x),device=device).split(64):
                opt.zero_grad()
                loss(net(x[ix]),y[ix]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                metrics=[]
                for a,b in [(x,y),(v,t)]:
                    z=torch.cat([net(batch) for batch in a.split(64)])
                    p=z.argmax(1)
                    metrics.extend([loss(z,b).item(),(p==b).float().mean().item(),
                                    f1_score(b.cpu(),p.cpu(),average='macro')])
                log.append([tag,epoch,*metrics])
                if metrics[-1]>best:
                    best=metrics[-1]
                    saved[tag]=(copy.deepcopy(net),epoch,best)
        print(tag,saved[tag][1:])
    pd.DataFrame(log,columns='model epoch loss acc f1 val_loss val_acc val_f1'.split()).to_csv(out/'news_history.csv',index=False)
    pred=pd.DataFrame({'true':frames[2].category})
    with torch.no_grad():
        for tag,(model,epoch,best) in saved.items():
            p=torch.cat([model(batch) for batch in q.split(64)]).argmax(1).cpu().numpy()
            pred[tag]=np.array(names)[p]
            print(tag,classification_report(pred.true,pred[tag],digits=4))
            pd.DataFrame(classification_report(pred.true,pred[tag],output_dict=True)).T.to_csv(out/f'news_{tag}.csv')
    pred.to_csv(out/'news_predictions.csv',index=False)
    (out/'vocab.json').write_text(json.dumps(vocab),encoding='utf8')

if __name__=='__main__':
    if len(sys.argv)>1:
        split(sys.argv[1])
    run()
