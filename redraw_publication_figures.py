"""Redraw publication panels from the real experiment CSVs (no model retraining)."""
from pathlib import Path
import warnings
import tempfile
from fontTools.ttLib import TTCollection
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
U=ROOT/'unsupervised_results'; S=ROOT/'supervised_results'
OUT=ROOT/'publication_figures';OUT.mkdir(exist_ok=True)
P={'teal':'#497987','navy':'#184D77','sand':'#E1BD89','orange':'#D48448','sage':'#858D7E','red':'#BE4A36'}
MODELS=['Ridge','Random forest','Histogram GBDT']
SHORT=['岭回归','随机森林','梯度提升树']
MODEL_COLORS=[P['sand'],P['red'],P['orange']]
# Select a local CJK font with glyph coverage before any drawing.
_font_temp = tempfile.TemporaryDirectory(prefix="plot_cjk_")

def chinese_font():
    preferred = ['Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei',
                 'PingFang SC', 'Source Han Sans SC', 'Noto Sans CJK JP',
                 'WenQuanYi Zen Hei', 'Arial Unicode MS']
    required = '累计解释方差主成分数量簇内平方和轮廓系数聚类中心岭回归随机森林梯度提升树真实临界温度预测误差训练验证测试集比例'
    available = {e.name: e.fname for e in font_manager.fontManager.ttflist}
    if 'Noto Sans CJK SC' not in available and 'Noto Sans CJK JP' in available:
        ttc = Path(available['Noto Sans CJK JP'])
        if ttc.suffix.lower() == '.ttc':
            collection = TTCollection(ttc)
            for face in collection.fonts:
                names = [n.toUnicode() for n in face['name'].names if n.nameID == 1]
                if 'Noto Sans CJK SC' in names:
                    target = Path(_font_temp.name) / 'NotoSansCJKSC.otf'
                    face.save(target)
                    font_manager.fontManager.addfont(target)
                    available['Noto Sans CJK SC'] = str(target)
                    break
            collection.close()
    for family in preferred + list(available):
        path = available.get(family)
        if path and all(ord(c) in FT2Font(path).get_charmap() for c in required):
            print(f'Chinese plotting font: {family}', flush=True)
            return family
    raise RuntimeError('Install a Chinese font (Noto Sans CJK SC, SimHei or Microsoft YaHei), then rerun.')

warnings.filterwarnings('error', message=r'Glyph .* missing from font.*')
plt.rcParams.update({'font.family':chinese_font(), 'axes.unicode_minus':False,'font.size':12,'text.color':'black','axes.labelcolor':'black','axes.titlecolor':'black','xtick.color':'black','ytick.color':'black','axes.edgecolor':'black','legend.labelcolor':'black','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.7,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'path'})

def save(fig,name):
    fig.tight_layout(pad=.65)
    # Fixed canvases give all subpanels in one logical figure a matching size.
    fig.savefig(OUT/(name+'.png'),dpi=330,facecolor='white')
    fig.savefig(OUT/(name+'.svg'),facecolor='white')
    plt.close(fig)

def grid(ax,axis='both'):
    ax.grid(axis=axis,color='#BFBFBF',alpha=.35,linewidth=.6,zorder=0)

# Figure 1: cumulative variance.
v=pd.read_csv(U/'pca_variance.csv');i=int((v.cumulative_variance>=.95).idxmax());n=int(v.component.iloc[i]);val=float(v.cumulative_variance.iloc[i])
fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(v.component,v.cumulative_variance*100,color=P['red'],lw=2.4)
ax.fill_between(v.component,v.cumulative_variance*100,0,color=P['sand'],alpha=.27)
ax.axhline(95,ls='--',color=P['orange'],lw=1.3);ax.axvline(n,ls='--',color=P['orange'],lw=1.3)
ax.scatter([n],[val*100],s=48,c=P['red'],zorder=4);ax.annotate(f'{n} 个主成分：{val:.2%}',(n,val*100),xytext=(21,-28),textcoords='offset points',fontsize=12,color='black')
ax.set(title='PCA累计解释方差',xlabel='主成分数量',ylabel='累计解释方差（%）',xlim=(1,81),ylim=(0,103));grid(ax);save(fig,'fig01_pca_variance')

# Figure 2: two independent K scans.
k=pd.read_csv(U/'k_scan.csv');chosen=int(k.loc[k.silhouette.idxmax(),'k'])
for j,(column,title,ylab,color) in enumerate([('inertia','(a) 肘部曲线','簇内平方和',P['orange']),('silhouette','(b) 轮廓系数','轮廓系数',P['red'])]):
    fig,ax=plt.subplots(figsize=(4.8,3.8));ax.plot(k.k,k[column],marker='o',ms=5,color=color,lw=2)
    y=float(k.loc[k.k==chosen,column].iloc[0]);ax.scatter([chosen],[y],s=90,facecolors='white',edgecolors=color,lw=1.9,zorder=4);ax.axvline(chosen,ls='--',color='black',lw=.8)
    ax.set(title=title,xlabel='聚类数 K',ylabel=ylab,xticks=k.k);grid(ax);save(fig,'fig02_'+('a_elbow' if j==0 else 'b_silhouette'))

# Figure 3: first-two-PC view of actual 17-D cluster assignments.
z=pd.read_csv(U/'cluster_assignments.csv');c=pd.read_csv(U/'cluster_centers.csv')
fig,ax=plt.subplots(figsize=(7.7,5.5))
for cluster,color in [(1,P['orange']),(2,P['teal'])]:
    m=z.cluster==cluster;ax.scatter(z.loc[m,'PC1'],z.loc[m,'PC2'],c=color,s=7,alpha=.34,linewidths=0,label=f'簇 {cluster}（n={m.sum():,}）',rasterized=True)
ax.scatter(c.PC1,c.PC2,c='black',s=105,marker='X',edgecolors='white',linewidths=.9,label='聚类中心',zorder=5)
for row in c.itertuples():ax.annotate(f'簇 {row.cluster}',(row.PC1,row.PC2),xytext=(8,8),textcoords='offset points',fontweight='bold',color='black')
ax.set(title=f'K-Means聚类结果（K = {chosen}）',xlabel=f'第一主成分（{v.variance_ratio.iloc[0]:.1%}）',ylabel=f'第二主成分（{v.variance_ratio.iloc[1]:.1%}）');ax.legend(loc='best',fontsize=10,frameon=False);grid(ax);save(fig,'fig03_cluster_scatter')

# Figure 4: one file for each of three metrics.
metrics=pd.read_csv(S/'model_metrics.csv');test=metrics[metrics['split']=='Test'].set_index('model').loc[MODELS]
for letter,col,lab in [('a','RMSE_K','均方根误差（K）'),('b','MAE_K','平均绝对误差（K）'),('c','R2','决定系数 R²')]:
    fig,ax=plt.subplots(figsize=(3.65,3.65));values=test[col].to_numpy();bars=ax.bar(range(3),values,color=MODEL_COLORS,width=.65,zorder=3,edgecolor='#666666',linewidth=.45)
    for bar,y in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,y+(max(values)*.034),f'{y:.3f}' if col=='R2' else f'{y:.2f}',ha='center',va='bottom',fontsize=11,fontweight='semibold',color='black')
    ax.set(title=f'({letter}) {lab}',xticks=range(3),xticklabels=['岭回归','随机森林','梯度提升树'],ylim=(0,max(values)*1.19));ax.tick_params(axis='x',labelsize=9.5);grid(ax,'y');save(fig,f'fig04_{letter}_{col}')

# Figures 5 and 6: common axes for all three models.
pred=pd.read_csv(S/'test_predictions.csv');y=pred.actual_K.to_numpy();allp=pred[MODELS].to_numpy()
lo=min(0,float(y.min()),float(allp.min()));hi=max(float(y.max()),float(allp.max()));pad=.04*(hi-lo);lim=(lo-pad,hi+pad)
reslim=float(np.abs(allp-y[:,None]).max())*1.04
for j,(name,short,color) in enumerate(zip(MODELS,SHORT,MODEL_COLORS)):
    letter='abc'[j];v_pred=pred[name].to_numpy()
    fig,ax=plt.subplots(figsize=(3.65,4.0));ax.scatter(y,v_pred,c=color,s=8,alpha=.50,linewidths=0,rasterized=True)
    ax.plot(lim,lim,'--',color='black',lw=1.1,zorder=2)
    ax.set(title=f'({letter}) {short}\nRMSE {test.loc[name,"RMSE_K"]:.2f} K',xlabel='真实临界温度（K）',ylabel='预测临界温度（K）',xlim=lim,ylim=lim,aspect='equal');grid(ax);save(fig,f'fig05_{letter}_prediction')
    fig,ax=plt.subplots(figsize=(3.65,3.65));ax.scatter(y,v_pred-y,c=color,s=8,alpha=.50,linewidths=0,rasterized=True);ax.axhline(0,ls='--',c='black',lw=1.1)
    ax.set(title=f'({letter}) {short}',xlabel='真实临界温度（K）',ylabel='预测误差（K）',xlim=(0,max(y)*1.03),ylim=(-reslim,reslim));grid(ax);save(fig,f'fig06_{letter}_residual')

# Figure 7: each learning curve is independently editable.
curve=pd.read_csv(S/'learning_curve_summary.csv')
for j,(name,short) in enumerate(zip(MODELS,SHORT)):
    letter='abc'[j];q=curve[curve.model==name].sort_values('group_fraction');x=q.group_fraction.to_numpy()*100
    fig,ax=plt.subplots(figsize=(3.65,3.75))
    for label,mean,sd,color,marker in [('训练集','train_RMSE_mean','train_RMSE_sd',P['orange'],'o'),('验证集','validation_RMSE_mean','validation_RMSE_sd',P['red'],'s')]:
        a=q[mean].to_numpy();b=q[sd].to_numpy();ax.plot(x,a,color=color,marker=marker,lw=1.8,ms=5,label=label);ax.fill_between(x,a-b,a+b,color=color,alpha=.14)
    ax.set(title=f'({letter}) {short}',xlabel='训练组比例（%）',ylabel='均方根误差（K）',xticks=[25,50,75,100],xlim=(20,108));ax.legend(loc='best',frameon=False,fontsize=9.5);grid(ax);save(fig,f'fig07_{letter}_learning_curve')

# Figure 8: grouped actual train/test RMSE.
train=metrics[metrics['split']=='Train'].set_index('model').loc[MODELS]
fig,ax=plt.subplots(figsize=(7.7,4.65));x=np.arange(3);w=.31
for offs,data,label,color in [(-w/2,train,'训练集',P['sand']),(w/2,test,'测试集',P['red'])]:
    vals=data.RMSE_K.to_numpy();bars=ax.bar(x+offs,vals,width=w,color=color,label=label,edgecolor='#666666',linewidth=.45,zorder=3)
    for b,yv in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,yv+.3,f'{yv:.2f}',ha='center',fontsize=11,color='black')
ax.set(title='训练集与独立测试集误差',ylabel='均方根误差（K）',xticks=x,xticklabels=SHORT,ylim=(0,max(test.RMSE_K)*1.18));ax.legend(frameon=False);grid(ax,'y');save(fig,'fig08_train_test_gap')
print(f'Redrawn {len(list(OUT.glob("*.png")))} independent panels in {OUT}')
