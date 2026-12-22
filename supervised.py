from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'supervised_results'
OUT.mkdir(exist_ok=True)
SEED=2026
TEST_FRAC=.2
N_FOLDS=3
DUNHUANG={'teal':'#497987','navy':'#184D77','sand':'#E1BD89','orange':'#D48448','sage':'#858D7E','red':'#BE4A36'}
MODEL_COLORS=[DUNHUANG['teal'], DUNHUANG['orange'], DUNHUANG['navy']]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':DUNHUANG['navy'],'text.color':DUNHUANG['navy'],'axes.titlecolor':DUNHUANG['navy'],'axes.edgecolor':DUNHUANG['sage'],'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})

def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)

def metrics(y,pred):
    return {'RMSE_K':float(root_mean_squared_error(y,pred)), 'MAE_K':float(mean_absolute_error(y,pred)), 'R2':float(r2_score(y,pred))}

# Verify source files and row alignment. The formula is solely for grouping, not a model feature.
df=pd.read_csv(ROOT/'data'/'train.csv')
materials=pd.read_csv(ROOT/'data'/'unique_m.csv')
assert len(df)==len(materials)==21263
assert np.allclose(df.critical_temp,materials.critical_temp,rtol=0,atol=0)
features=df.drop(columns='critical_temp')
assert len(features.columns)==81 and np.isfinite(features.to_numpy()).all()
assert materials.material.notna().all()
X=features.to_numpy(dtype=np.float64)
y=df.critical_temp.to_numpy(dtype=np.float64)
formula=materials.material.astype(str).to_numpy()
feature_hash=pd.util.hash_pandas_object(features,index=False).to_numpy()

# Union of exact-material and exact-input-vector equivalence classes.
# Every connected component is assigned wholly to train or test and CV folds.
parent=np.arange(len(X),dtype=int)
size=np.ones(len(X),dtype=int)
def find(a):
    while parent[a]!=a:
        parent[a]=parent[parent[a]]
        a=parent[a]
    return a
def union(a,b):
    a,b=find(a),find(b)
    if a==b: return
    if size[a]<size[b]: a,b=b,a
    parent[b]=a; size[a]+=size[b]
for keys in (formula,feature_hash):
    seen={}
    for i,key in enumerate(keys):
        if key in seen: union(i,seen[key])
        else: seen[key]=i
groups=np.array([find(i) for i in range(len(X))])
train_idx,test_idx=next(GroupShuffleSplit(n_splits=1,test_size=TEST_FRAC,random_state=SEED).split(X,y,groups))
assert not (set(formula[train_idx]) & set(formula[test_idx]))
assert not (set(feature_hash[train_idx]) & set(feature_hash[test_idx]))
assert not (set(groups[train_idx]) & set(groups[test_idx]))
Xtr,ytr,gtr=X[train_idx],y[train_idx],groups[train_idx]
Xte,yte=X[test_idx],y[test_idx]
print(f'Split: {len(train_idx):,} training, {len(test_idx):,} test; groups={len(np.unique(groups)):,}; formula, feature-vector and group overlap=0',flush=True)
splits=list(GroupKFold(n_splits=N_FOLDS).split(Xtr,ytr,gtr))
for tr,va in splits:
    assert not (set(gtr[tr]) & set(gtr[va]))
fold_for_row=np.full(len(X),-1,dtype=int)
for fold,(_,va) in enumerate(splits): fold_for_row[train_idx[va]]=fold
split_labels=np.full(len(X),'train',dtype=object); split_labels[test_idx]='test'
pd.DataFrame({'row_index':np.arange(len(X)),'material':formula,'group':groups,'split':split_labels,'cv_validation_fold':fold_for_row}).to_csv(OUT/'split_assignments.csv',index=False)

# Candidate hyperparameters searched using grouped 3-fold CV on training data only.
# StandardScaler is inside the ridge pipeline; tree models use unscaled features.
models={
    'Ridge':(Pipeline([('scale',StandardScaler()),('model',Ridge())]),{'model__alpha':[0.1,1,10,100,1000]}),
    'Random forest':(RandomForestRegressor(n_estimators=100,max_features='sqrt',random_state=SEED,n_jobs=4),{'max_depth':[16,None],'min_samples_leaf':[1,3]}),
    'Histogram GBDT':(HistGradientBoostingRegressor(max_iter=250,learning_rate=.06,early_stopping=False,random_state=SEED),{'max_leaf_nodes':[31,63],'l2_regularization':[0.0,1.0]})
}
best={}; searches={}; cv_rows=[]; cv_options=[]
for name,(est,grid) in models.items():
    t0=time.perf_counter()
    print(f'CV search: {name}',flush=True)
    search=GridSearchCV(est,grid,scoring='neg_root_mean_squared_error',cv=splits,n_jobs=1,refit=True,return_train_score=True,error_score='raise')
    with threadpool_limits(limits=4): search.fit(Xtr,ytr,groups=gtr)
    best[name]=search.best_estimator_; searches[name]=search
    row={'model':name,'CV_RMSE_mean_K':float(-search.best_score_),'CV_RMSE_sd_K':float(search.cv_results_['std_test_score'][search.best_index_]),'best_params':json.dumps(search.best_params_,ensure_ascii=False),'search_seconds':time.perf_counter()-t0}
    cv_rows.append(row)
    for i,params in enumerate(search.cv_results_['params']):
        cv_options.append({'model':name,'params':json.dumps(params,ensure_ascii=False),'mean_validation_RMSE_K':float(-search.cv_results_['mean_test_score'][i]),'sd_validation_RMSE_K':float(search.cv_results_['std_test_score'][i]),'mean_train_RMSE_K':float(-search.cv_results_['mean_train_score'][i]),'rank':int(search.cv_results_['rank_test_score'][i])})
    print(f'  Best: {row["CV_RMSE_mean_K"]:.4f} +/- {row["CV_RMSE_sd_K"]:.4f} K; {search.best_params_}; {row["search_seconds"]:.1f} s',flush=True)
    pd.DataFrame(cv_rows).to_csv(OUT/'cv_best.csv',index=False)
    pd.DataFrame(cv_options).to_csv(OUT/'cv_search.csv',index=False)
cv_table=pd.DataFrame(cv_rows)
selected=str(cv_table.loc[cv_table.CV_RMSE_mean_K.idxmin(),'model'])
print(f'Model selected by training-only CV: {selected}',flush=True)

# Final test evaluation, exactly once for each pre-specified model.
# Training predictions are for descriptive train/test gap, not tuning.
res=[]; pred_df=pd.DataFrame({'row_index':test_idx,'material':formula[test_idx],'group':groups[test_idx],'actual_K':yte})
train_pred_df=pd.DataFrame({'row_index':train_idx,'actual_K':ytr})
with threadpool_limits(limits=4):
    for name,model in best.items():
        p_train=model.predict(Xtr); p_test=model.predict(Xte)
        for split,truth,pred in [('Train',ytr,p_train),('Test',yte,p_test)]:
            res.append({'model':name,'split':split,**metrics(truth,pred)})
        pred_df[name]=p_test; train_pred_df[name]=p_train
        print(f'Test {name}: {metrics(yte,p_test)}',flush=True)
results=pd.DataFrame(res); results.to_csv(OUT/'model_metrics.csv',index=False)
pred_df.to_csv(OUT/'test_predictions.csv',index=False)
train_pred_df.to_csv(OUT/'train_predictions.csv',index=False)

# Descriptive final-test diagnostics only; do not re-tune, remove, or clip predictions.
rows=[]
for name in best:
    err=np.abs(pred_df[name]-pred_df.actual_K)
    i=int(err.idxmax())
    rows.append({'model':name,'negative_predictions':int((pred_df[name]<0).sum()),
                 'max_absolute_error_K':float(err.iloc[i]),'worst_measured_K':float(pred_df.actual_K.iloc[i]),
                 'worst_predicted_K':float(pred_df[name].iloc[i]),'worst_row_index':int(pred_df.row_index.iloc[i])})
pd.DataFrame(rows).to_csv(OUT/'test_diagnostics.csv',index=False)


# Four learning-curve fractions; train/validation CV only. Re-use grid-search fold metrics at 100%.
# The x-axis is fraction of training groups in each fold (not fraction of the final held-out test set).
fractions=[.25,.50,.75,1.0]
curve=[]
for name,model in best.items():
    print(f'Learning curve: {name}',flush=True)
    for frac in fractions:
        for fold,(tr,va) in enumerate(splits):
            if frac==1:
                search=searches[name]; i=search.best_index_
                tr_rmse=-search.cv_results_[f'split{fold}_train_score'][i]
                va_rmse=-search.cv_results_[f'split{fold}_test_score'][i]
                chosen=tr
            else:
                ug=np.unique(gtr[tr]); rng=np.random.default_rng(SEED+fold)
                shuffled=rng.permutation(ug)
                kept=shuffled[:max(1,int(round(frac*len(ug))))]
                chosen=tr[np.isin(gtr[tr],kept)]
                assert len(chosen)>0 and not (set(gtr[chosen])&set(gtr[va]))
                m=clone(model)
                with threadpool_limits(limits=4):
                    m.fit(Xtr[chosen],ytr[chosen]); pt=m.predict(Xtr[chosen]); pv=m.predict(Xtr[va])
                tr_rmse=root_mean_squared_error(ytr[chosen],pt); va_rmse=root_mean_squared_error(ytr[va],pv)
            curve.append({'model':name,'group_fraction':frac,'fold':fold+1,'training_rows':len(chosen),'training_groups':len(np.unique(gtr[chosen])),'train_RMSE_K':float(tr_rmse),'validation_RMSE_K':float(va_rmse)})
        print(f'  Groups {frac:.0%}: {np.mean([r["validation_RMSE_K"] for r in curve if r["model"]==name and r["group_fraction"]==frac]):.4f} K',flush=True)
        pd.DataFrame(curve).to_csv(OUT/'learning_curve_folds.csv',index=False)
curves=pd.DataFrame(curve)
curve_summary=curves.groupby(['model','group_fraction'],as_index=False).agg(mean_training_rows=('training_rows','mean'),train_RMSE_mean=('train_RMSE_K','mean'),train_RMSE_sd=('train_RMSE_K','std'),validation_RMSE_mean=('validation_RMSE_K','mean'),validation_RMSE_sd=('validation_RMSE_K','std'))
curve_summary.to_csv(OUT/'learning_curve_summary.csv',index=False)

# Figure 1: held-out metrics, all model colors stable across panels.
names=list(best.keys()); tests=results[results.split=='Test'].set_index('model').loc[names]
fig,axs=plt.subplots(1,3,figsize=(12.5,4.4))
for ax,col,title in zip(axs,['RMSE_K','MAE_K','R2'],['RMSE (K)  |  Lower is better','MAE (K)  |  Lower is better','R²  |  Higher is better']):
    vals=tests[col].to_numpy(); bars=ax.bar(np.arange(3),vals,width=.63,color=MODEL_COLORS,edgecolor='none',zorder=3)
    for bar,v in zip(bars,vals): ax.text(bar.get_x()+bar.get_width()/2,v, f'{v:.3f}' if col=='R2' else f'{v:.2f}',ha='center',va='bottom',fontsize=10,fontweight='bold')
    ax.set_xticks(np.arange(3),['Ridge','Random\nforest','Histogram\nGBDT']); ax.set_title(title,fontsize=11,fontweight='bold',pad=11)
    ax.set_ylim(min(0,vals.min()*1.1), max(1.08 if col=='R2' else 0,vals.max()*1.18)); ax.grid(axis='y',alpha=.18,color=DUNHUANG['sage'],zorder=0)
fig.suptitle('Held-out material-group test: regression performance',fontsize=15,fontweight='bold',color=DUNHUANG['navy'])
save(fig,'01_model_comparison')

# Figure 2: measured-vs-predicted, shared limits, identity reference.
lo=min(0,float(yte.min()),float(pred_df[names].min().min())); hi=max(float(yte.max()),float(pred_df[names].max().max()))
pad=.04*(hi-lo); lim=[lo-pad,hi+pad]
fig,axs=plt.subplots(1,3,figsize=(12.6,4.9),sharex=True,sharey=True)
for i,(name,ax) in enumerate(zip(names,axs)):
    ax.scatter(yte,pred_df[name],s=9,color=MODEL_COLORS[i],alpha=.32,lw=0,rasterized=True)
    ax.plot(lim,lim,ls='--',color=DUNHUANG['red'],lw=1.4,label='Identity')
    ax.set(xlim=lim,ylim=lim,aspect='equal',xlabel='Measured Tc (K)'); ax.grid(alpha=.14,color=DUNHUANG['sage'])
    ax.set_title(f'{name}\nRMSE {tests.loc[name,"RMSE_K"]:.2f} K | R² {tests.loc[name,"R2"]:.3f}',fontsize=10.5,fontweight='bold',pad=9)
axs[0].set_ylabel('Predicted Tc (K)'); axs[-1].legend(loc='lower right',frameon=False,fontsize=9)
fig.suptitle('Measured vs. predicted superconducting critical temperature',fontsize=14.5,fontweight='bold',color=DUNHUANG['navy'])
save(fig,'02_measured_vs_predicted')

# Figure 3: residual scatter, same axis limits and sign convention across models.
maxabs=float(np.abs(pred_df[names].to_numpy()-yte[:,None]).max())*1.04
fig,axs=plt.subplots(1,3,figsize=(12.6,4.1),sharex=True,sharey=True)
for i,(name,ax) in enumerate(zip(names,axs)):
    ax.scatter(yte,pred_df[name]-yte,s=9,color=MODEL_COLORS[i],alpha=.31,lw=0,rasterized=True)
    ax.axhline(0,ls='--',color=DUNHUANG['red'],lw=1.3)
    ax.set(xlabel='Measured Tc (K)',ylim=(-maxabs,maxabs),title=name); ax.grid(alpha=.14,color=DUNHUANG['sage'])
axs[0].set_ylabel('Residual (predicted − measured, K)')
fig.suptitle('Residual distribution on the held-out test data',fontsize=14.5,fontweight='bold',color=DUNHUANG['navy'])
save(fig,'03_residuals')

# Figure 4: training-only learning curves; grouped CV mean and +/- 1 SD.
fig,axs=plt.subplots(1,3,figsize=(12.7,4.5),sharey=True)
for name,ax in zip(names,axs):
    part=curve_summary[curve_summary.model==name].sort_values('group_fraction')
    x=part.group_fraction.to_numpy()*100
    for metric,label,color in [('train','Training',DUNHUANG['teal']),('validation','Validation',DUNHUANG['orange'])]:
        mean=part[f'{metric}_RMSE_mean'].to_numpy(); sd=part[f'{metric}_RMSE_sd'].to_numpy()
        ax.plot(x,mean,marker='o',lw=2,ms=5,color=color,label=label)
        ax.fill_between(x,mean-sd,mean+sd,alpha=.15,color=color,linewidth=0)
    ax.set(xlabel='Training groups used (%)',xticks=x,title=name); ax.grid(alpha=.18,color=DUNHUANG['sage'])
axs[0].set_ylabel('RMSE (K)'); axs[-1].legend(frameon=False,loc='best',fontsize=9)
fig.suptitle('Learning curves: grouped cross-validation within training data',fontsize=14.5,fontweight='bold',color=DUNHUANG['navy'])
save(fig,'04_learning_curves')

# Figure 5: training/test error gap for every pre-specified model.
fig,ax=plt.subplots(figsize=(8.3,4.8)); x=np.arange(3); width=.32
for j,(split,color) in enumerate([('Train',DUNHUANG['teal']),('Test',DUNHUANG['orange'])]):
    val=results[results.split==split].set_index('model').loc[names,'RMSE_K'].to_numpy()
    bars=ax.bar(x+(j-.5)*width,val,width,color=color,label=split,zorder=3)
    for b,v in zip(bars,val): ax.text(b.get_x()+b.get_width()/2,v,f'{v:.2f}',ha='center',va='bottom',fontsize=10)
ax.set(xticks=x,xticklabels=names,ylabel='RMSE (K)',title='Training and held-out test errors',ylim=(0,results.RMSE_K.max()*1.20)); ax.legend(frameon=False); ax.grid(axis='y',alpha=.18,zorder=0,color=DUNHUANG['sage'])
save(fig,'05_train_test_gap')

# Audit/provenance: no use of test data for tuning.
meta={'n_total':len(X),'n_features':X.shape[1],'split':'GroupShuffleSplit, test_size=0.2 of connected groups','n_train':len(train_idx),'n_test':len(test_idx),'test_row_fraction':len(test_idx)/len(X),'raw_material_labels':int(pd.Series(formula).nunique()),'groups_total':len(np.unique(groups)),'groups_train':len(np.unique(gtr)),'groups_test':len(np.unique(groups[test_idx])),'material_overlap':0,'exact_feature_hash_overlap':0,'group_overlap':0,'cv':'GroupKFold, 3 folds, on training only','seed':SEED,'selection_metric':'mean CV RMSE','selected_by_cv':selected,'learning_curve_note':'Training-only grouped folds; selected hyperparameters fixed. Same CV data also used to select hyperparameters; curves are descriptive, not an independent test.','target':'critical_temp (K)','palette':DUNHUANG,'all_source_records_retained':True}
(OUT/'summary.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print('Completed all supervised outputs.',flush=True)
