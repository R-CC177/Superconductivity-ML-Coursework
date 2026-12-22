from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from threadpoolctl import threadpool_limits

# Unsupervised experiment: PCA + K-means. No target variable is used.
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'train.csv'
OUT = ROOT / 'unsupervised_results'
OUT.mkdir(exist_ok=True)
SEED = 2026
SAMPLE_N = 3000
VARIANCE_THRESHOLD = 0.95
K_VALUES = range(2, 11)
COLORS = ['#497987', '#D48448', '#184D77', '#BE4A36', '#E1BD89', '#858D7E', '#497987', '#D48448', '#184D77', '#BE4A36']
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.labelcolor':'#184D77', 'text.color':'#184D77', 'axes.edgecolor':'#858D7E', 'figure.facecolor':'white', 'axes.facecolor':'white', 'savefig.facecolor':'white'})

def save(fig, file):
    fig.tight_layout()
    fig.savefig(OUT / file, dpi=300, bbox_inches='tight')
    fig.savefig((OUT / file).with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)

# Load and verify. Retain all observations; repeated X rows are reported.
df = pd.read_csv(DATA)
X_raw = df.drop(columns=['critical_temp'])
assert X_raw.shape == (21263, 81), X_raw.shape
assert np.isfinite(X_raw.to_numpy()).all()
X = StandardScaler().fit_transform(X_raw)
print(f'Loaded {X.shape[0]} observations, {X.shape[1]} features; target excluded.', flush=True)

# PCA fits only X; choose the smallest dimension reaching 95% cumulative variance.
pca = PCA(svd_solver='full')
with threadpool_limits(limits=4):
    scores = pca.fit_transform(X)
variance = pca.explained_variance_ratio_
cum_variance = np.cumsum(variance)
n_components = int(np.searchsorted(cum_variance, VARIANCE_THRESHOLD) + 1)
Z = scores[:, :n_components]
pd.DataFrame({'component':np.arange(1, len(variance)+1), 'variance_ratio':variance, 'cumulative_variance':cum_variance}).to_csv(OUT/'pca_variance.csv', index=False)
print(f'PCA: {X.shape[1]} -> {n_components}; variance retained = {cum_variance[n_components-1]:.4%}', flush=True)

fig, ax = plt.subplots(figsize=(8,4.6))
ax.plot(np.arange(1, len(variance)+1), cum_variance*100, color=COLORS[0], lw=2.3)
ax.fill_between(np.arange(1, len(variance)+1), cum_variance*100, color=COLORS[0], alpha=.10)
ax.axhline(95, color=COLORS[1], linestyle='--', linewidth=1.2)
ax.axvline(n_components, color=COLORS[1], linestyle='--', linewidth=1.2)
ax.scatter([n_components], [cum_variance[n_components-1]*100], color=COLORS[1], zorder=3)
ax.annotate(f'{n_components} components: {cum_variance[n_components-1]:.1%}', (n_components, cum_variance[n_components-1]*100), xytext=(12,-28), textcoords='offset points')
ax.set(xlabel='Number of principal components', ylabel='Cumulative explained variance (%)', title='PCA: cumulative explained variance', xlim=(1,81), ylim=(0,103))
ax.grid(alpha=.17)
save(fig,'01_pca_variance.png')

# Fixed evaluation subset: same sample for all K and for both representations.
rng = np.random.default_rng(SEED)
idx = np.sort(rng.choice(len(X), size=min(SAMPLE_N,len(X)), replace=False))
scan = []
models = {}
with threadpool_limits(limits=4):
    for k in K_VALUES:
        model = KMeans(n_clusters=k, random_state=SEED, n_init=10, algorithm='lloyd').fit(Z)
        models[k] = model
        sil = silhouette_score(Z[idx], model.labels_[idx])
        scan.append({'k':k,'inertia':model.inertia_, 'silhouette':sil})
        print(f'K={k:2d} | silhouette={sil:.5f} | inertia={model.inertia_:.1f}', flush=True)
scan = pd.DataFrame(scan)
scan.to_csv(OUT/'k_scan.csv', index=False)
selected_k = int(scan.loc[scan.silhouette.idxmax(), 'k'])
reduced_model = models[selected_k]
print(f'Selected K={selected_k} by maximum sampled silhouette.', flush=True)

fig, axes = plt.subplots(1,2,figsize=(10,4.4))
for ax, col, ylabel, color in [(axes[0], 'inertia','Within-cluster sum of squares',COLORS[0]),(axes[1], 'silhouette','Silhouette score',COLORS[1])]:
    ax.plot(scan.k,scan[col],marker='o',color=color,lw=1.8)
    point=scan.loc[scan.k==selected_k,col].iloc[0]
    ax.scatter([selected_k],[point],s=120,facecolors='white',edgecolors=color,lw=2.2,zorder=5)
    ax.axvline(selected_k,color='#858D7E',ls='--',lw=1)
    ax.set(xlabel='Number of clusters (K)',ylabel=ylabel,xticks=list(K_VALUES))
    ax.grid(alpha=.17)
axes[0].set_title('Elbow curve'); axes[1].set_title(f'Silhouette (selected K = {selected_k})')
save(fig,'02_k_selection.png')

# Refit the baseline in the complete standardized feature space at the same K.
with threadpool_limits(limits=4):
    full_model = KMeans(n_clusters=selected_k, random_state=SEED, n_init=10, algorithm='lloyd').fit(X)

def measures(data, labels):
    return {'silhouette_sample':float(silhouette_score(data[idx],labels[idx])),
            'calinski_harabasz':float(calinski_harabasz_score(data,labels)),
            'davies_bouldin':float(davies_bouldin_score(data,labels))}

rows=[]
with threadpool_limits(limits=4):
    for name, dimensions, own_data, model in [('Standardized original',81,X,full_model),('PCA (95% variance)',n_components,Z,reduced_model)]:
        for space, data in [('Own feature space',own_data),('Common standardized 81D', X)]:
            rows.append({'representation':name,'dimensions':dimensions,'k':selected_k,'evaluation_space':space, **measures(data,model.labels_)})
comparison = pd.DataFrame(rows)
comparison.to_csv(OUT/'clustering_comparison.csv',index=False)
print(comparison.to_string(index=False), flush=True)

# Visualize assignments from reduced-space clustering in the first two PCs.
# Centroids are actual K-means cluster centers projected onto those two axes.
fig, ax = plt.subplots(figsize=(8.2,6.1))
for k in range(selected_k):
    mask=reduced_model.labels_==k
    ax.scatter(Z[mask,0],Z[mask,1],s=8,alpha=.28,color=COLORS[k],label=f'C{k+1} (n={mask.sum():,})',linewidths=0,rasterized=True)
centers = reduced_model.cluster_centers_
ax.scatter(centers[:,0],centers[:,1],marker='X',s=118,color='#184D77',edgecolor='white',linewidths=1.1,zorder=6,label='Cluster centroids')
for k, (cx,cy) in enumerate(centers[:,:2]):
    ax.annotate(f'C{k+1}',(cx,cy),xytext=(7,7),textcoords='offset points',fontweight='bold',zorder=7)
ax.set(xlabel=f'PC1 ({variance[0]:.1%} explained variance)', ylabel=f'PC2 ({variance[1]:.1%} explained variance)', title=f'K-means cluster assignments (K = {selected_k})')
ax.legend(loc='best',frameon=True,markerscale=1.8,fontsize=9)
ax.grid(alpha=.12)
save(fig,'03_cluster_scatter.png')

# Descriptive cluster data (not a causal conclusion).
counts=pd.Series(reduced_model.labels_+1,name='cluster').value_counts().sort_index().rename('count')
summary=(X_raw.assign(cluster=reduced_model.labels_+1).groupby('cluster').mean())
summary.insert(0,'count',counts)
summary.insert(1,'fraction',counts/len(X))
summary.to_csv(OUT/'cluster_feature_means.csv')
pd.DataFrame({'cluster':np.arange(1,selected_k+1),'PC1':centers[:,0],'PC2':centers[:,1],'count':counts.to_numpy()}).to_csv(OUT/'cluster_centers.csv', index=False)
pd.DataFrame({'row_index':np.arange(len(X)), 'cluster':reduced_model.labels_+1, 'PC1':Z[:,0], 'PC2':Z[:,1]}).to_csv(OUT/'cluster_assignments.csv',index=False)

metadata={'sample_count':len(X),'input_features':X.shape[1],'missing_features':int(X_raw.isna().sum().sum()),'repeated_X_rows':int(X_raw.duplicated().sum()),'retained_components':n_components,'retained_variance':float(cum_variance[n_components-1]),'first_two_variance':float(sum(variance[:2])),'selected_k':selected_k,'selection_rule':'maximum silhouette over K=2..10 on fixed sampled points in PCA space','silhouette_n':len(idx),'seed':SEED,'cluster_counts':counts.to_dict(),'note':'All source rows retained; target excluded; silhouette evaluated using a fixed subset; CH and DB evaluated on all rows.'}
(OUT/'summary.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print(f'Completed. Results: {OUT}',flush=True)
