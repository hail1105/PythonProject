# 降维对比：无降维 vs chi2过滤法 vs SVD
# 同一LR、同一GroupKFold 5折，只改变特征维度

import os, time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score

DATA_PATH = '关系表_MLready.csv'
OUT_DIR = 'results'
os.makedirs(OUT_DIR, exist_ok=True)

# ========== 加载 ==========
df = pd.read_csv(DATA_PATH)
df = df[df['is_noise'] == 0].copy()
df['label'] = df['rel_type_fixed'].replace({'考课': '监督'})
labels_order = ['行文', '职任', '监督', '奖惩', '给付']
label2id = {l: i for i, l in enumerate(labels_order)}

X_text = df['evidence_clean'].fillna('').values
y = df['label'].map(label2id).values
groups = df['group_key'].values
weights = df['sample_weight'].values

gkf = GroupKFold(n_splits=5)
splits = list(gkf.split(X_text, y, groups))  # 固定划分，三种配置共用

# ========== 三个配置 ==========
def make_tfidf():
    return TfidfVectorizer(analyzer='char', ngram_range=(1, 3),
                           min_df=2, max_features=20000)

def run_config(name, transform_fn):
    """transform_fn: 接收 (X_trn, X_val, y_trn) 返回 (X_trn_new, X_val_new)"""
    fold_f1s = []
    fold_times = []
    n_features_list = []

    for fold, (trn, val) in enumerate(splits, 1):
        tfidf = make_tfidf()
        X_trn = tfidf.fit_transform(X_text[trn])
        X_val = tfidf.transform(X_text[val])

        X_trn_new, X_val_new = transform_fn(X_trn, X_val, y[trn])

        clf = LogisticRegression(max_iter=2000, class_weight='balanced',
                                 solver='lbfgs')
        t0 = time.time()
        clf.fit(X_trn_new, y[trn], sample_weight=weights[trn])
        fold_times.append(time.time() - t0)

        pred = clf.predict(X_val_new)
        fold_f1s.append(f1_score(y[val], pred, average='macro'))
        n_features_list.append(X_trn_new.shape[1])

    result = {
        '配置': name,
        '特征数': n_features_list[0],
        'macro-F1均值': np.mean(fold_f1s),
        'macro-F1标准差': np.std(fold_f1s),
        '每折F1': [round(f, 4) for f in fold_f1s],
        '平均训练时间(s)': np.mean(fold_times),
    }
    print(f'\n[{name}] 特征数={result["特征数"]}, '
          f'macro-F1={result["macro-F1均值"]:.4f}±{result["macro-F1标准差"]:.4f}, '
          f'训练时间={result["平均训练时间(s)"]:.2f}s')
    print(f'  每折: {result["每折F1"]}')
    return result

# ========== 配置1：无降维 ==========
def no_reduction(X_trn, X_val, y_trn):
    return X_trn, X_val

# ========== 配置2：chi2过滤法，选2000维 ==========
def chi2_select(X_trn, X_val, y_trn):
    selector = SelectKBest(chi2, k=2000)
    X_trn_new = selector.fit_transform(X_trn, y_trn)
    X_val_new = selector.transform(X_val)
    return X_trn_new, X_val_new

# ========== 配置3：SVD降到128维 ==========
def svd_reduce(X_trn, X_val, y_trn):
    svd = TruncatedSVD(n_components=128, random_state=42)
    X_trn_new = svd.fit_transform(X_trn)
    X_val_new = svd.transform(X_val)
    return X_trn_new, X_val_new

# ========== 跑三个配置 ==========
print('=' * 60)
print('降维对比实验：无降维 vs chi2-2000 vs SVD-128')
print('=' * 60)

results = []
results.append(run_config('无降维(20000维)', no_reduction))
results.append(run_config('chi2过滤(2000维)', chi2_select))
results.append(run_config('SVD(128维)', svd_reduce))

# ========== 输出对比表 ==========
cmp_df = pd.DataFrame([
    {'配置': r['配置'], '特征数': r['特征数'],
     'macro-F1均值': round(r['macro-F1均值'], 4),
     'macro-F1标准差': round(r['macro-F1标准差'], 4),
     '平均训练时间(s)': round(r['平均训练时间(s)'], 2)}
    for r in results
])
print('\n' + '=' * 60)
print('降维对比汇总表')
print('=' * 60)
print(cmp_df.to_string(index=False))

cmp_df.to_csv(os.path.join(OUT_DIR, 'dim_reduction_comparison.csv'),
              index=False, encoding='utf-8-sig')
print('\n已保存:', os.path.join(OUT_DIR, 'dim_reduction_comparison.csv'))