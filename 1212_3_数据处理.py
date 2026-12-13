import os
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (classification_report, f1_score,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression

from softmax_1212_2 import SoftmaxRegression

# ========== 0. 配置 ==========
DATA_PATH = '关系表_MLready.csv'
OUT_DIR = 'results'
os.makedirs(OUT_DIR, exist_ok=True)

# ========== 1. 加载与清洗 ==========
df = pd.read_csv(DATA_PATH)
print('原始条数:', len(df))
df = df[df['is_noise'] == 0].copy()
print('去噪后:', len(df))

df['label'] = df['rel_type_fixed'].replace({'考课': '监督'})
print('\n五类分布:')
print(df['label'].value_counts())

labels_order = ['行文', '职任', '监督', '奖惩', '给付']
label2id = {l: i for i, l in enumerate(labels_order)}

X_text = df['evidence_clean'].fillna('').values
y = df['label'].map(label2id).values
groups = df['group_key'].values
conf_weight = df['sample_weight'].values  # 原置信度权重

gkf = GroupKFold(n_splits=5)

# ========== 2. 自编Softmax：GroupKFold ==========
print('\n' + '=' * 60)
print('自编Softmax（类别平衡权重 × 置信度权重），GroupKFold 5折')
print('=' * 60)

oof_softmax = np.empty(len(df), dtype=int)
softmax_time_total = 0.0

for fold, (trn, val) in enumerate(gkf.split(X_text, y, groups), 1):
    tfidf = TfidfVectorizer(analyzer='char', ngram_range=(1, 3),
                            min_df=2, max_features=20000)
    X_trn = tfidf.fit_transform(X_text[trn])
    X_val = tfidf.transform(X_text[val])

    # 核心：类别平衡权重 × 置信度权重
    cw = compute_sample_weight('balanced', y[trn])
    class_boost = np.array([1.0, 1.0, 1.5, 1.5, 1.0])
    cw = cw * class_boost[y[trn]]
    combined_w = cw * conf_weight[trn]
    combined_w = cw * conf_weight[trn]

    print(f'Fold {fold}:')
    clf = SoftmaxRegression(n_classes=5, lr=3e-3, epochs=300,
                            batch_size=256, weight_decay=0.001,
                            grad_clip=1.0, warmup_ratio=0.1)
    t0 = time.time()
    clf.fit(X_trn, y[trn], sample_weight=combined_w)
    fold_time = time.time() - t0
    softmax_time_total += fold_time

    oof_softmax[val] = clf.predict(X_val)
    fold_f1 = f1_score(y[val], oof_softmax[val], average='macro')
    print(f'  验证集 macro-F1={fold_f1:.4f}, 训练时间={fold_time:.1f}s\n')

print('=' * 60)
print('自编Softmax 汇总分类报告（out-of-fold）')
print('=' * 60)
print(classification_report(y, oof_softmax, target_names=labels_order,
                            digits=4, zero_division=0))
print('自编Softmax macro-F1:',
      round(f1_score(y, oof_softmax, average='macro'), 4))
print('自编Softmax 总训练时间: %.1fs' % softmax_time_total)

with open(os.path.join(OUT_DIR, 'softmax_classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(classification_report(y, oof_softmax, target_names=labels_order,
                                  digits=4, zero_division=0))
    f.write(f"\nmacro-F1: {f1_score(y, oof_softmax, average='macro'):.4f}\n")
    f.write(f"总训练时间: {softmax_time_total:.1f}s\n")

cm_softmax = confusion_matrix(y, oof_softmax)
pd.DataFrame(cm_softmax,
             index=[f'真_{l}' for l in labels_order],
             columns=[f'预_{l}' for l in labels_order]).to_csv(
    os.path.join(OUT_DIR, 'confusion_matrix_softmax.csv'), encoding='utf-8-sig')

# ========== 3. sklearn LR：同特征同划分，做对照 ==========
print('\n' + '=' * 60)
print('sklearn LR（class_weight=balanced），同GroupKFold')
print('=' * 60)

oof_lr = np.empty(len(df), dtype=int)
lr_time_total = 0.0

for fold, (trn, val) in enumerate(gkf.split(X_text, y, groups), 1):
    tfidf = TfidfVectorizer(analyzer='char', ngram_range=(1, 3),
                            min_df=2, max_features=20000)
    X_trn = tfidf.fit_transform(X_text[trn])
    X_val = tfidf.transform(X_text[val])

    clf = LogisticRegression(max_iter=2000, class_weight='balanced',
                             solver='lbfgs')
    t0 = time.time()
    clf.fit(X_trn, y[trn], sample_weight=conf_weight[trn])
    lr_time_total += time.time() - t0

    oof_lr[val] = clf.predict(X_val)
    fold_f1 = f1_score(y[val], oof_lr[val], average='macro')
    print(f'Fold {fold}: 验证集 macro-F1={fold_f1:.4f}')

print('\n' + '=' * 60)
print('sklearn LR 汇总分类报告（out-of-fold）')
print('=' * 60)
print(classification_report(y, oof_lr, target_names=labels_order,
                            digits=4, zero_division=0))
print('LR macro-F1:', round(f1_score(y, oof_lr, average='macro'), 4))
print('LR 总训练时间: %.1fs' % lr_time_total)

with open(os.path.join(OUT_DIR, 'lr_classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(classification_report(y, oof_lr, target_names=labels_order,
                                  digits=4, zero_division=0))
    f.write(f"\nmacro-F1: {f1_score(y, oof_lr, average='macro'):.4f}\n")
    f.write(f"总训练时间: {lr_time_total:.1f}s\n")

# ========== 4. 三者对比：规则 / 自编Softmax / sklearn LR ==========
print('\n' + '=' * 60)
print('自编Softmax vs sklearn LR 每类F1对比')
print('=' * 60)

sm_p, sm_r, sm_f1, sm_s = precision_recall_fscore_support(
    y, oof_softmax, labels=range(5), zero_division=0)
lr_p, lr_r, lr_f1, lr_s = precision_recall_fscore_support(
    y, oof_lr, labels=range(5), zero_division=0)

cmp_df = pd.DataFrame({
    '类别': labels_order,
    '样本数': sm_s,
    '自编Softmax_F1': np.round(sm_f1, 4),
    '自编Softmax_Recall': np.round(sm_r, 4),
    'sklearnLR_F1': np.round(lr_f1, 4),
    'sklearnLR_Recall': np.round(lr_r, 4),
    'F1差(LR-自编)': np.round(lr_f1 - sm_f1, 4),
})
print(cmp_df.to_string(index=False))
cmp_df.to_csv(os.path.join(OUT_DIR, 'softmax_vs_lr.csv'),
              index=False, encoding='utf-8-sig')

print('\n所有结果已保存到:', os.path.abspath(OUT_DIR))