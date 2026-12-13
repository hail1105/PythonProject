# 学习曲线：LR（sklearn learning_curve）+ 自编Softmax（单折手动循环）
import os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, learning_curve, GroupShuffleSplit
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from softmax_1212_2 import SoftmaxRegression

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

DATA_PATH = '关系表_MLready.csv'
OUT_DIR = 'results'
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df = df[df['is_noise'] == 0].copy()
df['label'] = df['rel_type_fixed'].replace({'考课': '监督'})
labels_order = ['行文', '职任', '监督', '奖惩', '给付']
label2id = {l: i for i, l in enumerate(labels_order)}

X_text = df['evidence_clean'].fillna('').values
y = df['label'].map(label2id).values
groups = df['group_key'].values
weights = df['sample_weight'].values

# ========== LR 学习曲线 ==========
print('=' * 60)
print('LR 学习曲线（5折GroupKFold）')
print('=' * 60)

tfidf = TfidfVectorizer(analyzer='char', ngram_range=(1, 3),
                        min_df=2, max_features=20000)
X_all = tfidf.fit_transform(X_text)

lr = LogisticRegression(max_iter=2000, class_weight='balanced', solver='lbfgs')
train_sizes = np.linspace(0.1, 1.0, 5)

t0 = time.time()
train_sizes_abs, train_scores, val_scores = learning_curve(
    lr, X_all, y, groups=groups,
    train_sizes=train_sizes,
    cv=GroupKFold(n_splits=5),
    scoring='f1_macro',
    n_jobs=-1, verbose=1
)
print(f'LR学习曲线耗时: {time.time()-t0:.0f}s')

lr_train_mean = train_scores.mean(axis=1)
lr_train_std = train_scores.std(axis=1)
lr_val_mean = val_scores.mean(axis=1)
lr_val_std = val_scores.std(axis=1)

print('训练样本数:', train_sizes_abs)
print('训练F1:', lr_train_mean.round(4))
print('验证F1:', lr_val_mean.round(4))

# 保存数值
pd.DataFrame({
    '训练样本数': train_sizes_abs,
    '训练F1均值': lr_train_mean.round(4),
    '训练F1标准差': lr_train_std.round(4),
    '验证F1均值': lr_val_mean.round(4),
    '验证F1标准差': lr_val_std.round(4),
}).to_csv(os.path.join(OUT_DIR, 'learning_curve_lr.csv'),
          index=False, encoding='utf-8-sig')

# ========== 自编Softmax 学习曲线（单折，缩减epoch） ==========
print('\n' + '=' * 60)
print('自编Softmax 学习曲线（单折GroupShuffleSplit，epoch=100加速）')
print('=' * 60)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
trn_idx, val_idx = next(gss.split(X_text, y, groups))

X_trn_full = tfidf.transform(X_text[trn_idx])
X_val = tfidf.transform(X_text[val_idx])
y_trn_full = y[trn_idx]
y_val = y[val_idx]
w_trn_full = weights[trn_idx]

cw = compute_sample_weight('balanced', y_trn_full)
combined_w_full = cw * w_trn_full

sm_train_f1s, sm_val_f1s, sm_sizes = [], [], []

for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
    n = int(frac * len(y_trn_full))
    # 分层抽样：按类别比例抽
    rng = np.random.default_rng(42)
    idx_sub = []
    for c in np.unique(y_trn_full):
        c_idx = np.where(y_trn_full == c)[0]
        k = max(1, int(round(len(c_idx) * frac)))
        idx_sub.extend(rng.choice(c_idx, size=k, replace=False))
    idx_sub = np.array(idx_sub)

    clf = SoftmaxRegression(n_classes=5, lr=3e-3, epochs=100,
                            batch_size=256, weight_decay=0.01,
                            grad_clip=1.0, warmup_ratio=0.1)
    t0 = time.time()
    clf.fit(X_trn_full[idx_sub], y_trn_full[idx_sub],
            sample_weight=combined_w_full[idx_sub])
    trn_pred = clf.predict(X_trn_full[idx_sub])
    val_pred = clf.predict(X_val)
    trn_f1 = f1_score(y_trn_full[idx_sub], trn_pred, average='macro')
    val_f1 = f1_score(y_val, val_pred, average='macro')
    sm_sizes.append(len(idx_sub))
    sm_train_f1s.append(trn_f1)
    sm_val_f1s.append(val_f1)
    print(f'  样本数={len(idx_sub)}, 训练F1={trn_f1:.4f}, 验证F1={val_f1:.4f}, '
          f'耗时={time.time()-t0:.0f}s')

pd.DataFrame({
    '训练样本数': sm_sizes,
    '训练F1': np.round(sm_train_f1s, 4),
    '验证F1': np.round(sm_val_f1s, 4),
}).to_csv(os.path.join(OUT_DIR, 'learning_curve_softmax.csv'),
          index=False, encoding='utf-8-sig')

# ========== 画图 ==========
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：LR
ax = axes[0]
ax.plot(train_sizes_abs, lr_train_mean, 'o-', color='tab:blue', label='训练F1')
ax.fill_between(train_sizes_abs, lr_train_mean - lr_train_std,
                lr_train_mean + lr_train_std, alpha=0.15, color='tab:blue')
ax.plot(train_sizes_abs, lr_val_mean, 's-', color='tab:orange', label='验证F1')
ax.fill_between(train_sizes_abs, lr_val_mean - lr_val_std,
                lr_val_mean + lr_val_std, alpha=0.15, color='tab:orange')
ax.set_xlabel('训练样本数')
ax.set_ylabel('macro-F1')
ax.set_title('sklearn LR 学习曲线（GroupKFold 5折）')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)

# 右图：自编Softmax
ax = axes[1]
ax.plot(sm_sizes, sm_train_f1s, 'o-', color='tab:green', label='训练F1')
ax.plot(sm_sizes, sm_val_f1s, 's-', color='tab:red', label='验证F1')
ax.set_xlabel('训练样本数')
ax.set_ylabel('macro-F1')
ax.set_title('自编Softmax 学习曲线（单折，epoch=100）')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'learning_curves.png'), dpi=150, bbox_inches='tight')
plt.close()
print('\n图已保存:', os.path.join(OUT_DIR, 'learning_curves.png'))