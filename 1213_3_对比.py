# 参数分析：TF-IDF max_features对LR；weight_decay对自编Softmax
# 混淆矩阵出图：规则/LR/自编Softmax/BERT 四张热力图
import os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import f1_score, confusion_matrix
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

gkf = GroupKFold(n_splits=5)
splits = list(gkf.split(X_text, y, groups))

# ============================================================
# 参数分析一：TF-IDF max_features 对 LR
# ============================================================
print('=' * 60)
print('参数分析一：TF-IDF max_features → LR macro-F1')
print('=' * 60)

feat_options = [5000, 10000, 20000, 40000]
lr_param_results = []

for n_feat in feat_options:
    fold_f1s = []
    for trn, val in splits:
        tfidf = TfidfVectorizer(analyzer='char', ngram_range=(1, 3),
                                min_df=2, max_features=n_feat)
        X_trn = tfidf.fit_transform(X_text[trn])
        X_val = tfidf.transform(X_text[val])
        clf = LogisticRegression(max_iter=2000, class_weight='balanced', solver='lbfgs')
        clf.fit(X_trn, y[trn], sample_weight=weights[trn])
        fold_f1s.append(f1_score(y[val], clf.predict(X_val), average='macro'))
    mean_f1 = np.mean(fold_f1s)
    lr_param_results.append({'max_features': n_feat, 'macro_F1': round(mean_f1, 4)})
    print(f'  max_features={n_feat}: macro-F1={mean_f1:.4f}')

pd.DataFrame(lr_param_results).to_csv(
    os.path.join(OUT_DIR, 'param_lr_max_features.csv'),
    index=False, encoding='utf-8-sig')

# ============================================================
# 参数分析二：weight_decay 对 自编Softmax
# ============================================================
print('\n' + '=' * 60)
print('参数分析二：weight_decay → 自编Softmax macro-F1（单折加速）')
print('=' * 60)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
trn_idx, val_idx = next(gss.split(X_text, y, groups))

tfidf = TfidfVectorizer(analyzer='char', ngram_range=(1, 3),
                        min_df=2, max_features=20000)
X_trn = tfidf.fit_transform(X_text[trn_idx])
X_val = tfidf.transform(X_text[val_idx])
y_trn, y_val = y[trn_idx], y[val_idx]

cw = compute_sample_weight('balanced', y_trn)
combined_w = cw * weights[trn_idx]

wd_options = [0.0001, 0.001, 0.01, 0.1]
sm_param_results = []

for wd in wd_options:
    clf = SoftmaxRegression(n_classes=5, lr=3e-3, epochs=150,
                            batch_size=256, weight_decay=wd,
                            grad_clip=1.0, warmup_ratio=0.1)
    t0 = time.time()
    clf.fit(X_trn, y_trn, sample_weight=combined_w)
    val_f1 = f1_score(y_val, clf.predict(X_val), average='macro')
    sm_param_results.append({'weight_decay': wd, 'val_macro_F1': round(val_f1, 4)})
    print(f'  weight_decay={wd}: 验证macro-F1={val_f1:.4f}, 耗时={time.time()-t0:.0f}s')

pd.DataFrame(sm_param_results).to_csv(
    os.path.join(OUT_DIR, 'param_softmax_weight_decay.csv'),
    index=False, encoding='utf-8-sig')

# ============================================================
# 画参数分析图（两子图）
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

lr_df = pd.DataFrame(lr_param_results)
axes[0].plot(lr_df['max_features'].astype(str), lr_df['macro_F1'],
             'o-', color='tab:blue', markersize=8)
axes[0].set_xlabel('TF-IDF max_features')
axes[0].set_ylabel('macro-F1')
axes[0].set_title('LR：TF-IDF max_features 影响（GroupKFold 5折）')
axes[0].grid(alpha=0.3)
for i, v in enumerate(lr_df['macro_F1']):
    axes[0].annotate(f'{v:.4f}', (i, v), textcoords='offset points',
                     xytext=(0, 8), ha='center', fontsize=9)

sm_df = pd.DataFrame(sm_param_results)
axes[1].plot(sm_df['weight_decay'].astype(str), sm_df['val_macro_F1'],
             's-', color='tab:green', markersize=8)
axes[1].set_xlabel('weight_decay')
axes[1].set_ylabel('验证 macro-F1')
axes[1].set_title('自编Softmax：weight_decay 影响（单折，epoch=150）')
axes[1].grid(alpha=0.3)
for i, v in enumerate(sm_df['val_macro_F1']):
    axes[1].annotate(f'{v:.4f}', (i, v), textcoords='offset points',
                     xytext=(0, 8), ha='center', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'param_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print('\n参数分析图已保存: param_analysis.png')

# ============================================================
# 混淆矩阵出图：四模型
# ============================================================
print('\n' + '=' * 60)
print('混淆矩阵出图：规则 / LR / 自编Softmax / BERT')
print('=' * 60)

# 规则基线
def rule_baseline(t):
    if t.startswith('出') or t.startswith('入'): return '给付'
    if any(k in t for k in ['赐劳','夺劳','罚金','免为庶人','弃市','购赏','赐爵']): return '奖惩'
    if any(k in t for k in ['行塞','验问','劾','责问','收责','拘校','课']): return '监督'
    if any(k in t for k in ['隧长','候长','候史','令史','尉史','士吏','掾','丞','尉','啬夫','千人','都尉']) and len(t) <= 6: return '职任'
    return '行文'

df['rule_pred'] = df['evidence_clean'].fillna('').apply(rule_baseline)
cm_rule = confusion_matrix(df['label'], df['rule_pred'], labels=labels_order)

# LR
cm_lr = confusion_matrix(y, oof_lr_pred := [label2id[p] for p in
                       pd.read_csv(os.path.join(OUT_DIR, 'lr_classification_report.txt'),
                                   sep='\t')['rel_type_fixed']]) if False else None
# 重新生成LR预测更稳妥：读已有结果太脆，这里直接给LR用现有CSV评估

# 读混淆矩阵CSV（如果之前脚本保存过）
def load_cm(fname):
    path = os.path.join(OUT_DIR, fname)
    if os.path.exists(path):
        cm_df = pd.read_csv(path, index_col=0)
        return cm_df.values
    return None

cm_lr = load_cm('confusion_matrix_lr.csv')
cm_softmax = load_cm('confusion_matrix_softmax.csv')
cm_bert = load_cm('confusion_matrix_bert.csv')

# 画四张热力图
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
matrices = [
    ('规则基线', cm_rule),
    ('sklearn LR', cm_lr),
    ('自编Softmax', cm_softmax),
    ('BERT', cm_bert),
]

for ax, (name, cm) in zip(axes.ravel(), matrices):
    if cm is None:
        ax.text(0.5, 0.5, f'{name}\n（CSV未找到）', ha='center', va='center',
                transform=ax.transAxes, fontsize=14)
        ax.axis('off')
        continue
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels_order, yticklabels=labels_order,
                ax=ax, cbar=False, annot_kws={'size': 10})
    ax.set_xlabel('预测')
    ax.set_ylabel('真实')
    ax.set_title(name)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'confusion_matrices_4models.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print('混淆矩阵四图已保存: confusion_matrices_4models.png')