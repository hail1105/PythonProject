import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, f1_score, confusion_matrix

# ========== 0. 配置 ==========
DATA_PATH = '关系表_MLready.csv'
OUT_DIR = 'results'
os.makedirs(OUT_DIR, exist_ok=True)

# ========== 1. 加载与清洗 ==========
df = pd.read_csv(DATA_PATH)
print('原始条数:', len(df))

# 去掉噪声（噪声单独做二分类，不进五类主实验）
df = df[df['is_noise'] == 0].copy()
print('去噪后:', len(df))

# 考课并入监督（考课仅7条，无法单独训练）
df['label'] = df['rel_type_fixed'].replace({'考课': '监督'})
print('\n五类分布:')
print(df['label'].value_counts())

# ========== 2. 规则基线 ==========
def rule_baseline(t):
    if t.startswith('出') or t.startswith('入'):
        return '给付'
    if any(k in t for k in ['赐劳','夺劳','罚金','免为庶人','弃市','购赏','赐爵']):
        return '奖惩'
    if any(k in t for k in ['行塞','验问','劾','责问','收责','拘校','课']):
        return '监督'
    if any(k in t for k in ['隧长','候长','候史','令史','尉史','士吏','掾','丞','尉','啬夫','千人','都尉']) and len(t) <= 6:
        return '职任'
    return '行文'

df['rule_pred'] = df['evidence_clean'].fillna('').apply(rule_baseline)

print('\n' + '='*60)
print('规则基线：分类报告')
print('='*60)
print(classification_report(df['label'], df['rule_pred'], digits=4))
print('规则 macro-F1:', round(f1_score(df['label'], df['rule_pred'], average='macro'), 4))

# 保存规则报告
with open(os.path.join(OUT_DIR, 'rule_classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(classification_report(df['label'], df['rule_pred'], digits=4))
    f.write(f"\nmacro-F1: {f1_score(df['label'], df['rule_pred'], average='macro'):.4f}\n")

# 规则混淆矩阵
labels_order = ['行文','职任','监督','奖惩','给付']
cm_rule = confusion_matrix(df['label'], df['rule_pred'], labels=labels_order)
pd.DataFrame(cm_rule, index=[f'真_{l}' for l in labels_order],
             columns=[f'预_{l}' for l in labels_order]).to_csv(
    os.path.join(OUT_DIR, 'confusion_matrix_rule.csv'), encoding='utf-8-sig')

# ========== 3. TF-IDF + LR，GroupKFold 5折 ==========
print('\n' + '='*60)
print('TF-IDF + LogisticRegression，GroupKFold 5折')
print('='*60)

X_text = df['evidence_clean'].fillna('').values
y = df['label'].values
groups = df['group_key'].values
weights = df['sample_weight'].values

gkf = GroupKFold(n_splits=5)
oof_pred = np.empty(len(df), dtype=object)  # out-of-fold 预测

for fold, (trn_idx, val_idx) in enumerate(gkf.split(X_text, y, groups), 1):
    # 每折单独 fit TF-IDF，避免用验证折的词表
    tfidf = TfidfVectorizer(analyzer='char', ngram_range=(1, 3),
                            min_df=2, max_features=20000)
    X_trn = tfidf.fit_transform(X_text[trn_idx])
    X_val = tfidf.transform(X_text[val_idx])

    clf = LogisticRegression(max_iter=2000, class_weight='balanced', solver='lbfgs')
    clf.fit(X_trn, y[trn_idx], sample_weight=weights[trn_idx])
    oof_pred[val_idx] = clf.predict(X_val)

    fold_f1 = f1_score(y[val_idx], oof_pred[val_idx], average='macro')
    print(f'Fold {fold}: 验证集 macro-F1 = {fold_f1:.4f}')

print('\n' + '='*60)
print('LR 汇总分类报告（out-of-fold 预测）')
print('='*60)
print(classification_report(y, oof_pred, digits=4))
print('LR macro-F1:', round(f1_score(y, oof_pred, average='macro'), 4))

# 保存LR报告
with open(os.path.join(OUT_DIR, 'lr_classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(classification_report(y, oof_pred, digits=4))
    f.write(f"\nmacro-F1: {f1_score(y, oof_pred, average='macro'):.4f}\n")

# LR混淆矩阵
cm_lr = confusion_matrix(y, oof_pred, labels=labels_order)
pd.DataFrame(cm_lr, index=[f'真_{l}' for l in labels_order],
             columns=[f'预_{l}' for l in labels_order]).to_csv(
    os.path.join(OUT_DIR, 'confusion_matrix_lr.csv'), encoding='utf-8-sig')

# ========== 4. 规则 vs LR 对比表 ==========
print('\n' + '='*60)
print('规则 vs LR 每类F1对比')
print('='*60)

from sklearn.metrics import precision_recall_fscore_support
rule_p, rule_r, rule_f1, rule_s = precision_recall_fscore_support(df['label'], df['rule_pred'], labels=labels_order, zero_division=0)
lr_p, lr_r, lr_f1, lr_s = precision_recall_fscore_support(y, oof_pred, labels=labels_order, zero_division=0)

cmp_df = pd.DataFrame({
    '类别': labels_order,
    '样本数': rule_s,
    '规则_F1': np.round(rule_f1, 4),
    'LR_F1': np.round(lr_f1, 4),
    'F1增益': np.round(lr_f1 - rule_f1, 4),
})
print(cmp_df.to_string(index=False))
cmp_df.to_csv(os.path.join(OUT_DIR, 'rule_vs_lr_comparison.csv'),
              index=False, encoding='utf-8-sig')

print('\n所有结果已保存到:', os.path.abspath(OUT_DIR))
print('文件: rule_classification_report.txt, lr_classification_report.txt,')
print('      confusion_matrix_rule.csv, confusion_matrix_lr.csv, rule_vs_lr_comparison.csv')