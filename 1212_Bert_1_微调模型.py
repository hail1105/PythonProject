# 古汉语BERT微调，CPU训练，冻结底层6层，加权CE处理类别不均衡
import os, time, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# ========== 配置 ==========
MODEL_NAME = 'hfl/chinese-roberta-wwm-ext'
MAX_LEN = 64
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
DATA_PATH = '关系表_MLready.csv'
OUT_DIR = 'results'
SAMPLE_LIMIT = None   # 先设500跑通，再改None全量
os.makedirs(OUT_DIR, exist_ok=True)

# CPU线程调优：8845HS 8核16线程
torch.set_num_threads(8)
device = torch.device('cpu')
print('设备:', device, '| CPU线程:', torch.get_num_threads())

# ========== 数据 ==========
df = pd.read_csv(DATA_PATH)
df = df[df['is_noise'] == 0].copy()
df['label'] = df['rel_type_fixed'].replace({'考课': '监督'})
labels_order = ['行文', '职任', '监督', '奖惩', '给付']
label2id = {l: i for i, l in enumerate(labels_order)}
df['label_id'] = df['label'].map(label2id)

if SAMPLE_LIMIT:
    df = df.sample(n=min(SAMPLE_LIMIT, len(df)), random_state=1).reset_index(drop=True)
    print(f'样本限制: {len(df)}')

# 单折GroupShuffleSplit，按group_key分组，80/20
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=1)
trn_idx, val_idx = next(gss.split(df, groups=df['group_key']))
trn_df = df.iloc[trn_idx].reset_index(drop=True)
val_df = df.iloc[val_idx].reset_index(drop=True)
print(f'训练: {len(trn_df)}, 验证: {len(val_df)}')
print('训练集分布:'); print(trn_df['label'].value_counts())

# ========== Dataset ==========
class JianDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx], truncation=True, padding='max_length',
            max_length=self.max_len, return_tensors='pt'
        )
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

print('加载tokenizer和模型...')
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=5
).to(device)

# 冻结embeddings和前6层
for p in model.bert.embeddings.parameters():
    p.requires_grad = False
for layer in model.bert.encoder.layer[:6]:
    for p in layer.parameters():
        p.requires_grad = False

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f'可训练参数: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)')

trn_ds = JianDataset(trn_df['evidence_clean'].fillna('').values,
                     trn_df['label_id'].values, tokenizer, MAX_LEN)
val_ds = JianDataset(val_df['evidence_clean'].fillna('').values,
                     val_df['label_id'].values, tokenizer, MAX_LEN)
trn_loader = DataLoader(trn_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=0)

# ========== 加权CE处理不均衡 ==========
class_weights = compute_class_weight('balanced',
                                     classes=np.arange(5),
                                     y=trn_df['label_id'].values)
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
print('类别权重:', class_weights.numpy().round(3))
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR, weight_decay=0.01
)
total_steps = len(trn_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer, int(0.1 * total_steps), total_steps
)

# ========== 训练 ==========
print(f'\n开始训练: {EPOCHS} epochs, {len(trn_loader)} steps/epoch')
for epoch in range(EPOCHS):
    model.train()
    t0 = time.time()
    total_loss = 0
    for step, batch in enumerate(trn_loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step(); optimizer.zero_grad()

        total_loss += loss.item()
        if (step + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f'  Epoch {epoch+1} step {step+1}/{len(trn_loader)} '
                  f'loss={loss.item():.4f} 耗时={elapsed:.0f}s')

    print(f'Epoch {epoch+1} 平均loss: {total_loss/len(trn_loader):.4f}, '
          f'总耗时: {time.time()-t0:.0f}s')

# ========== 验证 ==========
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for batch in val_loader:
        logits = model(
            input_ids=batch['input_ids'].to(device),
            attention_mask=batch['attention_mask'].to(device)
        ).logits
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(batch['labels'].numpy())

print('\n' + '='*60)
print('BERT 验证集分类报告')
print('='*60)
print(classification_report(all_labels, all_preds,
                            target_names=labels_order, digits=4, zero_division=0))
bert_f1 = f1_score(all_labels, all_preds, average='macro')
print('BERT macro-F1:', round(bert_f1, 4))

with open(os.path.join(OUT_DIR, 'bert_classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(classification_report(all_labels, all_preds,
                                  target_names=labels_order, digits=4, zero_division=0))
    f.write(f"\nmacro-F1: {bert_f1:.4f}\n")

cm = confusion_matrix(all_labels, all_preds)
pd.DataFrame(cm, index=[f'真_{l}' for l in labels_order],
             columns=[f'预_{l}' for l in labels_order]).to_csv(
    os.path.join(OUT_DIR, 'confusion_matrix_bert.csv'), encoding='utf-8-sig')

print('\n结果已保存到:', os.path.abspath(OUT_DIR))