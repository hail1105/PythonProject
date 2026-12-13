import pandas as pd
df = pd.read_csv('关系表_MLready.csv')
df = df[df.is_noise==0].copy()
df['rel_type_fixed'] = df['rel_type_fixed'].replace({'考课':'监督'})

def rule_baseline(t):
    if t.startswith('出') or t.startswith('入'): return '给付'
    if any(k in t for k in ['赐劳','夺劳','罚金','免为庶人','弃市','购赏','赐爵']): return '奖惩'
    if any(k in t for k in ['行塞','验问','劾','责问','收责','拘校','课']): return '监督'
    if any(k in t for k in ['隧长','候长','候史','令史','尉史','士吏','掾','丞','尉','啬夫','千人','都尉']) and len(t)<=6: return '职任'
    return '行文'

df['rule_pred'] = df['evidence_clean'].apply(rule_baseline)
print(pd.crosstab(df['rel_type_fixed'], df['rule_pred']))
print('规则准确率:', (df['rule_pred']==df['rel_type_fixed']).mean())