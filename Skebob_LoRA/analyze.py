"""Summarize real evaluation logs; generate tables, error analysis, and report draft."""
import argparse
import csv
import json
from pathlib import Path
import math
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from input_data import sha256
ROOT=Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))


def kind(piece):
    p=piece.replace('▁','').strip()
    if any(c.isdigit() for c in p): return 'с цифрами'
    if p and all(not c.isalnum() for c in p): return 'пунктуация/символы'
    if p and p[0].isupper(): return 'начинающиеся с заглавной'
    return 'прочие'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['native','common-fp32'],default='native')
    p.add_argument('--data',type=Path,default=ROOT/'evaluation_data')
    p.add_argument('--results',type=Path,default=ROOT/'evaluation_results')
    args=p.parse_args(); folder=args.results/args.mode
    run=json.loads((folder/'run.json').read_text()); manifest=json.loads((args.data/'manifest.json').read_text())
    if run['manifest_sha256']!=sha256(args.data/'manifest.json') or run['mode']!=args.mode: raise ValueError('Run/manifest mismatch')
    records={(r['method'],r['split']):r for r in run['metrics']}
    methods=['base','lora','qlora']; splits=['validation','test']
    perf={r['method']:r for r in read_csv(ROOT/'performance.csv')}
    for key in [(m,s) for m in methods for s in splits]:
        r=records[key]
        if r['target_tokens']!=manifest['splits'][key[1]]['target_tokens'] or not math.isclose(math.exp(r['loss']),r['perplexity']): raise ValueError('Metric mismatch')
    lines=['# Результаты оценки качества', '',f'Режим оценки: {args.mode}.', '', '| Модель | Validation Loss | Validation PPL | Test Loss | Test PPL |', '|---|---:|---:|---:|---:|']
    for m in methods:
        v,t=(records[m,s] for s in splits)
        lines.append(f"| {m} | {v['loss']:.4f} | {v['perplexity']:.2f} | {t['loss']:.4f} | {t['perplexity']:.2f} |")
    lines+=['','## Сравнение качества','']
    for s in splits:
        l,q,b=(records[m,s] for m in ['lora','qlora','base'])
        winner='LoRA' if l['loss']<q['loss'] else ('QLoRA' if q['loss']<l['loss'] else 'равенство')
        lines.append(f"- {s}: {manifest['splits'][s]['examples']} примеров, {l['target_tokens']} целевых токенов. LoRA – изменение loss относительно базы {l['loss']-b['loss']:+.4f}; QLoRA – {q['loss']-b['loss']:+.4f}. Меньший loss: {winner}. QLoRA − LoRA: {q['loss']-l['loss']:+.4f} нат/токен; относительное изменение PPL {100*(q['perplexity']/l['perplexity']-1):+.2f}%.")
    lines+=['','## Анализ ошибок на validation','', 'Категории эвристические: части токенов с цифрами, символы, начальная заглавная буква и остальные. Это не лингвистическая разметка. Top-1 — вспомогательная метрика.','', '| Категория | Токенов | LoRA loss | QLoRA loss | LoRA top-1 | QLoRA top-1 |','|---|---:|---:|---:|---:|---:|']
    l=read_csv(folder/'lora_validation_tokens.csv'); q=read_csv(folder/'qlora_validation_tokens.csv')
    keys=['example_index','source_row','position','target_id']
    if len(l)!=len(q) or any(tuple(a[k] for k in keys)!=tuple(b[k] for k in keys) for a,b in zip(l,q)): raise ValueError('Different evaluation positions')
    groups={}
    for a,b in zip(l,q): groups.setdefault(kind(a['target_piece']),[]).append((float(a['nll']),float(b['nll']),int(a['correct']),int(b['correct'])))
    stats=[]
    for k,vals in groups.items():
        mean=np.mean(vals,axis=0); stats.append((k,len(vals),*mean))
        lines.append(f'| {k} | {len(vals)} | {mean[0]:.4f} | {mean[1]:.4f} | {100*mean[2]:.2f}% | {100*mean[3]:.2f}% |')
    lines+=['','## Наиболее различающиеся примеры','', 'Положительная разница означает, что QLoRA предсказывает данный фрагмент хуже. Номера строк относятся к оригинальному validation (нумерация с нуля).','', '| Строка | LoRA loss | QLoRA loss | Δ loss |','|---|---:|---:|---:|']
    le=read_csv(folder/'lora_validation_examples.csv'); qe=read_csv(folder/'qlora_validation_examples.csv')
    if len(le)!=len(qe) or any(a['source_row']!=b['source_row'] for a,b in zip(le,qe)): raise ValueError('Different rows')
    pairs=[(a,b,float(b['mean_nll'])-float(a['mean_nll'])) for a,b in zip(le,qe)]
    pairs.sort(key=lambda x:abs(x[2]),reverse=True)
    for a,b,d in pairs[:5]: lines.append(f"| {a['source_row']} | {float(a['mean_nll']):.4f} | {float(b['mean_nll']):.4f} | {d:+.4f} |")
    with (folder/'largest_token_differences.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['source_row','position','target_piece','lora_prediction','qlora_prediction','lora_nll','qlora_nll','delta_nll'])
        for a,b in sorted(zip(l,q),key=lambda ab:abs(float(ab[1]['nll'])-float(ab[0]['nll'])),reverse=True)[:50]:
            w.writerow([a['source_row'],a['position'],a['target_piece'],a['predicted_piece'],b['predicted_piece'],a['nll'],b['nll'],float(b['nll'])-float(a['nll'])])
    lines+=['','См. `largest_token_differences.csv` и `*_validation_examples.csv` для ручного просмотра характерных ошибок. При чтении нужно учитывать субсловную токенизацию. Один запуск не доказывает статистическую значимость отличий.']
    if args.mode=='native':
        lines+=['','## Общая таблица для команды','', '| Метод | Validation Loss | Validation PPL | Время обучения, с | Пик allocated VRAM, МиБ |','|---|---:|---:|---:|---:|']
        for m in ['lora','qlora']:
            r=records[m,'validation']; a=perf[m]; lines.append(f"| {m} | {r['loss']:.4f} | {r['perplexity']:.2f} | {float(a['training_seconds']):.2f} | {float(a['peak_vram_mib']):.2f} |")
    (folder/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(len(methods)); width=.35
    for i,s in enumerate(splits): ax.bar(x+(i-.5)*width,[records[m,s]['loss'] for m in methods],width,label=s)
    ax.set_xticks(x,['Base','LoRA','QLoRA']); ax.set_ylabel('Cross-entropy (nat/token)'); ax.legend(); fig.tight_layout(); fig.savefig(folder/'loss_comparison.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));
    for i,s in enumerate(splits): ax.bar(x+(i-.5)*width,[records[m,s]['perplexity'] for m in methods],width,label=s)
    ax.set_xticks(x,['Base','LoRA','QLoRA']); ax.set_ylabel('Perplexity'); ax.legend(); fig.tight_layout(); fig.savefig(folder/'ppl_comparison.png',dpi=180); plt.close(fig)
    # Compact section 2 with measured values; preserve methodological limits.
    v_l,v_q=(records[m,'validation'] for m in ['lora','qlora']); t_l,t_q=(records[m,'test'] for m in ['lora','qlora']); base=records['base','validation']
    hardest=max((r for r in stats if r[1]>=20),key=lambda r:(r[2]+r[3])/2,default=None)
    text=(ROOT/'report_section_2.md').read_text(encoding='utf-8')
    text=text.replace('**[РЕЗУЛЬТАТЫ ПОСЛЕ ЗАПУСКА]**',f"В режиме {args.mode} получены следующие показатели: validation loss/PPL исходной модели — {base['loss']:.4f}/{base['perplexity']:.2f}, LoRA — {v_l['loss']:.4f}/{v_l['perplexity']:.2f}, QLoRA — {v_q['loss']:.4f}/{v_q['perplexity']:.2f}. На test показатели LoRA составили {t_l['loss']:.4f}/{t_l['perplexity']:.2f}, QLoRA — {t_q['loss']:.4f}/{t_q['perplexity']:.2f}. Разность validation loss (QLoRA − LoRA) равна {v_q['loss']-v_l['loss']:+.4f} нат/токен. " + (f"Среди эвристических категорий с ≥20 позициями наибольшая средняя ошибка двух моделей наблюдалась у токенов категории «{hardest[0]}» ({hardest[1]} позиций; loss {hardest[2]:.4f} и {hardest[3]:.4f})." if hardest else 'Для качественной классификации ошибок требуется ручная проверка примеров.'))
    text=text.replace('[N_val]',str(manifest['splits']['validation']['examples'])).replace('[N_test]',str(manifest['splits']['test']['examples']))
    if args.mode!='native': text=text.replace('Основное сравнение проводится в режимах FP16 и NF4 с вычислениями FP16 соответственно.','Дополнительное сравнение проводится на общей базе FP32; оно не измеряет качество инференса NF4.').replace('Исходная модель без обученной поправки служит контрольной точкой FP16.','Исходная модель без обученной поправки служит контрольной точкой FP32.')
    (folder/'report_section_2_measured.md').write_text(text,encoding='utf-8')
    print('\n'.join(lines[:10])); print('Saved analysis, graphs and draft report:',folder)

if __name__=='__main__': main()
