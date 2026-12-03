"""Verify portable paper results, raw scores, and the current LaTeX tables.

Default: verify every checksum and independently recompute every metric.
--seal is for maintainers after an intentional paper/results update.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from itertools import combinations
import csv
import io
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn.metrics import roc_curve
from scipy.stats import rankdata, friedmanchisquare, f, studentized_range
from scripts.export_paper_results import (read, write, sha, digest, near, csv_read,
                                         aggregate, METHODS, METRICS, METRIC_NAMES)
from utils.records import metrics_for
OUT=ROOT/'results/paper'


def table_rows(file):
    return [line.strip().split('&') for line in file.read_text(encoding='utf-8').splitlines()
            if '&' in line and line.rstrip().endswith('\\\\')]


def numbers(cell):
    return re.findall(r'(?<![a-zA-Z])\d+(?:\.\d+)?',cell.replace(',',''))


def verify(seal=False):
    if not seal:
        manifest=read(OUT/'manifest.json')
        for path,h in manifest['files_sha256'].items():
            assert sha(ROOT/path)==h,('hash',path)
    counters=defaultdict(int)
    coverage=read(OUT/'coverage.json')
    all_rows={name:csv_read(OUT/name/'seed_bank.csv') for name in ('main','ablation','sensitivity')}
    linked=defaultdict(list)
    for study,rows in all_rows.items():
        seen=set()
        for row in rows:
            row['seed']=int(row['seed'])
            key=(row['dataset'],row['method'],row['seed'],row['bank'])
            assert key not in seen,(study,'duplicate',key)
            seen.add(key);linked[row['raw_case_id']].append(row)
            for m in METRICS:row[m]=float(row[m])
        per,summary=aggregate(rows)
        exported={(r['dataset'],r['method']):r for r in csv_read(OUT/study/'per_dataset.csv')}
        assert len(per)==len(exported)
        for row in per:
            for m in METRICS:
                for suffix in ('','_seed_sd_pp'):
                    near(row[m+suffix],exported[row['dataset'],row['method']][m+suffix],(study,row['dataset'],m))
        if study!='main':
            expected={r['method']:r for r in csv_read(OUT/study/'summary.csv')}
            for row in summary:
                for k,v in row.items():
                    if k!='method':near(v,expected[row['method']][k],(study,k))
        counters['metric_rows']+=len(rows)

    selected=csv_read(OUT/'datasets/current24.csv')
    names={r['display_name']:r['dataset_id'] for r in selected}
    selected_ids=set(names.values())
    assert selected_ids=={r['dataset_id'] for r in csv_read(ROOT/'data/schemas/datasets.csv')}
    assert len(selected_ids)==24
    main=csv_read(OUT/'main/per_dataset.csv')
    by_main={(r['dataset'],r['method']):r for r in main}
    summary={(r['scope'],r['method']):r for r in csv_read(OUT/'main/summary.csv')}
    for scope,cohort in [('full52',all_rows['main']),('current24',[r for r in all_rows['main'] if r['dataset'] in selected_ids])]:
        _,aggregates=aggregate(cohort)
        for record in aggregates:
            for key,value in record.items():
                if key!='method':near(value,summary[scope,record['method']][key],(scope,record['method'],key))
    body=(ROOT/'paper/main.tex').read_text(encoding='utf-8')
    for scope,filename in [('current24','critical_difference.json'),('full52','full52_rank_comparison.json')]:
        evidence=read(OUT/'figures'/filename)
        expected_ids=selected_ids if scope=='current24' else {r['dataset'] for r in main}
        for metric,record in evidence.items():
            assert record['methods']==list(METHODS) and set(record['datasets'])==expected_ids
            a=np.array([[float(by_main[d,m][metric]) for m in METHODS] for d in record['datasets']])
            rounded=np.array([[float(f'{v:.2f}') for v in row] for row in a])
            ranks=np.array([rankdata(-row) for row in rounded])
            n,k=a.shape
            np.testing.assert_array_equal(ranks,record['dataset_ranks'])
            np.testing.assert_allclose(ranks.mean(0),record['mean_ranks'])
            chi,p=friedmanchisquare(*rounded.T)
            near(chi,record['friedman_chi2'])
            np.testing.assert_allclose(p,record['friedman_p'],rtol=1e-10,atol=0)
            assert record['alpha']==.1 and record['friedman_df']==k-1
            se=np.sqrt(k*(k+1)/(6*n))
            near(studentized_range.ppf(.9,k,np.inf)*se/np.sqrt(2), record['nemenyi_CD'])
            pairs=record['all_pairs']
            assert {(r['first'],r['second']) for r in pairs}==set(combinations(METHODS,2)) and len(pairs)==36
            for pair in pairs:
                i,j=METHODS.index(pair['first']),METHODS.index(pair['second'])
                diff=(ranks[:,i]-ranks[:,j]).mean()
                near(diff,pair['rank_difference'])
                prob=studentized_range.sf(abs(diff)*np.sqrt(2)/se,k,np.inf)
                np.testing.assert_allclose(prob,pair['p_adjusted'],rtol=1e-5,atol=1e-14)
                assert (abs(diff)>record['nemenyi_CD'])==pair['significant']
            for j,m in enumerate(METHODS):
                near(ranks[:,j].mean(),summary[scope,m][metric+'_average_rank'])
                wins=np.sum(a[:,j]>np.delete(a,j,axis=1).max(axis=1))
                near(wins,summary[scope,m][metric+'_strict_wins'])
            if scope=='current24':
                assert p<1e-15 and 'p<10^{-15}' in body
                assert f"{record['nemenyi_CD']:.4f}" in body
            significant_rivals={r['first'] if r['second']=='DOCL' else r['second']
                                for r in pairs if 'DOCL' in (r['first'],r['second']) and r['significant']}
            assert significant_rivals=={'VAE','DeepSVDD','DIF','DDPM','DDAE-C'}
            counters['dataset_rank_analyses']+=1
    main_tables=table_rows(ROOT/'paper/tables/main_results.tex')
    metric='ROC'
    for fields in main_tables:
        label=fields[0].strip()
        if label=='Datasets':continue
        if label in names:
            for m,cell in zip(METHODS,fields[1:]):
                r=by_main[names[label],m]
                expected=[f'{float(r[metric]):.2f}',f'{float(r[metric+"_seed_sd_pp"]):.2f}']
                assert numbers(cell)==expected,('main cell',metric,label,m,numbers(cell),expected)
                scores=[float(by_main[names[label],mm][metric]) for mm in METHODS]
                rank=sorted(set(scores),reverse=True).index(float(r[metric]))+1
                assert ('\\textbf' in cell)==(rank==1),(metric,label,m,'bold')
                assert ('\\underline' in cell)==(rank==2),(metric,label,m,'underline')
                counters['main_table_cells']+=1
        elif label in ('Average','Average rank','Wins','Average std'):
            suffix={'Average':'','Average rank':'_average_rank','Wins':'_strict_wins','Average std':'_average_dataset_sd_pp'}[label]
            decimals={'Average':2,'Average rank':3,'Wins':0,'Average std':2}[label]
            for m,cell in zip(METHODS,fields[1:]):
                assert numbers(cell)==[f'{float(summary["current24",m][metric+suffix]):.{decimals}f}'],(metric,label,m)
                counters['main_summary_cells']+=1
            if label=='Average std':metric='PR'
    reg={r['dataset_id']:r for r in selected}
    for fields in table_rows(ROOT/'paper/tables/datasets.tex'):
        label=fields[1].strip()
        if label not in names:continue
        r=reg[names[label]]
        filename=r['upstream_object'].rsplit('/',1)[-1]
        assert fields[0].strip()==r'\nolinkurl{'+filename+'}',('dataset source filename',label)
        expected=[str(r[k]) for k in ('rows','features','anomaly_rows')]+[f"{100*int(r['anomaly_rows'])/int(r['rows']):.2f}"]
        assert [numbers(c)[0] for c in fields[2:]]==expected,('dataset counts',label)
        counters['dataset_table_rows']+=1
    ablation={r['method']:r for r in csv_read(OUT/'ablation/summary.csv')}
    arms={'Reconstruction only':'DDAE_matched','Full DOCL':'uniform'}
    arm_rows=table_rows(ROOT/'paper/tables/ablation.tex')[1:]
    assert [fields[0].strip() for fields in arm_rows]==list(arms)
    for label,roc_cell,pr_cell in arm_rows:
        method=arms[label.strip()]
        r=ablation[method]
        for m,cell in zip(('ROC','PR'),(roc_cell,pr_cell)):
            assert numbers(cell)==[f'{float(r[m]):.2f}',f'{float(r[m+"_macro_seed_sd_pp"]):.2f}'],('ablation',method,m)
            best=max(float(ablation[arm][m]) for arm in arms.values())
            assert ('\\textbf' in cell)==(float(r[m])==best)
            counters['ablation_table_cells']+=1
    grid={(r['dataset'],r['method']):r for r in csv_read(OUT/'sensitivity/per_dataset.csv')}
    for cell in csv_read(OUT/'figures/parameter_heatmap.csv'):
        arm=f"l{float(cell['lambda']):g}_c{float(cell['c']):g}"
        near(cell['AUC_ROC_percent'],grid[cell['dataset'],arm]['ROC'],'heatmap')
        counters['heatmap_cells']+=1
    assert counters['heatmap_cells']==24*56
    artwork={r['name']:r for r in read(ROOT/'paper/figures/sources.json')['figures']}
    for name,record in artwork.items():
        assert sha(ROOT/'paper/figures'/f'{name}.svg')==record['svg_sha256']
    assert artwork['parameter_sensitivity']['original_pdf_sha256']==read(OUT/'provenance/heatmap_manifest.json')['outputs']['pdf']
    if 'data_sha256' in artwork['parameter_sensitivity']:
        assert artwork['parameter_sensitivity']['data_sha256']==sha(OUT/'figures/parameter_heatmap.csv')
    assert artwork['critical_difference']['historical_pdf_sha256']==read(OUT/'provenance/critical_difference_artwork.json')['files_sha256']['pdf']
    assert artwork['roc_curves']['original_pdf_sha256'] in read(OUT/'provenance/roc_artwork.json')['artifacts_sha256'].values()
    assert artwork['critical_difference']['data_sha256']==sha(OUT/'figures/critical_difference.json')
    counters['bound_figure_sources']=4

    with ExitStack() as stack:
        opened={}
        def z(path):
            if path not in opened:opened[path]=stack.enter_context(zipfile.ZipFile(OUT/path))
            return opened[path]
        for audit in read(OUT/'provenance/source_audits.json'):
            archive=z(audit['archive'])
            close=json.loads(archive.read('closeout.json'))
            assert digest(archive.read('protocol.json'))==close['protocol_sha256']
            assert digest(archive.read('closeout.json'))==audit['closeout_sha256']
            for name,h in close.get('files',close.get('files_sha256',{})).items():assert digest(archive.read(name))==h
        curve_rows=defaultdict(list)
        data=z('figures/roc_vertices.zip').read('roc_vertices.csv')
        assert digest(data)==read(OUT/'provenance/roc_vertices.audit.json')['csv_sha256']
        for r in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
            method='DOCL' if r['method']=='DOCL_K04' else r['method']
            curve_rows[r['dataset'],method].append((float(r['fpr']),float(r['tpr'])))
        raw=read(OUT/'raw_score_index.json')
        assert {r['case_id'] for r in raw}==set(linked)
        for r in raw:
            blob=z(r['archive']).read(r['entry'])
            assert digest(blob)==r['score_sha256']
            assert digest(z('provenance/receipts.zip').read(r['receipt_entry']))==r['receipt_sha256']
            with np.load(io.BytesIO(blob),allow_pickle=False) as a:
                ids,y=a['test_indices'],a['labels']
                assert digest(ids.tobytes())==r['row_ids_sha256'] and digest(y.tobytes())==r['labels_sha256']
                assert not r['transductive']
                with np.load(io.BytesIO(z('datasets/main_splits.zip').read(f"{r['dataset']}/seed{r['seed']}.npz")),allow_pickle=False) as split:
                    assert np.array_equal(ids,split['test_indices']) and np.array_equal(y,split['test_labels'])
                for bank in 'AB':
                    s=a[r['score_keys'][bank]]
                    metrics=metrics_for(y,s)
                    for cell in linked[r['case_id']]:
                        if cell['bank']==bank:
                            for m in METRICS:near(100*metrics[METRIC_NAMES[m]],cell[m],(r['case_id'],bank,m))
                    if r['case_id'].startswith('main/') and r['seed']==42 and r['dataset'] in selected_ids and bank=='A':
                        method=r['case_id'].split('/')[1]
                        fpr,tpr,_=roc_curve(y,s,drop_intermediate=False)
                        assert np.array_equal(np.column_stack([fpr,tpr]),np.array(curve_rows[r['dataset'],method]))
                        counters['roc_curves']+=1
            counters['raw_score_files']+=1
            if counters['raw_score_files']%1000==0:print('VERIFIED raw scores',counters['raw_score_files'],flush=True)
    assert counters['roc_curves']==216 and counters['main_table_cells']==432
    assert counters['main_summary_cells']==72 and counters['dataset_table_rows']==24 and counters['ablation_table_cells']==4
    report=dict(status='PASS',
                checks=dict(counters),independent_metrics='sklearn + grouped-threshold implementation',
                tolerance_metric_percentage_points=1e-10,
                raw_scores_and_row_ids=True,latex_numeric_cells=True,roc_vertices_exact=True)
    if seal:
        write(OUT/'verification.json',report)
        bound=[*sorted(OUT.rglob('*')),ROOT/'paper/main.tex',*sorted((ROOT/'paper/tables').glob('*.tex')),
               *sorted((ROOT/'paper/figures').glob('*.svg')),ROOT/'paper/figures/sources.json',
               ROOT/'scripts/verify_paper_results.py',ROOT/'scripts/export_paper_results.py',
               ROOT/'scripts/rank_comparisons.py',ROOT/'paper/tools/render_rank_comparison.py',
               ROOT/'paper/tools/render_parameter_sensitivity.py',
               ROOT/'utils/records.py',ROOT/'docl_fixed_params.json']
        files={p.relative_to(ROOT).as_posix():sha(p) for p in bound if p.is_file() and p.name!='manifest.json'}
        write(OUT/'manifest.json',dict(status=report['status'],manuscript='paper/main.tex',files_sha256=files))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal',action='store_true')
    a=parser.parse_args();verify(a.seal)
