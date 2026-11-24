"""Verify portable paper results, raw scores, and the current LaTeX tables.

Default: verify every checksum and independently recompute every metric.
--seal is for maintainers after an intentional paper/results update.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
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


def verify(seal=False, allow_pending=False):
    if not seal:
        manifest=read(OUT/'manifest.json')
        for path,h in manifest['files_sha256'].items():
            assert sha(ROOT/path)==h,('hash',path)
    counters=defaultdict(int)
    coverage=read(OUT/'coverage.json')
    if not allow_pending:
        assert 'status' not in coverage['mixed'], 'Current24 mixed study has not been exported'
    all_rows={name:csv_read(OUT/name/'seed_bank.csv') for name in ('main','ablation','sensitivity')}
    if (OUT/'mixed/seed_bank.csv').exists():all_rows['mixed']=csv_read(OUT/'mixed/seed_bank.csv')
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
    for metric,record in read(OUT/'figures/critical_difference.json').items():
        a=np.array([[float(by_main[d,m][metric]) for m in record['methods']] for d in record['datasets']])
        ranks=np.array([rankdata(-row) for row in a])
        np.testing.assert_array_equal(ranks,record['dataset_ranks'])
        np.testing.assert_allclose(ranks.mean(0),record['mean_ranks'],atol=1e-12,rtol=0)
        chi=friedmanchisquare(*a.T).statistic;n,k=a.shape
        F=(n-1)*chi/(n*(k-1)-chi)
        near(F,record['iman_davenport_F']);near(f.sf(F,k-1,(k-1)*(n-1)),record['iman_davenport_p'])
        near(chi/(n*(k-1)),record['kendall_W'])
        near(studentized_range.ppf(.95,k,np.inf)*np.sqrt(k*(k+1)/(12*n)),record['nemenyi_CD'])
        j=int(a[:,:-1].mean(0).argmax());boot=record['paired_bootstrap']
        assert record['methods'][j]==boot['comparator']
        samples=np.random.default_rng(boot['random_seed']).integers(0,n,size=(boot['replicates'],n))
        delta=a[:,-1]-a[:,j]
        np.testing.assert_allclose(np.quantile(delta[samples].mean(1),[.025,.975]),boot['percentile_95_pp'],atol=1e-10,rtol=0)
        body=(ROOT/'paper/main.tex').read_text(encoding='utf-8')
        assert f'{F:.3f}' in body and f"{record['kendall_W']:.3f}" in body and f"{record['nemenyi_CD']:.4f}" in body
        interval=', '.join(f'{v:.2f}' for v in boot['percentile_95_pp'])
        assert '['+interval+']' in body,('bootstrap interval in text',metric)
        for j,m in enumerate(record['methods']):
            near(ranks[:,j].mean(),summary['current24',m][metric+'_average_rank'])
            wins=sum(float(by_main[d,m][metric])>max(float(by_main[d,o][metric]) for o in METHODS if o!=m) for d in selected_ids)
            near(wins,summary['current24',m][metric+'_strict_wins'])
        counters['rank_and_interval_analyses']+=1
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
        label=fields[0].strip()
        if label not in names:continue
        r=reg[names[label]]
        expected=[str(r[k]) for k in ('rows','features','anomaly_rows')]+[f"{100*int(r['anomaly_rows'])/int(r['rows']):.2f}"]
        assert [numbers(c)[0] for c in fields[1:]]==expected,('dataset counts',label)
        counters['dataset_table_rows']+=1
    ablation={r['method']:r for r in csv_read(OUT/'ablation/summary.csv')}
    arms={'Reconstruction only':'DDAE_matched','DOCL, zero margin':'zero_margin',
          'DOCL, fixed margin':'fixed_margin','DOCL, independent noise':'independent_noise',
          'DOCL, curriculum':'gapcurriculum','DOCL, uniform':'uniform'}
    for fields in table_rows(ROOT/'paper/tables/ablation.tex'):
        if fields[1].strip() not in arms:continue
        r=ablation[arms[fields[1].strip()]]
        for m,cell in zip(('ROC','PR'),fields[2:]):
            assert numbers(cell)==[f'{float(r[m]):.2f}',f'{float(r[m+"_macro_seed_sd_pp"]):.2f}'],('ablation',r['method'],m)
            counters['ablation_table_cells']+=1
    if 'mixed' in all_rows:
        mix={r['method']:r for r in csv_read(OUT/'mixed/summary.csv')}
        for fields in table_rows(ROOT/'paper/tables/mixed_training.tex'):
            method=fields[0].strip()
            if method not in mix:continue
            for m,cell in zip(('ROC','PR','AP'),fields[1:]):
                assert numbers(cell)==[f'{float(mix[method][m]):.2f}'],('mixed',method,m)
                assert ('\\textbf' in cell)==(float(mix[method][m])==max(float(r[m]) for r in mix.values()))
                counters['mixed_table_cells']+=1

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
    assert artwork['critical_difference']['original_pdf_sha256']==read(OUT/'provenance/critical_difference_artwork.json')['files_sha256']['pdf']
    assert artwork['roc_curves']['original_pdf_sha256'] in read(OUT/'provenance/roc_artwork.json')['artifacts_sha256'].values()
    counters['bound_figure_sources']=4

    with ExitStack() as stack:
        opened={}
        def z(path):
            if path not in opened:opened[path]=stack.enter_context(zipfile.ZipFile(OUT/path))
            return opened[path]
        if 'mixed' in all_rows:
            close=read(OUT/'mixed/closeout.json')
            assert close['status']=='COMPLETE_AUDITED' and close['model_cases']==144 and close['score_banks']==288
            assert close['failures']==[] and coverage['mixed']['missing']==[]
            archive=z('provenance/current24_mixed.zip')
            assert digest(archive.read('protocol.json'))==close['protocol_sha256']
            for name,h in close['files_sha256'].items():assert sha(OUT/'mixed'/name)==h
            proof=json.loads(archive.read('proof.json'))
            assert proof['status']=='PASS' and proof['protocol_sha256']==close['protocol_sha256']
            checkpoint_audit=read(OUT/'mixed/checkpoint_audit.json')
            assert {(r['dataset'],r['method'],r['seed']) for r in checkpoint_audit}=={(d,m,s) for d in selected_ids for m in ('DOCL','DDAE-C') for s in (42,43,44)}
            assert all(r['epochs']==100 and r['checkpoint_training_matches'] and r['all_model_values_finite'] for r in checkpoint_audit)
            for attempt in close['preserved_failed_attempts']:
                assert digest(archive.read(attempt['failed_attempt']))==attempt['failed_attempt_sha256']
                assert attempt['preserved_old_epochs']==attempt['fresh_epochs']==100
            assert close['actual_full_training_attempts']==144+len(close['preserved_failed_attempts'])
            counters['mixed_checkpoint_audit_records']=len(checkpoint_audit)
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
                if r['transductive']:
                    split=json.loads(z('datasets/mixed_splits.zip').read(f"{r['dataset']}/seed{r['seed']}.json"))
                    assert split['train_indices']==split['test_indices']==list(range(len(y)))
                    assert np.array_equal(y,split['test_labels'])
                else:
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
    assert counters['main_summary_cells']==72 and counters['dataset_table_rows']==24 and counters['ablation_table_cells']==12
    report=dict(status='PASS' if 'mixed' in all_rows else 'PREPARED_MIXED_PENDING',
                checks=dict(counters),independent_metrics='sklearn + grouped-threshold implementation',
                tolerance_metric_percentage_points=1e-10,
                raw_scores_and_row_ids=True,latex_numeric_cells=True,roc_vertices_exact=True)
    if seal:
        write(OUT/'verification.json',report)
        bound=[*sorted(OUT.rglob('*')),ROOT/'paper/main.tex',*sorted((ROOT/'paper/tables').glob('*.tex')),
               *sorted((ROOT/'paper/figures').glob('*.svg')),ROOT/'paper/figures/sources.json',
               ROOT/'scripts/verify_paper_results.py',ROOT/'scripts/export_paper_results.py',
               ROOT/'scripts/run_mixed_robustness.py',ROOT/'tests/mixed_reference.py',
               ROOT/'utils/records.py',ROOT/'docl_fixed_params.json']
        files={p.relative_to(ROOT).as_posix():sha(p) for p in bound if p.is_file() and p.name!='manifest.json'}
        write(OUT/'manifest.json',dict(status=report['status'],manuscript='paper/main.tex',files_sha256=files))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--allow-pending',action='store_true')
    a=parser.parse_args();verify(a.seal,a.allow_pending)
