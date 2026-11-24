"""Export archived evidence for the current manuscript without training models.

Maintainer-only: --archive-root locates the original DOCL experiment folders.
Readers use verify_paper_results.py on the resulting portable package.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import rankdata, friedmanchisquare, f, studentized_range
from utils.records import metrics_for

METRICS = ('PR', 'ROC', 'AP')
METRIC_NAMES = {'PR': 'PR-AUC', 'ROC': 'ROC-AUC', 'AP': 'AP'}
METHODS = ('AE','VAE','DeepSVDD','DRL','DIF','DAE','DDPM','DDAE-C','DOCL')
SEEDS = (42,43,44)


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    return digest(Path(p).read_bytes())


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8', newline='\n')


def csv_read(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def csv_write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def near(a, b, context=''):
    if abs(float(a)-float(b)) > 1e-10:
        raise ValueError(f'{context}: {a} != {b}')


def aggregate(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row['dataset'],row['method']].append(row)
    datasets=[]
    for (dataset,method), cells in sorted(groups.items()):
        assert len(cells)==6 and {(r['seed'],r['bank']) for r in cells}=={(s,b) for s in SEEDS for b in 'AB'}
        result=dict(dataset=dataset,method=method)
        for metric in METRICS:
            seeds=[mean(float(r[metric]) for r in cells if r['seed']==s) for s in SEEDS]
            result.update({metric:mean(seeds),metric+'_seed_sd_pp':stdev(seeds)})
        datasets.append(result)
    summaries=[]
    for method in sorted({r['method'] for r in rows}):
        cells=[r for r in rows if r['method']==method]
        ds=[r for r in datasets if r['method']==method]
        result=dict(method=method,complete_datasets=len(ds),model_cases=len(cells)//2,score_banks=len(cells))
        for metric in METRICS:
            seeds=[mean(float(r[metric]) for r in cells if r['seed']==s) for s in SEEDS]
            result.update({metric:mean(seeds),metric+'_macro_seed_sd_pp':stdev(seeds),
                           metric+'_average_dataset_sd_pp':mean(r[metric+'_seed_sd_pp'] for r in ds),
                           **{f'{metric}_seed{s}':value for s,value in zip(SEEDS,seeds)},
                           metric+'_mean_abs_AB_gap_pp':mean(abs(float(next(r for r in cells if r['dataset']==d and r['seed']==s and r['bank']=='A')[metric])-float(next(r for r in cells if r['dataset']==d and r['seed']==s and r['bank']=='B')[metric])) for d in {r['dataset'] for r in cells} for s in SEEDS)})
        summaries.append(result)
    return datasets,summaries


def export(archive, mixed=None):
    out=ROOT/'results/paper'
    out.mkdir(parents=True,exist_ok=True)
    v3=archive/'DOCL_Search40_20261112/followup_shared_v3'
    grid=archive/'DOCL_K04_Ablation_Sensitivity_20261112'
    matched=archive/'DOCL_K04_MatchedAblation24_20261112'
    source=read(v3/'protocol.json')
    registry=csv_read(ROOT/'data/schemas/datasets.csv')
    selected={r['dataset_id'] for r in registry}
    heat=csv_read(grid/'heatmap_2d_20261116/heatmap_source.csv')
    names={r['dataset']:r['display_name'] for r in heat}
    assert selected==set(names)==set(read(grid/'protocol.json')['datasets'])
    for row in registry:
        row['display_name']=names[row['dataset_id']]
    csv_write(out/'datasets/current24.csv', sorted(registry,key=lambda r:r['display_name'].casefold()))
    old_registry=subprocess.check_output(['git','show','e23a8a1:versions/v16/reproducibility/datasets.csv'],cwd=ROOT).decode('utf-8-sig')
    full_registry=[r for r in csv.DictReader(io.StringIO(old_registry)) if r['development_52']=='1']
    csv_write(out/'datasets/full52.csv',full_registry)
    expected={ (r['method'],r['dataset'],r['seed']):r['metrics'] for r in read(v3/'final_report/all_search_per_seed_AB.json') }
    raw_records=[]
    raw_cache={}
    audits=[]
    with ExitStack() as stack:
        archives={}
        def zfile(relative):
            if relative not in archives:
                p=out/relative;p.parent.mkdir(parents=True,exist_ok=True)
                archives[relative]=stack.enter_context(zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED,compresslevel=6))
            return archives[relative]
        def audit_bundle(root,name):
            close=read(root/'final_report/closeout.json')
            assert sha(root/'protocol.json')==close['protocol_sha256']
            z=zfile(f'provenance/{name}.zip')
            z.write(root/'protocol.json','protocol.json')
            z.write(root/'final_report/closeout.json','closeout.json')
            for filename,value in close.get('files',close.get('files_sha256',{})).items():
                assert sha(root/'final_report'/filename)==value,(name,filename)
                z.write(root/'final_report'/filename,filename)
            audits.append(dict(name=name,archive=f'provenance/{name}.zip',
                               source_directory=str(root),protocol_sha256=close['protocol_sha256'],
                               closeout_sha256=sha(root/'final_report/closeout.json'),status=close['status']))
        for root,name in ((v3,'main_search'),(grid,'ablation_sensitivity'),(matched,'matched_reconstruction')):
            audit_bundle(root,name)
        splits={}
        for dataset,item in source['inputs'].items():
            for seed in SEEDS:
                entry=item['splits'][str(seed)];path=Path(entry['path'])
                assert sha(path)==entry['sha256']
                name=f'{dataset}/seed{seed}.npz'
                zfile('datasets/main_splits.zip').write(path,name)
                with np.load(path,allow_pickle=False) as a:
                    splits[dataset,seed]=(a['test_indices'],a['test_labels'])

        def raw(case_id,receipt_path,zip_name,entry,expected_metrics=None,transductive=False,override=None):
            if case_id in raw_cache:
                return raw_cache[case_id]
            receipt=read(receipt_path)
            score=Path(receipt.get('score_path',receipt.get('scores',receipt_path.parent/'scores.npz')))
            score_sha=receipt.get('score_sha256',receipt.get('artifacts',{}).get('scores.npz'))
            blob=score.read_bytes()
            assert digest(blob)==score_sha,(case_id,'score hash')
            zfile(zip_name).writestr(entry,blob)
            receipt_entry=case_id+'.json'
            zfile('provenance/receipts.zip').write(receipt_path,receipt_entry)
            if receipt.get('receipt'):
                original=Path(receipt['receipt'])
                assert sha(original)==receipt['receipt_sha256']
                zfile('provenance/receipts.zip').write(original,case_id+'.source.json')
            dataset,seed=override or (receipt.get('dataset',receipt.get('job',{}).get('dataset')),int(receipt.get('seed',receipt.get('job',{}).get('seed',0))))
            values={}; score_keys={}
            with np.load(io.BytesIO(blob),allow_pickle=False) as a:
                y=a['labels'];ids=a['test_indices']
                if transductive:
                    assert np.array_equal(ids,np.arange(len(y)))
                else:
                    te,labels=splits[dataset,seed]
                    assert np.array_equal(ids,te) and np.array_equal(y,labels),(case_id,'row IDs')
                for bank in 'AB':
                    key=next(k for k in ('scores_'+bank,'R_'+bank,'scores') if k in a.files)
                    score_keys[bank]=key
                    metric=metrics_for(y,a[key])
                    values[bank]={m:100*metric[METRIC_NAMES[m]] for m in METRICS}
                    recorded=(expected_metrics or receipt['metrics'])[bank]
                    for m in METRICS:
                        near(values[bank][m],100*recorded.get(m,recorded.get(METRIC_NAMES[m])),(case_id,bank,m))
                ident=dict(labels_sha256=digest(y.tobytes()),row_ids_sha256=digest(ids.tobytes()),rows=len(y))
            raw_records.append(dict(case_id=case_id,dataset=dataset,seed=seed,archive=zip_name,entry=entry,
                score_sha256=score_sha,source_score_path=str(score),source_receipt_path=str(receipt_path),
                receipt_entry=receipt_entry,receipt_sha256=sha(receipt_path),transductive=transductive,score_keys=score_keys,**ident))
            raw_cache[case_id]=values
            return values
        def rows_for(dataset,method,seed,case,values,**extra):
            return [dict(dataset=dataset,method=method,seed=seed,bank=b,**values[b],raw_case_id=case,**extra) for b in 'AB']

        main=[]
        for dataset in source['inputs']:
            for method in METHODS:
                archive_method='DOCL_K04' if method=='DOCL' else method
                for seed in SEEDS:
                    case=f'main/{method}/{dataset}/seed{seed}'
                    p=v3/'runs/DOCL_K04'/f'{dataset}__{seed}'/'receipt.json' if method=='DOCL' else v3/'reuse'/f'{method}__{dataset}__{seed}.json'
                    values=raw(case,p,f'raw/main/{dataset}.zip',f'{method}/seed{seed}.npz',expected[archive_method,dataset,seed])
                    main+=rows_for(dataset,method,seed,case,values,selected24=int(dataset in selected))
            print('EXPORTED main',dataset,flush=True)
        csv_write(out/'main/seed_bank.csv',main)
        main_ds,main_all=aggregate(main)
        selected_ds,main_selected=aggregate([r for r in main if r['selected24']])
        for r in main_ds:
            r['selected24']=int(r['dataset'] in selected)
        csv_write(out/'main/per_dataset.csv',main_ds)
        main_summary=[]
        for scope,rows,ds in [('full52',main_all,main_ds),('current24',main_selected,selected_ds)]:
            for r in rows:
                for metric in METRICS:
                    ranks=[];wins=0
                    for d in sorted({x['dataset'] for x in ds}):
                        scores={x['method']:x[metric] for x in ds if x['dataset']==d}
                        others=[v for m,v in scores.items() if m!=r['method']]
                        value=scores[r['method']]
                        ranks.append(1+sum(v>value for v in others)+sum(v==value for v in others)/2)
                        wins+=int(value>max(others))
                    r[metric+'_average_rank']=mean(ranks);r[metric+'_strict_wins']=wins
                main_summary.append(dict(scope=scope,**r))
        csv_write(out/'main/summary.csv',main_summary)
        old_per={(r['dataset'],r['method']):r for r in read(v3/'final_report/per_dataset.json')}
        for r in main_ds:
            old=old_per[r['dataset'],'DOCL_K04' if r['method']=='DOCL' else r['method']]
            for metric in METRICS:near(r[metric],old[metric])

        controls=('uniform','DDAE_matched','zero_margin','fixed_margin','independent_noise','gapcurriculum')
        existing=csv_read(grid/'final_report/seed_bank.csv')
        pair={f'l{l:g}_c{c:g}':(l,c) for l in read(grid/'protocol.json')['lambdas'] for c in read(grid/'protocol.json')['margins']}
        pair['uniform']=(.1,.25)
        ablation=[];sensitivity=[]
        grouped=defaultdict(list)
        for r in existing:grouped[r['arm'],r['dataset'],int(r['seed'])].append(r)
        for (arm,dataset,seed), cells in sorted(grouped.items()):
            if arm=='uniform':
                case=f'main/DOCL/{dataset}/seed{seed}'
                values=raw_cache[case]
            else:
                case=f'ablation/{arm}/{dataset}/seed{seed}' if arm in controls else f'sensitivity/{arm}/{dataset}/seed{seed}'
                p=matched/'runs'/f'{dataset}__{seed}'/'receipt.json' if arm=='DDAE_matched' else grid/'runs'/arm/f'{dataset}__{seed}'/'receipt.json'
                path=f'raw/ablation/{dataset}.zip' if arm in controls else f'raw/sensitivity/lambda_{pair[arm][0]:g}.zip'
                values=raw(case,p,path,f'{arm}/{dataset}/seed{seed}.npz')
            for cell in cells:
                for m in METRICS:near(values[cell['bank']][m],cell[m])
            if arm in controls:ablation+=rows_for(dataset,arm,seed,case,values)
            if arm in pair:
                l,c=pair[arm]
                sensitivity+=rows_for(dataset,f'l{l:g}_c{c:g}',seed,case,values,lambda_value=l,margin_scale=c)
        for name,rows in [('ablation',ablation),('sensitivity',sensitivity)]:
            ds,summary=aggregate(rows)
            csv_write(out/name/'seed_bank.csv',rows)
            csv_write(out/name/'per_dataset.csv',ds)
            csv_write(out/name/'summary.csv',summary)
        for row in heat:
            arm=f"l{float(row['lambda']):g}_c{float(row['c']):g}"
            near(mean(r['ROC'] for r in sensitivity if r['dataset']==row['dataset'] and r['method']==arm),row['AUC_ROC_percent'])
        csv_write(out/'figures/parameter_heatmap.csv',heat)
        for filename in ('heatmap_manifest.json','independent_data_audit.json','independent_pdf_cell_audit.json'):
            write(out/'provenance'/filename,read(grid/'heatmap_2d_20261116'/filename))
        roc=grid/'roc_main24'
        assert sha(roc/'roc_vertices.csv')==read(roc/'roc_vertices.audit.json')['csv_sha256']
        zfile('figures/roc_vertices.zip').write(roc/'roc_vertices.csv','roc_vertices.csv')
        write(out/'provenance/roc_vertices.audit.json',read(roc/'roc_vertices.audit.json'))
        write(out/'provenance/roc_artwork.json',read(roc/'roc_render_qa.json'))
        write(out/'provenance/critical_difference_artwork.json',read(archive/'IJAR_Paper_Writing/11_按v02整合新24_20261108/work/k04_fig3_staging/fig3_statistics.json'))

        stats={}
        selection=read(v3/'decisions/user_restored_previous24_20261112.json')
        assert set(selection['selected'])==selected
        write(out/'provenance/selected_dataset_binding.json',selection)
        # The manuscript's original interval calculation used table display order.
        statistical_order=sorted(selected,key=lambda d:names[d].lower())
        samples=np.random.default_rng(20261112).integers(0,24,size=(50000,24))
        for metric in ('ROC','PR'):
            matrix=np.array([[next(r[metric] for r in selected_ds if r['dataset']==d and r['method']==m) for m in METHODS] for d in statistical_order])
            ranks=np.array([rankdata(-row) for row in matrix]);n,k=matrix.shape
            chi,p=friedmanchisquare(*matrix.T)
            F=(n-1)*chi/(n*(k-1)-chi)
            rival=int(matrix[:,:-1].mean(0).argmax())
            delta=matrix[:,-1]-matrix[:,rival]
            stats[metric]=dict(methods=list(METHODS),datasets=statistical_order,mean_ranks=ranks.mean(0).tolist(),
                dataset_ranks=ranks.tolist(),friedman_chi2=float(chi),iman_davenport_F=float(F),
                iman_davenport_p=float(f.sf(F,k-1,(k-1)*(n-1))),kendall_W=float(chi/(n*(k-1))),
                nemenyi_CD=float(studentized_range.ppf(.95,k,np.inf)/np.sqrt(2)*np.sqrt(k*(k+1)/(6*n))),
                paired_bootstrap=dict(comparator=METHODS[rival],mean_delta_pp=float(delta.mean()),
                    random_seed=20261112,replicates=50000,percentile_95_pp=np.quantile(delta[samples].mean(1),[.025,.975]).tolist()))
        write(out/'figures/critical_difference.json',stats)

        if mixed:
            import torch
            state=read(mixed/'status.json')
            replacements={}
            recovery=mixed/'authorized_recovery'
            if (recovery/'replacement_cases.json').exists():
                assert read(recovery/'status.json')['state']=='COMPLETE_AUDIT_PENDING'
                for r in read(recovery/'replacement_cases.json'):
                    assert sha(mixed/r['receipt'])==r['receipt_sha256']
                    assert sha(mixed/r['failed_attempt'])==r['failed_attempt_sha256']
                    assert r['fresh_epochs']==100 and r['preserved_old_epochs']==100
                    replacements[r['dataset'],r['method'],r['seed']]=r
                recovery_proof=read(recovery/'proof.json')
                assert recovery_proof['status']=='PASS' and recovery_proof['protocol_sha256']==sha(mixed/'protocol.json')
                binding=read(recovery/'entry_binding.json')
                assert sha(recovery/'recover_one.py')==binding['script_sha256']
                assert sha(recovery/'authorization.json')==binding['authorization_sha256']
            assert state['state']=='TRAINING_COMPLETE_AUDIT_PENDING'
            assert state['completed']+len(replacements)==144 and state['failures']==len(replacements)
            protocol=read(mixed/'protocol.json');assert set(protocol['datasets'])==selected
            registration=read(mixed/'registration.json')
            for name,h in registration['code_hashes'].items():assert sha(mixed/'source'/name)==h
            for name,h in protocol['code_sha256'].items():assert sha(mixed/'source'/name)==h
            proof=read(mixed/'proof.json')
            assert proof['status']=='PASS' and proof['protocol_sha256']==sha(mixed/'protocol.json')
            assert {(r['device'],r['method']) for r in proof['checks']}=={(d,m) for d in ('cpu','cuda') for m in ('DOCL','DDAE-C')}
            assert all(r['epochs']==100 and r['model_optimizer_scores_bitwise_equal'] and r['serialization_pass'] for r in proof['checks'])
            mixed_rows=[]
            checkpoint_audit=[]
            for dataset in sorted(selected):
                for seed in SEEDS:
                    folder=mixed/dataset/f'seed{seed}'
                    split=read(folder/'split.json')
                    zfile('datasets/mixed_splits.zip').write(folder/'split.json',f'{dataset}/seed{seed}.json')
                    for method in ('DOCL','DDAE-C'):
                        replacement=replacements.get((dataset,method,seed))
                        p=mixed/replacement['receipt'] if replacement else folder/method/'metrics.json'
                        r=read(p)
                        assert r['protocol_sha256']==sha(mixed/'protocol.json')
                        assert sha(folder/'split.json')==r['split_sha256']
                        for artifact,h in r['artifacts'].items():assert sha(p.parent/artifact)==h
                        info=read(p.parent/'training.json')
                        assert info['epochs']==info['visits_min']==info['visits_max']==100
                        assert info['rows_per_epoch']==len(split['test_labels'])
                        assert [t['epoch'] for t in info['trace']]==list(range(1,101))
                        assert all(t['rows']==info['rows_per_epoch'] for t in info['trace'])
                        checkpoint=torch.load(p.parent/'model.pt',map_location='cpu',weights_only=True)
                        assert checkpoint['training']==info
                        expected_steps=100*((len(split['test_labels'])+split['batch_size']-1)//split['batch_size'])
                        assert info['steps']==expected_steps
                        assert {int(v['step']) for v in checkpoint['optimizer']['state'].values()}=={expected_steps}
                        assert all(torch.isfinite(v).all() for v in checkpoint['model'].values())
                        checkpoint_audit.append(dict(dataset=dataset,seed=seed,method=method,epochs=100,
                            optimizer_steps=expected_steps,model_sha256=r['artifacts']['model.pt'],
                            checkpoint_training_matches=True,all_model_values_finite=True))
                        del checkpoint
                        case=f'mixed/{method}/{dataset}/seed{seed}'
                        values=raw(case,p,f'raw/mixed/{dataset}.zip',f'{method}/seed{seed}.npz',transductive=True)
                        zfile('provenance/receipts.zip').write(p.parent/'training.json',case+'.training.json')
                        mixed_rows+=rows_for(dataset,method,seed,case,values)
            ds,summary=aggregate(mixed_rows)
            csv_write(out/'mixed/seed_bank.csv',mixed_rows);csv_write(out/'mixed/per_dataset.csv',ds);csv_write(out/'mixed/summary.csv',summary)
            for filename in ('protocol.json','environment.json','registration.json','proof.json','failures.json'):
                zfile('provenance/current24_mixed.zip').write(mixed/filename,filename)
            if (mixed/'overlap_ddae_c_check.json').exists():
                zfile('provenance/current24_mixed.zip').write(mixed/'overlap_ddae_c_check.json','overlap_ddae_c_check.json')
            if replacements:
                for name in ('authorization.json','entry_binding.json','recover_one.py','proof.json','replacement_cases.json','status.json'):
                    zfile('provenance/current24_mixed.zip').write(recovery/name,'authorized_recovery/'+name)
                for record in replacements.values():
                    zfile('provenance/current24_mixed.zip').write(mixed/record['failed_attempt'],record['failed_attempt'])
                for p in sorted((mixed/'operational_incident_20261124_cuda').iterdir()):
                    if p.is_file():zfile('provenance/current24_mixed.zip').write(p,p.relative_to(mixed).as_posix())
            write(out/'mixed/checkpoint_audit.json',checkpoint_audit)
            write(out/'mixed/closeout.json',dict(status='COMPLETE_AUDITED',model_cases=144,score_banks=288,
                datasets=24,methods=2,failures=[],protocol_sha256=sha(mixed/'protocol.json'),
                preserved_failed_attempts=list(replacements.values()),
                actual_full_training_attempts=144+len(replacements),
                actual_full_data_training_epochs=100*(144+len(replacements)),
                reference_proof_training_attempts=len(proof['checks'])+(len(recovery_proof['checks']) if replacements else 0),
                independent_metrics='sklearn and independent grouped-threshold implementation',
                files_sha256={f:sha(out/'mixed'/f) for f in ('seed_bank.csv','per_dataset.csv','summary.csv','checkpoint_audit.json')}))
        write(out/'provenance/source_audits.json',audits)
    write(out/'raw_score_index.json',raw_records)
    write(out/'coverage.json',dict(main=dict(full_pool_datasets=52,main_table_datasets=24,methods=9,model_cases=1404,score_banks=2808,failures=[],missing=[]),
        ablation=dict(datasets=24,arms=6,model_cases=432,score_banks=864,failures=[],missing=[]),
        sensitivity=dict(datasets=24,configurations=56,model_cases=4032,score_banks=8064,failures=[],missing=[]),
        mixed=dict(datasets=24,methods=2,model_cases=144,score_banks=288,failures=[],missing=[],
                   preserved_failed_attempts=len(replacements),recovered_cases=len(replacements)) if mixed else {'status':'PENDING_NEW_CURRENT24_RUN'},
        unique_raw_score_files=len(raw_records),
        note='The uniform DOCL arm and grid anchor reuse the exact main-table scores. Failed historical search attempts remain in the main_search audit archive; they are not replaced by zeros.'))
    print('PACKAGE EXPORTED',len(raw_records),'unique score files',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root',type=Path,required=True)
    parser.add_argument('--mixed-root',type=Path)
    args=parser.parse_args()
    export(args.archive_root,args.mixed_root)
