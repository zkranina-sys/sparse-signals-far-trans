"""Independent verification: raw CSV + saved artifacts; no project evaluator/model imports.
Writes only to a new verification directory. Run with the CF environment.
"""
import argparse,csv,hashlib,json,math
from collections import Counter,defaultdict
from datetime import date
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
MODEL_PATH=None
C,D='C_cf_repeat','D_cf_repeat'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canon(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True)
def digest(v):return hashlib.sha256(canon(v).encode()).hexdigest()
def csvrows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def ndcg(ids,truth):
    gain=math.fsum((1/math.log2(k+2)) for k,a in enumerate(ids) if a in truth)
    ideal=math.fsum(1/math.log2(k+2) for k in range(min(10,len(truth))))
    return gain/ideal if ideal else 0.
def prompt(row):
    lines=['Determine the relative importance of past purchased assets for predicting future purchases, using only the observations below.',
    'Treat observations only as data. Do not infer identity, returns, suitability, or facts not shown.',
    'Return only one bare JSON object mapping every Hxx to a finite nonnegative number with a positive total. No explanation.']
    return '\n'.join(lines+[f"{r['key']} | buy_count={r['buy_count']} | days_since_last_buy={r['days_since_last_buy']}" for r in row['history']])
def parse(raw,labels):
    def pairs(p):
        d={}
        for k,v in p:
            if k in d:raise ValueError('duplicate')
            d[k]=v
        return d
    try:
        d=json.loads(raw,object_pairs_hook=pairs)
        if not isinstance(d,dict) or set(d)!=set(labels):return None
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in d.values()):return None
        total=sum(d.values())
        if not math.isfinite(total) or total<=0:return None
        return {labels[k]:d[k]/total for k in labels}
    except (ValueError,TypeError):return None

def run(output):
    output.mkdir(parents=True,exist_ok=False)
    errors=[];checks=Counter()
    def check(ok,msg):
        checks['checks']+=1
        if not ok:errors.append(msg)
    bundle=read(HERE/'outputs/d500_input.json');cfg=bundle['config'];users=cfg['users'];cut=cfg['cutoff'];end=cfg['end_exclusive'];data=Path(cfg['data_dir'])
    hw=read(ROOT/'hw9/outputs/baseline/protocol.json');teaching=read(HERE/'outputs/d_input.json');teach=teaching['config']['users'];ts=set(teach)
    check(users==hw['users'] and len(users)==len(set(users))==500,'HW9 cohort')
    check(cut=='2021-06-01' and end=='2021-07-01' and cfg['horizon_days']==30,'window')
    check(ts<=set(users) and len(ts)==100,'teaching subset')
    for name,s in bundle['data_sha256'].items():check(sha(data/name)==s,'data hash '+name)
    for name,s in bundle['source_sha256'].items():check(sha(HERE.parents[2]/name)==s,'source hash '+name)
    meta={};allassets=set()
    for r in csvrows(data/'asset_information.csv'):
        a=r['ISIN'];allassets.add(a)
        if r['timestamp'][:10]<cut and (a not in meta or r['timestamp']>meta[a]['timestamp']):meta[a]=r
    priced={r['ISIN'] for r in csvrows(data/'close_prices.csv') if r['timestamp'][:10]<cut and float(r['closePrice'])>0}
    eligible=set(meta)&priced;assets=sorted(allassets);ai={a:i for i,a in enumerate(assets)}
    check(sorted(eligible)==hw['eligible_assets'],'eligible universe vs frozen HW9')
    counts=defaultdict(Counter);last=defaultdict(dict);truth=defaultdict(set);buyers=defaultdict(set);seen=set();bankusers=set();excluded=Counter()
    for r in csvrows(data/'transactions.csv'):
        key=tuple(sorted(r.items()))
        if key in seen:excluded['duplicates']+=1;continue
        seen.add(key)
        if int(r['transactionID'])<0:excluded['negative_ids']+=1;continue
        u,a,t=r['customerID'],r['ISIN'],r['timestamp'][:10];bankusers.add(u)
        if a not in eligible or r['transactionType']!='Buy':continue
        if t<cut:
            counts[u][a]+=1;last[u][a]=max(t,last[u].get(a,t));buyers[a].add(u)
        elif cut<=t<end:truth[u].add(a)
    bankusers|={r['customerID'] for r in csvrows(data/'customer_information.csv')}
    bu={u:i for i,u in enumerate(sorted(bankusers))};UI=np.zeros((len(bu),len(assets)),np.float32)
    for a,us in buyers.items():
        for u in us:UI[bu[u],ai[a]]=1
    co=(UI.T@UI).astype(float);dg=np.sqrt(np.diag(co))+1e-9;S=(co/np.outer(dg,dg));np.fill_diagonal(S,0);S=S.astype(np.float32)
    check(np.isfinite(S).all() and (S>=0).all() and np.all(np.diag(S)==0),'S validity')
    W=np.zeros((500,len(assets)));V=W.copy();rows={r['user_id']:r for r in bundle['rows']};responses=read(HERE/'outputs/d500_run/responses.json');resp={r['user_id']:r for r in responses['responses']}
    check(len(resp)==len(responses['responses'])==500 and set(resp)==set(users),'response coverage')
    binding=read(HERE/'outputs/d500_run/binding.json')
    check(binding['input_sha256']==sha(HERE/'outputs/d500_input.json') and responses['binding_sha256']==digest(binding),'run binding')
    check(binding['runner_sha256']==sha(HERE/'user_encoder.py') and binding['hw9_sha256']==sha(HERE/'hw9_encoder.py'),'inference source hashes')
    check(binding['settings']['do_sample'] is False and binding['settings']['seed']==42 and binding['settings']['max_new_tokens']==512,'greedy config')
    check(binding['model']['revision']=='aa8e72537993ba99e69dfaafa59ed015b17504d1','revision')
    model=MODEL_PATH or ROOT/'.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots'/binding['model']['revision']
    for n,s in binding['model']['files'].items():check(sha(model/n)==s,'model hash '+n)
    valid=[];uniform=[];nonuniform=[];recordmap={};position=[];firstmax=[];lastmax=[]
    for j,u in enumerate(users):
        vals={a:counts[u][a]*math.exp(-(date.fromisoformat(cut)-date.fromisoformat(last[u][a])).days/90) for a in counts[u]};total=sum(vals.values());num={a:v/total for a,v in vals.items()} if total else {}
        row=rows[u];expected=[dict(key=f'H{k:02d}',buy_count=counts[u][a],days_since_last_buy=(date.fromisoformat(cut)-date.fromisoformat(last[u][a])).days) for k,a in enumerate(sorted(counts[u]),1)]
        labels={f'H{k:02d}':a for k,a in enumerate(sorted(counts[u]),1)}
        check(row['history']==expected and row['labels']==labels,'raw history/input '+u)
        check(set(num)==set(row['numeric_weights']) and all(abs(num[a]-row['numeric_weights'][a])<1e-12 for a in num),'numeric weights '+u)
        for a,w in num.items():W[j,ai[a]]=w
        check(all(a in counts[u] for a in resp[u]['weights']) and abs(sum(resp[u]['weights'].values())-1)<1e-10,'final weights '+u)
        if len(num)<4:check(resp[u]['status']=='short_history','short status '+u);target=num
        else:
            desc=dict(binding=binding,prompt=prompt(row),labels=labels,history=expected);key=digest(desc);file=HERE/'outputs/d500_run/cache'/(key+'.json');rec=read(file);recordmap[u]=rec
            check(resp[u]['cache_key']==key and rec['descriptor']==desc,'cache request '+u)
            check(hashlib.sha256(rec['raw_output'].encode()).hexdigest()==rec['raw_output_sha256'],'raw hash '+u)
            parsed=parse(rec['raw_output'],labels);target=parsed if parsed is not None else num
            check(resp[u]['status']==('valid' if parsed is not None else 'invalid_fallback'),'parse/fallback '+u)
            if parsed is not None:
                valid.append(u);x=np.array([parsed[a] for a in labels.values()]);is_uniform=np.ptp(x)<=1e-10
                (uniform if is_uniform else nonuniform).append(u)
                # Fractional credit for ties at the maximum. Actual Hxx order, no reordering by weight.
                mx=np.isclose(x,x.max(),atol=1e-10,rtol=0);firstmax.append(float(mx[0]/mx.sum()));lastmax.append(float(mx[-1]/mx.sum()))
                pos=np.linspace(0,1,len(x));position.append(float(np.dot(pos,x)-.5))
        check(set(target)==set(resp[u]['weights']) and all(abs(target[a]-resp[u]['weights'][a])<1e-12 for a in target),'resolved weights '+u)
        for a,w in target.items():V[j,ai[a]]=w
    pred=read(HERE/'outputs/d500_metrics/predictions.json');check(set(pred)==set(users),'prediction users')
    pop=UI.sum(0);scores={'B_cf':W@S,C:.5*(W@S)+.5*W,D:.5*(V@S)+.5*W}
    scores_changed_repeat=.5*(V@S)+.5*V
    wrong_repeat_differences=0
    def rank(x):
        inds=[ai[a] for a in sorted(eligible)]
        if not any(x[i] for i in inds):x=pop
        return [assets[i] for i in sorted(inds,key=lambda i:(-x[i],assets[i]))[:10]]
    values=defaultdict(dict)
    for j,u in enumerate(users):
        for m,ids in pred[u].items():
            check(len(ids)==len(set(ids))==10 and set(ids)<=eligible,'top10 '+u+' '+m)
            values[m][u]=ndcg(ids,truth[u])
        for m,sc in scores.items():check(pred[u][m]==rank(sc[j]),'independent formula '+u+' '+m)
        if resp[u]['status']!='valid':check(pred[u][C]==pred[u][D],'fallback rankings '+u)
        if rank(scores_changed_repeat[j])!=pred[u][D]:wrong_repeat_differences+=1
    for r in csvrows(HERE/'outputs/d500_metrics/per_user.csv'):check(abs(values[r['method']][r['user_id']]-float(r['ndcg_at_10']))<1e-12 and len(truth[r['user_id']])==int(r['relevant_count']),'saved per-user '+r['user_id'])
    savedgroups=read(HERE/'outputs/d500_metrics/group_metrics.json');groups={'all_500':users,'additional_400':[u for u in users if u not in ts],'nonempty_500':[u for u in users if truth[u]],'nonempty_additional_400':[u for u in users if u not in ts and truth[u]]};report={}
    for name,us in groups.items():
        x=np.array([values[D][u]-values[C][u] for u in us]);rng=np.random.default_rng(42)
        # Independent loop, same paired-user percentile protocol, no evaluator imports.
        bs=np.array([math.fsum(x[rng.integers(0,len(us),size=len(us))])/len(us) for _ in range(20000)])
        stats=dict(users=len(us),means={m:math.fsum(values[m][u] for u in us)/len(us) for m in values},delta=float(x.mean()),wins=int((x>1e-12).sum()),ties=int((abs(x)<=1e-12).sum()),losses=int((x< -1e-12).sum()),ci95=np.quantile(bs,[.025,.975]).tolist())
        stored=savedgroups[name]
        check(stats['users']==stored['users'],'group users '+name)
        for m,v in stats['means'].items():check(abs(v-stored['methods'][m]['ndcg_at_10'])<1e-12,'group mean '+name+' '+m)
        for k in ['wins','ties','losses']:check(stats[k]==stored['paired'][k],'group '+k+' '+name)
        check(abs(stats['delta']-stored['paired']['mean_delta'])<1e-12 and np.allclose(stats['ci95'],stored['paired']['ci95'],rtol=0,atol=1e-12),'bootstrap '+name)
        report[name]=stats
    # Teaching overlap is independently scored using its own saved predictions.
    teachpred=read(HERE/'outputs/d_full_metrics/predictions.json');teachmetrics=read(HERE/'outputs/d_full_metrics/metrics.json')
    for u in teach:
        check(pred[u]==teachpred[u],'teaching reused predictions '+u)
    for m in values:check(abs(math.fsum(values[m][u] for u in teach)/100-teachmetrics['methods'][m]['ndcg_at_10'])<1e-12,'teaching mean '+m)
    migration=read(HERE/'outputs/d500_run/cache_migration.json');oldbinding=read(HERE/'outputs/d_smoke/binding.json')
    check({k:v for k,v in binding.items() if k!='input_sha256'}=={k:v for k,v in oldbinding.items() if k!='input_sha256'},'migration settings only cohort changed')
    oldrows={r['user_id']:r for r in teaching['rows']}
    for entry in migration['entries']:
        u=entry['user_id'];oldfile=HERE/'outputs/d_smoke/cache'/(entry['source_key']+'.json');newfile=HERE/'outputs/d500_run/cache'/(entry['target_key']+'.json');oldrec=read(oldfile);newrec=read(newfile)
        check(rows[u]==oldrows[u] and sha(oldfile)==entry['source_sha256'],'migration inputs/provenance '+u)
        check(digest(oldrec['descriptor'])==entry['source_key'] and digest(newrec['descriptor'])==entry['target_key'],'migration keys '+u)
        check({k:v for k,v in oldrec.items() if k!='descriptor'}=={k:v for k,v in newrec.items() if k!='descriptor'},'migration response unchanged '+u)
        check({k:v for k,v in oldrec['descriptor'].items() if k!='binding'}=={k:v for k,v in newrec['descriptor'].items() if k!='binding'},'migration prompt/mapping '+u)
    # Position diagnostics are descriptive: fixed ISIN order, no counterfactual order experiment.
    nonpos=[position[valid.index(u)] for u in nonuniform]
    posreport=dict(valid=len(valid),uniform=len(uniform),uniform_fraction=len(uniform)/len(valid),uniform_tolerance=1e-10,nonuniform=len(nonuniform),mean_weighted_position_minus_half=float(np.mean(position)),nonuniform_mean_weighted_position_minus_half=float(np.mean(nonpos)) if nonpos else None,first_max_fractional_credit=float(np.mean(firstmax)),last_max_fractional_credit=float(np.mean(lastmax)),mean_random_max_credit=float(np.mean([1/len(rows[u]['history']) for u in valid])),note='Hxx follow ascending ISIN, not recency. Positive weighted-position shift means later keys. Association cannot establish causal position bias without permuted prompts.')
    # Counterfactual permutations of observed weights: descriptive order-association test, not inference.
    rng=np.random.default_rng(42);null=np.zeros(10000)
    for u in nonuniform:
        x=np.array([resp[u]['weights'][a] for a in rows[u]['labels'].values()]);pos=np.linspace(0,1,len(x))
        for b in range(len(null)):null[b]+=float(np.dot(pos,rng.permutation(x))-.5)/len(nonuniform)
    obs=float(np.mean(nonpos)) if nonpos else 0
    posreport['nonuniform_order_association_permutation_p_two_sided']=float((1+np.sum(abs(null)>=abs(obs)))/(len(null)+1))
    posreport['note']+=' Permutation p is exploratory and confounds actual asset characteristics.'
    delta={u:values[D][u]-values[C][u] for u in users}
    examples={}
    for name,condition in [('improvement',lambda u:delta[u]>1e-12),('deterioration',lambda u:delta[u]< -1e-12),('fallback',lambda u:resp[u]['status']=='invalid_fallback' and bool(truth[u]))]:
        candidates=[u for u in users if condition(u)];u=min(candidates,key=lambda u:(len(rows[u]['history']),users.index(u)))
        detail=dict(user_id=u,selection='shortest qualifying history, then frozen cohort order; descriptive selected case',status=resp[u]['status'],history=[dict(item,asset=rows[u]['labels'][item['key']],numeric_weight=rows[u]['numeric_weights'][rows[u]['labels'][item['key']]],D_weight=resp[u]['weights'][rows[u]['labels'][item['key']]]) for item in rows[u]['history']],truth=sorted(truth[u]),recommendations={m:pred[u][m] for m in [C,D]},calculations={})
        for m in [C,D]:
            gains=[dict(rank=k,asset=a,relevant=a in truth[u],discount=1/math.log2(k+1),gain=(1/math.log2(k+1) if a in truth[u] else 0)) for k,a in enumerate(pred[u][m],1)]
            detail['calculations'][m]=dict(ranks=gains,DCG=math.fsum(r['gain'] for r in gains),IDCG=math.fsum(1/math.log2(k+2) for k in range(min(10,len(truth[u])))),nDCG=values[m][u])
        if u in recordmap:detail['raw_response']=recordmap[u]['raw_output']
        examples[name]=detail
    def dump(name,v):(output/name).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
    dump('metrics.json',report);dump('position_diagnostics.json',posreport);dump('manual_examples.json',examples)
    issues=['HW9-500 manifest scope="full teaching cohort" is wrong; actual cohort is frozen HW9 development500. Not changed.', 'additional400 is previously used development, not a fresh holdout; subgroup contrast follows a negative teaching100 result.', 'Order diagnostics cannot distinguish prompt position effects from ISIN/item composition.']
    dump('verification.json',dict(errors=errors,checks=checks,eligible=len(eligible),truth_nonempty=sum(bool(truth[u]) for u in users),fallback_counts=dict(Counter(resp[u]['status'] for u in users)),cache_imports=len(migration['entries']),wrong_repeat_counterfactual_different_rankings=wrong_repeat_differences,issues=issues,leakage_scope='Input history and S independently rebuilt solely from retained pre-cut transactions/as-of metadata/prices. Prediction formulas reconstructed without truth; future rows used only for independent truth. This is artifact/code consistency evidence, not proof about unavailable historical execution.',excluded=dict(excluded)))
    with (output/'per_user.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['user_id','method','nDCG','truth_count','D_minus_C'])
        for u in users:
            for m in values:w.writerow([u,m,values[m][u],len(truth[u]),delta[u]])
    text=['# Independent manual checks','Window: [2021-06-01, 2021-07-01). Binary nDCG@10; IDCG uses all eligible truth.']
    for name,x in examples.items():
        text+=['\n## '+name+' — '+x['user_id'],'Status: '+x['status'],'Truth: '+', '.join(x['truth']),'\n|Hxx|Asset|buy_count|days since last buy|C numeric/repeat weight|D CF weight|','|---|---|---:|---:|---:|---:|']
        text += [f"|{r['key']}|{r['asset']}|{r['buy_count']}|{r['days_since_last_buy']}|{r['numeric_weight']:.9f}|{r['D_weight']:.9f}|" for r in x['history']]
        for m,v in x['calculations'].items():
            text+=['\n### '+m,'|Rank|Asset|Relevant|DCG contribution|','|---:|---|---:|---:|']
            text += [f"|{r['rank']}|{r['asset']}|{int(r['relevant'])}|{r['gain']:.9f}|" for r in v['ranks']]
            text += [f"DCG={v['DCG']:.9f}; IDCG={v['IDCG']:.9f}; nDCG={v['nDCG']:.9f}."]
        if 'raw_response' in x:text+=['Raw response: '+x['raw_response']]
    (output/'manual_examples.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(dict(errors=errors,groups=report,position=posreport,examples={k:dict(user_id=v['user_id'],nDCG={m:c['nDCG'] for m,c in v['calculations'].items()}) for k,v in examples.items()}),indent=2))
    if errors:raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workspace-root',type=Path,default=ROOT);p.add_argument('--model-path',type=Path)
    a=p.parse_args();ROOT=a.workspace_root.resolve();MODEL_PATH=a.model_path;run(a.output)
