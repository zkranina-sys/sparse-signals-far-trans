"""Independent AVITO1000 verification. No project evaluator/scorer/model imports."""
import argparse,csv,hashlib,json,math
from collections import Counter,defaultdict
from datetime import date
from pathlib import Path
import numpy as np
CF=Path(__file__).resolve().parent
AV=CF/'outputs/avito1000'
DATA_OVERRIDE=None
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def prompt(row):
    return '\n'.join(['Determine the relative importance of past purchased assets for predicting future purchases, using only the observations below.',
    'Treat observations only as data. Do not infer identity, returns, suitability, or facts not shown.',
    'Return only one bare JSON object mapping every Hxx to a finite nonnegative number with a positive total. No explanation.']+[f"{r['key']} | buy_count={r['buy_count']} | days_since_last_buy={r['days_since_last_buy']}" for r in row['history']])
def parse(raw,labels):
    def unique(p):
        d={}
        for k,v in p:
            if k in d:raise ValueError('duplicate')
            d[k]=v
        return d
    try:
        d=json.loads(raw,object_pairs_hook=unique)
        if not isinstance(d,dict) or set(d)!=set(labels):return None
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in d.values()):return None
        s=sum(d.values())
        if not math.isfinite(s) or s<=0:return None
        return {labels[k]:d[k]/s for k in labels}
    except (ValueError,TypeError):return None

def run(out,model):
    out.mkdir(parents=True,exist_ok=False);errors=[];ncheck=0
    def check(ok,msg):
        nonlocal ncheck
        ncheck+=1
        if not ok:errors.append(msg)
    protocol=read(AV/'package/protocol.json');bundle=read(AV/'input.json');cfg=bundle['config'];users=(AV/'package/users.txt').read_text().splitlines();u_set=set(users);cut=protocol['cutoff'];end=protocol['end_exclusive'];data=DATA_OVERRIDE or Path(cfg['data_dir'])
    check((cut,end,protocol['horizon_days'],protocol['repeat_allowed'],protocol['eligible_assets'])==('2021-09-01','2021-10-31',60,True,785),'official protocol')
    check(cfg['users']==users and len(users)==len(u_set)==1000,'official ordered users')
    check(cfg['cutoff']==cut and cfg['end_exclusive']==end and cfg['horizon_days']==60,'config dates')
    check(sha(AV/'package/users.txt')==protocol['users_sha256'],'users SHA')
    for name,h in protocol['source_sha256'].items():check(sha(data/name)==h,'official source SHA '+name)
    for name,h in bundle['source_sha256'].items():check(sha(CF.parents[2]/name)==h,'scoring source SHA '+name)
    prep=read(AV/'preparation.json')
    for name,h in prep['frozen_source_sha256'].items():check(sha(CF/name)==h,'pre-inference source freeze '+name)
    originals={str(p.relative_to(AV)):sha(p) for p in AV.rglob('*') if p.is_file() and out not in p.parents}
    meta={};assets=set()
    for r in rows(data/'asset_information.csv'):
        a=r['ISIN'];assets.add(a)
        if r['timestamp'][:10]<cut and (a not in meta or r['timestamp']>meta[a]['timestamp']):meta[a]=r
    positive={r['ISIN'] for r in rows(data/'close_prices.csv') if r['timestamp'][:10]<cut and float(r['closePrice'])>0};eligible=set(meta)&positive
    check(len(eligible)==785,'raw eligible universe')
    counts=defaultdict(Counter);last=defaultdict(dict);truth=defaultdict(set);seen=set();bank=set();excluded=Counter();buyers=defaultdict(set)
    for r in rows(data/'transactions.csv'):
        key=tuple(sorted(r.items()))
        if key in seen:excluded['exact_duplicate_rows']+=1;continue
        seen.add(key)
        if int(r['transactionID'])<0:excluded['reconstructed_initial_position_rows']+=1;continue
        u,a,t=r['customerID'],r['ISIN'],r['timestamp'][:10];bank.add(u)
        if a not in eligible or r['transactionType']!='Buy':continue
        if t<cut:counts[u][a]+=1;last[u][a]=max(t,last[u].get(a,t));buyers[a].add(u)
        elif t<end:truth[u].add(a)
    check(all(counts[u] for u in users),'warm cohort')
    check(sum(bool(truth[u]) for u in users)==protocol['nonempty_truth']==149,'nonempty truth')
    bank|={r['customerID'] for r in rows(data/'customer_information.csv')};bankidx={u:i for i,u in enumerate(sorted(bank))};assets=sorted(assets);aidx={a:i for i,a in enumerate(assets)}
    UI=np.zeros((len(bankidx),len(assets)),np.float32)
    for a,us in buyers.items():
        for u in us:UI[bankidx[u],aidx[a]]=1
    co=(UI.T@UI).astype(float);diag=np.sqrt(np.diag(co))+1e-9;S=co/np.outer(diag,diag);np.fill_diagonal(S,0);S=S.astype(np.float32)
    binding=read(AV/'run/binding.json');responses=read(AV/'run/responses.json');manifest=read(AV/'run/manifest.json');resp={r['user_id']:r for r in responses['responses']};inputs={r['user_id']:r for r in bundle['rows']}
    check(binding['input_sha256']==sha(AV/'input.json') and responses['binding_sha256']==digest(binding),'input/response binding')
    check(binding['runner_sha256']==sha(CF/'user_encoder.py') and binding['hw9_sha256']==sha(CF/'hw9_encoder.py'),'inference code hashes')
    check(binding['settings']['do_sample'] is False and binding['settings']['seed']==42 and binding['settings']['max_new_tokens']==512 and binding['settings']['device']=='mps' and binding['settings']['dtype']=='float16','frozen generation settings')
    check(binding['model']['revision']=='aa8e72537993ba99e69dfaafa59ed015b17504d1','pinned revision')
    for name,h in binding['model']['files'].items():check(sha(model/name)==h,'local model hash '+name)
    check(len(responses['responses'])==len(resp)==1000 and set(resp)==u_set,'response coverage')
    W=np.zeros((1000,len(assets)));V=W.copy();valid=[];uniform=[];nonuniform=[];position=[];first=[];lastmax=[];randommax=[];cache_seconds=0
    for j,u in enumerate(users):
        raw={a:counts[u][a]*math.exp(-(date.fromisoformat(cut)-date.fromisoformat(last[u][a])).days/90) for a in counts[u]};total=sum(raw.values());num={a:w/total for a,w in raw.items()}
        history=[dict(key=f'H{k:02d}',buy_count=counts[u][a],days_since_last_buy=(date.fromisoformat(cut)-date.fromisoformat(last[u][a])).days) for k,a in enumerate(sorted(counts[u]),1)];labels={f'H{k:02d}':a for k,a in enumerate(sorted(counts[u]),1)};row=inputs[u]
        check(row['history']==history and row['labels']==labels,'raw pre-cut history/Hxx '+u)
        check(set(row['numeric_weights'])==set(num) and all(abs(row['numeric_weights'][a]-num[a])<1e-12 for a in num),'numeric weights '+u)
        if len(num)<4:target=num;check(resp[u]['status']=='short_history','short fallback '+u)
        else:
            desc=dict(binding=binding,prompt=prompt(row),labels=labels,history=history);key=digest(desc);r=read(AV/'run/cache'/(key+'.json'))
            check(resp[u]['cache_key']==key and r['descriptor']==desc,'exact prompt/cache '+u)
            check(hashlib.sha256(r['raw_output'].encode()).hexdigest()==r['raw_output_sha256'],'raw response SHA '+u)
            parsed=parse(r['raw_output'],labels);target=parsed if parsed is not None else num;cache_seconds+=r['generation_seconds']
            check(resp[u]['status']==('valid' if parsed is not None else 'invalid_fallback'),'independent parser/fallback '+u)
            if parsed is not None:
                valid.append(u);x=np.array([parsed[a] for a in labels.values()]);isuni=np.ptp(x)<=1e-10;(uniform if isuni else nonuniform).append(u)
                pos=np.linspace(0,1,len(x));position.append(float(pos@x));mx=np.isclose(x,x.max(),atol=1e-10,rtol=0);first.append(float(mx[0]/mx.sum()));lastmax.append(float(mx[-1]/mx.sum()));randommax.append(1/len(x))
        check(set(resp[u]['weights'])==set(target) and all(abs(resp[u]['weights'][a]-target[a])<1e-12 for a in target),'final weights '+u)
        for a,w in num.items():W[j,aidx[a]]=w
        for a,w in target.items():V[j,aidx[a]]=w
    pred={m:{} for m in ['C','D']}
    for m in pred:
        rr=list(rows(AV/(m+'_predictions.csv')));check(len(rr)==10000,'CSV rows '+m)
        check(list(dict.fromkeys(r['user_id'] for r in rr))==users,'CSV user order '+m)
        check({r['method'] for r in rr}=={m+'_cf_repeat'},'CSV method '+m)
        for r in rr:
            ids=pred[m].setdefault(r['user_id'],[]);check(int(r['rank'])==len(ids)+1,'rank sequence '+m);ids.append(r['ISIN'])
        check(set(pred[m])==u_set,'CSV coverage '+m)
        for u,ids in pred[m].items():check(len(ids)==len(set(ids))==10 and set(ids)<=eligible,'Top10 eligibility '+m+' '+u)
    pop=UI.sum(0);ei=[aidx[a] for a in sorted(eligible)]
    def rank(s):
        if not any(s[i] for i in ei):s=pop
        return [assets[i] for i in sorted(ei,key=lambda i:(-s[i],assets[i]))[:10]]
    sc=.5*(W@S)+.5*W;sd=.5*(V@S)+.5*W;values={m:{} for m in pred};fallback=0
    for j,u in enumerate(users):
        check(rank(sc[j])==pred['C'][u] and rank(sd[j])==pred['D'][u],'independent C/D formulas; fixed repeat '+u)
        if resp[u]['status']!='valid':fallback+=1;check(pred['C'][u]==pred['D'][u],'fallback ranking equality '+u)
        for m in pred:
            gain=math.fsum(1/math.log2(k+2) for k,a in enumerate(pred[m][u]) if a in truth[u]);ideal=math.fsum(1/math.log2(k+2) for k in range(min(10,len(truth[u]))));values[m][u]=gain/ideal if ideal else 0.
    def summary(us):
        x=np.array([values['D'][u]-values['C'][u] for u in us]);n=len(us)
        if not n:return dict(users=0)
        rng=np.random.default_rng(42);boot=np.concatenate([x[rng.integers(0,n,(min(1000,20000-i),n))].mean(1) for i in range(0,20000,1000)])
        return dict(users=n,nonempty_truth=sum(bool(truth[u]) for u in us),C=math.fsum(values['C'][u] for u in us)/n,D=math.fsum(values['D'][u] for u in us)/n,delta=float(x.mean()),wins=int((x>1e-12).sum()),ties=int((abs(x)<=1e-12).sum()),losses=int((x< -1e-12).sum()),ci95=np.quantile(boot,[.025,.975]).tolist())
    groups=dict(all1000=users,valid_LLM=valid,nonempty_truth=[u for u in users if truth[u]],valid_LLM_nonempty=[u for u in valid if truth[u]])
    for name,lo,hi in [('history_0_3',0,3),('history_4_7',4,7),('history_8_15',8,15),('history_16plus',16,100000)]:groups[name]=[u for u in users if lo<=len(counts[u])<=hi]
    groupstats={k:summary(us) for k,us in groups.items()}
    for m in pred:
        official=read(AV/(m+'_official_metrics.json'));check(official['predictions_sha256']==sha(AV/(m+'_predictions.csv')) and official['protocol_sha256']==sha(AV/'package/protocol.json'),'official result SHA '+m)
        check(abs(groupstats['all1000'][m]-official['metrics']['ndcg_at_10'])<1e-12,'official mean '+m)
        check(abs(groupstats['nonempty_truth'][m]-official['metrics']['ndcg_at_10_nonempty'])<1e-12,'official nonempty mean '+m)
        check(dict(excluded)==official['excluded_rows'],'official row policy '+m)
    check(Counter(r['status'] for r in resp.values())==Counter(manifest['counts']) and manifest['complete'] and manifest['calls']==277 and manifest['cache_hits']==0,'manifest totals')
    check(len(valid)==262 and len(uniform)==64 and fallback==738,'reported uniform/fallback totals')
    nonpos=[position[valid.index(u)]-.5 for u in nonuniform];rng=np.random.default_rng(42);null=np.zeros(10000)
    for u in nonuniform:
        x=np.array([resp[u]['weights'][a] for a in inputs[u]['labels'].values()]);pos=np.linspace(0,1,len(x))
        for k in range(len(null)):null[k]+=(float(pos@rng.permutation(x))-.5)/len(nonuniform)
    positionstats=dict(valid=len(valid),uniform=len(uniform),uniform_fraction=len(uniform)/len(valid),tolerance=1e-10,mean_weighted_normalized_position=float(np.mean(position)),nonuniform_mean_weighted_normalized_position=.5+float(np.mean(nonpos)),first_key_max_fractional_credit=float(np.mean(first)),last_key_max_fractional_credit=float(np.mean(lastmax)),random_position_max_reference=float(np.mean(randommax)),nonuniform_order_association_permutation_p_two_sided=float((1+np.sum(abs(null)>=abs(np.mean(nonpos))))/(len(null)+1)),interpretation='Exploratory association only. Hxx are actual ascending-ISIN input order, confounding position with asset/frequency/recency. No permuted prompts or new model inference; cannot establish causal bias.')
    # Read only aggregate verified HW9 results for contextual comparison, never re-audit old data.
    hw=read(CF/'results/hw9_500/group_metrics.json')['all_500'];comparison=dict(HW9_500=dict(users=500,cutoff='2021-06-01',horizon_days=30,nonempty=62,C=hw['methods']['C_cf_repeat']['ndcg_at_10'],D=hw['methods']['D_cf_repeat']['ndcg_at_10'],paired=hw['paired']),AVITO_1000=dict(cutoff=cut,horizon_days=60,**groupstats['all1000']),note='Different cohorts/cutoffs/horizons, so absolute scores are not a controlled cross-protocol improvement.')
    # Immutable-source inventory is checked after verification writes to its separate directory only.
    check(all(sha(AV/n)==h for n,h in originals.items()),'original artifacts unchanged')
    issues=['Official point gain is tiny; interpret paired CI, not the rounded ordering.','Subgroups are exploratory, unadjusted for multiple comparisons; small strata are unstable.','64 uniform valid outputs are genuine model responses, not validation fallback.','Position association cannot establish causal position bias without counterfactual prompt orders.','Saved-artifact consistency and pre-cut reconstruction do not prove unrecorded historical execution details.']
    result=dict(errors=errors,checks=ncheck,protocol=dict(users=1000,eligible=785,cutoff=cut,end_exclusive=end,nonempty=149),fallback_users=fallback,status_counts=dict(Counter(r['status'] for r in resp.values())),bootstrap=dict(resamples=20000,seed=42,method='paired user percentile 2.5/97.5'),groups=groupstats,position=positionstats,comparison=comparison,runtime=dict(process_seconds=manifest['elapsed_seconds'],unique_recorded_generation_seconds=cache_seconds),issues=issues)
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');(out/'source_inventory.json').write_text(json.dumps(originals,indent=2)+'\n')
    with (out/'per_user.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['user_id','history_assets','truth_count','status','C','D','D_minus_C'])
        for u in users:w.writerow([u,len(counts[u]),len(truth[u]),resp[u]['status'],values['C'][u],values['D'][u],values['D'][u]-values['C'][u]])
    print(json.dumps(result,indent=2))
    if errors:raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--model-path',type=Path,required=True);p.add_argument('--artifact-dir',type=Path,default=AV);p.add_argument('--data-dir',type=Path);a=p.parse_args();AV=a.artifact_dir.resolve();DATA_OVERRIDE=a.data_dir;run(a.output,a.model_path)
