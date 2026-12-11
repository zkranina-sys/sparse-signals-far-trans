import csv,json,hashlib,math,sys,subprocess
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import argparse
parser=argparse.ArgumentParser(description="AI-assisted independent AVITO baseline audit; no training or inference")
for arg in ('data-dir','package','baselines','predictions','output'):
 parser.add_argument('--'+arg,type=Path,required=True)
args=parser.parse_args()
D=args.data_dir; P=args.package; B=args.baselines; T=args.predictions; A=B.parent; C=A/"ctrl.csv"; N=A/"none.csv"; files_by_method={"gbm_qwen_asset_encoder":T,"gbm_tfidf_control":C,"gbm_no_text":N}; ref_names={"gbm_qwen_asset_encoder":"final","gbm_tfidf_control":"ctrl_tfidf","gbm_no_text":"no_text"}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f: yield from csv.DictReader(f)
p=json.loads((P/'protocol.json').read_text()); assert all(sha(D/n)==h for n,h in p['source_sha256'].items()); assert sha(P/p['users_file'])==p['users_sha256']; users=(P/p['users_file']).read_text().split(); us=set(users); cutoff=p['cutoff']; end=p['end_exclusive']; k=p['k']; assert len(users)==len(us)==1000 and k==10 and p['repeat_allowed']; elig={r['ISIN'] for r in rows(D/'asset_information.csv') if r['timestamp'][:10]<cutoff}&{r['ISIN'] for r in rows(D/'close_prices.csv') if r['timestamp'][:10]<cutoff and float(r['closePrice'])>0}; assert len(elig)==785; assert us<={r['customerID'] for r in rows(D/'customer_information.csv') if r['timestamp'][:10]<cutoff}; truth=defaultdict(set); warm=set(); seen=set(); excluded=Counter()
for r in rows(D/'transactions.csv'):
 key=tuple(r.values())
 if key in seen:excluded['exact_duplicate_rows']+=1;continue
 seen.add(key)
 if int(r['transactionID'])<0:excluded['reconstructed_initial_position_rows']+=1;continue
 u,a,t=r['customerID'],r['ISIN'],r['timestamp'][:10]
 if u not in us or a not in elig or r['transactionType']!='Buy':continue
 if t<cutoff:warm.add(u)
 elif t<end:truth[u].add(a)
assert warm==us and len(truth)==149
orders=defaultdict(lambda:defaultdict(dict)); counts=Counter()
for f in [B,T,C,N]:
 for r in rows(f):
  assert list(r)==['method','user_id','rank','ISIN'] and all(r.values()); m,u,j,a=(r[x] for x in r); assert u in us and a in elig and j in [str(i) for i in range(1,11)]; j=int(j); assert j not in orders[m][u];orders[m][u][j]=a;counts[m]+=1
assert len(orders)==11
assert sha(T)=="e184e5d7356e936c5de81284c17213a5d48d34936e4e479db97139a58e95ec2f"
assert sha(B)=="8bec91e5a6faa570ab992a141526fd2917bbe8a3297bbca0fd96f964e639b910"
# Also bind the matched controls to their saved run manifests, and verify all frozen files.
control_manifest_matches = {f.name: sha(f)==json.loads((A/('run_'+f.stem+'.json')).read_text())['predictions_sha256'] for f in (C,N)}
assert all(control_manifest_matches.values())
code=T.parent/'code'
frozen_cfg=json.loads((code/'outputs/final_config.json').read_text())
frozen_checks={name: sha(code/name)==digest for name,digest in frozen_cfg['sha256'].items()}
assert len(frozen_checks)==10 and all(frozen_checks.values())
v={}; out={}; discount=[1/math.log2(i+1) for i in range(1,11)]; ne=np.array([bool(truth.get(u)) for u in users]); stored=json.loads((A/'avito_report.json').read_text())['scores']; team='gbm_qwen_asset_encoder'
for m,order in orders.items():
 assert set(order)==us and counts[m]==10000
 assert all(set(r)==set(range(1,11)) and len(set(r.values()))==10 for r in order.values())
 v[m]=np.array([math.fsum(discount[j-1] for j,a in order[u].items() if a in truth.get(u,set()))/math.fsum(discount[:min(10,len(truth[u]))]) if truth.get(u) else 0 for u in users]); s=math.fsum(v[m])/1000; n=math.fsum(v[m][ne])/149; ref=stored[ref_names.get(m,m)]; assert abs(s-ref['all'])<1e-12 and abs(n-ref['buyers'])<1e-12;out[m]={'rows':counts[m],'all_user_ndcg':s,'nonempty_ndcg':n,'stored_all_difference':s-ref['all'],'stored_nonempty_difference':n-ref['buyers']}
 print(m,s,n,flush=True)
def official(m):
 f=files_by_method.get(m,B)
 res=json.loads(subprocess.check_output([sys.executable,str(P/'avito_final_evaluate.py'),'--data-dir',str(D),'--predictions',str(f),'--method',m],text=True)); assert abs(res['metrics']['ndcg_at_10']-out[m]['all_user_ndcg'])<1e-12 and abs(res['metrics']['ndcg_at_10_nonempty']-out[m]['nonempty_ndcg'])<1e-12;return m,res
with ThreadPoolExecutor(max_workers=3) as ex: official_results=dict(ex.map(official,orders))
print('all official results matched',flush=True)
rng=np.random.default_rng(42); comparisons=[(team,'llmrank'),('llmrank','candidate_order_first10'),(team,'latest_llm_encoder_fill'),(team,'latest_buy'),('latest_llm_encoder_fill','latest_original_text_fill'),(team,'gbm_tfidf_control'),(team,'gbm_no_text'),('gbm_no_text','latest_buy'),('gbm_tfidf_control','latest_buy')]; diffs=np.stack([v[a]-v[b] for a,b in comparisons],axis=1); samples=[]
for _ in range(100):
 idx=rng.integers(0,1000,size=(200,1000)); samples.append(diffs[idx].mean(axis=1))
ci=np.quantile(np.concatenate(samples),[.025,.975],axis=0); paired={}
for i,(a,b) in enumerate(comparisons):
 d=diffs[:,i]; paired[a+' - '+b]={'difference':float(d.mean()),'ci_95':[float(ci[0,i]),float(ci[1,i])],'wins':int((d>1e-12).sum()),'ties':int((abs(d)<=1e-12).sum()),'losses':int((d< -1e-12).sum())}
print(paired,flush=True)
result={'snapshot':'37ac42277ac8b77c99998a73c4f91e73795e9dab','source_hashes_match':True,'user_list_hash_match':True,'protocol_sha256':sha(P/'protocol.json'),'baseline_csv_sha256':sha(B),'original_ranker_eval_csv_sha256':json.loads((A/'ranker_eval.json').read_text())['predictions_sha256'],'original_ranker_hash_matches_combined':sha(B)==json.loads((A/'ranker_eval.json').read_text())['predictions_sha256'],'six_method_filtered_sha256':hashlib.sha256(B.read_bytes().splitlines(keepends=True)[0]+b''.join(line for line in B.read_bytes().splitlines(keepends=True)[1:] if line.split(b',',1)[0].decode() in json.loads((A/'ranker_metrics.json').read_text()))).hexdigest(),'team_csv_sha256':sha(T),'matched_control_sha256':{f.name:sha(f) for f in [C,N]},'matched_control_manifest_hashes_match':control_manifest_matches,'frozen_file_hash_checks':frozen_checks,'total_methods':11,'total_rows':sum(counts.values()),'baseline_rows':80000,'baseline_methods':8,'users':1000,'nonempty_users':149,'eligible_assets':785,'excluded_rows':dict(excluded),'all_ranks_complete_distinct_eligible':True,'independent_metrics':out,'official_evaluator':official_results,'candidate_order_equals_cbf_per_user':orders['candidate_order_first10']==orders['cbf'],'paired_bootstrap':{'draws':20000,'seed':42,'type':'paired ordinary user bootstrap; percentile; no adjustment','comparisons':paired},'scope':'Saved predictions only. No inference or retraining. Original six-method source file byte identity not established.'}
args.output.write_text(json.dumps(result,indent=2)+'\n')
