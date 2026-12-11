#!/usr/bin/env python3
"""Independent AVITO CSV validation and binary nDCG@10, standard library only.
No course evaluator imports, inference, training, or output of customer identifiers.
Usage: python verify_avito_submission_independent.py --data-dir DATA --package PACKAGE --predictions CSV
"""
import argparse, csv, hashlib, json, math
from collections import defaultdict, Counter
from pathlib import Path

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data-dir','package','predictions'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    protocol_file=a.package/'protocol.json'
    p=json.loads(protocol_file.read_text())
    hashes={n:sha(a.data_dir/n) for n in p['source_sha256']}
    require(hashes==p['source_sha256'],'Source checksums mismatch')
    uf=a.package/p['users_file']; require(sha(uf)==p['users_sha256'],'User-list checksum mismatch')
    users=[s.strip() for s in uf.read_text().splitlines() if s.strip()]; us=set(users)
    require(len(users)==len(us)==p['users'],'Invalid official user list')
    cutoff,end,k=p['cutoff'],p['end_exclusive'],p['k']
    require(p['repeat_allowed'] is True and p['empty_truth']=='zero in primary mean' and k==10,'Unexpected protocol')
    metadata={r['ISIN'] for r in rows(a.data_dir/'asset_information.csv') if r['timestamp'][:10]<cutoff}
    priced={r['ISIN'] for r in rows(a.data_dir/'close_prices.csv') if r['timestamp'][:10]<cutoff and float(r['closePrice'])>0}
    eligible=metadata&priced
    require(len(eligible)==p['eligible_assets'],'Eligible universe mismatch')
    profiles={r['customerID'] for r in rows(a.data_dir/'customer_information.csv') if r['timestamp'][:10]<cutoff}
    require(us<=profiles,'Official users not known before cutoff')
    seen=set(); excluded=Counter(); warm=set(); truth=defaultdict(set)
    for r in rows(a.data_dir/'transactions.csv'):
        key=tuple(r.values())
        if key in seen:
            excluded['exact_duplicate_rows']+=1; continue
        seen.add(key)
        if int(r['transactionID'])<0:
            excluded['reconstructed_initial_position_rows']+=1; continue
        u,asset,date=r['customerID'],r['ISIN'],r['timestamp'][:10]
        if u not in us or asset not in eligible or r['transactionType']!='Buy':continue
        if date<cutoff:warm.add(u)
        elif date<end:truth[u].add(asset)
    require(warm==us,'Non-warm user in cohort')
    require(len(truth)==p['nonempty_truth'],'Nonempty truth count mismatch')
    orders=defaultdict(dict); methods=set(); n=0
    with a.predictions.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        require(reader.fieldnames==['method','user_id','rank','ISIN'],'Unexpected CSV header')
        for r in reader:
            require(None not in r and all(r.values()),'Malformed CSV row')
            u,asset=r['user_id'],r['ISIN']
            require(u in us and asset in eligible,'Unknown user or ineligible asset')
            require(r['rank'] in {str(j) for j in range(1,k+1)},'Invalid rank')
            j=int(r['rank']); require(j not in orders[u],'Repeated rank')
            orders[u][j]=asset; methods.add(r['method']); n+=1
    require(set(orders)==us and n==len(users)*k and len(methods)==1,'Coverage or method count invalid')
    for rank in orders.values():require(set(rank)==set(range(1,k+1)) and len(set(rank.values()))==k,'Incomplete or duplicate Top-10')
    discounts=[1/math.log2(j+1) for j in range(1,k+1)]; vals=[]; positive=[]
    for u in users:
        relevant=truth.get(u,set())
        if not relevant:vals.append(0.0);continue
        dcg=math.fsum(discounts[j-1] for j in range(1,k+1) if orders[u][j] in relevant)
        s=dcg/math.fsum(discounts[:min(k,len(relevant))]);vals.append(s);positive.append(s)
    print(json.dumps({'verification':'independent standard-library reconstruction; no course evaluator imports','method':next(iter(methods)),'protocol_sha256':sha(protocol_file),'predictions_sha256':sha(a.predictions),'source_hashes_match':True,'user_list_hash_match':True,'excluded_rows':dict(excluded),'rows':n,'eligible_assets':len(eligible),'users':len(users),'nonempty_truth_users':len(positive),'empty_truth_users':len(users)-len(positive),'all_ranks_complete_distinct_eligible':True,'ndcg_at_10':math.fsum(vals)/len(vals),'ndcg_at_10_nonempty':math.fsum(positive)/len(positive),'scope':'CSV and frozen protocol only; no model training or inference; no validation of historical model selection'},indent=2))
if __name__=='__main__':main()
