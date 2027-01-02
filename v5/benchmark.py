"""Exhaustive identification, matched budgets and a noisy-channel stress test."""
import json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import Designer, Diagnosis
from pulse import ROOT, PAIRS, measure, simulate, torch
from reader import tree, diagnose

def fixed_score(response):
    # An upper bound on success with any decoder for these fixed tests under a uniform prior.
    codes=(response.long()*(2**torch.arange(response.shape[0]))[:,None]).sum(0)
    counts=codes.unique(return_counts=True)[1]
    return dict(unique=int((counts==1).sum()),best_correct=len(counts))

def empirical_table(d):
    # Independent truth generated via direct sequence membership rather than neural weights.
    truth=simulate(d.x)
    return torch.stack([truth[:,list(h)].any(1) for h in d.hypotheses],1)

def evaluate(d, truth):
    paths=[]
    online=[]
    changed=0
    wrong=0
    t=tree()
    assert d.protocol()==t
    for h in d.hypotheses:
        diag=Diagnosis(d)
        while diag.result() is None and len(diag.history)<16:
            test=diag.next()
            diag.update(test,measure(d.programs[test],h))
        assert diag.result()==h
        online.append(len(diag.history))
        keys,route=diagnose(t,lambda p:measure(p,h))
        assert keys==[PAIRS[i] for i in h]
        paths.append(len(route))
        reverse,_=diagnose(t,lambda p:measure(p[::-1],h))
        if reverse!=keys:wrong+=1
        if set(keys)!={x[::-1] for x in keys}:changed+=1
    budget=max(paths)
    fixed=d.fixed(budget)
    gen=torch.Generator().manual_seed(1148)
    random=[fixed_score(truth[torch.randperm(len(truth),generator=gen)[:budget]]) for _ in range(200)]
    return dict(states=len(paths),depth={i:paths.count(i) for i in sorted(set(paths))},mean=sum(paths)/len(paths),
        maximum=budget,online_maximum=max(online),online_mean=sum(online)/len(online),
        inverted_errors=wrong,inverted_noninvariant=changed,
        greedy=fixed_score(truth[fixed]),fixed_programs=[d.programs[i] for i in fixed],
        random_mean_best=sum(r['best_correct'] for r in random)/len(random),
        random_mean_unique=sum(r['unique'] for r in random)/len(random))

def noisy(d,truth):
    # Two rounds for every ground-truth state. Reuse the flip mask across methods.
    n=len(d.hypotheses)
    target=torch.arange(n).repeat(2)
    g=torch.Generator().manual_seed(908)
    err=torch.rand(len(target),18,generator=g)<.05
    fixed=d.fixed(18)
    results={}
    for mode in ('adaptive','fixed'):
        logp=torch.zeros(len(target),n)
        results[mode]={}
        for i in range(18):
            if mode=='adaptive':
                mass=logp.softmax(1)@d.table.T
                q=(mass-.5).abs().argmin(1)
            else:q=torch.full_like(target,fixed[i])
            y=truth[q,target]^err[:,i]
            expected=d.table[q].bool()
            logp+=torch.where(expected==y[:,None],.95,.05).log()
            if i in (8,17):
                guess=logp.argmax(1)
                results[mode][i+1]=dict(correct=int((guess==target).sum()),total=len(target))
    # Evaluate the actual desktop stopping rule separately from a forced guess.
    accepted=correct=total_steps=0
    for h,mask in zip(target.tolist(),err.tolist()):
        diag=Diagnosis(d,.05)
        for flip in mask:
            q=diag.next()
            diag.update(q,int(truth[q,h]) ^ int(flip))
            total_steps+=1
            result=diag.result()
            if result is not None:
                accepted+=1
                correct+=int(result==d.hypotheses[h])
                break
    results['desktop']=dict(correct=correct,wrong=accepted-correct,skipped=len(target)-accepted,
                            total=len(target),mean_steps=total_steps/len(target))
    return results

if __name__=='__main__':
    d=Designer()
    truth=empirical_table(d)
    errors=int((truth!=d.table.bool()).sum())
    assert not errors
    results=dict(outcomes=truth.numel(),errors=errors,clean=evaluate(d,truth),noise=noisy(d,truth))
    print(results)
    if '--report' in sys.argv:(ROOT/'report.json').write_text(json.dumps(results,indent=2))
