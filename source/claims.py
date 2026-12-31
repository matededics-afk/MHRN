"""Recheck a decoded, delayed role against its attached source. Never repair by copying."""
def reason(p,cp,claim):
    if claim is None:return 'address'
    observed=cp['s1']['readings']
    if not isinstance(claim,list)or len(claim)!=len(observed):return 'count'
    lines=cp['ledger']['log'];objects=p['objects']
    vocabulary=set(p['roots'])|{r['id']for r in p['gates']}
    for row,item in zip(claim,observed):
        if type(row)is not list or len(row)!=4 or any(type(v)is not int for v in row):return 'syntax'
        a,b,c,t=row
        if not 0<=b<len(objects):return 'object-bound'
        x=objects[b]
        if x not in vocabulary:return 'not-variable'
        if not 0<=a<len(lines) or lines[a]['id']!=item['key']:return 'source'
        if x!=item['obj']:return 'object'
        if c!=1-item['bit']:return 'bit'
        if t!=item['at']%16:return 'clock'
    return ''


def audit_roles(p,cp,claim):
    # Rejection will leave the case unresolved. Nothing inferred from the source can promote it.
    return reason(p,cp,claim)==''
