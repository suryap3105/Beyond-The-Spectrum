"""Frozen v1.0.2 reference with unresolved events charged adversely."""
def rank(protocol,sizes,unknown):
    return protocol.plan(sum(sizes),unknown,max(sizes,default=0))["rank"]
