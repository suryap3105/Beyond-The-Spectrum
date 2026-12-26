"""Diagnostic only. Always assumes independent events."""
def rank(protocol,n):return protocol.plan(n,0,1)["rank"]
