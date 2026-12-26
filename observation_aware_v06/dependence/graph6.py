from core6 import *
from itertools import combinations
CONTEXT={"survey","pipeline","detector","instrument","cadence"}
MECHANISM={"host","night","field","skycell","reference","difference","exposure","batch","target","warp"}
def distinct_host(name):
    token=clean(name)
    return bool(token) and token not in {"none","na","null","nan","0","1","missing","pending","tbd","ambiguous","unverified","unidentified"} and not token.startswith(("singleton","unknown","unresolved","hostless"))
def attestation(records):
    return digest(sorted(([v["parent"],v["window"],v.get("canonical"),v["keys"]] for v in records),key=lambda row:row[0]))
def audit(records):
    # Candidates and cross-classified mechanisms require a human resolution. No automatic blocks.
    who={};vertex=defaultdict(set);binding=attestation(records)
    for v in records:
        n=v["parent"]
        if n in who:raise ValueError("duplicate parent")
        who[n]=v
        for typ,values in v["keys"].items():
            if typ not in MECHANISM|CONTEXT:raise ValueError("unrecognized evidence")
            for key in values:
                token=re.sub(r"[\s_:]+","",key.casefold())
                if token in ("","none","unknown","?","null","n/a","unresolved","hostless"):continue
                vertex[(typ,token)].add(n)
    alias=defaultdict(set)
    result=[]
    for (typ,key),people in vertex.items():
        if len(people)<2:continue
        if typ=="host":
            for n in people:alias[n].update(people)
        for a,b in combinations(sorted(people),2):
            result.append(dict(a=a,b=b,kind=typ,key=key,cross_window=who[a]["window"]!=who[b]["window"],context=typ in CONTEXT))
    flags={}
    for n,v in who.items():
        group=set();todo=[n]
        while todo:
            j=todo.pop()
            if j in group:continue
            group.add(j);todo.extend(alias[j]-group)
        shared={r["kind"] for r in result if n in (r["a"],r["b"]) and not r["context"]}
        collision=len({who[j]["window"] for j in group})>1 or any(r["cross_window"] and not r["context"] and n in (r["a"],r["b"]) for r in result)
        ids=v["keys"].get("host",[])
        verified=(v.get("verified") is True and bool(v.get("canonical")) and v["canonical"] in ids
                  and distinct_host(v["canonical"])
                  and v.get("attested_keys")==digest(sorted(ids)))
        approved=(verified and not shared and not collision and v.get("partition_signed") is True
                  and v.get("attested_graph")==binding and v.get("stable") is True)
        flags[n]=dict(parent=n,component="|".join(sorted(group)) if verified else "",unknown=not verified,
                    potential_peers="|".join(sorted(group-{n})),mechanisms="|".join(sorted(shared)),
                    collision=collision,independent=approved)
    return flags,result
def run(out,register,phot,groups):
    records=[];nodes={};graph=[]
    def node(kind,value):
        key=digest([kind,value])
        nodes[key]=dict(node=key,kind=kind,value=value)
        return key
    for item in register:
        n=item["parent"];keys=defaultdict(set)
        for h in item["proposals"].split("|"):
            if h:keys["host"].add(h)
        for r in phot:
            if r["parent"]!=n:continue
            ident=node("measurement",r["row_id"])
            graph.append(dict(left=node("parent",n),right=ident,relation="source row",context=False))
            if r["instrument"]!="unknown":keys["instrument"].add(r["instrument"])
            if r["origin"]!="OSC":keys["survey"].add(r["origin"])
            if n.startswith("SDSS-II"):keys["survey"].add("SDSS-II")
            if n.startswith("OGLE"):keys["survey"].add("OGLE")
            if r["mjd_same_scale"]:keys["night"].add(str(int(float(r["mjd_same_scale"]))))
        for g in groups:
            if g["parent"]!=n:continue
            kind=g["kind"];key=g["value"]
            if kind in ("night","timestamp"):continue
            if kind=="pipeline" and key.startswith("OSC/"):key=n+"/"+key
            if kind in CONTEXT|MECHANISM:
                keys[kind].add(key)
                graph.append(dict(left=node("measurement",g["row_id"]),right=node(kind,key),relation=g["basis"],context=kind in CONTEXT))
        for r in rows(V/"origins/essence.csv"):
            if r["parent"]==n:
                keys["field"].add("ESSENCE/"+r["field"]);keys["detector"].add("ESSENCE/"+r["chip"])
        for r in rows(out/"hosts/neighbors.csv"):
            if r["parent"]==n and r["possible_neighbor"]=="True":
                keys["batch"].add("PS1-neighbor/"+r["batch"]);keys["pipeline"].add("PS1-neighbor/"+r["version"])
        for r in rows(out/"spectra/inventory.csv"):
            if r["parent_id"]==n:
                keys["instrument"].add(r["instrument"])
                graph.append(dict(left=node("parent",n),right=node("spectrum",r["spectrum_id"]),relation="spectrum",context=False))
        records.append(dict(parent=n,window="archive",keys={k:sorted(v) for k,v in keys.items()},verified=False,canonical="",stable=False,partition_signed=False))
        for k,values in keys.items():
            for val in sorted(values):graph.append(dict(left=node("parent",n),right=node(k,val),relation="candidate",context=k in CONTEXT))
    flags,result=audit(records)
    dump(out/"dependence/census.json",records)
    save(out/"dependence/nodes.csv.gz",list(nodes.values()))
    save(out/"dependence/edges.csv.gz",graph)
    save(out/"dependence/shared.csv",result)
    save(out/"dependence/decision.csv",list(flags.values()))
    return flags
