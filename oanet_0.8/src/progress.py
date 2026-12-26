from common import ROOT,now,write
import sys,re
# Persist the current state separately from the fixed task inventory.
done,task,detail,evidence,block = sys.argv[1:6]
stamp=now()
s=ROOT/"STATUS.md"
body=s.read_text(encoding="utf8").split("### PHASE 0")[1]
for k in done.split(","):
    body=body.replace("- [ ] "+k+" ","- [x] "+k+" ")
pending=re.findall(r"^- \[ \] (\d+\.\d+) ",body,re.M)
completed=re.findall(r"^- \[x\] (\d+\.\d+) ",body,re.M)
write(s,f"""# OANet 0.8 | Surya

Last updated {stamp}

Current phase and task — {task}

Completed — {', '.join(completed)}
 
Next three open items — {', '.join(pending[:3])}

Questions and blockers — {block}

## Task register

### PHASE 0"""+body)
with open("FINDINGS.md","a",encoding="utf8") as f:
    f.write(f"\n- {stamp} | {done} | {detail} | {evidence}\n")
q=ROOT/"QUESTIONS.md"
write(q,q.read_text(encoding="utf8").split("\n\nLast reviewed")[0].strip()+"\n\nLast reviewed "+stamp)
