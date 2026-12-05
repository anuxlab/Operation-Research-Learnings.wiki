import re,glob,sys
def segs(text):
    # split into (is_code, chunk) by ``` fences
    parts=re.split(r"(^```.*?^```[ \t]*$)",text,flags=re.S|re.M); return [(i%2==1,p) for i,p in enumerate(parts)]
def fix(text):
    text=re.sub(r'\\operatorname\*?\{([^}]*)\}',r'\\mathrm{\1}',text)   # GitHub math rejects \operatorname
    text=text.replace('\\DeclareMathOperator','')
    # 1 strip blockquote around 'Check your understanding' blocks
    out=[];inchk=False
    for ln in text.split("\n"):
        if ln.startswith("> **Check your understanding"): inchk=True
        if inchk:
            ln=re.sub(r"^> ?","",ln)
            if ln.strip()=="</details>": inchk=False
            if ln.startswith("<details>"): out.append("")
        out.append(ln)
    text="\n".join(out)
    # 2 display math $$..$$ -> ```math
    res=[]
    for code,ch in segs(text):
        if not code: ch=re.sub(r"\$\$(.+?)\$\$",lambda m:"\n\n```math\n"+m.group(1).strip()+"\n```\n\n",ch,flags=re.S)
        res.append(ch)
    text="".join(res)
    # 3 inline math
    res=[]
    for code,ch in segs(text):
        if not code: ch=re.sub(r"(?<![\$`])\$(?![\$`])([^$\n]+?)\$(?!\$)",lambda m:"$`"+m.group(1).strip()+"`$",ch)
        res.append(ch)
    text="".join(res)
    return re.sub(r"\n{4,}","\n\n\n",text)
for f in glob.glob("*.md"):
    s=open(f).read(); t=fix(s)
    if t!=s: open(f,"w").write(t)
