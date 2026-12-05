import re, subprocess, sys, difflib, pathlib
SRC, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
def plain(text, fmt):
    return subprocess.run(["pandoc","-f",fmt,"-t","plain","--wrap=none"],input=text,capture_output=True,text=True,check=True).stdout
def words(s):
    s = re.sub(r"[^\w.%,]+", " ", s)
    return s.split()
tot=0
for n in ["01_introduction","02_related_work","03_environment","04_methods","05_results","07_discussion","08_conclusion"]:
    md=(SRC/f"{n}.md").read_text(encoding="utf8")
    md=re.sub(r"(?:^\|.*\n)+","",md,flags=re.M)            # tables checked separately
    tex=(OUT/"sections"/f"{n}.tex").read_text(encoding="utf8")
    tex=re.sub(r"\\begin\{(figure|center)\}.*?\\end\{\1\}","",tex,flags=re.S)
    tex=re.sub(r"\\input\{[^}]*\}","",tex)
    a=words(plain(md,"markdown")); b=words(plain(tex,"latex"))
    sm=difflib.SequenceMatcher(None,a,b,autojunk=False)
    d=[(tag," ".join(a[i1:i2])," ".join(b[j1:j2])) for tag,i1,i2,j1,j2 in sm.get_opcodes() if tag!="equal"]
    tot+=len(d)
    print(f"== {n}: {len(a)} words, {len(d)} differences")
    for x in d: print("   ",x)
print("total",tot)
