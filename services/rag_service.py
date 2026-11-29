from pathlib import Path
import re

KNOWLEDGE = Path(__file__).resolve().parents[1] / "data" / "medical_knowledge"

def retrieve_context(df, top_k=5):
    docs=[]
    for p in KNOWLEDGE.glob("*.md"):
        text=p.read_text(encoding="utf-8")
        title=text.splitlines()[0].lstrip("# ").strip()
        url=""
        for line in text.splitlines():
            if line.startswith("Source URL:"): url=line.split(":",1)[1].strip()
        body="\n".join(x for x in text.splitlines()[1:] if not x.startswith("Source URL:"))
        docs.append({"title":title,"url":url,"body":body})
    query=" ".join(str(x) for x in df.get("test_name",[])).lower()
    scored=[]
    for d in docs:
        words=set(re.findall(r"[a-z]+", d["title"]+" "+d["body"].lower()))
        qwords=set(re.findall(r"[a-z]+", query))
        score=len(words & qwords)
        if score: scored.append((score,d))
    scored.sort(key=lambda x:x[0], reverse=True)
    chosen=[d for _,d in scored[:top_k]]
    if not chosen: chosen=docs[:top_k]
    context="\n\n".join(f"REFERENCE: {d['title']}\n{d['body']}" for d in chosen)
    sources=[{"title":d["title"],"url":d["url"],"snippet":d["body"][:220].replace("\n"," ")} for d in chosen]
    return context, sources
