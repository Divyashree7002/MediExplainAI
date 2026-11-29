import sqlite3, json
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "data" / "mediexplain.db"

def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB)

def init_db():
    with connect() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS reports(
            id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, raw_text TEXT,
            results_json TEXT, created_at TEXT, test_count INTEGER)""")

def save_report(filename, raw_text, df):
    with connect() as c:
        cur = c.execute("INSERT INTO reports(filename,raw_text,results_json,created_at,test_count) VALUES(?,?,?,?,?)",
            (filename, raw_text, json.dumps(df.to_dict(orient="records")), __import__("datetime").datetime.now().isoformat(timespec="seconds"), len(df)))
        return cur.lastrowid

def list_reports():
    with connect() as c:
        c.row_factory = sqlite3.Row
        return [dict(x) for x in c.execute("SELECT id,filename,created_at,test_count FROM reports ORDER BY id DESC").fetchall()]

def get_report(rid):
    with connect() as c:
        c.row_factory = sqlite3.Row
        r = c.execute("SELECT * FROM reports WHERE id=?", (rid,)).fetchone()
        if not r: return None
        d = dict(r)
        d["results"] = json.loads(d.pop("results_json"))
        return d

def delete_report(rid):
    with connect() as c:
        c.execute("DELETE FROM reports WHERE id=?", (rid,))
