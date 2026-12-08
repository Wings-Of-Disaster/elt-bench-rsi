#!/usr/bin/env python3
"""Export unchanged ELT trains inputs from the original BIRD SQLite database."""
import argparse,csv,hashlib,json,sqlite3
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--sqlite',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
expected='5ff21e3769ac341aec4b58d8c3e2fc5215688958cc2c0a82132223eeb124d724'
actual=hashlib.sha256(a.sqlite.read_bytes()).hexdigest()
if actual!=expected:raise ValueError('Source differs from the verified official BIRD trains SQLite')
a.output.mkdir(parents=True,exist_ok=True);files=[]
with sqlite3.connect('file:'+str(a.sqlite.resolve())+'?mode=ro',uri=True) as db:
 for table,name in [('cars','cars.csv'),('trains','train.csv')]:
  cur=db.execute('SELECT * FROM '+table+' ORDER BY id');rows=cur.fetchall();columns=[c[0] for c in cur.description];out=a.output/name
  with out.open('w',newline='',encoding='utf-8') as stream:
   writer=csv.writer(stream,lineterminator='\n');writer.writerow(columns);writer.writerows(rows)
  files.append({'file':name,'source_table':table,'rows':len(rows),'columns':columns,'sha256':hashlib.sha256(out.read_bytes()).hexdigest()})
receipt={'upstream':'https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip','sqlite_sha256':actual,'values_changed':False,'gold_used':False,'exports':files};(a.output/'source_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
