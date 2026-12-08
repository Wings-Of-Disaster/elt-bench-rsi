#!/usr/bin/env python3
"""Faithful, credential-free CSV exports from the official BIRD trains SQLite."""
import argparse,csv,hashlib,json,shutil,sqlite3
from pathlib import Path
from datetime import datetime,timezone

def prepare(source:Path,output:Path):
    source=source.resolve();output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    database=output/'trains.sqlite';shutil.copyfile(source,database);exports=[]
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as db:
        for table,filename in [('cars','cars.csv'),('trains','train.csv')]:
            cursor=db.execute('SELECT * FROM "'+table+'" ORDER BY id');columns=[x[0] for x in cursor.description];rows=cursor.fetchall();path=output/filename
            with path.open('w',newline='',encoding='utf-8') as handle:
                writer=csv.writer(handle,lineterminator='\n');writer.writerow(columns);writer.writerows(rows)
            exports.append({'source_sqlite_table':table,'path':str(path),'rows':len(rows),'columns':columns,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'value_changes':False})
    receipt={'prepared_at':datetime.now(timezone.utc).isoformat(),'database_path':str(database),'database_sha256':hashlib.sha256(database.read_bytes()).hexdigest(),'source_database_path':str(source),'exports':exports,'used_gold_to_construct_inputs':False}
    (output/'source_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sqlite',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(prepare(a.sqlite,a.output),indent=2))
