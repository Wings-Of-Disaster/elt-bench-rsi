import importlib.util,sqlite3,csv,json,hashlib
from pathlib import Path

def test_input_export_preserves_source_bytes_values_and_has_no_gold_dependency(tmp_path):
    path=Path(__file__).parents[1]/'scripts/prepare_official_trains_inputs.py';spec=importlib.util.spec_from_file_location('input_preparation',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source=tmp_path/'raw.sqlite'
    with sqlite3.connect(source) as db:
        db.execute('CREATE TABLE cars(id INTEGER PRIMARY KEY,roof TEXT)');db.executemany('INSERT INTO cars VALUES(?,?)',[(2,None),(1,'none')]);db.execute('CREATE TABLE trains(id INTEGER PRIMARY KEY,direction TEXT)');db.execute("INSERT INTO trains VALUES(1,'east')")
    receipt=module.prepare(source,tmp_path/'prepared')
    assert receipt['database_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    assert receipt['used_gold_to_construct_inputs'] is False
    assert list(csv.reader((tmp_path/'prepared/cars.csv').open()))==[['id','roof'],['1','none'],['2','']]
    assert receipt['exports'][0]['rows']==2 and receipt['exports'][1]['rows']==1
