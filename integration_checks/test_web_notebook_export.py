"""Offline synthetic fixtures only. Never use these fixtures as acquisition evidence."""
import gzip
import json
from pathlib import Path
import pytest
from movierating.ingestion.crawl_imdb_person import parse_person, person_ids
from movierating.ingestion.imdb_notebook_export import export, SCHEMA, sha256

META = dict(data_source='imdb_web', observation_mode='live_selenium',
            observed_at='2026-01-01T00:00:00+00:00', supports_as_of=False)

def put(path, rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))

def movie(**kw):
    return dict(META, **dict(tconst='tt99999991', primary_title='Fixture\tMovie', original_title=None,
        title_type='movie', is_adult=False, start_year=2023, runtime_minutes=100,
        genres=['Drama'], average_rating=7.1, num_votes=200,
        directors=[dict(nconst='nm99999991',primary_name='Fixture Person')],
        writers=[], cast=[dict(nconst='nm99999992',primary_name='Fixture Cast')]) | kw)

def test_person_parser():
    html='<html><script type="application/ld+json">'+json.dumps({'@type':'Person','url':'https://www.imdb.com/name/nm99999991/','name':'Fixture Person','birthDate':'1980-04-01'})+'</script></html>'
    r=parse_person(html,'nm99999991'); assert r['birth_year']==1980 and r['primary_profession'] is None
    with pytest.raises(ValueError): parse_person(html,'nm99999992')

def test_person_next_data():
    payload={'props':{'pageProps':{'aboveTheFoldData':{'id':'nm99999991','nameText':{'text':'Fixture'},'birthDate':{'dateComponents':{'year':1975}},'primaryProfessions':[{'id':'director'}]}}}}
    html='<script id="__NEXT_DATA__" type="application/json">'+json.dumps(payload)+'</script>'
    r=parse_person(html,'nm99999991'); assert r['birth_year']==1975 and r['primary_profession']=='director'

def test_export_contract(tmp_path):
    d,p,out=[tmp_path/x for x in ('d.jsonl','p.jsonl','out')]
    put(d,[movie(),movie(tconst='tt99999992',is_adult=None),movie(tconst='tt99999993',num_votes='1.2K')]);put(p,[dict(META,nconst='nm99999991',primary_name='Fixture Person',birth_year=1980,primary_profession='director')])
    assert person_ids(d)==['nm99999991','nm99999992']
    m=export(d,p,out);assert m['files']['title.basics.tsv.gz']['rows']==2
    assert m['files']['title.ratings.tsv.gz']['rows']==1 and m['skipped']['not_verified_nonadult_movie']==1
    for name, cols in SCHEMA.items():
        with gzip.open(out/name,'rt') as f:
            rows=[s.rstrip('\n').split('\t') for s in f]
        assert tuple(rows[0])==cols and all(len(row)==len(cols) for row in rows)
        assert m['files'][name]['sha256']==sha256(out/name)
    with gzip.open(out/'name.basics.tsv.gz','rt') as f:
        assert 'nm99999992\tFixture Cast\t\\N\t\\N' in f.read()
    with pytest.raises(FileExistsError): export(d,p,out)

def test_reject_offline_or_bulk(tmp_path):
    d,p,out=[tmp_path/x for x in ('d.jsonl','p.jsonl','out')]
    put(p,[])
    for tag in ('saved_html','bulk'):
        put(d,[movie(observation_mode=tag)])
        with pytest.raises(ValueError): export(d,p,out)
        assert not out.exists()

def test_latest_observation(tmp_path):
    d,p,out=[tmp_path/x for x in ('d.jsonl','p.jsonl','out')]
    put(d,[movie(observed_at='2026-03-01T00:00:00+00:00',num_votes=400),movie(num_votes=200)]);put(p,[])
    export(d,p,out)
    with gzip.open(out/'title.ratings.tsv.gz','rt') as f: assert '7.1\t400' in f.read()
