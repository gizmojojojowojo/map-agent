import hashlib
import json
import pytest
from pydantic import ValidationError
from mapagent.models import SearchSites, SitesNear
from mapagent.store import MemoryStore, match_places, PROJECT, Point
from mapagent import tools


def test_exact_exclusive_threshold_and_smallest_order():
    store=MemoryStore()
    base=dict(store.sites[0]);store.sites=[{**base,'site_id':'A','acres':400},{**base,'site_id':'B','acres':400.000001}]
    result=store.search(SearchSites(min_acres=400,strict_limits=['min_acres']))
    assert [s['site_id'] for s in result]==['B']
    assert [s['site_id'] for s in store.search(SearchSites(sort_by='smallest'))]==['A','B']
    with pytest.raises(ValidationError):SearchSites(min_acres=500,max_acres=400)


def test_places_respect_state_and_county():
    store=MemoryStore()
    assert store.geocode('Hudson, Wyoming')==[]
    assert store.geocode('Hudson, CO')[0]['name']=='Hudson'
    places=[{'name':'Twin Lakes','county':c} for c in ('Lake','Adams')]
    assert match_places(places,'Twin Lakes, Adams County, Colorado')==[{'name':'Twin Lakes','county':'Adams','match':'exact'}]
    assert match_places(places,'Twin Lakes, Weld County, CO')==[]


def test_total_and_citations_are_not_page_length():
    result,features=tools.call(MemoryStore(),'search_sites',{'limit':2})
    assert result['count']==2 and result['total_matches']==12 and result['has_more']
    citation=result['citations'][0]
    assert hashlib.sha256(json.dumps(citation['record'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==citation['sha256']
    assert citation['record']['site_id']==features[0]['id']


def test_radius_uses_parcel_boundary_not_center():
    store=MemoryStore();site=store.sites[0];store.sites=[site]
    lon,lat=site['geometry']['coordinates'][0][0]
    result=store.near(SitesNear(latitude=lat,longitude=lon,radius_miles=.001))
    assert result[0]['site_id']==site['site_id'] and result[0]['distance_miles']<.001
    assert all(__import__('math').isfinite(v) for v in PROJECT(lon,lat))


def test_inventory_floor_is_disclosed_below_requested_acreage(tmp_path):
    from mapagent.agent import verified_summary
    from mapagent.store import FIXTURE
    data=json.loads(FIXTURE.read_text())
    data.update(min_acres=80,built='2026-11-23',synthetic=False,sources={'parcels':'https://example.org/parcels'})
    path=tmp_path/'inventory.json';path.write_text(json.dumps(data))
    result,_=tools.call(MemoryStore(path),'search_sites',{'min_acres':20.5,'limit':3})
    text,complete=verified_summary(result,[])
    assert complete and 'parcels of at least 80 acres' in text
    assert 'loaded inventory only' in text and 'built 2026-11-23' in text
    assert result['coverage']['sources']==data['sources']
