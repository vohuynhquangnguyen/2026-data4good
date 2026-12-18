"""Public historical context for Tempe. All spatial queries run locally."""
from pathlib import Path
import hashlib, json, os, urllib.request, tempfile
import numpy as np
import pandas as pd

SOURCES={
  "tiger/tl_2020_04_arealm.zip": "https://www2.census.gov/geo/tiger/TIGER2020/AREALM/tl_2020_04_arealm.zip",
  "tiger/tl_2020_04_pointlm.zip": "https://www2.census.gov/geo/tiger/TIGER2020/POINTLM/tl_2020_04_pointlm.zip",
  "tiger/tl_2020_04_prisecroads.zip": "https://www2.census.gov/geo/tiger/TIGER2020/PRISECROADS/tl_2020_04_prisecroads.zip",
  "tiger/tl_2020_04013_areawater.zip": "https://www2.census.gov/geo/tiger/TIGER2020/AREAWATER/tl_2020_04013_areawater.zip",
  "tiger/tl_2020_04013_roads.zip": "https://www2.census.gov/geo/tiger/TIGER2020/ROADS/tl_2020_04013_roads.zip",
  "schools.json": "https://nces.ed.gov/opengis/rest/services/K12_School_Locations/EDGE_GEOCODE_PUBLICSCH_1920/MapServer/0/query?where=1%3D1&geometry=-112.12%2C33.25%2C-111.73%2C33.54&geometryType=esriGeometryEnvelope&inSR=4326&spatialRel=esriSpatialRelIntersects&outFields=*&returnGeometry=true&outSR=4326&f=json",
  "phx.csv": "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=PHX&data=vsby&data=gust&data=sknt&data=wxcodes&data=p01i&year1=2021&month1=12&day1=31&year2=2026&month2=1&day2=2&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3"
}
def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def download(cache):
    for file,url in SOURCES.items():
        dest=cache/file
        if dest.exists(): continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        print('Fetching',file,flush=True)
        with urllib.request.urlopen(url,timeout=150) as response:
            content=response.read()
        if file.endswith('zip') and not content.startswith(b'PK'): raise ValueError(file)
        if file.endswith('json') and not json.loads(content).get('features'): raise ValueError(file)
        if file.endswith('csv') and b'vsby' not in content[:256]: raise ValueError(file)
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f: f.write(content)
        Path(f.name).replace(dest)

def spatial(data,cache):
    import shapefile,shapely
    from shapely.ops import transform
    from shapely.geometry import shape,Point
    from pyproj import Transformer
    project=Transformer.from_crs(4326,26912,always_xy=True).transform
    layers={'highway':['S1100'],'arterial':['S1200'],'ramp':['S1630'],'local_road':['S1400'],
            'health':['K1231'],'campus':['K2540'],'parks':['K2180','K2181','K2182','K2183','K2184','K2185','K2186','K2187','K2188','K2189'],
            'water':['H2030','H2040','H2041','H3010','H3020']}
    maps={k:[] for k in layers}
    codes={c:k for k,cs in layers.items() for c in cs}
    area=shapely.box(-112.12,33.25,-111.73,33.54)
    for file in SOURCES:
        if not file.endswith('zip'): continue
        with shapefile.Reader(str(cache/file)) as source:
            for r in source.iterShapeRecords():
                code=r.record['MTFCC']
                if code not in codes: continue
                if file.endswith('_roads.zip') and code in ('S1100','S1200'): continue
                g=shape(r.shape.__geo_interface__)
                if not g.is_empty and area.intersects(g):
                    maps[codes[code]].append(transform(project,g))
    schools=json.loads((cache/'schools.json').read_bytes())
    if schools.get('exceededTransferLimit') or schools['spatialReference']['wkid']!=4326:
        raise ValueError('Incomplete or unprojected school data')
    maps['school']=[Point(*project(i['geometry']['x'],i['geometry']['y'])) for i in schools['features']]
    keys=['Longitude','Latitude']
    valid=data.Longitude.between(-112.05,-111.8)&data.Latitude.between(33.31,33.48)
    coords=data.loc[valid,keys].drop_duplicates().reset_index(drop=True)
    if not len(coords): raise ValueError('No local coordinates')
    x,y=project(coords.Longitude.to_numpy(),coords.Latitude.to_numpy())
    pts=shapely.points(x,y)
    audit={}
    for k,v in maps.items():
        if not v: raise ValueError('No geometry for '+k)
        tree=shapely.STRtree(v)
        dist=shapely.distance(pts,tree.geometries[tree.nearest(pts)])
        coords['map_'+k]=np.log1p(dist).astype('float32')
        if k in ['school','local_road','ramp']:
            ii,_=tree.query(pts,predicate='dwithin',distance=500)
            coords['map_'+k+'_500']=np.bincount(ii,minlength=len(pts))
        audit[k]=dict(objects=len(v),unique_sites=len(coords),sites_within_250m=int(sum(dist<=250)),median_m=float(np.median(dist)))
    (cache/'map_audit.json').write_text(json.dumps(audit,indent=2))
    return data[keys].merge(coords,how='left',sort=False,validate='many_to_one').drop(columns=keys)

def weather(data,cache):
    w=pd.read_csv(cache/'phx.csv',na_values=['M'])
    assert w.station.eq('PHX').all()
    w['obs']=pd.to_datetime(w.valid,utc=True).astype('datetime64[ns, UTC]')
    w=w.sort_values('obs').drop_duplicates('obs',keep='last')
    w['air_visibility']=pd.to_numeric(w.vsby,errors='coerce')
    w['air_wind']=pd.to_numeric(w.sknt,errors='coerce')
    w['air_gust']=pd.to_numeric(w.gust,errors='coerce').fillna(w.air_wind)
    w['air_rain']=pd.to_numeric(w.p01i.replace('T','0.001'),errors='coerce')
    for k,pattern in [('dust','DU|DS|SA|HZ'),('storm','TS|SQ'),('rain_code','RA|DZ')]:
        w['air_'+k]=w.wxcodes.fillna('').str.contains(pattern).astype(float)
    w['air_rain6']=w.rolling('6h',on='obs',min_periods=4).air_rain.sum()
    # Only observations 60–180 minutes before receipt. Never forward-fill a long outage.
    start=pd.to_datetime(data.OccurrenceDatetime,utc=True).astype('datetime64[ns, UTC]')
    a=pd.DataFrame({'cut':start-pd.Timedelta('60min'),'row':data.index})
    cols=[k for k in w if k.startswith('air_')]
    m=pd.merge_asof(a.sort_values('cut'),w[['obs']+cols],left_on='cut',right_on='obs',direction='backward',
                    tolerance=pd.Timedelta('120min')).sort_values('row').reset_index(drop=True)
    assert (m.obs.isna()|(m.obs<=m.cut)).all()
    if m.obs.notna().mean()<.9: raise ValueError('Weather time alignment failed')
    return m[cols]

def prepare(data_dir,cache):
    cache.mkdir(exist_ok=True,parents=True)
    download(cache)
    cols=['PrimaryKey','OccurrenceDatetime','OccurrenceYear','OccurrenceHour','Latitude','Longitude','InitialCaseTypeGroup','InitialCaseType','HowReceived']
    train=pd.read_csv(data_dir/'train.csv',usecols=cols+['Priority'])
    test=pd.read_csv(data_dir/'test.csv',usecols=cols)
    d=pd.concat([train[cols],test],ignore_index=True)
    for c in ('PrimaryKey','InitialCaseTypeGroup','InitialCaseType','HowReceived'): d[c]=d[c].str.strip()
    assert d.PrimaryKey.is_unique
    g=d.InitialCaseTypeGroup
    hour=pd.to_datetime(d.OccurrenceDatetime,utc=True).dt.tz_convert('America/Phoenix')
    spatial_data=spatial(d,cache)
    air=weather(d,cache)
    f=pd.concat([d[['PrimaryKey']],spatial_data,air],axis=1)
    traffic=g.isin(['Vehicle','Traffic'])
    young=g.eq('Juvenile')
    health=g.eq('Health and Welfare')
    recreation=g.isin(['Property','Drugs/Alcohol','Code Violation','Assault/Homicide/Sex Related'])
    def proximity(name):
        return np.exp(-np.expm1(f['map_'+name])/300)
    f['ctx_road']=traffic*proximity('highway')
    f['ctx_ramp']=traffic*proximity('ramp')
    f['ctx_visibility']=traffic*(10-f.air_visibility.clip(upper=10))
    f['ctx_wet']=traffic*f.air_rain6
    f['ctx_care']=health*proximity('health')
    f['ctx_parks']=recreation*proximity('parks')
    f['ctx_school']=young*proximity('school')
    f['ctx_school_hours']=young*proximity('school')*(hour.dt.weekday<5)*hour.dt.hour.between(7,16)
    f['ctx_night_campus']=recreation*proximity('campus')*((hour.dt.hour>=21)|(hour.dt.hour<5))
    f['ctx_fire_wind']=g.eq('Fire')*f.air_gust
    f['geo_missing']=d[['Longitude','Latitude']].isna().any(axis=1).astype(int)
    f['geo_outside']=((f.geo_missing==0)&f.map_school.isna()).astype(int)
    assert len(f)==len(d) and f.PrimaryKey.equals(d.PrimaryKey)
    audit=pd.DataFrame({'year':d.OccurrenceYear,'calls':1,'map_matched':f.map_school.notna(),
                        'missing_geo':f.geo_missing,'outside':f.geo_outside,'weather_matched':f.air_visibility.notna()}).groupby('year').sum()
    print(audit.to_string(),flush=True)
    audit.to_csv(cache/'coverage.csv')
    # Descriptive only. Center within exact type and channel, separately by year.
    sample=d.iloc[:len(train)].join(f.drop(columns='PrimaryKey')).assign(Priority=train.Priority)
    rows=[]
    for year,part in sample.groupby('OccurrenceYear'):
        for group,col,cut,label in [('Traffic','map_highway',250,2),('Vehicle','map_highway',250,3),
                                  ('Juvenile','map_school',250,2),('Health and Welfare','map_health',1000,2),
                                  ('Property','map_campus',500,2),('Traffic','air_visibility',8,2)]:
            x=part[(part.InitialCaseTypeGroup==group)&part[col].notna()].copy()
            x['hit']=(x.Priority==label).astype(float)
            resid=x.hit-x.groupby(['InitialCaseType','HowReceived']).hit.transform('mean')
            m=x[col]<(cut if col.startswith('air') else np.log1p(cut))
            rows.append([year,group,col,label,int(m.sum()),len(x),x.hit[m].mean(),x.hit[~m].mean(),resid[m].mean()-resid[~m].mean()])
    pd.DataFrame(rows,columns=['year','group','feature','priority','near','total','rate_near','rate_other','gap_within_type_channel']).to_csv(cache/'exploration.csv',index=False)
    pd.crosstab([d.OccurrenceYear.iloc[:len(train)],g.iloc[:len(train)]],train.Priority).to_csv(cache/'groups.csv')
    pd.crosstab(d.InitialCaseType,d.InitialCaseTypeGroup).to_csv(cache/'type_group.csv')
    f.to_csv(cache/'features.csv.gz',index=False,float_format='%.7g')
    inputs={name:fingerprint(data_dir/name) for name in ('train.csv','test.csv')}
    (cache/'sources.json').write_text(json.dumps(dict(inputs=inputs,sources={k:dict(url=v,sha256=fingerprint(cache/k)) for k,v in SOURCES.items()},features=fingerprint(cache/'features.csv.gz')),indent=2))
    return f

if __name__=='__main__':
    root=Path(os.getenv('PROJECT_ROOT',Path(__file__).resolve().parents[1]))
    raw=root/'data'
    if not (raw/'train.csv').exists():raw=root.parent/'2026-data-4-good-analytics-competition'
    prepare(raw,root/'external_12')

