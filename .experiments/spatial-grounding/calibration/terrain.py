"""Read small COG windows at road stations. No storage of full DEMs or imagery."""
import json
import math
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parent

def sources(lat,lon):
    def tile(step):
        x,y = math.floor(lon/step)*step, math.floor(lat/step)*step
        def key(a,b):
            return f"{'N' if b>=0 else 'S'}{abs(b):02d}{'E' if a>=0 else 'W'}{abs(a):03d}"
        return key(x,y),key(x+step,y+step)
    name = tile(1)[0]
    fab = '-'.join(tile(10))+'_FABDEM_V1-2'
    cop = f'Copernicus_DSM_COG_10_{name[:3]}_00_{name[3:]}_00_DEM'
    return {
        'egm08':'https://cdn.proj.org/us_nga_egm08_25.tif',
        'egm96':'https://cdn.proj.org/us_nga_egm96_15.tif',
        'cop30':f'https://copernicus-dem-30m.s3.amazonaws.com/{cop}/{cop}.tif',
        'fab30':f'https://huggingface.co/buckets/links-ads/fabdem/resolve/tiles/{fab}/{name}_FABDEM_V1-2.tif',
    }

def sample(data, transform, lat, lon):
    # Rasterio's inverse affine returns coordinates relative to the corner.
    x,y = ~transform * (lon,lat)
    x,y = x-.5,y-.5
    i,j = math.floor(x),math.floor(y)
    if not (0<=i<data.shape[1]-1 and 0<=j<data.shape[0]-1):
        raise ValueError('Station outside interpolation window')
    a,b = x-i,y-j
    return float(np.array([1-b,b]) @ data[j:j+2,i:i+2] @ [1-a,a])

def sample_grid(url,points):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='25'):
        with rasterio.open(url) as ds:
            if ds.crs.to_epsg() not in (4326,4979):
                raise ValueError('Need geographic WGS84 grids')
            rows,cols = zip(*(ds.index(lon,lat) for lat,lon in points.values()))
            win = Window(min(cols)-2,min(rows)-2,max(cols)-min(cols)+5,max(rows)-min(rows)+5)
            grid = ds.read(1,window=win,masked=True).astype(float).filled(np.nan)
            t = ds.window_transform(win)
            values = {k:round(sample(grid,t,*ll),4) for k,ll in points.items()}
            if not np.isfinite(list(values.values())).all():
                raise ValueError('Missing elevation data')
            return values

def api_grid(dataset,points):
    coords = '|'.join(f'{lat:.8f},{lon:.8f}' for lat,lon in points.values())
    url = 'https://api.opentopodata.org/v1/'+dataset+'?'+urlencode({'locations':coords,'interpolation':'bilinear'})
    with urlopen(url, timeout=25) as r:
        doc = json.load(r)
    if doc['status']!='OK' or len(doc['results'])!=len(points):
        raise ValueError('Unexpected elevation response')
    values = {}
    for (k,ll),r in zip(points.items(),doc['results']):
        assert r['dataset']==dataset
        np.testing.assert_allclose([r['location']['lat'],r['location']['lng']],ll,rtol=0,atol=1e-6)
        values[k] = float(r['elevation'])
    return url,values

if __name__=='__main__':
    points = json.loads((ROOT/'road_points.json').read_text())['points']
    urls = sources(*points['junction'])
    values = {}
    for key,url in urls.items():
        values[key] = sample_grid(url,points)
        print(key,values[key]['junction'])
    for key in ['srtm30m','aster30m']:
        if key=='aster30m':
            sleep(1.2)  # public service: at most one call per second
        urls[key],values[key] = api_grid(key,points)
        print(key,values[key]['junction'])
    out = {'points':points,'sources':urls,'data':values}
    (ROOT/'terrain.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
