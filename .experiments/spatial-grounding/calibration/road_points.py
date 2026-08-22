"""Export the matched crossing and along-road sampling locations, before any height fit."""
import json
import re
from register import pair, side, root, np, pose, l2, repo
from mapview import tree, nodes

def extended(way):
    # The original map extraction ends before the final bend control rows.
    # Only join a mapped way sharing the exact end node.
    from register import en
    _, key, line = way
    ends = {n.get('ref') for n in tree.find(f"way[@id='{key}']").findall('nd')}
    extensions = json.loads((root/'road_extension.json').read_text())['ways']
    for ext in extensions:
        if not (ends & set(ext['node_ids'])):
            continue
        coords = en(np.array(ext['points'])[:,::-1])
        if ext['node_ids'][0] in ends:
            coords = coords[::-1]
        if np.linalg.norm(line[0]-coords[-1]) < .1:
            return np.vstack([coords[:-1],line])
        if np.linalg.norm(line[-1]-coords[-1]) < .1:
            return np.vstack([line,coords[-2::-1]])
        raise ValueError('Extension junction moved')
    return line

def stations(pair, side):
    def ids(way):
        obj = tree.find(f"way[@id='{way[1]}']")
        return [r.get('ref') for r in obj.findall('nd')]

    # Use shared OSM nodes rather than the camera GPS position or vehicle centroids.
    shared = [set(ids(r)).intersection(ids(side)) for r in pair]
    if any(len(s) != 1 for s in shared):
        raise ValueError('Each carriageway must meet the branch at a unique node')
    junctions = [next(iter(s)) for s in shared]
    origin = np.mean([nodes[k] for k in junctions], axis=0)
    result = {'junction': origin}
    for r, key in zip(pair, junctions):
        line = extended(r)
        i = np.argmin(np.linalg.norm(line-nodes[key], axis=1))
        np.testing.assert_allclose(line[i], nodes[key], atol=1e-5)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        arc -= arc[i]
        # Use increasing easting for a reproducible signed distance on this road.
        if line[0,0] > line[-1,0]:
            arc, line = -arc[::-1], line[::-1]
        # Include the bend seen in the second, more oblique clip.
        for m in range(-780,91,30):
            if arc[0] <= m <= arc[-1]:
                result[f'{r[1]}:{m:+d}'] = np.array([np.interp(m,arc,p) for p in line.T])
    for key, p in nodes.items():
        if key in ids(side) and 15 < np.linalg.norm(p-origin) <= 70:
            result['branch:'+key] = p
    def to_ll(p):
        scale = l2.EARTH_RADIUS_M * np.array([np.cos(np.radians(pose.latitude)),1])
        lon,lat = [pose.longitude,pose.latitude] + np.degrees(p/scale)
        return [round(float(lat),8),round(float(lon),8)]
    return {'ways':[r[1] for r in pair+[side]], 'nodes':junctions,
            'points':{k:to_ll(p) for k,p in result.items()}}

def telemetry(path):
    text = path.read_text(encoding='utf-8-sig')
    pairs = np.array(re.findall(r'rel_alt:\s*([-\d.]+)\s+abs_alt:\s*([-\d.]+)',text),float)
    assert len(pairs) and len(pairs)==text.count('FrameCnt:')
    offsets = pairs[:,1]-pairs[:,0]
    return {'records':len(pairs),'median_absolute':float(np.median(pairs[:,1])),
            'absolute_minus_relative_m':[round(float(v),4) for v in (offsets.min(),np.median(offsets),offsets.max())]}

if __name__ == '__main__':
    data = stations(pair,side)
    data['srt'] = [telemetry(repo/'artifacts/l3/verified/intersection.srt'),telemetry(root.parent/'multi.srt')]
    data['relative_m'] = float(pose.relative_altitude_m)
    data['absolute_m'] = round(data['relative_m']+data['srt'][0]['absolute_minus_relative_m'][1],4)
    print(data)
    (root/'road_points.json').write_text(json.dumps(data,indent=2)+'\n')
