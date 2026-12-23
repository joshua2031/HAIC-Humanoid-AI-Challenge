"""Same cone region at collection and inference."""
import numpy as np

def crop(image, box):
    x,y,w,h=box
    r=int(np.ceil(.67*max(w,h)))
    u,v=x+w//2,y+h//2
    return image[max(0,v-r):v+r,max(0,u-r):u+r].copy()

import os
from urllib.parse import urlsplit
from http.client import HTTPConnection
import json
from custom.team_inference import encode_views

def classify(task,images):
    """Issue an explicit opt-in request via the notebook SSH loopback."""
    url=urlsplit(os.environ['HAIC_HEADS_URL'])
    if url.scheme!='http' or url.hostname!='127.0.0.1' or not url.port or url.path not in ('','/'):
        raise ValueError('HAIC_HEADS_URL must be the team loopback tunnel')
    if task not in ('cone','room') or not 1<=len(images)<=4:raise ValueError('invalid batch')
    client=HTTPConnection('127.0.0.1',url.port,timeout=25)
    try:
        client.request('POST','/'+task,json.dumps(encode_views(images)),{'Content-Type':'application/json'})
        response=client.getresponse()
        if response.status!=200:raise RuntimeError(f'heads HTTP status {response.status}')
        reply=json.loads(response.read(16001))
    finally:client.close()
    labels=('classroom','medical','cafeteria') if task=='room' else ('blue','green','orange','background')
    scores=np.asarray(reply['scores'],float)
    if tuple(reply['labels'])!=labels or scores.shape!=(len(images),len(labels)) or not np.isfinite(scores).all():
        raise ValueError('invalid scores')
    return labels,scores

def confirm(rgb,candidates,color):
    accepted=[]
    for i in range(0,len(candidates),4):
        detections=candidates[i:i+4]
        labels,logits=classify('cone',[crop(rgb,c.bbox) for c in detections])
        for d,row in zip(detections,logits):
            p=np.exp(row-row.max())
            if p[labels.index(color)]/p.sum()>=.5:accepted.append(d)
    return accepted
