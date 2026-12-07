"""Read-only primary-source reference checks. No local data is uploaded."""
import datetime
import hashlib
import re
import urllib.request
import design as d

SOURCES=[
    ('Datasheets for Datasets','https://arxiv.org/abs/1803.09010','Dataset documentation structure; not a certification.'),
    ('HOTA: A Higher Order Metric for Evaluating Multi-object Tracking','https://arxiv.org/abs/2009.07736','Future tracking comparison. This release does not implement HOTA.'),
    ('EMVA 1288','https://www.emva.org/standards-technology/emva-1288/','Sensor-characterization terminology. No EMVA compliance is claimed.'),
    ('NIST experimental design','https://www.itl.nist.gov/div898/handbook/pri/section3/pri3.htm','Controlled-factor design background. The 400 cases are not a full factorial.'),
    ('Basilisk basic orbit example','https://hanspeterschaub.info/basilisk/examples/scenarioBasicOrbit.html','Possible external propagator cross-check. Basilisk was not run in v4.')]


def main():
    rows=[]
    for name,url,scope in SOURCES:
        row=dict(name=name,url=url,scope=scope,checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 research-reference-check'})
            with urllib.request.urlopen(req,timeout=20) as response:
                body=response.read(500000);row['http_status']=response.status
                row['final_url']=response.url;row['response_sha256']=hashlib.sha256(body).hexdigest()
            title=re.search(r'<title[^>]*>(.*?)</title>',body.decode('utf-8','replace'),flags=re.S|re.I)
            row['page_title']=re.sub(r'\s+',' ',title.group(1)).strip() if title else ''
            row['retrieved']=True
        except Exception as exc:row.update(retrieved=False,error=str(exc))
        rows.append(row);print(name,row['retrieved'],flush=True)
    d.c.save_json(d.ROOT/'docs/source_register.json',rows)


if __name__=='__main__':main()
