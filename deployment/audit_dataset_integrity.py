"""Exact-pixel duplicate and DICOM grouping metadata audit; no model inference."""
import csv,collections,hashlib,json
from pathlib import Path
import numpy as np
import pydicom
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/project_audit'

def main():
    groups=collections.defaultdict(list);metadata=collections.Counter();patient_hashes=set()
    for split in ['train','validation','test']:
        rows=list(csv.DictReader((ROOT/f'dataset/stroke_processed/{split}.csv').open()))
        for row in rows:
            ds=pydicom.dcmread(ROOT/row['image_path'])
            array=ds.pixel_array
            digest=hashlib.sha256()
            digest.update(str(array.shape).encode());digest.update(str(array.dtype).encode());digest.update(array.tobytes())
            digest.update(str(float(getattr(ds,'RescaleSlope',1))).encode());digest.update(str(float(getattr(ds,'RescaleIntercept',0))).encode())
            groups[digest.hexdigest()].append({'split':split,'label':row['label'],'image_path':row['image_path']})
            for name in ['PatientID','StudyInstanceUID','SeriesInstanceUID']:
                value=str(getattr(ds,name,'')).strip()
                if value.lower() not in ('','unknown','anonymous','anonymized','none','0'):
                    metadata[name]+=1
                    if name=='PatientID':patient_hashes.add(hashlib.sha256(value.encode()).hexdigest())
        print('Pixel audit',split,len(rows),flush=True)
    pairs=[('train','validation'),('train','test'),('validation','test')]
    result={'image_count':sum(len(v) for v in groups.values()),'unique_pixel_and_rescale_hashes':len(groups),'dicom_nonempty_group_fields':dict(metadata),'distinct_nonempty_patient_id_hashes':len(patient_hashes),'cross_split_duplicate_groups':{},'conflicting_class_duplicate_groups':sum(len({v['label'] for v in group})>1 for group in groups.values())}
    for a,b in pairs:
        matched=[g for g in groups.values() if a in {r['split'] for r in g} and b in {r['split'] for r in g}]
        result['cross_split_duplicate_groups'][a+'_'+b]={'unique_hashes':len(matched),'examples':matched[:3]}
    summary=json.loads((OUT/'summary.json').read_text());summary['pixel_integrity_audit']=result;(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
