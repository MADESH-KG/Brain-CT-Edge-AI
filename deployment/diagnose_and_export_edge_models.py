import csv, json, time, hashlib, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import tensorflow as tf
from preprocessing.ct_preprocessor import preprocess_dicom
from deployment.final_inference import run_interpreter, STROKE_TFLITE
root=Path.cwd()
model=tf.keras.models.load_model(root/'models/stroke_mobilenetv2.keras',compile=False)
case=root/'dataset/stroke_source/Brain_Stroke_CT_Dataset/Bleeding/DICOM/10049.dcm'
x=preprocess_dicom(str(case))
print('CASE 10049 KERAS',model(x[None],training=False).numpy().tolist(), 'INT8',run_interpreter(STROKE_TFLITE,x).tolist(),flush=True)
validation=list(csv.DictReader((root/'dataset/stroke_processed/validation.csv').open()))
selected=[]
for label in ['0','1','2']:
    rows=[row for row in validation if row['label']==label]
    chosen=np.random.default_rng(42).choice(len(rows),size=min(20,len(rows)),replace=False)
    selected += [rows[int(i)] for i in chosen]
records=[]
for row in selected:
    path=root/row['image_path'].replace('\\','/')
    x=preprocess_dicom(str(path))
    f=model(x[None],training=False).numpy()[0]
    q=run_interpreter(STROKE_TFLITE,x)[0]
    records.append({'label':int(row['label']),'keras':int(f.argmax()),'int8':int(q.argmax()),'keras_scores':f.tolist(),'int8_scores':q.tolist(),'image_path':str(path)})
summary={'samples':len(records),'keras_accuracy':sum(r['keras']==r['label'] for r in records)/len(records),'int8_accuracy':sum(r['int8']==r['label'] for r in records)/len(records),'case10049_keras':model(preprocess_dicom(str(case))[None],training=False).numpy()[0].tolist(),'records':records}
(root/'deployment/stroke_quantization_diagnosis.json').write_text(json.dumps(summary,indent=2))
print('VALIDATION SUMMARY', {k:v for k,v in summary.items() if k!='records'},flush=True)
out=root/'deployment/edge_models';out.mkdir(exist_ok=True)
for name,path in [('stroke_mobilenetv2_float32',root/'models/stroke_mobilenetv2.keras'),('stroke_bleeding_segmentation_float32',root/'models/stroke_bleeding_segmentation.keras'),('stroke_ischemia_segmentation_float32',root/'models/stroke_ischemia_segmentation.keras')]:
    m=model if name=='stroke_mobilenetv2_float32' else tf.keras.models.load_model(path,compile=False)
    converter=tf.lite.TFLiteConverter.from_keras_model(m)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    payload=converter.convert()
    dest=out/(name+'.tflite');dest.write_bytes(payload)
    print('EXPORTED',dest.name,len(payload),hashlib.sha256(payload).hexdigest(),flush=True)
print('DONE',flush=True)
