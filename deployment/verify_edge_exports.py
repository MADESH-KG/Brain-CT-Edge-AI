"""PC-only export verification. Not needed or shipped on the Pi."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'deployment/edge_validation_runtime'))
import numpy as np
import tensorflow as tf
from PIL import Image
from deployment import edge_runtime as edge
from deployment.combined_inference import analyze_scan, FINDING_MODELS
from preprocessing.ct_preprocessor import preprocess_dicom

reference=json.loads((ROOT/'deployment/stroke_quantization_diagnosis.json').read_text())
results=[]
max_diff=0.0
for row in reference['records']:
    scores=edge.run_interpreter(edge.STROKE_TFLITE,preprocess_dicom(row['image_path']))[0]
    difference=float(np.max(np.abs(scores-row['keras_scores'])))
    max_diff=max(max_diff,difference)
    assert int(scores.argmax())==row['keras'], (row,scores)
    assert difference < 1e-3, difference
    results.append({'label':row['label'],'prediction':int(scores.argmax())})
print('PASS: Float32 classifier agrees with Keras on all 60 validation samples; max score difference',max_diff,flush=True)

preprocessing_max=0.0
segmentation=[]
for key in ['bleeding','ischemia']:
    model=tf.keras.models.load_model(ROOT/f'models/stroke_{key}_segmentation.keras',compile=False)
    for name in ['Normal','Bleeding','Ischemia']:
        p=next((ROOT/f'dataset/stroke_source/Brain_Stroke_CT_Dataset/{name}/PNG').glob('*.png'))
        gray=np.asarray(Image.open(p).convert('L'))
        expected=tf.image.resize(gray[...,None],[256,256]).numpy()/255.0
        prepared=edge.resize_bilinear(gray[...,None],(256,256))/np.float32(255)
        difference=float(np.max(np.abs(prepared-expected)))
        preprocessing_max=max(preprocessing_max,difference)
        assert difference < 1e-5, difference
        baseline=model(expected[None],training=False).numpy()[0,:,:,0]
        exported=edge.run_interpreter(FINDING_MODELS[key],prepared)[0,:,:,0]
        max_probability_diff=float(np.max(np.abs(baseline-exported)))
        mask_agreement=float(np.mean((baseline>=.5)==(exported>=.5)))
        assert max_probability_diff < 0.002, (key,name,max_probability_diff)
        assert mask_agreement > .999, (key,name,mask_agreement)
        segmentation.append({'model':key,'sample_category':name,'max_probability_difference':max_probability_diff,'mask_agreement':mask_agreement})
print('PASS: stroke segmenters match Keras on Normal/Bleeding/Ischemia samples; resize maximum difference',preprocessing_max,flush=True)

case=ROOT/'dataset/stroke_source/Brain_Stroke_CT_Dataset/Bleeding/DICOM/10049.dcm'
report=analyze_scan(case,ROOT/'deployment/demo_outputs/edge_verified_10049')
assert report['summary']['status']=='complete',report
assert report['classification']['prediction']=='Bleeding',report['classification']
assert report['findings']['bleeding']['detected']
assert not report['summary']['normal_pattern']
(ROOT/'deployment/demo_outputs/edge_verified_10049/report.json').write_text(json.dumps(report,indent=2))
print('CASE 10049 corrected:',report['classification']['probabilities_percent'],report['summary']['label'],flush=True)
summary={'classifier_samples':60,'classifier_accuracy':sum(r['label']==r['prediction'] for r in results)/60,'classifier_keras_prediction_agreement':1.0,'max_classifier_score_difference':max_diff,'max_preprocessing_difference':preprocessing_max,'segmentation':segmentation,'case10049':report['classification'],'hardware':'Windows x86-64 CPU; Raspberry Pi hardware not yet tested'}
(ROOT/'deployment/edge_export_verification.json').write_text(json.dumps(summary,indent=2))
print('PASS: export verification completed',flush=True)
