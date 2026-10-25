"""Reproducible component evaluation and split-leakage audit; no training."""
import csv,json,sys,time,hashlib,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'deployment/edge_validation_runtime'))
import numpy as np
from PIL import Image
from deployment import edge_runtime as edge
from preprocessing.ct_preprocessor import preprocess_dicom

OUT=ROOT/'results/project_audit';OUT.mkdir(parents=True,exist_ok=True)
def path(value):return ROOT/str(value).replace('\\','/')
def read(name):return list(csv.DictReader((ROOT/name).open()))
class Runner:
    def __init__(self,model):
        self.i=edge.interpreter_class()(model_path=str(model),num_threads=2);self.i.allocate_tensors()
        self.a=self.i.get_input_details()[0];self.b=self.i.get_output_details()[0]
    def __call__(self,image):
        x=np.asarray(image,dtype=np.float32)[None]
        if np.issubdtype(self.a['dtype'],np.integer):
            scale,zero=self.a['quantization'];limits=np.iinfo(self.a['dtype'])
            x=np.clip(np.round(x/scale+zero),limits.min,limits.max).astype(self.a['dtype'])
        self.i.set_tensor(self.a['index'],x.astype(self.a['dtype']));self.i.invoke();y=self.i.get_tensor(self.b['index']).astype(np.float32)
        if np.issubdtype(self.b['dtype'],np.integer):
            scale,zero=self.b['quantization'];y=(y-zero)*scale
        return y

def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def classification():
    rows=read('dataset/stroke_processed/test.csv');models=[('float32',edge.STROKE_TFLITE),('int8_previous',ROOT/'deployment/stroke_mobilenetv2_int8.tflite')]
    runners={name:Runner(model) for name,model in models};conf={name:np.zeros((3,3),dtype=int) for name,_ in models};records=[]
    for index,row in enumerate(rows):
        image=preprocess_dicom(str(path(row['image_path'])));truth=int(row['label']);record={'image_path':row['image_path'],'label':truth}
        for name,runner in runners.items():
            scores=runner(image)[0];pred=int(scores.argmax());conf[name][truth,pred]+=1
            record[name+'_prediction']=pred
            for label,score in zip(edge.CLASS_NAMES,scores):record[name+'_'+label]=float(score)
        records.append(record)
        if (index+1)%100==0:print('Stroke test',index+1,'/',len(rows),flush=True)
    result={}
    for name,matrix in conf.items():
        per={}
        for index,label in enumerate(edge.CLASS_NAMES):
            tp=int(matrix[index,index]);actual=int(matrix[index].sum());predicted=int(matrix[:,index].sum())
            per[label]={'support':actual,'precision':tp/predicted if predicted else 0,'recall':tp/actual if actual else 0,'f1':2*tp/(actual+predicted) if actual+predicted else 0}
        result[name]={'samples':len(rows),'accuracy':float(np.trace(matrix)/matrix.sum()),'balanced_accuracy':float(np.mean([v['recall'] for v in per.values()])),'confusion_matrix_true_rows':matrix.tolist(),'per_class':per}
    write_csv('stroke_test_predictions.csv',records)
    print('STROKE',json.dumps(result),flush=True)
    return result

def segmentation(kind):
    if kind=='edema':
        rows=read('dataset/edema_processed/test.csv');runner=Runner(edge.EDEMA_TFLITE);threshold=.3
    else:
        rows=[r for r in read('deployment/demo_outputs/stroke_segmentation_v1/manifest.csv') if r['split']=='val'];runner=Runner(ROOT/f'deployment/edge_models/stroke_{kind}_segmentation_float32.tflite');threshold=.5
    records=[]
    for index,row in enumerate(rows):
        with Image.open(path(row['image_path'])) as im:gray=np.asarray(im.convert('L'))
        if kind=='edema':
            image=edge.load_image(path(row['image_path']));raw=runner(image)[0,:,:,0];prob=1/(1+np.exp(-np.clip(raw,-80,80)));size=(224,224)
        else:
            image=edge.resize_bilinear(gray[...,None],(256,256))/np.float32(255);prob=runner(image)[0,:,:,0];size=(256,256)
        category=row.get('category','Edema' if row['label']=='1' else 'Normal') if kind=='edema' else row['category']
        target=kind=='edema' or category.lower()==kind
        if target:
            with Image.open(path(row['mask_path'])) as im:gt=np.asarray(im.convert('L').resize(size,Image.Resampling.NEAREST))>0
        else:gt=np.zeros(prob.shape,dtype=bool)
        pred=prob>=threshold;tp=int((gt&pred).sum());fp=int((~gt&pred).sum());fn=int((gt&~pred).sum());positive=bool(gt.any())
        record={'image_path':row['image_path'],'category':category,'positive':int(positive),'true_pixels':int(gt.sum()),'predicted_pixels':int(pred.sum()),'tp':tp,'fp':fp,'fn':fn,'dice':2*tp/(2*tp+fp+fn) if positive else '', 'iou':tp/(tp+fp+fn) if positive else ''}
        records.append(record)
        if (index+1)%150==0:print(kind,index+1,'/',len(rows),flush=True)
    pos=[r for r in records if r['positive']];neg=[r for r in records if not r['positive']]
    tp=sum(r['tp'] for r in records);fp=sum(r['fp'] for r in records);fn=sum(r['fn'] for r in records)
    result={'split':'test' if kind=='edema' else 'validation','samples':len(rows),'positive_samples':len(pos),'positive_mean_dice':float(np.mean([r['dice'] for r in pos])),'positive_median_dice':float(np.median([r['dice'] for r in pos])),'positive_mean_iou':float(np.mean([r['iou'] for r in pos])),'positive_nonempty_prediction_count':sum(r['predicted_pixels']>0 for r in pos),'positive_prediction_overlaps_reference_count':sum(r['tp']>0 for r in pos),'negative_samples':len(neg),'negative_false_positive_slices':sum(r['predicted_pixels']>0 for r in neg),'micro_pixel_precision':tp/(tp+fp) if tp+fp else 0,'micro_pixel_recall':tp/(tp+fn) if tp+fn else 0,'threshold':threshold,'negative_fp_by_category':{cat:{'samples':sum(r['category']==cat for r in neg),'false_positive_slices':sum(r['category']==cat and r['predicted_pixels']>0 for r in neg)} for cat in sorted({r['category'] for r in neg})}}
    write_csv(kind+'_segmentation.csv',records);print(kind.upper(),json.dumps(result),flush=True);return result

def audit_splits():
    stroke={s:read(f'dataset/stroke_processed/{s}.csv') for s in ['train','validation','test']}
    edema={s:read(f'dataset/edema_processed/{s}.csv') for s in ['train','validation','test']}
    pairs=[('train','validation'),('train','test'),('validation','test')]
    result={'stroke_path_overlap':{},'edema_patient_overlap':{},'edema_path_overlap':{}}
    for a,b in pairs:
        result['stroke_path_overlap'][a+'_'+b]=len({r['image_path'] for r in stroke[a]}&{r['image_path'] for r in stroke[b]})
        result['edema_patient_overlap'][a+'_'+b]=len({r['patient_id'] for r in edema[a]}&{r['patient_id'] for r in edema[b]})
        result['edema_path_overlap'][a+'_'+b]=len({r['image_path'] for r in edema[a]}&{r['image_path'] for r in edema[b]})
    manifest=read('deployment/demo_outputs/stroke_segmentation_v1/manifest.csv')
    trained={(r['category'],Path(r['image_path']).stem) for r in manifest if r['split']=='train'}
    test={(r['class_name'],Path(r['image_path']).stem) for r in stroke['test']}
    result['classifier_test_images_used_for_segmentation_training']=len(trained&test)
    result['classifier_test_images']=len(test)
    result['stroke_split_unit']='random slices/files; patient-independent separation is not established by the split script'
    result['segmentation_masks']='derived by differencing annotation overlays; not independently adjudicated clinical masks'
    result['combined_independent_test_available']=False
    print('SPLIT AUDIT',json.dumps(result),flush=True);return result

def main():
    summary={'models':'Current local Float32 TFLite exports; previous INT8 classifier included for comparison','hardware':'Windows CPU with LiteRT; not a Raspberry Pi benchmark','scope':'Component metrics only, not a single combined-system accuracy or clinical validation'}
    summary['splits']=audit_splits()
    summary['stroke_classification']=classification();(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    for kind in ['edema','bleeding','ischemia']:
        summary[kind+'_segmentation']=segmentation(kind);(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print('COMPLETE',OUT/'summary.json',flush=True)

if __name__=='__main__':main()
