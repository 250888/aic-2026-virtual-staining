"""Isolated, from-scratch, per-organ single-target training using primary engine."""
import copy,csv,hashlib,json,os,random,sys,time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset,Sampler
SOURCE=Path(os.environ.get('AIC_PRIMARY_SOURCE','<DATA_ROOT>/reform'))
sys.path.insert(0,str(SOURCE/'src'))
from virtual_staining.engine.validator import Validator
from virtual_staining.engine.trainer import Trainer
from compliance_monitor import ComplianceMonitor
from validate_single_target import model_hash
ROOT=Path(__file__).resolve().parent.parent
FOCUS={'colon':'CD68','liver':'CD45RO','stomach':'CD68'}
COLUMNS={'CD68':'cd68_path','CD45RO':'cd45ro_path','HLA-DR':'hla_dr_path','Vimentin':'vimentin_path'}

def assigned(row):
    stem=str(row.get('patch_id') or row.get('stem') or Path(row['dapi_path']).stem)
    organ=stem.split('__',1)[0]
    if organ not in FOCUS:raise ValueError('No authoritative organ prefix: '+stem)
    return organ,FOCUS[organ]

def verify_rows(rows):
    for row in rows:
        organ,target=assigned(row)
        actual={m for m,col in COLUMNS.items() if str(row.get(col,'')).strip()}
        if actual!={target}:raise ValueError(f'{organ}: expected ONLY {target} GT, found {actual}')

class FocusedDataset(Dataset):
    def __init__(self,rows,root,config,train,original_loader):
        self.rows=list(rows);verify_rows(self.rows);self.transform=None
        self.indices={m:[] for m in sorted(set(FOCUS.values()))};self.local={};self.parts={}
        for i,row in enumerate(self.rows):self.indices[assigned(row)[1]].append(i)
        for marker,indices in self.indices.items():
            if not indices:continue
            cfg=copy.deepcopy(config);cfg['data']['targets']=[marker]
            cfg['train']['batch_size']=int(config['train']['batch_size']) if train else 1
            self.parts[marker]=original_loader([self.rows[i] for i in indices],root,cfg,train=train).dataset
            for local,i in enumerate(indices):self.local[i]=(marker,local)
        if train:self.transform='paired-training-only'
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        marker,local=self.local[i];sample=dict(self.parts[marker][local])
        assert set(sample['targets'])=={marker}
        sample.pop('organ',None);sample.pop('organ_id',None)
        return sample

class HomogeneousBatches(Sampler):
    """Each row exactly once/epoch; one target per batch, no replacement."""
    def __init__(self,dataset,batch_size,generator):
        self.groups=[v for v in dataset.indices.values() if v];self.batch_size=batch_size;self.generator=generator
    def __len__(self):return sum((len(v)+self.batch_size-1)//self.batch_size for v in self.groups)
    def __iter__(self):
        batches=[]
        for group in self.groups:
            order=torch.randperm(len(group),generator=self.generator).tolist()
            values=[group[i] for i in order]
            batches.extend(values[i:i+self.batch_size] for i in range(0,len(values),self.batch_size))
        for i in torch.randperm(len(batches),generator=self.generator).tolist():yield batches[i]

class FocusValidator(Validator):
    def _predict(self,inputs,task_name,model_kwargs=None,prototype_diagnostics=None,prototype_metadata=None):
        assert not self.tta and task_name in set(FOCUS.values()) and not model_kwargs
        with self._autocast():out=self.model(inputs,task_name=task_name)
        assert set(out.predictions)=={task_name}
        return out.predictions
    def evaluate(self,*,records_path=None):
        assert not self.tta and self.dataloader.batch_size==1 and self.dataloader.dataset.transform is None
        py,npstate,cpu=random.getstate(),np.random.get_state(),torch.get_rng_state()
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        self.image_spec={m:{'mode':'RGB','storage_channels':3,'logical_channels':1} for m in FOCUS.values()}
        before=model_hash(self.model);monitor=ComplianceMonitor(self.model,spatial_shape=(256,256))
        folder=ROOT/'validation_audit'/str(time.time_ns());folder.mkdir(parents=True)
        try:
            result=super().evaluate(records_path=folder/'per_image.csv')
            assert monitor.calls==len(self.dataloader.dataset) and model_hash(self.model)==before
            proof={'runtime':monitor.report(),'model_before':before,'model_after':model_hash(self.model),'rng_restored':True}
            (folder/'compliance.json').write_text(json.dumps(proof,indent=2))
            result['focused_runtime_evidence']=proof
            return result
        finally:
            monitor.close();random.setstate(py);np.random.set_state(npstate);torch.set_rng_state(cpu)
            if cuda is not None:torch.cuda.set_rng_state_all(cuda)

class FocusTrainer(Trainer):
    def _compute_loss(self,output,targets,**kwargs):
        assert len(targets)==1 and set(output.predictions)==set(targets),'Forbidden extra training target'
        result=super()._compute_loss(output,targets,**kwargs)
        assert set(result[2])==set(targets),'Loss includes unassigned marker'
        return result
    def _backward_microbatch(self,batch,**kwargs):
        assert len(batch['targets'])==1
        marker=next(iter(batch['targets']))
        for path in batch['dapi_path']:
            organ,expected=assigned({'dapi_path':path});assert expected==marker
            self.focus_counts[organ]+=1
        result=super()._backward_microbatch(batch,**kwargs)
        if not (ROOT/'first_batch_verified.json').exists():
            (ROOT/'first_batch_verified.json').write_text(json.dumps({'at':time.time(),'target':marker,
                'batch':len(batch['dapi_path']),'forward_and_loss_single_target_verified':True,'model_kwargs':[]},indent=2))
        return result
    def train_epoch(self,epoch=0,**kwargs):
        self.focus_counts=Counter();decodes=Counter();current=[None,0]
        original=self.model._decode_task
        def before(module,args,kws):
            assert len(args)==1 and set(kws)=={'task_name'} and kws['task_name'] in set(FOCUS.values())
            current[:]=[kws['task_name'],0]
        def decode(*args,**kws):
            marker=kws.get('task',args[2] if len(args)>2 else None)
            current[1]+=1;assert marker==current[0] and current[1]==1
            decodes[marker]+=1
            return original(*args,**kws)
        handle=self.model.register_forward_pre_hook(before,with_kwargs=True);self.model._decode_task=decode
        try:result=super().train_epoch(epoch,**kwargs)
        finally:handle.remove();self.model._decode_task=original
        expected=Counter(assigned(row)[0] for row in self.dataloader.dataset.rows)
        assert self.focus_counts==expected,(self.focus_counts,expected)
        proof={'epoch':epoch,'GT_samples_by_organ':dict(self.focus_counts),'single_decoder_batches':dict(decodes),
            'fixed_targets':FOCUS,'no_other_GT_loaded':True,'extra_model_inputs':[]}
        folder=ROOT/'training_audit';folder.mkdir(exist_ok=True)
        (folder/f'epoch_{epoch:03d}.json').write_text(json.dumps(proof,indent=2))
        return result

def main():
    from virtual_staining import cli
    from virtual_staining.utils.seed import seed_worker
    import virtual_staining.engine.trainer as tm
    audit=json.loads((ROOT/'preparation_complete.json').read_text())
    for relative,expected in audit['source_files'].items():
        assert hashlib.sha256((SOURCE/relative).read_bytes()).hexdigest()==expected,relative
    assert not any(x in sys.argv for x in ['--initial-checkpoint','--pretrain-checkpoint'])
    original_loader=cli._make_loader;original_discovery=cli._resolve_discovery
    original_hardware=cli._apply_hardware_defaults;original_stats=cli.model_statistics
    def hardware(config):
        original_hardware(config);config['model']['base_channels']=48
        assert config['train']['batch_size']==4 and config['project']['seed']==2026
    def discovery(root,*,config=None,output_path=None):
        return original_discovery(root,config=config,output_path=ROOT/'artifacts/data_discovery.json')
    def manifests(root,config):
        return SimpleNamespace(**{s+'_manifest':ROOT/'focused_manifests'/(s+'_manifest.csv') for s in ['train','val','test','smoke']})
    def loader(manifest,root,config,*,train,inference=False,activity_plan=None):
        assert not inference and not config.get('model',{}).get('context',{}).get('enabled',False)
        rows=cli.read_manifest(manifest) if isinstance(manifest,(str,Path)) else manifest
        dataset=FocusedDataset(rows,root,config,train,original_loader)
        generator=torch.Generator().manual_seed(2026)
        options=dict(num_workers=int(config['data']['num_workers']) if train else 0,
            generator=generator,pin_memory=torch.cuda.is_available())
        if train:
            return DataLoader(dataset,batch_sampler=HomogeneousBatches(dataset,4,generator),worker_init_fn=seed_worker,**options)
        return DataLoader(dataset,batch_size=1,shuffle=False,**options)
    def stats(*args,**kwargs):
        kwargs['forward_kwargs']={'task_name':'CD68'};return original_stats(*args,**kwargs)
    def model_kwargs(metadata):
        assert not any(k in metadata for k in ['organ','organ_id','context_tiles','context_valid_mask'])
        return {}
    cli._apply_hardware_defaults=hardware;cli._resolve_discovery=discovery;cli._ensure_manifests=manifests
    cli._make_loader=loader;cli.Trainer=FocusTrainer;cli.Validator=FocusValidator;cli.model_statistics=stats
    tm.model_kwargs_from_metadata=model_kwargs
    return cli.main()

if __name__=='__main__':sys.exit(main())
