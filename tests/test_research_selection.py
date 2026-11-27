import copy
import json

import torch
from transformers import GPT2Config

from lif_cot.models.official_coconut import OfficialCoconutReasoner
from lif_cot.runtime import read_checkpoint, save_checkpoint
from lif_cot.training.engine import train_updates
from lif_cot.training.phase2 import load_reasoner


def test_official_coconut_cached_generation_and_gradients(tmp_path):
    torch.manual_seed(42)
    config = GPT2Config(n_layer=2,n_head=2,n_embd=16,n_positions=40,vocab_size=40,
                        resid_pdrop=0,embd_pdrop=0,attn_pdrop=0)
    model = OfficialCoconutReasoner(config.to_dict()).eval()
    model.configure_token_ids({'special_token_ids':[38,37,39],'eos_token_id':36})
    ids = torch.tensor([[1,2,38,39,39,37]])
    mask = torch.ones_like(ids)
    actual = model.generate(ids,mask,max_new_tokens=8,eos_token_id=36)
    reference = model._core().generate(ids,mask,max_new_tokens=8)[0].tolist()[ids.shape[1]:]
    def without_eos(sequence):
        return sequence[:sequence.index(36)] if 36 in sequence else sequence
    assert without_eos(actual) == without_eos(reference)
    architecture={'backbone':config.to_dict(),'mixture_size':40,'mode':'coconut','temperature':0.05,
                  'implementation':'official_coconut','special_token_ids':[38,37,39],'eos_token_id':36}
    save_checkpoint(tmp_path/'model.pt',model,architecture)
    restored,_=load_reasoner(tmp_path/'model.pt')
    restored.eval()
    assert restored.generate(ids,mask,max_new_tokens=8,eos_token_id=36)==actual
    model.train()
    train_ids = torch.cat((ids,torch.tensor([[4,5]])),dim=1)
    labels = train_ids.clone()
    labels[:,:ids.shape[1]] = -100
    loss = model(train_ids,torch.ones_like(train_ids),labels=labels).loss
    loss.backward()
    assert torch.isfinite(loss)
    assert model.lm.transformer.h[0].attn.c_attn.weight.grad.abs().sum() > 0


def test_validation_selection_restores_best_and_early_stops(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda:None)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:0)
    model = torch.nn.Linear(1,1,bias=False)
    model.weight.data.zero_()
    config = {'precision':'fp32','seed':1234,'training':{'batch_size':1,'gradient_accumulation':1,
              'lr':0.1,'weight_decay':0,'max_grad_norm':100,'checkpoint_every':1,'log_every':1,
              'validation_examples':0,'early_stopping_patience':2,'select_best_at_stage_end':True}}
    rows = [{'target':1.0}]
    validation = [{'target':0.0}]
    def loss_fn(batch):
        return (model(torch.ones(1,1))-batch[0]['target']).square().mean(),{}
    report = train_updates(model,{},config,tmp_path,'fit',10,rows,validation,lambda r:r,loss_fn)
    assert report['stopped_early'] and report['optimizer_updates'] == 3
    best = read_checkpoint(tmp_path/'fit/best-model.pt')
    last = read_checkpoint(tmp_path/'fit/checkpoint.pt')
    torch.testing.assert_close(model.weight,best['model']['weight'])
    assert not torch.equal(model.weight,last['model']['weight'])


def test_cot_warmup_to_official_coconut_curriculum(tmp_path,monkeypatch):
    from transformers import GPT2LMHeadModel
    import lif_cot.training.phase2 as phase2
    import lif_cot.models.hybrid as hybrid_module
    import lif_cot.models.official_coconut as official_module
    from lif_cot.data import collate
    torch.set_num_threads(1)
    cfg=GPT2Config(n_layer=1,n_head=1,n_embd=8,n_positions=64,vocab_size=50257,
                   resid_pdrop=0,embd_pdrop=0,attn_pdrop=0).to_dict()
    def make_small(config,pretrained=None):
        return GPT2LMHeadModel(GPT2Config.from_dict(config))
    monkeypatch.setattr(phase2,'ROOT',tmp_path)
    monkeypatch.setattr(phase2,'architecture_for',lambda c:{'backbone':cfg,'mixture_size':1,'temperature':0.05})
    monkeypatch.setattr(hybrid_module,'make_lm',make_small)
    monkeypatch.setattr(official_module,'make_lm',make_small)
    monkeypatch.setattr(torch.nn.Module,'cuda',lambda self:self)
    monkeypatch.setattr(phase2,'collate',lambda rows,pad,device:collate(rows,pad,'cpu'))
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda:None)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:0)
    data=tmp_path/'data'
    data.mkdir()
    record={'question':'How many?','steps':['1+1=2','2+0=2'],'answer':'2'}
    for split in ['train','valid']:
        (data/f'{split}.jsonl').write_text(json.dumps(record)+'\n')
    config={'backbone':'gpt2','seed':1234,'precision':'fp32','gradient_checkpointing':False,
            'dataset':{'prepared':'data'},'training':{'batch_size':1,'gradient_accumulation':1,'lr':0.001,
            'weight_decay':0,'max_grad_norm':1,'checkpoint_every':1,'log_every':1,'validation_examples':0,
            'select_best_at_stage_end':True,'stage_milestones':{'curriculum-0':[1]}},
            'phase2':{'reset_optimizer':True,'strategy':'A','epochs':1,'max_latent_stage':3,
                      'terminal_stage':True,'c_thought':2,'lr':0.001,'updates_per_stage':0}}
    phase2.train_phase2(config,tmp_path/'cot',mode='cot')
    milestone=tmp_path/'cot/curriculum-0/milestone-1.pt'
    assert milestone.exists()
    config=copy.deepcopy(config)
    config['phase2'].update(implementation='official_coconut',initial_cot_checkpoint=str(milestone),
                             stage_epochs=[1,1,1,1,1],only_stages=[1,4])
    reports=phase2.train_phase2(config,tmp_path/'coconut',mode='coconut')
    assert [r['stage'] for r in reports]==['curriculum-1','curriculum-4']
    assert all(r['selected_update']==1 for r in reports)
    restored,architecture=load_reasoner(tmp_path/'coconut/export/model.pt')
    assert isinstance(restored,OfficialCoconutReasoner)
    assert architecture['backbone']['vocab_size']==50260
