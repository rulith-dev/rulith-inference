from collections import Counter
import http.server
import threading
import json
import os
import subprocess
import sys
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manager as m
from mode_coordinator import Engines
from brain_runtime_host import HostError

def gguf(path):
    def s(text):
        b=text.encode();return struct.pack('<Q',len(b))+b
    fields=s('general.name')+struct.pack('<I',8)+s('Small model')
    fields+=s('tokenizer.ggml.tokens')+struct.pack('<IIQ',9,8,2)+s('one')+s('two')
    fields+=s('general.architecture')+struct.pack('<I',8)+s('qwen4exp')
    fields+=s('qwen4exp.context_length')+struct.pack('<II',4,32768)
    for key, value in [('block_count',48),('embedding_length',2560),('attention.head_count',24),('attention.head_count_kv',2)]:
        fields += s('qwen4exp.'+key)+struct.pack('<II',4,value)
    path.write_bytes(b'GGUF'+struct.pack('<IQQ',3,0,8)+fields)

def gguf_tensors(path,tensors,arch='qwen4exp'):
    """A GGUF v3 file with real tensor infos and a data section: tensors = [(name, dims, type, bytes)]."""
    def s(text):
        b=text.encode();return struct.pack('<Q',len(b))+b
    kv=s('general.architecture')+struct.pack('<I',8)+s(arch)+s('general.name')+struct.pack('<I',8)+s('tiny')
    infos,offset,data=b'',0,b''
    for name,dims,ttype,payload in tensors:
        infos+=s(name)+struct.pack('<I',len(dims))+b''.join(struct.pack('<Q',d) for d in dims)+struct.pack('<IQ',ttype,offset)
        data+=payload;offset+=len(payload)
        pad=-offset%32;data+=b'\0'*pad;offset+=pad
    head=b'GGUF'+struct.pack('<IQQ',3,len(tensors),2)+kv+infos
    path.write_bytes(head+b'\0'*(-len(head)%32)+data)

def gguf_q35(path,blocks=41,nextn=1,name='Qwen3.6-35B-A3B',trunk=True,arch='qwen35moe'):
    """A qwen35moe GGUF header with Qwen3.6-35B-A3B's shape keys and tiny tensors (32 bytes each): the embeddings, the
    head, an expert tensor per trunk block and the MTP block (blk.<trunk>) when nextn; trunk=False makes a draft file of
    the MTP block alone, as one extracted from Unsloth's MTP file would be."""
    kv=[('general.architecture',8,arch),('general.name',8,name),(f'{arch}.block_count',4,blocks),(f'{arch}.context_length',4,262144),
        (f'{arch}.embedding_length',4,2048),(f'{arch}.attention.head_count',4,16),(f'{arch}.attention.head_count_kv',4,2),
        (f'{arch}.attention.key_length',4,256),(f'{arch}.attention.value_length',4,256),(f'{arch}.expert_used_count',4,8),
        (f'{arch}.expert_feed_forward_length',4,512),(f'{arch}.ssm.conv_kernel',4,4),(f'{arch}.ssm.state_size',4,128),
        (f'{arch}.ssm.group_count',4,16),(f'{arch}.ssm.inner_size',4,4096),(f'{arch}.full_attention_interval',4,4)]
    if nextn: kv.append((f'{arch}.nextn_predict_layers',4,nextn))
    n_layer=blocks-nextn
    names=['token_embd.weight','output.weight']+([f'blk.{i}.ffn_up_exps.weight' for i in range(n_layer)] if trunk else [])
    names+=[f'blk.{i}.{t}' for i in range(n_layer,blocks) for t in ('nextn.eh_proj.weight','ffn_up_exps.weight')]
    fields = {key: value for key, _, value in kv}
    if arch == 'qwen4exp':
        shape = {'context_length':1048576, 'ssm.time_step_rank':32, 'hyper_connection.count':4,
                 'attention.recurrent_layers':[i % 4 != 3 and i < n_layer for i in range(blocks)],
                 'attention.compress_ratios':[4 if i % 4 == 3 or i >= n_layer else 0 for i in range(blocks)],
                 'attention.indexer.key_length':128, 'attention.indexer.head_count':4, 'attention.indexer.top_k':2048}
        if trunk:
            shape.update({'ple.layers':[1], 'ple.ngram_size':3, 'ple.conv_kernel':4})
            names.append('per_layer_token_embd.weight')
        fields.update({f'{arch}.{k}':v for k,v in shape.items()})
    tiny_header(path, fields, names)


def tiny_header(path, fields, names=()):
    """GGUF v3 metadata and 32-byte tensor spans for shape/placement tests."""
    def s(text):
        b=text.encode();return struct.pack('<Q',len(b))+b
    def value(v):
        if isinstance(v, str): return struct.pack('<I',8) + s(v)
        if isinstance(v, list):
            return struct.pack('<IIQ',9,4,len(v)) + struct.pack(f'<{len(v)}I',*v)
        return struct.pack('<II',4,v)
    kv=b''.join(s(k)+value(v) for k,v in fields.items())
    infos=b''.join(s(n)+struct.pack('<IQIQ',1,8,0,32*i) for i,n in enumerate(names))
    head=b'GGUF'+struct.pack('<IQQ',3,len(names),len(fields))+kv+infos
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(head+b'\0'*(-len(head)%32)+b'w'*32*len(names))

def first_model(refresh=True):
    # the catalog sorts by role, and the draft and projector created in setUp sort before the model
    return next(x for x in m.catalog(refresh)['models'] if x['role']=='model')

class ManagerTests(unittest.TestCase):
    def test_status_and_slots_subprocess_poll_cycles(self):
        # Exercise the same short-lived processes and stdin requests as the desktop timer.
        counts = Counter()
        live = os.urandom(18).hex()
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_GET(self):
                code=200 if self.headers.get('Authorization')=='Bearer '+live or self.path=='/health' else 401
                counts[self.path,code]+=1
                self.send_response(code);self.end_headers()
                self.wfile.write({'/health':b'{"status":"ok"}','/slots':b'[]','/v1/models':b'{"data":[]}'}.get(self.path,b'{}'))
        with http.server.HTTPServer(('127.0.0.1',0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                record=dict(identity=m.process_identity(os.getpid()),host='127.0.0.1',port=server.server_port,
                            model_path='fixture.gguf',api_key=live,adopted=False)
                script=("import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);import manager as m;"
                        "m.DATA=Path(sys.argv[2]);m.RUNTIME=Path(sys.executable);m.main()")
                cmd=[sys.executable,'-I','-B','-S','-c',script,str(Path(__file__).parent),str(m.DATA)]
                for variant in ('managed','changed_saved','legacy','adopted'):
                    rec=dict(record)
                    if variant=='changed_saved':self.save_network(port=server.server_port,api_key=os.urandom(18).hex())
                    if variant=='legacy':del rec['api_key']
                    if variant=='adopted':rec.update(adopted=True,api_key='')
                    m.atomic_json(m.DATA/'process.json',rec)
                    for _ in range(4):
                        for op in ('status','slots'):
                            proc=subprocess.run(cmd,input=json.dumps(dict(op=op)).encode(),capture_output=True,timeout=20)
                            reply=json.loads(proc.stdout)
                            self.assertTrue(reply['ok'])
                            if op=='status':
                                self.assertEqual(reply['data'].get('failure_code'),
                                                 'status_unavailable' if variant in ('legacy','adopted') else None)
                self.assertEqual(counts,Counter({('/health',200):8,('/v1/models',200):8,('/slots',200):8}))
            finally:
                server.shutdown();thread.join()

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()   # long path names: the catalogue lists them resolved
        self.context=dict(permit=True,owner=dict(host='inference',install_id=str(m.uuid.uuid4()),instance_id=str(m.uuid.uuid4())))
        for p in (patch.object(m,'brain_home',return_value=self.root/'brain'),
                  patch.object(m,'listener_matches',return_value=True),
                  patch.object(Engines,'admission',side_effect=lambda mode,r,tid,admit:dict(admit=admit,in_flight=0))):
            p.start();self.addCleanup(p.stop)
        self.patcher=patch.object(m,'DATA',self.root/'state');self.patcher.start();self.addCleanup(self.patcher.stop)
        # RULITH_PORT, RULITH_HOST and RULITH_API_KEY override the network setting: none unless a test sets one
        env=patch.dict(os.environ,{k:v for k,v in os.environ.items() if not k.startswith('RULITH_')},clear=True)
        env.start();self.addCleanup(env.stop)
        m.atomic_json(m.DATA/'settings.json',{'roots':[str(self.root/'models')],'profiles':{}})
        (self.root/'models').mkdir()
        self.file=self.root/'models'/'model-Q8_0-00001-of-00002.gguf';gguf(self.file)
        self.second=self.file.with_name('model-Q8_0-00002-of-00002.gguf');gguf(self.second)
        # vision defaults on, and the projector is looked for beside the model. Without this the
        # suite passed only on a machine that happened to have a real one at the old default path.
        self.mmproj=self.file.with_name(m.MMPROJ_NAME);gguf(self.mmproj)
        # MTP likewise defaults on only when a draft for the family is on disk
        self.draft=self.file.with_name('mtp-'+m.MODEL_FAMILY+'-shared-Q4_K_M.gguf');gguf(self.draft)
        self.model={'id':'model','family':m.MODEL_FAMILY,'path':str(self.file),'architecture':'qwen4exp','context':32768,'role':'model'}
        # a fake runtime, so the suite runs on a machine that has never built one
        rt=self.root/'bin'/'hip';rt.mkdir(parents=True)
        for name in ('llama-server.exe','ggml-hip.dll'):(rt/name).write_bytes(b'')
        rocm=self.root/'toolchain'/'rocm';rocm.mkdir(parents=True);(rocm/'amdhip64_7.dll').write_bytes(b'')
        for attr,value in (('RUNTIME',rt/'llama-server.exe'),('ROCM_BIN',rocm)):
            pat=patch.object(m,attr,value);pat.start();self.addCleanup(pat.stop)
    def native(self,op,data):
        # These configuration tests simulate the live engine's save acknowledgement.
        with patch.object(Engines,'save'), patch.object(Engines,'ready'):
            result=m.host_request(op,data,self.context)
            if op=='start':
                m.host_request('host_finish_start',{},self.context)
            return result

    def test_metadata_skips_tokenizer_and_reads_later_fields(self):
        self.assertEqual(m.metadata(self.file)['qwen4exp.context_length'],32768)

    def test_quit_after_a_failed_load_requires_a_verified_empty_installation(self):
        from mode_coordinator import initial
        journal = {**initial(), 'target': 'inference', 'state': 'blocked', 'owner': self.context['owner']}
        m.atomic_json(self.root/'brain/config/brain/mode.json', journal)
        with patch.object(Engines, 'current', return_value=(None, None)):
            self.assertEqual(m.host_request('host_close', {}, self.context), {'status': 'stopped'})
            tid = str(m.uuid.uuid4())
            journal.update(state='waiting_ready', transition_id=tid, requests=[dict(op='start', request_id=tid)])
            m.atomic_json(self.root/'brain/config/brain/mode.json', journal)
            self.assertEqual(m.host_request('host_close', {}, self.context), {'status': 'stopped'})
        with patch.object(Engines, 'current', side_effect=HostError('owner_unknown')):
            with self.assertRaises(HostError) as caught:
                m.host_request('host_close', {}, self.context)
            self.assertEqual(caught.exception.code, 'owner_unknown')
    def journal(self):
        return json.loads((self.root/'brain/config/brain/mode.json').read_text())
    def test_startup_after_quit_uses_saved_profile_and_allows_retry_if_model_is_gone(self):
        model=first_model()
        with patch.object(m,'state',return_value={}), patch.object(m,'discover',return_value=[]):
            m.handle('save',dict(id=model['id'],profile=dict(context=8192,thinking='low',mtp=False)))
        record=dict(owner=self.context['owner'],identity=dict(pid=25,birth=1,exe='fixture.exe'),
                    launch_id=str(m.uuid.uuid4()),model_id=model['id'],profile=m.profile(model))
        with patch.object(Engines,'current',return_value=('inference',record)), patch('mode_coordinator.Coordinator.barrier'):
            m.host_request('host_close',{},self.context)
        self.context['owner']['instance_id']=str(m.uuid.uuid4())
        with patch.object(Engines,'current',return_value=(None,None)) as current, patch.object(m,'launch',return_value={}) as launch:
            status=m.host_request('mode_status',{},dict(self.context,permit=False))
            self.assertTrue(status['transition_id'] and status['clean_stop'])
            with self.assertRaises(m.ManagerError) as caught:
                m.host_request('start',dict(id='gone'),self.context)
            self.assertEqual(caught.exception.code,'model_unlisted')
            failed=m.host_request('mode_status',{},self.context)
            self.assertEqual((failed['state'],failed['target'],failed['can_retry']),('launch_failed',None,False))
            launch.assert_not_called()
            def started(*args):
                current.return_value=('inference',record)
                return {}
            launch.side_effect=started
            self.native('start',dict(id=model['id']))
            loaded,profile,_=launch.call_args.args
            self.assertEqual((loaded['id'],profile['context'],profile['thinking']), (model['id'],8192,'low'))
            self.assertEqual(self.journal()['state'],'inference_ready')

    def test_a_failed_load_leaves_nothing_in_the_way_of_the_next(self):
        # issue #37: the journal kept target 'inference' after a failed Load, and every later Load was switch_busy
        model=first_model()
        with patch.object(Engines,'current',return_value=(None,None)), \
             patch.object(m,'launch',side_effect=HostError('launch_failed')) as launch:
            for attempt in (1,2):
                with self.assertRaises(HostError) as caught:
                    m.host_request('start',{'id':model['id']},self.context)
                self.assertEqual(caught.exception.code,'launch_failed')
                self.assertEqual(launch.call_count,attempt)
                j=self.journal()
                self.assertEqual((j['state'],j['target'],j['error']['code']),('launch_failed',None,'launch_failed'))
    def test_a_load_whose_process_exited_before_it_was_ready_is_over(self):
        from mode_coordinator import initial
        tid=str(m.uuid.uuid4())
        m.atomic_json(self.root/'brain/config/brain/mode.json',{**initial(),'state':'waiting_ready','target':'inference',
            'transition_id':tid,'owner':self.context['owner'],'requests':[dict(op='start',data={},request_id=tid,transition_id=tid)]})
        with patch.object(Engines,'current',return_value=(None,None)):
            status=m.host_request('host_finish_start',{},self.context)
        self.assertEqual((status['state'],status['target'],status['error']['code']),('launch_failed',None,'launch_failed'))
    def test_a_failed_readiness_with_the_process_still_there_stays_blocked(self):
        from mode_coordinator import initial
        tid=str(m.uuid.uuid4())
        m.atomic_json(self.root/'brain/config/brain/mode.json',{**initial(),'state':'waiting_ready','target':'inference',
            'transition_id':tid,'owner':self.context['owner'],'requests':[dict(op='start',data={},request_id=tid,transition_id=tid)]})
        record=dict(owner=self.context['owner'],identity=dict(pid=25,birth=1,exe='x.exe'),launch_id=tid,model_id='model')
        from mode_coordinator import identity
        j=self.journal();j['dest_identity']=identity(record);m.atomic_json(self.root/'brain/config/brain/mode.json',j)
        with patch.object(Engines,'current',return_value=('inference',record)), \
             patch.object(Engines,'ready',side_effect=HostError('ready_timeout')):
            m.host_request('host_finish_start',{},self.context)
        j=self.journal()
        self.assertEqual((j['state'],j['target'],j['error']['code']),('blocked','inference','ready_timeout'))
    def test_a_failed_unload_can_be_asked_again(self):
        # issue #37: a stop whose drain or save failed kept its target, and the next Unload was switch_busy
        record=dict(owner=self.context['owner'],identity=dict(pid=25,birth=1,exe='x.exe'),launch_id=str(m.uuid.uuid4()),
                    model_id='model',profile={})
        from mode_coordinator import Coordinator
        with patch.object(Engines,'current',return_value=('inference',record)), \
             patch.object(Coordinator,'barrier',side_effect=HostError('engine_busy')) as barrier:
            for attempt in (1,2):
                with self.assertRaises(HostError) as caught:
                    m.host_request('stop',{},self.context)
                self.assertEqual(caught.exception.code,'engine_busy')
                self.assertEqual(barrier.call_count,attempt)
                j=self.journal()
                self.assertEqual((j['state'],j['target']),('blocked',None))
    def test_catalog_groups_shards_and_marks_missing(self):
        first=[x for x in m.catalog(True)['models'] if x['role']=='model'];self.assertEqual(len(first),1)
        self.assertEqual(first[0]['size'],self.file.stat().st_size*2)
        self.second.unlink()
        self.assertEqual(first_model()['missing'],[self.second.name])
    def test_model_path_cannot_escape_registered_roots(self):
        outside=self.root/'outside.gguf';gguf(outside)
        with self.assertRaises(ValueError):m.checked_file(outside)
        with self.assertRaises(ValueError):m.checked_file(self.second)
    def test_invalid_profiles_fail_before_launch(self):
        for values in [{'context':999999},{'context':True},{'ubatch':1024,'batch':512},{'kv':'q4_0'},{'kv':'Q8_0'}, {'flash_attention':'auto'}, {'flash_attention':True}, {'flash_attention':['on']},{'draft_min':float('nan')},{'command':'calc.exe'}]:
            with self.subTest(values=values),self.assertRaises(ValueError):m.validate_profile(values,self.model)
    def test_argv_keeps_paths_as_single_arguments(self):
        cfg=m.validate_profile({'mtp':False},self.model)
        args=m.argv(self.model,cfg)
        self.assertEqual(args[args.index('-m')+1],str(self.file))
        self.assertIn('f16',args);self.assertNotIn('--spec-type',args)
        # the name API clients send: the file's, without the shard suffix (issue #9)
        self.assertEqual(args[args.index('--alias')+1],'model-Q8_0')
        for name,alias in (('Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf','Qwen3.8-Flash-Next-UD-IQ4_XS'),
                           ('gpt-oss-120b-MXFP4.GGUF','gpt-oss-120b-MXFP4'),('a,b.gguf','a_b')):
            self.assertEqual(m.api_model_name({'path':str(self.root/name)}),alias)
    def test_large_batches_survive_save_and_reach_launch_without_starting_model(self):
        model=first_model()
        with patch.object(m,'state',return_value={}),patch.object(m.subprocess,'Popen') as popen:
            for batch,ubatch in ((4096,4096),(8192,4096),(8192,8192),(16384,16384),(32768,32768)):
                with self.subTest(batch=batch,ubatch=ubatch):
                    m.handle('save',{'id':model['id'],'profile':{'mtp':False,'batch':batch,'ubatch':ubatch}})
                    cfg=m.profile(model)
                    self.assertEqual((cfg['batch'],cfg['ubatch']),(batch,ubatch))
                    args=m.argv(model,cfg)
                    self.assertEqual(args[args.index('-b')+1],str(batch))
                    self.assertEqual(args[args.index('-ub')+1],str(ubatch))
            popen.assert_not_called()
        for values in ({'batch':32769},{'batch':32768,'ubatch':32769},
                       {'batch':4096,'ubatch':8192},{'batch':31},{'ubatch':31}):
            with self.subTest(values=values),self.assertRaises(ValueError):
                m.validate_profile({'mtp':False,**values},model)
    def test_ngram_spec_legacy_default_and_invalid_values(self):
        model=first_model()
        settings=m.settings();settings['profiles'][model['id']]={'mtp':False,'context':8192}
        m.atomic_json(m.DATA/'settings.json',settings)
        before=(m.DATA/'settings.json').read_bytes()
        cfg=m.validate_profile({},model)
        self.assertIs(cfg['ngram_spec'],False)
        self.assertEqual(cfg['context'],8192)
        self.assertNotIn('--spec-type',m.argv(model,cfg))
        self.assertEqual((m.DATA/'settings.json').read_bytes(),before)
        for value in ('true',1,None):
            with self.subTest(value=value),self.assertRaises(ValueError):
                m.validate_profile({'ngram_spec':value},model)
    def test_ngram_save_start_is_independent_of_mtp_and_embedding_placement(self):
        from types import SimpleNamespace
        model=first_model()
        ident={'pid':123,'exe':str(m.RUNTIME.resolve()),'birth':456}
        with patch.object(m,'ROOT',self.root),patch.object(m,'discover',return_value=[]), \
             patch.object(m,'process_identity',return_value=ident), \
             patch.object(m,'http_json',side_effect=m.urllib.error.URLError('no listener')), \
             patch('socket.socket'),patch.object(m.subprocess,'Popen',return_value=SimpleNamespace(pid=123)) as popen:
            for mtp,ngram in ((False,False),(False,True),(True,False),(True,True)):
                if True:
                    with self.subTest(mtp=mtp,ngram=ngram):
                        popen.reset_mock()
                        m.handle('save',{'id':model['id'],'profile':{'mtp':mtp,'ngram_spec':ngram,
                            'draft':str(self.draft) if mtp else str(self.root/'missing.gguf'),
                            'draft_max':3,'draft_min':0.3}})
                        popen.assert_not_called()
                        self.assertIs(m.profile(model)['ngram_spec'],ngram)
                        result=self.native('start',{'id':model['id']})
                        args=popen.call_args.args[0]
                        expected=','.join((['ngram-mod'] if ngram else [])+(['draft-mtp'] if mtp else []))
                        self.assertEqual(args.count('--spec-type'),int(bool(expected)))
                        if expected:self.assertEqual(args[args.index('--spec-type')+1],expected)
                        self.assertEqual('-md' in args,mtp)
                        # this runtime reads the per-layer embedding table itself, never pinned to CPU
                        self.assertNotIn('-ot',args)
                        self.assertIn('--lazy-mode',args)
                        self.assertEqual('--spec-ngram-mod-n-max' in args,ngram)
                        if ngram:
                            for option,value in (('--spec-ngram-mod-n-match','24'),('--spec-ngram-mod-n-min','4'),('--spec-ngram-mod-n-max','8')):
                                self.assertEqual(args[args.index(option)+1],value)
                        if mtp:
                            self.assertEqual(args[args.index('--spec-draft-n-max')+1],'3')
                            self.assertEqual(args[args.index('--spec-draft-p-min')+1],'0.3')
                        self.assertEqual(args[args.index('-ctk')+1],'f16')
                        self.assertEqual(args[args.index('-ctv')+1],'f16')
                        self.assertIs(result['profile']['ngram_spec'],ngram)
                        self.assertIn('n-gram draft=on' if ngram else 'n-gram draft=off',Path(result['log']).read_text())
                        self.native('stop',{})
    def kwargs_for(self,thinking):
        # issue #15: --reasoning / --reasoning-effort, never the deprecated enable_thinking template kwarg
        cfg=m.validate_profile({'mtp':False,'thinking':thinking},self.model)
        args=m.argv(self.model,cfg)
        self.assertIn('--cache-prompt',args)
        self.assertNotIn('--chat-template-kwargs',args)
        out={'reasoning':args[args.index('--reasoning')+1]}
        if '--reasoning-effort' in args: out['effort']=args[args.index('--reasoning-effort')+1]
        return out
    def test_thinking_levels_map_to_the_template_s_reasoning_effort(self):
        # the chat template raises on anything outside low/medium/xhigh, so these are not free-form
        self.assertEqual(self.kwargs_for('off'),{'reasoning':'off'})
        for level,effort in (('low','low'),('medium','medium'),('high','xhigh')):
            self.assertEqual(self.kwargs_for(level),{'reasoning':'on','effort':effort})
    def test_thinking_still_accepts_the_boolean_it_used_to_be(self):
        self.assertEqual(self.kwargs_for(False),{'reasoning':'off'})
        self.assertEqual(self.kwargs_for(True),{'reasoning':'on','effort':'xhigh'})
    def test_thinking_rejects_a_level_the_template_would_raise_on(self):
        for bad in ('false','xhigh','extra-high',3):
            with self.assertRaises(ValueError):m.validate_profile({'thinking':bad},self.model)
    def test_profile_normalises_the_old_boolean_thinking_and_drops_unknown_fields(self):
        model=first_model()
        settings=m.settings();settings['profiles'][model['id']]={'thinking':True,'ngram_cpu':True,'context':8192}
        m.atomic_json(m.DATA/'settings.json',settings)
        cfg=m.profile(model)
        # the page displays what profile() returns, so a stored switch must already be a level
        self.assertEqual(cfg['thinking'],'high');self.assertNotIn('ngram_cpu',cfg);self.assertEqual(cfg['context'],8192)
        # and sends it straight back: an earlier version's field must not make the whole profile unknown
        self.assertEqual(m.validate_profile({**cfg,'mtp':False},model)['context'],8192)
    def test_no_unified_memory_variable_is_set_or_inherited(self):
        # up to 0.1.14 the manager set GGML_HIP_ENABLE_UNIFIED_MEMORY, which nothing reads; ggml reads only
        # GGML_CUDA_ENABLE_UNIFIED_MEMORY, and any value of it - "0" too - turns managed memory on
        cfg=m.validate_profile({'mtp':False},self.model)
        with patch.dict(m.os.environ,{'GGML_HIP_ENABLE_UNIFIED_MEMORY':'1','GGML_CUDA_ENABLE_UNIFIED_MEMORY':'0'}):
            env=m.runtime_environment(cfg)
        self.assertFalse([k for k in env if 'UNIFIED_MEMORY' in k.upper()])
    def test_a_profile_saved_with_the_retired_shared_vram_field_still_loads(self):
        cfg=m.validate_profile({'mtp':False,'shared_vram':True},self.model)
        self.assertNotIn('shared_vram',cfg)
        with self.assertRaises(m.ManagerError) as caught:m.validate_profile({'mtp':False,'no_such_field':1},self.model)
        self.assertEqual(caught.exception.code,'unknown_field')
    def running(self,alive,dedicated=64*2**30):
        """The launch fixture: a fake runtime, no listener on 8080, and process_identity answering
        from `alive` - a queue whose last entry repeats, so [None, ident] is one dead check and
        then a live process."""
        from types import SimpleNamespace
        from contextlib import ExitStack
        stack=ExitStack()
        for p in (patch.object(m,'ROOT',self.root),patch.object(m,'discover',return_value=[]),
                  patch.object(m,'dedicated_vram_bytes',return_value=dedicated),
                  patch.object(m,'process_identity',side_effect=lambda pid,*a,**k: alive.pop(0) if len(alive)>1 else alive[0]),
                  patch.object(m,'http_json',side_effect=m.urllib.error.URLError('no listener')),
                  patch('socket.socket')):
            stack.enter_context(p)
        popen=stack.enter_context(patch.object(m.subprocess,'Popen',return_value=SimpleNamespace(pid=123)))
        return stack,popen
    def test_a_ready_server_with_little_commit_left_is_flagged(self):
        model=first_model()
        ident={'pid':123,'exe':str(m.RUNTIME.resolve()),'birth':456}
        stack,popen=self.running([ident])
        with stack:
            self.native('start',{'id':model['id'],'profile':{'mtp':False}})
            answers=lambda path,server:{'status':'ok'} if path=='/health' else {'data':[]}
            with patch.object(m,'http_json',side_effect=answers):
                for available,low in ((20<<30,False),(3<<30,True)):
                    with self.subTest(available=available),patch.object(m,'commit_bytes',return_value=(128<<30,available)):
                        s=m.status()
                        self.assertEqual((s['status'],s['commit_available'],s['commit_low']),('ready',available,low))
            # still loading: nothing to say about commit yet
            with patch.object(m,'commit_bytes',return_value=(128<<30,1<<30)):
                self.assertNotIn('commit_low',m.status())
    def test_out_of_memory_is_reported_not_retried(self):
        model=first_model()
        ident={'pid':123,'exe':str(m.RUNTIME.resolve()),'birth':456}
        alive=[ident]
        stack,popen=self.running(alive)
        with stack:
            first=self.native('start',{'id':model['id'],'profile':{'mtp':False}})
            self.assertNotIn('unified',first);self.assertNotIn('shared memory=',Path(first['log']).read_text())
            with open(first['log'],'a') as f:f.write('ggml_backend_cuda_buffer_type_alloc_buffer: allocating 3488.00 MiB on device 0: cudaMalloc failed: out of memory\n')
            alive[0]=None
            status=m.status()
            # the same load again would run out the same way: it is reported, and nothing is started
            self.assertEqual(popen.call_count,1)
            self.assertEqual(status['status'],'stopped');self.assertIn('out of memory',status['failure'])
            self.assertNotIn('notice',status)
            # a plain exit - the app closing takes the server with it - is not a failure to report
            self.native('stop',{});alive[0]=ident
            self.native('start',{'id':model['id'],'profile':{'mtp':False}})
            alive[0]=None
            self.assertNotIn('failure',m.status())
            self.native('stop',{})
            self.assertNotIn('exited',m.read_json(m.DATA/'process.json',{}))
    def test_installed_layout_needs_no_sdk_directory_and_no_path_entry(self):
        # tools/make_runtime_bundle.py puts the ROCm DLLs beside llama-server
        with patch.object(m,'ROCM_BIN',self.root/'nowhere'):
            self.assertFalse(m.runtime_available())
            for name in ('amdhip64_7.dll','hipblas.dll'):(m.RUNTIME.parent/name).write_bytes(b'')
            self.assertTrue(m.runtime_available())
            env=m.runtime_environment(m.validate_profile({'mtp':False},self.model))
            self.assertNotIn('nowhere',env['PATH'])
    def test_build_tree_with_the_hip_runtime_beside_it_still_takes_the_sdk_through_path(self):
        # bootstrap.py --build copies only the DLLs System32 would shadow; hipBLAS and the rest are the SDK's
        (m.RUNTIME.parent/'amdhip64_7.dll').write_bytes(b'')
        self.assertFalse(m.bundled_rocm())
        self.assertTrue(m.runtime_available())
        env=m.runtime_environment(m.validate_profile({'mtp':False},self.model))
        self.assertTrue(env['PATH'].startswith(str(m.ROCM_BIN)))
    def test_draft_falls_back_to_the_family_s_shared_head_beside_the_model(self):
        # an installed copy has no models/ of ours; Unsloth's mtp-*.gguf sits next to the model
        shared=self.file.with_name('mtp-'+m.MODEL_FAMILY+'-shared-Q4_K_M.gguf');gguf(shared)
        other=self.file.with_name('mtp-Other-Model-shared-Q4_K_M.gguf');gguf(other)
        m.catalog(True)
        with patch.object(m,'DEFAULT_DRAFT',self.root/'models'/'missing-head.gguf'):
            # the catalog stores resolved paths; the temp dir may be an 8.3 short name
            self.assertEqual(Path(m.family_draft()).resolve(),shared.resolve())
            model={**self.model,'path':str(self.file.with_name(m.MODEL_FAMILY+'-UD-IQ4_XS.gguf'))}
            self.assertEqual(Path(m.profile(model)['draft']).resolve(),shared.resolve())
            # a head made by tools/make_draft_head.py beside the model wins over the shared file
            head=self.file.with_name('mtp-'+m.MODEL_FAMILY+'-shared-Q4_K_M-head-iq4_xs.gguf');gguf(head)
            m.catalog(True)
            self.assertEqual(Path(m.profile(model)['draft']).resolve(),head.resolve())
            head.unlink();shared.unlink();m.catalog(True)
            with self.assertRaisesRegex(ValueError,'draft'):m.validate_profile({'mtp':True},model)
            # and the default no longer asks for a file that is not there
            self.assertFalse(m.profile(model)['mtp']);self.assertEqual(m.profile(model)['draft'],'')
    def test_saving_configuration_does_not_start_a_process(self):
        m.catalog(True)
        model=first_model(False)
        with patch.object(m,'state',return_value={}),patch.object(m.subprocess,'Popen') as popen:
            result=m.handle('save',{'id':model['id'],'profile':{'context':8192,'mtp':False}})
            self.assertEqual(result['profile']['context'],8192);popen.assert_not_called()
        self.assertEqual(m.profile(model)['context'],8192)
    def test_flash_attention_survives_save_and_reaches_launch_arguments(self):
        model=first_model()
        self.assertEqual(m.profile(model)['flash_attention'],'on')
        with patch.object(m,'state',return_value={}),patch.object(m.subprocess,'Popen') as popen:
            for mode in ('on','off'):
                # sparse attention needs flash attention, so turning the latter off means both
                m.handle('save',{'id':model['id'],'profile':{'mtp':False,'flash_attention':mode,'qsa':mode=='on'}})
                cfg=m.validate_profile(m.profile(model),model)
                args=m.argv(model,cfg)
                self.assertEqual(args[args.index('-fa')+1],mode)
                self.assertEqual(args[args.index('-ctk')+1],'f16')
                self.assertEqual(args[args.index('-ctv')+1],'f16')
            popen.assert_not_called()
    def test_unknown_operation_rejected(self):
        with self.assertRaises(ValueError):m.handle('execute',{'cmd':'calc.exe'})
    def test_runtime_allowlist_is_exact_and_status_uses_live_binary(self):
        runtime=m.RUNTIME
        self.assertTrue(m.managed_runtime(runtime))
        self.assertFalse(m.managed_runtime(runtime.parent/'other.exe'))
        ident={'pid':123,'exe':str(runtime.resolve()),'birth':456}
        with patch.object(m,'state',return_value={'identity':ident,'adopted':True}),patch.object(m,'http_json',return_value={'status':'ok','data':[]}):
            status=m.status()
            self.assertEqual(status['runtime'],str(runtime.resolve()))
            # a binary at the right path proves nothing about the gates it was started with
            self.assertNotIn('runtime_env',status)
        self.assertFalse(m.managed_runtime(self.root/'some-other-build'/'llama-server.exe'))
        # the folder was bin/hip-rocm101 up to 0.2.4: a server an older install started there is still ours
        self.assertTrue(m.managed_runtime(runtime.parent.parent/'hip-rocm101'/'llama-server.exe'))
    def test_runtime_info_names_the_rocm_release_and_gpu_of_the_bundle(self):
        (self.root/'BUNDLE.json').write_text(json.dumps({'gfx':'gfx1151','rocm':'rocm_sdk_devel-10.2.0a20260925.dist-info'}),encoding='utf-8')
        self.assertEqual(m.runtime_info(),{'rocm':'10.2.0a20260925','gfx':'gfx1151'})
        with patch.object(m,'state',return_value={}):
            self.assertEqual(m.status()['runtime_info']['rocm'],'10.2.0a20260925')
    def test_answers_stopped_for_lack_of_memory_are_reported_with_their_time(self):
        log=self.root/'jan-managed-20260926-132707-dacb1d.log'
        log.write_text('0.29.818.996 W llama_context: n_ctx_seq (500224) > n_ctx_train (262144)\n'
                       '6.19.909.169 E srv  update_slots: decode() failed: bad allocation\n'
                       '6.19.909.251 E srv    send_error: task id = 2742, error: decode() failed: bad allocation\n'
                       '6.20.035.229 E srv    send_error: task id = 2894, error: decode() failed: bad allocation\n'
                       '7.07.387.619 W srv  persist_runs:  - disk cache: not enough memory to copy the checkpoints, not saving\n',encoding='utf-8')
        self.assertEqual(m.memory_events(log),{'answers_stopped':2,'saves_skipped':1,
                                               'last_stop':'2026-09-26T13:33:27','last_skip':'2026-09-26T13:34:14'})
        clean=self.root/'jan-managed-20260926-140000-aaaaaa.log'
        clean.write_text('0.33.207.886 I srv  llama_server: model loaded\n',encoding='utf-8')
        self.assertIsNone(m.memory_events(clean))
        self.assertIsNone(m.memory_events(self.root/'missing.log'))
        self.assertIsNone(m.memory_events(None))
    def test_memory_events_reads_only_what_the_log_gained(self):
        # issue #22: the status poll read the whole log every few seconds
        log=self.root/'jan-managed-20260926-132707-dacb1d.log'
        stop=b'6.19.909.251 E srv    send_error: task id = 1, error: decode() failed: bad allocation\n'
        log.write_bytes(b'0.29.818.996 I model loaded\n'+stop)
        self.assertEqual(m.memory_events(log)['answers_stopped'],1)
        self.assertEqual(m.memory_events(log)['answers_stopped'],1)         # nothing new, nothing counted twice
        with log.open('ab') as f: f.write(stop+stop[:30])                  # one more, and the start of another
        self.assertEqual(m.memory_events(log)['answers_stopped'],2)
        with log.open('ab') as f: f.write(stop[30:])                        # its end
        self.assertEqual(m.memory_events(log)['answers_stopped'],3)
        log.write_bytes(stop)                                               # cut shorter (STRIX_LOG_MAX_MB): read again
        self.assertEqual(m.memory_events(log)['answers_stopped'],1)
        long=self.root/'jan-managed-20260926-140000-bbbbbb.log'
        long.write_bytes(stop*3)
        with patch.object(m,'MEMORY_EVENTS_READ',len(stop)+5):            # a long log is read over several calls
            self.assertEqual([m.memory_events(long)['answers_stopped'] for _ in range(4)],[1,2,3,3])
    def test_old_server_logs_are_pruned_before_a_start(self):
        d=self.root/'logs';d.mkdir()
        def run(stamp,size,requests=0):
            name='jan-managed-'+stamp+'-abcdef'
            (d/(name+'.log')).write_bytes(b'x'*size)
            for part in range(requests): (d/(name+'.requests.jsonl'+('' if part==0 else '.%d'%(part+1)))).write_bytes(b'r')
            return name
        names=[run('202610%02d-120000'%day,10,requests=2) for day in range(1,13)]   # 12 runs, the newest last
        (d/'not-started.log').write_bytes(b'n')
        with patch.object(m,'ROOT',self.root):
            m.prune_logs(keep=(str(d/(names[0]+'.log')),None))
        left={p.name for p in d.iterdir()}
        for i,name in enumerate(names):
            kept=i==0 or i>=2                       # the newest ten, and the oldest one because it was kept
            self.assertEqual(name+'.log' in left,kept,name)
            self.assertEqual(name+'.requests.jsonl.2' in left,kept,name)
        self.assertIn('not-started.log',left)
        # by size: the newest two stay whatever their size, then nothing past LOG_KEEP_BYTES
        with patch.object(m,'ROOT',self.root),patch.object(m,'LOG_KEEP_BYTES',25):
            m.prune_logs()
        left={p.name for p in d.iterdir()}
        self.assertEqual(sorted(n for n in left if n.endswith('.log') and n.startswith('jan-')),
                         [names[-2]+'.log',names[-1]+'.log'])
    def test_slots_reports_each_slots_counters_and_nothing_without_a_server(self):
        with patch.object(m,'state',return_value={}):
            self.assertEqual(m.slots(),{'slots':[]})
        answer=[{'id':0,'is_processing':True,'id_task':12,'n_prompt_tokens':51008,'n_prompt_tokens_processed':15,
                 'n_prompt_tokens_cache':50993,'next_token':[{'n_decoded':1892,'n_remain':-1}]},
                {'id':1,'is_processing':False,'n_ctx':262144}]
        class Res:
            headers={'X-Strix-Waiting':'2'}
            def __enter__(s): return s
            def __exit__(s,*a): return False
            def read(s,*a): return json.dumps(answer).encode()
        with patch.object(m,'state',return_value={'identity':{'pid':1},'adopted':False,'api_key':''}),patch.object(m.HTTP,'open',return_value=Res()):
            r=m.slots()
        got=r['slots']
        self.assertEqual(r['waiting'],2)
        self.assertEqual(got[0],{'id':0,'active':True,'task':12,'context':51008,'prompt_processed':15,'prompt_cached':50993,'generated':1892})
        self.assertEqual(got[1],{'id':1,'active':False,'task':None,'context':0,'prompt_processed':0,'prompt_cached':0,'generated':0})
        with patch.object(m,'state',return_value={'identity':{'pid':1},'adopted':False,'api_key':''}),patch.object(m.HTTP,'open',side_effect=OSError('busy')):
            self.assertEqual(m.slots(),{'slots':None})
    def test_foreign_runtime_and_candidate_remain_untouched(self):
        for exe in (m.RUNTIME,self.root/'another'/'llama-server.exe'):
            entry=dict(ProcessId=321,ExecutablePath=str(exe))
            with patch.object(m,'discover',return_value=[entry]),patch.object(m,'process_identity') as inspect:
                self.assertNotIn('identity',m.state())
                with self.assertRaises(HostError) as caught:
                    self.native('stop',{})
                self.assertEqual(caught.exception.code,'owner_busy')
                inspect.assert_not_called()

    def test_defaults_are_the_measured_configuration_per_architecture(self):
        model=first_model()
        cfg=m.profile(model)
        # the numbers in docs/results.md, so a first load performs as claimed
        self.assertEqual((cfg['context'],cfg['batch'],cfg['ubatch'],cfg['flash_attention']),(32768,8192,8192,'on'))  # context clamped to the model's declared length
        self.assertTrue(cfg['qsa'])
        # The header identifies Flash-Next, including after renaming the model.
        family={**model,'path':str(self.file.with_name(m.MODEL_FAMILY+'-UD-IQ4_XS.gguf'))}
        self.assertTrue(m.profile(family)['mtp']);self.assertTrue(cfg['mtp'])
        # sparse attention is qwen4exp's; another architecture must not be handed a profile that fails validation
        other={**model,'architecture':'qwen35moe','path':str(self.file.with_name('Other-35B-Q4.gguf'))}
        self.assertFalse(m.profile(other)['qsa']);self.assertFalse(m.profile(other)['mtp'])
        m.validate_profile(m.profile(other),other)
    def test_qsa_legacy_profile_keeps_its_saved_fields(self):
        model=first_model()
        settings=m.settings();settings['profiles'][model['id']]={'context':16384,'flash_attention':'on'}
        m.atomic_json(m.DATA/'settings.json',settings)
        cfg=m.validate_profile({},model)
        self.assertTrue(cfg['qsa'])
        self.assertEqual(m.selected_runtime(cfg),m.RUNTIME)
        self.assertEqual(cfg['context'],16384)
    def test_qsa_invalid_dependencies_rejected(self):
        for values in ({'qsa':'true'},{'qsa':1},{'qsa':None},
                       {'qsa':True,'flash_attention':'off'},
                       {'qsa':True,'flash_attention':'off'}):
            with self.subTest(values=values),self.assertRaises(ValueError):
                m.validate_profile(values,self.model)
        with self.assertRaisesRegex(ValueError,'qwen4exp'):
            m.validate_profile({'qsa':True,'flash_attention':'on'},{**self.model,'architecture':'qwen35moe'})
    def test_qsa_save_start_stop_roundtrip_preserves_model_settings(self):
        from types import SimpleNamespace
        model=first_model()
        baseline=m.validate_profile({'context':16384,'flash_attention':'on','mtp':True,
                                     'draft':str(self.draft),'draft_max':3,'draft_min':0.35},model)
        settings=m.settings();settings['profiles'][model['id']]=baseline
        m.atomic_json(m.DATA/'settings.json',settings)
        ident={'pid':123,'exe':str(m.RUNTIME.resolve()),'birth':456}
        with patch.object(m,'ROOT',self.root),patch.object(m,'discover',return_value=[]),              patch.object(m,'process_identity',return_value=ident) as identity,              patch.object(m,'http_json',side_effect=m.urllib.error.URLError('no listener')),              patch('socket.socket'),patch.object(m.subprocess,'Popen',return_value=SimpleNamespace(pid=123)) as popen:
            popen.reset_mock()
            m.handle('save',{'id':model['id'],'profile':{'qsa':True}})
            popen.assert_not_called()
            cfg=m.profile(model)
            self.assertEqual({**cfg,'qsa':baseline['qsa']},baseline)
            result=self.native('start',{'id':model['id']})
            args=popen.call_args.args[0];env=popen.call_args.kwargs['env']
            self.assertEqual(args[0],str(m.RUNTIME))
            for option,value in (('-fa','on'),('-ctk','f16'),('-ctv','f16'),
                                 ('--spec-draft-n-max','3'),('--spec-draft-p-min','0.35')):
                self.assertEqual(args[args.index(option)+1],value)
            # this runtime has no context threshold: the gates are simply on
            self.assertEqual(env['LLAMA_QSA_SPARSE'],'1')
            self.assertEqual(env['LLAMA_QSA_QUERY_STRIP'],'512')
            self.assertEqual(result['runtime_env']['LLAMA_QSA_SPARSE'],'1')
            self.assertIn('QSA=on',Path(result['log']).read_text())
            self.assertEqual(m.status()['runtime_env'],result['runtime_env'])
            self.native('stop',{});identity.assert_called_with(123,True,ident)
            m.handle('save',{'id':model['id'],'profile':{'qsa':False}})
            self.assertEqual(m.selected_runtime(m.profile(model)),m.RUNTIME)

    def test_log_polling_preserves_partial_utf8(self):
        log=self.root/'logs'/'unicode.log';log.parent.mkdir()
        log.write_bytes(b'line\n'+'中'.encode()[:2])
        with patch.object(m,'ROOT',self.root),patch.object(m,'state',return_value={'log':str(log)}):
            first=m.logs();self.assertEqual(first['text'],'line\n')
            with log.open('ab') as f:f.write('中'.encode()[2:])
            self.assertEqual(m.logs(first['offset'])['text'],'中')
    @unittest.skipUnless(os.name=='nt','Windows process identity')
    def test_process_guard_rejects_pid_reuse_and_other_executable(self):
        child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(15)'],creationflags=m.HIDDEN)
        try:
            ident=m.process_identity(child.pid)
            self.assertIsNotNone(ident)
            with self.assertRaises(ValueError):m.process_identity(child.pid,True,{**ident,'birth':ident['birth']+1})
            with self.assertRaises(ValueError):m.process_identity(child.pid,True,ident)
            self.assertIsNone(child.poll())
        finally:
            child.terminate();child.wait(timeout=5)
    def test_draft_head_merge_splices_the_tensor_without_decoding_anything(self):
        base=self.root/'models'/'mtp-Fam-shared-Q4_K_M.gguf';gguf_tensors(base,[('a',[4],0,b'A'*16),('b',[2],0,b'B'*8)])
        head=self.root/'models'/'mtp-Fam-head-iq4_xs.gguf';gguf_tensors(head,[('output.weight',[8,2],1,b'H'*32)])
        out=self.root/'models'/'merged.gguf'
        m.merge_draft_head(base,head,out)
        lay=m.gguf_layout(out)
        self.assertEqual([t[0] for t in lay['tensors']],['a','b','output.weight'])
        self.assertEqual(lay['tensors'][2][1:],([8,2],1,64))   # after the 40 base bytes, aligned to 32
        data=out.read_bytes()[lay['data_start']:]
        self.assertEqual(data[:40],b'A'*16+b'\0'*16+b'B'*8);self.assertEqual(data[64:96],b'H'*32)
        self.assertEqual(m.metadata(out)['general.architecture'],'qwen4exp')
        self.assertFalse(out.with_suffix('.part').exists())
        # the low-rank head: its tensors keep their offsets within the appended data section
        lr=self.root/'models'/'mtp-Fam-head-lr512.gguf';gguf_tensors(lr,[('blk.48.nextn.lr_proj.weight',[4],0,b'P'*16),('blk.48.nextn.lr_scores.weight',[2],0,b'S'*8)])
        out2=self.root/'models'/'merged-lr.gguf';m.merge_draft_head(base,lr,out2)
        lay2=m.gguf_layout(out2);data2=out2.read_bytes()[lay2['data_start']:]
        self.assertEqual([t[0] for t in lay2['tensors']],['a','b','blk.48.nextn.lr_proj.weight','blk.48.nextn.lr_scores.weight'])
        for t,content in zip(lay2['tensors'][2:],(b'P'*16,b'S'*8)):self.assertEqual(data2[t[3]:t[3]+len(content)],content)
        # only output.weight or the low-rank pair may be appended, and only once
        two=self.root/'models'/'mtp-Fam-head-two.gguf';gguf_tensors(two,[('output.weight',[2],0,b'x'*8),('other',[2],0,b'y'*8)])
        with self.assertRaises(ValueError) as caught:m.merge_draft_head(base,two,self.root/'models'/'x.gguf')
        self.assertEqual(caught.exception.code,'head_mismatch')
        with self.assertRaises(ValueError):m.merge_draft_head(out,head,self.root/'models'/'y.gguf')
    def test_placement_uses_what_the_last_load_with_these_settings_took(self):
        cfg=m.validate_profile({'mtp':False},self.model)
        with patch.object(m,'gpu_need_raw',return_value=50<<30):
            self.assertEqual(m.gpu_need_bytes(self.model,cfg,{}),(50<<30)+m.HOST_EXPERT_MARGIN)     # never measured
            s={'mem':{'key':m.mem_key(self.model,cfg),'est':40<<30,'host_layers':3},'started_at':'2000-01-01T00:00:00+00:00'}
            # it ran with 4 GiB more on the GPU than estimated, in a carve with room left
            with patch.object(m,'gpu_dedicated_usage',return_value=(50<<30,44<<30)),patch.object(m,'dedicated_vram_bytes',return_value=64<<30):
                self.assertFalse(m.note_gpu_use(s))
            self.assertEqual(m.gpu_need_bytes(self.model,cfg,{}),(54<<30)+m.MEASURED_HEADROOM)
            # a lower reading later does not lower the record; another profile has its own
            with patch.object(m,'gpu_dedicated_usage',return_value=(50<<30,42<<30)),patch.object(m,'dedicated_vram_bytes',return_value=64<<30):
                m.note_gpu_use(s)
            self.assertEqual(m.gpu_need_bytes(self.model,cfg,{}),(54<<30)+m.MEASURED_HEADROOM)
            self.assertEqual(m.gpu_need_bytes(self.model,dict(cfg,ubatch=4096),{}),(50<<30)+m.HOST_EXPERT_MARGIN)
            # a carve full as the load becomes ready: replace it once, soon after the start only
            import datetime as dt
            now=dt.datetime.now().astimezone().isoformat()
            with patch.object(m,'gpu_dedicated_usage',return_value=((64<<30)-(256<<20),44<<30)),patch.object(m,'dedicated_vram_bytes',return_value=64<<30):
                self.assertTrue(m.note_gpu_use(dict(s,started_at=now)))
                self.assertFalse(m.note_gpu_use(dict(s,started_at=now,replaced=True)))
                self.assertFalse(m.note_gpu_use(s))                                                # long after the start
    def test_the_overflow_can_be_left_to_the_driver(self):
        tb={f'blk.{i}.ffn_{k}_exps.weight':100 for i in range(4) for k in ('gate','up','down')}
        cfg=m.validate_profile({'mtp':False},self.model)
        self.assertTrue(cfg['host_experts'])                                                   # the app places by default
        with patch.object(m,'tensor_bytes',return_value=tb),patch.object(m,'gpu_need_bytes',return_value=1000):
            self.assertEqual(m.host_expert_layers(self.model,cfg,dedicated=800),[3])
            off=m.validate_profile({'mtp':False,'host_experts':False},self.model)
            self.assertEqual(m.host_expert_layers(self.model,off,dedicated=800),[])             # the driver's then
            self.assertNotIn('-ot',m.argv(self.model,off))
        # nothing measured, nothing replaced: the carve is full by design
        self.assertIsNone(m.gpu_share_estimate(self.model,off))
        self.assertNotEqual(m.mem_key(self.model,cfg),m.mem_key(self.model,off))
    def test_a_new_draft_length_goes_to_the_running_server_without_a_reload(self):
        run=m.validate_profile({'mtp':True,'draft_max':2},self.model)
        env=m.runtime_environment(run)
        self.assertEqual(env['STRIX_SPEC_DRAFT_CAP'],'2')                       # the cap under a limit of 3
        args=m.argv(self.model,run)
        self.assertEqual(args[args.index('--spec-draft-n-max')+1],'3')
        s={'identity':{'pid':1},'adopted':False,'api_key':'','model_id':self.model['id'],'profile':run,'host':'127.0.0.1','port':8080}
        sent=[]
        class R:
            def __enter__(self):return self
            def __exit__(self,*a):return False
            def read(self):return b'{}'
        def fake_open(req,timeout=None):
            sent.append((req.full_url,json.loads(req.data)));return R()
        with patch.object(m.HTTP,'open',side_effect=fake_open),patch.object(m,'atomic_json'):
            self.assertTrue(m.apply_live(dict(s),self.model,dict(run,draft_max=3)))   # within the limit
            self.assertTrue(sent[-1][0].endswith('/strix/spec') and sent[-1][1]=={'draft_max':3})
            self.assertFalse(m.apply_live(dict(s),self.model,dict(run,draft_max=4)))  # above it: a reload
            self.assertFalse(m.apply_live(dict(s),self.model,dict(run,draft_max=3,parallel=2)))  # something else too
            self.assertFalse(m.apply_live(dict(s,identity=None),self.model,dict(run,draft_max=3)))  # nothing runs
        self.assertEqual(len(sent),1)
    def test_the_q6k_trunk_copies_count_in_the_estimate_only_when_switched_on(self):
        # Q6_K copies of the 2-D Q8_0 weights but the token embedding: 210 bytes per 256 weights (issue #18)
        f=self.root/'models'/'trunk.gguf'
        gguf_tensors(f,[('blk.0.attn_q.weight',[512,4],8,b'q'*16),('token_embd.weight',[512,4],8,b'e'*16),
                        ('blk.0.ffn_down_exps.weight',[512,4,2],8,b'x'*16),('blk.0.hc_attn_up.weight',[640,2],8,b'h'*16),
                        ('blk.0.attn_gate.weight',[512,4],12,b'k'*16)])
        self.assertEqual(m.trunk_twin_bytes([f]),2*4*210)
        with patch.object(m,'metadata',return_value={'general.architecture':'qwen4exp','qwen4exp.block_count':4,
                          'qwen4exp.attention.head_count_kv':1,'qwen4exp.attention.key_length':8}), \
             patch.object(m,'model_shards',return_value=[f]):
            cfg={'kv':'f16','ubatch':8,'parallel':1,'kv_pool':0,'context':16}
            self.assertAlmostEqual(m.gpu_need_bytes(self.model,dict(cfg,trunk_decode_q6k=True),{})-
                                   m.gpu_need_bytes(self.model,dict(cfg,trunk_decode_q6k=False),{}),2*4*210*1.01,places=3)
    def test_experts_that_do_not_fit_the_carve_go_to_system_memory_from_the_last_layer(self):
        tb={f'blk.{i}.ffn_{k}_exps.weight':100 for i in range(4) for k in ('gate','up','down')}
        tb['blk.0.attn_q.weight']=50
        with patch.object(m,'tensor_bytes',return_value=tb),patch.object(m,'gpu_need_bytes',return_value=1000):
            self.assertEqual(m.host_expert_layers(self.model,{},dedicated=2000),[])        # fits: nothing moves
            self.assertEqual(m.host_expert_layers(self.model,{},dedicated=800),[3])        # 200 over: one layer of 300
            self.assertEqual(m.host_expert_layers(self.model,{},dedicated=500),[2,3])      # 500 over: two
            self.assertEqual(m.host_expert_layers(self.model,{},dedicated=500,ram=(16<<30)+400),[3])  # system memory caps it
            self.assertEqual(m.host_expert_layers(self.model,{},dedicated=0),[])           # carve unknown: leave it to the driver
            # what other programs hold past the baseline, and room for them to grow, comes off the carve's share
            with patch.object(m,'OTHERS_BASELINE',100),patch.object(m,'OTHERS_GROWTH',50),patch.object(m,'CARVE_USABLE',1.0):
                self.assertEqual(m.host_expert_layers(self.model,{},dedicated=1200,others=100),[])     # 1150 left: fits
                self.assertEqual(m.host_expert_layers(self.model,{},dedicated=1200,others=300),[3])    # 950 left: one layer
                # measured when the carve is: a reading of the counters
                with patch.object(m,'dedicated_vram_bytes',return_value=1200),patch.object(m,'other_programs_dedicated',return_value=600):
                    self.assertEqual(m.host_expert_layers(self.model,{}),[2,3])                       # 650 left: two
        with patch.object(m,'host_expert_layers',return_value=[46,47]):
            args=m.argv(self.model,m.validate_profile({'mtp':False},self.model))
            self.assertEqual(args[args.index('-ot')+1],r'blk\.(46|47)\.ffn_(gate|up|down)_exps\.weight=ROCm_Host')
            # experts in system memory no longer cap the drafts (0.5.3 drafted one; the pauses were the carve overfilled)
            args=m.argv(self.model,m.validate_profile({'mtp':True,'draft':str(self.draft),'draft_max':3},self.model))
            self.assertEqual(args[args.index('--spec-draft-n-max')+1],'3')
    def test_a_projector_under_another_name_beside_the_model_is_found(self):
        self.mmproj.unlink()
        self.assertFalse(m.profile(self.model)['vision'])                                  # none: image input off
        f32=self.file.with_name('mmproj-Model-F32.gguf');gguf(f32)
        bf16=self.file.with_name('mmproj-Model-BF16.gguf');gguf(bf16)
        self.assertEqual(m.mmproj_path({},self.model),bf16)                                # LM Studio's names, BF16 before F32
        self.assertTrue(m.profile(self.model)['vision'])
        args=m.argv(self.model,m.validate_profile({'mtp':False},self.model))
        self.assertEqual(Path(args[args.index('--mmproj')+1]),bf16)
        gguf(self.mmproj)
        self.assertEqual(m.mmproj_path({},self.model),self.mmproj)                         # Unsloth's name first
        self.assertEqual(m.mmproj_path({'mmproj':str(f32)},self.model),f32)                # a picked file wins
    def test_other_architectures_are_estimated_from_their_shape_keys(self):
        # a Nemotron-H-like hybrid: 4 blocks (recurrent, MoE, attention, MoE) and one appended MTP block
        meta={'general.architecture':'nemo','nemo.block_count':5,'nemo.nextn_predict_layers':1,'nemo.embedding_length':64,
              'nemo.attention.head_count':4,'nemo.attention.head_count_kv':[0,0,2,0,2],'nemo.attention.key_length':16,
              'nemo.feed_forward_length':[0,32,0,32,32],'nemo.ssm.inner_size':128,'nemo.ssm.state_size':8,
              'nemo.ssm.group_count':2,'nemo.ssm.conv_kernel':4,'nemo.expert_used_count':2,'nemo.expert_feed_forward_length':32}
        tb={'token_embd.weight':1000,'blk.0.ssm_in.weight':100,'blk.1.ffn_up_exps.weight':300,'blk.2.attn_q.weight':100,
            'blk.3.ffn_up_exps.weight':300,'blk.4.ffn_up_exps.weight':300}
        cfg={'kv':'f16','ubatch':8,'parallel':2,'kv_pool':0,'context':256,'vision':False}
        self.assertEqual(m.appended_blocks(meta,'nemo'),{4})
        with patch.object(m,'metadata',return_value=meta):
            weights=800*1.01                                                               # no embedding, no MTP block
            kv=256*2*(16+16)*2.0                                                           # block 2 only (4 is the MTP's)
            states=3*1*((4-1)*(128+2*2*8)+128*8)*4                                         # block 0, slots + 1
            compute=8*(64*m.GENERIC_EMBD_ROWS+2*32*m.GENERIC_FFN_ROWS)*4
            self.assertAlmostEqual(m.gpu_need_raw(self.model,cfg,tb),weights+kv+states+compute,places=3)
            # moving the MTP block's experts frees nothing: placement starts at the last trunk layer
            with patch.object(m,'tensor_bytes',return_value=tb),patch.object(m,'gpu_need_bytes',return_value=1000):
                self.assertEqual(m.host_expert_layers(self.model,{},dedicated=800),[3])
    def test_a_model_with_its_own_mtp_layer_drafts_from_it_without_a_draft_file(self):
        model={**self.model,'id':'nemo','architecture':'nemo'}
        meta={'general.architecture':'nemo','nemo.block_count':5,'nemo.nextn_predict_layers':1}
        with patch.object(m,'metadata',return_value=meta):
            self.assertTrue(m.builtin_mtp(model))
            self.assertTrue(m.profile(model)['mtp'])                                       # on by default, as Qwen's
            args=m.argv(model,m.validate_profile({'draft':''},model))
            self.assertNotIn('-md',args)                                                   # the draft context is the model's
            self.assertEqual(args[args.index('--spec-type')+1],'draft-mtp')
            self.assertFalse(m.builtin_mtp(self.model))                                    # qwen4exp drafts from its file
        with patch.object(m,'metadata',return_value={'general.architecture':'nemo','nemo.block_count':5}):
            self.assertFalse(m.profile(model)['mtp'])
            with self.assertRaises(m.ManagerError): m.validate_profile({'mtp':True},model)
    def test_low_rank_head_is_preferred_and_saved_profiles_move_to_it(self):
        iq=self.draft.with_name(self.draft.stem+'-head-iq4_xs.gguf');gguf(iq)
        lr=self.draft.with_name(self.draft.stem+'-head-lr512.gguf');gguf(lr)
        with patch.object(m,'DEFAULT_DRAFT',self.root/'models'/'missing-head.gguf'):
            m.catalog(True)
            self.assertEqual(Path(m.family_draft()).resolve(),lr.resolve())
            model={**self.model,'path':str(self.file.with_name(m.MODEL_FAMILY+'-UD-IQ4_XS.gguf'))}
            s=m.settings();s['profiles'][model['id']]={'draft':str(iq)};m.atomic_json(m.DATA/'settings.json',s)
            self.assertEqual(Path(m.profile(model)['draft']).resolve(),lr.resolve())
            # a draft the user picked that is not an older head stays
            s['profiles'][model['id']]={'draft':str(self.draft)};m.atomic_json(m.DATA/'settings.json',s)
            self.assertEqual(Path(m.profile(model)['draft']).resolve(),self.draft.resolve())
    def test_exl3_targets_take_the_ownhead_draft_and_others_never_do(self):
        lr=self.draft.with_name(self.draft.stem+'-head-lr512.gguf');gguf(lr)
        own=self.draft.with_name('mtp-'+m.MODEL_FAMILY+'-lr512-ownhead.gguf');gguf(own)
        with patch.object(m,'DEFAULT_DRAFT',self.root/'models'/'missing-head.gguf'):
            m.catalog(True)
            ud={**self.model,'path':str(self.file.with_name(m.MODEL_FAMILY+'-UD-IQ4_XS.gguf')),'quant':'IQ4_XS'}
            exl3={**self.model,'id':'exl3','path':str(self.file.with_name(m.MODEL_FAMILY+'-EXL3-4.05bpw.gguf')),'quant':'EXL3 4.05 bpw'}
            self.assertEqual(Path(m.family_draft(ud)).resolve(),lr.resolve())
            self.assertEqual(Path(m.family_draft(exl3)).resolve(),own.resolve())
            self.assertEqual(Path(m.profile(exl3)['draft']).resolve(),own.resolve())
            # a saved profile keeps neither a wrong-kind draft: ownhead on a GGUF target, a shared-head one on EXL3
            s=m.settings();s['profiles'][ud['id']]={'draft':str(own)};s['profiles'][exl3['id']]={'draft':str(lr)}
            m.atomic_json(m.DATA/'settings.json',s)
            self.assertEqual(Path(m.profile(ud)['draft']).resolve(),lr.resolve())
            self.assertEqual(Path(m.profile(exl3)['draft']).resolve(),own.resolve())
            # without an ownhead draft, an EXL3 target still drafts (with the whole head)
            own.unlink();m.catalog(True)
            self.assertEqual(Path(m.family_draft(exl3)).resolve(),lr.resolve())
    def test_rescan_merges_a_downloaded_head_with_the_shared_draft_once_and_prefers_it(self):
        head=self.file.with_name('mtp-'+m.MODEL_FAMILY+'-head-iq4_xs.gguf');gguf_tensors(head,[('output.weight',[4],0,b'H'*16)])
        merged=self.draft.with_name(self.draft.stem+'-head-iq4_xs.gguf')
        with patch.object(m,'DEFAULT_DRAFT',self.root/'models'/'missing-head.gguf'):
            c=m.catalog(True)
            self.assertEqual([Path(p).resolve() for p in c['merged']],[merged.resolve()]);self.assertEqual(c['merge_errors'],{})
            roles={x['filename']:x['role'] for x in c['models']}
            self.assertEqual(roles[head.name],'head');self.assertEqual(roles[merged.name],'draft')
            self.assertEqual(Path(m.family_draft()).resolve(),merged.resolve())
            model={**self.model,'path':str(self.file.with_name(m.MODEL_FAMILY+'-UD-IQ4_XS.gguf'))}
            self.assertEqual(Path(m.profile(model)['draft']).resolve(),merged.resolve())
            self.assertEqual(m.catalog(True)['merged'],[])   # already there: not written again
            # a head alone, nothing to merge it with, is listed and left alone
            self.draft.unlink();merged.unlink()
            c=m.catalog(True);self.assertEqual(c['merged'],[]);self.assertIn(head.name,{x['filename'] for x in c['models']})
            self.assertFalse(m.profile(model)['mtp'])
    def test_errors_carry_a_code_for_the_app_to_translate(self):
        with self.assertRaises(m.ManagerError) as caught:m.validate_profile({'context':1},self.model)
        self.assertEqual((caught.exception.code,caught.exception.params),('out_of_range',{'field':'context','low':512,'high':262144}))
        self.assertIn('between 512 and 262144',str(caught.exception))
        for code in m.ERRORS: m.ERRORS[code].format(**{k:'' for k in ('field','low','high','levels','name','head','base','limit','context','port','host','drive','need','free','repo','reason','status','room','carve')})
    def test_a_kv_pool_larger_than_the_context_holds_more_conversations_each_capped_at_the_context(self):
        cfg=m.validate_profile({'parallel':4,'vision':False,'mtp':False,'kv_pool':40000},self.model)
        args=m.argv(self.model,cfg)
        self.assertEqual(args[args.index('-c')+1],'40192')   # one allocation, rounded up to 256 cells
        self.assertEqual(args[args.index('--kv-unified-per-slot')+1],str(cfg['context']))
        # 0, or a single slot: the pool is the context and nothing caps the slots
        for raw in ({'parallel':4,'vision':False,'mtp':False},{'parallel':1,'mtp':False,'kv_pool':40000}):
            args=m.argv(self.model,m.validate_profile(raw,self.model))
            self.assertEqual(args[args.index('-c')+1],str(m.profile(self.model)['context']))
            self.assertNotIn('--kv-unified-per-slot',args)
        with self.assertRaises(m.ManagerError) as caught:m.validate_profile({'parallel':4,'vision':False,'kv_pool':1000},self.model)
        self.assertEqual(caught.exception.code,'kv_pool_below_context')
    def test_the_draft_ubatch_shrinks_with_a_kv_pool_past_512k_cells(self):
        # the draft reserves a dense mask over the whole pool for its ubatch; past 512K cells a smaller one keeps it there
        self.assertEqual([m.draft_ubatch(p) for p in (131072,524288,786432,1048576)],[2048,2048,1280,1024])
        cfg=dict(m.profile(self.model),parallel=4,mtp=True,kv_pool=786432)
        self.assertEqual(m.runtime_environment(cfg)['STRIX_SPEC_DRAFT_UBATCH'],'1280')
        cfg['kv_pool']=0
        self.assertEqual(m.runtime_environment(cfg)['STRIX_SPEC_DRAFT_UBATCH'],'2048')
    def test_disk_prompt_cache_is_a_switch_that_sets_the_server_environment(self):
        # off unless asked for: nothing goes to the SSD by default
        self.assertIs(m.validate_profile({'mtp':False},self.model)['prompt_cache_disk'],False)
        on=m.runtime_environment(m.validate_profile({'mtp':False,'prompt_cache_disk':True},self.model))
        self.assertEqual(Path(on['STRIX_PROMPT_CACHE_DIR']),m.DATA/'prompt-cache');self.assertEqual(on['STRIX_PROMPT_CACHE_MIB'],str(m.PROMPT_CACHE_DISK_MIB))
        off=m.runtime_environment(m.validate_profile({'mtp':False,'prompt_cache_disk':False},self.model))
        self.assertNotIn('STRIX_PROMPT_CACHE_DIR',off)
        with self.assertRaises(ValueError):m.validate_profile({'prompt_cache_disk':'yes'},self.model)
    def test_idle_slots_stay_warm_and_the_disk_tier_writes_in_blocks(self):
        cfg=m.validate_profile({'parallel':4,'vision':False,'prompt_cache_disk':True},self.model)
        self.assertIn('--no-cache-idle-slots',m.argv(self.model,cfg))
        env=m.runtime_environment(cfg)
        self.assertEqual(env['STRIX_PROMPT_CACHE_BLOCK'],str(m.PROMPT_CACHE_BLOCK_TOKENS))
        self.assertNotIn('STRIX_PROMPT_CACHE_BLOCK',m.runtime_environment(m.validate_profile({'prompt_cache_disk':False},self.model)))

    def test_drafts_shrink_as_more_slots_generate(self):
        env=lambda raw: m.runtime_environment(m.validate_profile(dict({'vision':False},**raw),self.model))
        self.assertNotIn('STRIX_SPEC_DRAFT_BY_SLOTS',env({'parallel':1}))
        self.assertEqual(env({'parallel':4})['STRIX_SPEC_DRAFT_BY_SLOTS'],'3,2,2,2,0')
        capped=env({'parallel':4,'draft_max':1})
        self.assertEqual(capped['STRIX_SPEC_DRAFT_BY_SLOTS'],'3,2,2,2,0')
        self.assertEqual(capped['STRIX_SPEC_DRAFT_CAP'],'1')
        self.assertNotIn('STRIX_SPEC_DRAFT_BY_SLOTS',env({'parallel':4,'mtp':False}))
    def test_sampled_requests_draft_less(self):
        env=lambda raw: m.runtime_environment(m.validate_profile(dict({'vision':False},**raw),self.model))
        # their own table, also with one slot: draft_max for one, 2 for two, 1 for three or four, none from five
        self.assertEqual(env({'parallel':1})['STRIX_SPEC_DRAFT_BY_SLOTS_SAMPLED'],'3,2,1,1,0')
        capped=env({'parallel':4,'draft_max':1})
        self.assertEqual(capped['STRIX_SPEC_DRAFT_BY_SLOTS_SAMPLED'],'3,2,1,1,0')
        self.assertEqual(capped['STRIX_SPEC_DRAFT_CAP'],'1')
        self.assertNotIn('STRIX_SPEC_DRAFT_BY_SLOTS_SAMPLED',env({'parallel':4,'mtp':False}))
    def test_draft_min_0_3_saved_before_profile_version_2_moves_to_the_new_default(self):
        model=first_model()
        s=m.settings();s['profiles'][model['id']]={'draft_min':0.3};m.atomic_json(m.DATA/'settings.json',s)
        self.assertEqual(m.profile(model)['draft_min'],0)
        # another value, or 0.3 saved by this version, is the user's
        s['profiles'][model['id']]={'draft_min':0.35};m.atomic_json(m.DATA/'settings.json',s)
        self.assertEqual(m.profile(model)['draft_min'],0.35)
        with patch.object(m,'state',return_value={}):
            m.handle('save',{'id':model['id'],'profile':{'vision':False,'mtp':False,'draft_min':0.3}})
        self.assertEqual(m.settings()['profiles'][model['id']]['version'],m.PROFILE_VERSION)
        self.assertEqual(m.profile(model)['draft_min'],0.3)
    def test_the_kv_cache_is_f16_or_q8_0_and_reaches_both_type_flags(self):
        for kv in m.KV_TYPES:
            a=m.argv(self.model,m.validate_profile({'vision':False,'kv':kv},self.model))
            self.assertEqual((a[a.index('-ctk')+1],a[a.index('-ctv')+1]),(kv,kv))
    def test_a_resident_conversation_keeps_its_last_checkpoints_and_a_sparse_few(self):
        # 0.11 GB each in system RAM: the last prompt's and one per 32K tokens, not llama-server's 32 per slot
        a=m.argv(self.model,m.validate_profile({'vision':False},self.model))
        self.assertEqual(a[a.index('--ctx-checkpoints')+1],str(m.CTX_CHECKPOINTS));self.assertEqual(m.CTX_CHECKPOINTS,8)
        self.assertEqual(a[a.index('--checkpoint-min-step')+1],str(m.CHECKPOINT_MIN_STEP));self.assertEqual(m.CHECKPOINT_MIN_STEP,4096)
    def test_the_disk_prompt_cache_ceiling_is_a_profile_field(self):
        env=m.runtime_environment(m.validate_profile({'prompt_cache_disk':True,'prompt_cache_disk_mib':204800},self.model))
        self.assertEqual(env['STRIX_PROMPT_CACHE_MIB'],'204800')
        # a profile saved before the field existed keeps the old ceiling
        env=m.runtime_environment(m.validate_profile({'prompt_cache_disk':True},self.model))
        self.assertEqual(env['STRIX_PROMPT_CACHE_MIB'],str(m.PROMPT_CACHE_DISK_MIB))
        with self.assertRaises(m.ManagerError) as caught:
            m.validate_profile({'prompt_cache_disk_mib':512},self.model)
        self.assertEqual(caught.exception.code,'out_of_range')

    def test_more_than_one_slot_keeps_the_full_context_and_the_ubatch(self):
        # since the mixed-sequence graphs took the sparse path there is no dense mask to size: four
        # slots at 262144 x 8192 load and cost ~1.3 GB over one (docs/results/concurrency-mtp-20260921.json)
        big={**self.model,'context':262144}
        cfg=m.validate_profile({'mtp':False,'vision':False,'context':262144,'parallel':4},big)
        self.assertEqual((cfg['context'],cfg['ubatch'],cfg['parallel']),(262144,8192,4))
        self.assertIn('-kvu',m.argv(big,cfg))
        self.assertNotIn('-kvu',m.argv(big,m.validate_profile({'mtp':False,'vision':False,'context':262144,'parallel':1},big)))

    def test_image_input_with_several_slots(self):
        # since 0.2.6 the sparse attention ranks an image's cells per sequence, so image input and several slots
        # go together, and four slots are the default: the conversations they hold stay resident
        self.assertEqual(m.DEFAULTS['parallel'],8)
        cfg=m.validate_profile({'mtp':False,'parallel':4},self.model)
        self.assertTrue(cfg['vision']);self.assertEqual(cfg['parallel'],4)
        self.assertTrue(m.validate_profile({'mtp':False,'parallel':1},self.model)['vision'])

    # Configuration › Network (GitHub issue #6): port, local network, API key, kept in settings.json
    def save_network(self,**net):
        # state() would look for a running llama-server on this machine; there is none in these tests
        with patch.object(m,'state',return_value={}),patch.object(m,'lan_addresses',return_value=[]):
            return m.handle('save_network',net)
    def test_without_a_network_setting_the_server_listens_on_loopback_8080_without_a_key(self):
        # a settings.json from before the setting: where the server always listened
        net=m.network()
        self.assertEqual((net['host'],net['port'],net['lan'],net['api_key'],net['forced']),('127.0.0.1',8080,False,'',{}))
        a=m.argv(self.model,m.validate_profile({'mtp':False},self.model))
        self.assertEqual((a[a.index('--host')+1],a[a.index('--port')+1]),('127.0.0.1','8080'));self.assertNotIn('--api-key',a)
        with patch.object(m,'state',return_value={}):s=m.status()
        self.assertEqual((s['endpoint'],s['api_key_set']),('http://127.0.0.1:8080/v1',False));self.assertNotIn('lan_endpoints',s)
    def test_a_saved_network_setting_reaches_the_launch_arguments_and_the_status(self):
        r=self.save_network(port=13305,lan=True,api_key='s3cret-Key_1')
        self.assertFalse(r['restart_required'])
        self.assertEqual(r['network']['saved'],{'port':13305,'lan':True,'api_key':'s3cret-Key_1'})
        self.assertEqual(r['network']['server'],{'endpoint':'http://127.0.0.1:13305/v1','api_key':'s3cret-Key_1'})
        saved=m.read_json(m.DATA/'settings.json',{})
        self.assertEqual(saved['network'],{'port':13305,'lan':True,'api_key':'s3cret-Key_1'});self.assertEqual(saved['profiles'],{})
        net=m.network();self.assertEqual((net['host'],net['port'],net['api_key']),('0.0.0.0',13305,'s3cret-Key_1'))
        a=m.argv(self.model,m.validate_profile({'mtp':False},self.model))
        self.assertEqual([a[a.index(o)+1] for o in ('--host','--port','--api-key')],['0.0.0.0','13305','s3cret-Key_1'])
        # bound to every address and reached on loopback; other devices use this PC's addresses; the key is never in it
        with patch.object(m,'state',return_value={}),patch.object(m,'lan_addresses',return_value=['192.168.1.20']):s=m.status()
        self.assertEqual((s['endpoint'],s['lan_endpoints'],s['api_key_set']),
                         ('http://127.0.0.1:13305/v1',['http://192.168.1.20:13305/v1'],True))
        self.assertNotIn('s3cret',json.dumps(s))
    def test_rulith_variables_override_the_saved_network_setting(self):
        self.save_network(port=13305,lan=True,api_key='filekey')
        with patch.dict(m.os.environ,{'RULITH_PORT':'13306','RULITH_HOST':'127.0.0.1','RULITH_API_KEY':'envkey'}):
            net=m.network()
            self.assertEqual((net['host'],net['port'],net['lan'],net['api_key']),('127.0.0.1',13306,False,'envkey'))
            self.assertEqual(net['forced'],{'port':'RULITH_PORT','lan':'RULITH_HOST','api_key':'RULITH_API_KEY'})
            a=m.argv(self.model,m.validate_profile({'mtp':False},self.model))
            self.assertEqual([a[a.index(o)+1] for o in ('--host','--port','--api-key')],['127.0.0.1','13306','envkey'])
            # the page edits the file's values, and shows what overrides them
            with patch.object(m,'state',return_value={}),patch.object(m,'lan_addresses',return_value=[]):view=m.handle('network',{})
            self.assertEqual(view['saved'],{'port':13305,'lan':True,'api_key':'filekey'})
            self.assertEqual((view['port'],view['host'],view['api_key'],view['server']['endpoint']),(13306,'127.0.0.1','envkey','http://127.0.0.1:13306/v1'))
        # a variable can also name the address to bind, and an empty one is not set
        with patch.dict(m.os.environ,{'RULITH_HOST':'192.168.1.20','RULITH_PORT':'','RULITH_API_KEY':' '}):
            net=m.network();self.assertEqual((net['host'],net['lan'],net['port'],net['api_key']),('192.168.1.20',True,13305,'filekey'))
            self.assertEqual(m.base_url(net),'http://192.168.1.20:13305')
        net=m.network();self.assertEqual((net['host'],net['port'],net['api_key'],net['forced']),('0.0.0.0',13305,'filekey',{}))
    def test_network_values_are_validated_before_they_are_saved_or_used(self):
        for raw,code in (({'port':80},'out_of_range'),({'port':65536},'out_of_range'),({'port':'8080'},'out_of_range'),
                         ({'port':True},'out_of_range'),({'lan':'yes'},'not_boolean'),({'lan':1},'not_boolean'),
                         ({'api_key':'two words'},'api_key_format'),({'api_key':'a,b'},'api_key_format'),
                         ({'api_key':'say"hi'},'api_key_format'),({'api_key':'ключ'},'api_key_format'),
                         ({'api_key':'k'*257},'api_key_format'),({'api_key':None},'api_key_format'),
                         ({'host':'0.0.0.0'},'unknown_field'),([13305],'unknown_field')):
            with self.subTest(raw=raw):
                with self.assertRaises(m.ManagerError) as caught:
                    with patch.object(m,'state',return_value={}):m.handle('save_network',raw)
                self.assertEqual(caught.exception.code,code)
        self.assertNotIn('network',m.read_json(m.DATA/'settings.json',{}))
        self.assertEqual(m.check_network({'port':1024,'api_key':'k'*256}),{'port':1024,'lan':False,'api_key':'k'*256})
        for env,code,params in ((('RULITH_PORT','http'),'out_of_range',{'field':'RULITH_PORT','low':1024,'high':65535}),
                                (('RULITH_PORT','99999'),'out_of_range',{'field':'RULITH_PORT','low':1024,'high':65535}),
                                (('RULITH_HOST','localhost'),'host_address',{}),(('RULITH_HOST','::'),'host_address',{}),
                                (('RULITH_API_KEY','a b'),'api_key_format',{'field':'RULITH_API_KEY'})):
            with self.subTest(env=env):
                with patch.dict(m.os.environ,dict([env])),self.assertRaises(m.ManagerError) as caught:m.network()
                self.assertEqual((caught.exception.code,caught.exception.params),(code,params))
        # a field a later version added to the file is dropped, not refused
        settings=m.settings();settings['network']={'port':13305,'cors':'*'};m.atomic_json(m.DATA/'settings.json',settings)
        self.assertEqual(m.saved_network(),{'port':13305,'lan':False,'api_key':''})
    def test_the_api_key_reaches_the_server_and_nothing_that_is_kept_or_shown(self):
        model=first_model()
        ident={'pid':123,'exe':str(m.RUNTIME.resolve()),'birth':456}
        self.save_network(port=13305,lan=False,api_key='s3cret')
        stack,popen=self.running([ident])
        with stack:
            self.assertNotIn('s3cret',json.dumps(m.handle('save',{'id':model['id'],'profile':{'mtp':False}})))
            result=self.native('start',{'id':model['id']})
            args=popen.call_args.args[0]
            self.assertEqual(args[args.index('--api-key')+1],'s3cret')
            kept=m.read_json(m.DATA/'process.json',{})
            self.assertIn('--api-key ***',kept['command']);self.assertNotIn('s3cret',kept['command'])
            self.assertNotIn('api_key',result)
            for shown in (json.dumps(result),json.dumps(m.status()),Path(result['log']).read_text()):
                self.assertNotIn('s3cret',shown)
            self.assertIn('listen=127.0.0.1:13305 (API key required)',Path(result['log']).read_text())
            self.assertTrue(m.status()['api_key_set'])
            self.native('stop',{})
        self.assertNotIn('s3cret',json.dumps(m.read_json(m.DATA/'process.json',{})))
    def test_the_manager_talks_to_the_running_server_where_it_listens_with_its_key(self):
        ident={'pid':123,'exe':str(m.RUNTIME.resolve()),'birth':456}
        calls=[]
        class Res:
            headers={}
            def __enter__(s):return s
            def __exit__(s,*a):return False
            def read(s,*a):return b'{"status":"ok","data":[]}'
        def opener(req,timeout=None):
            calls.append((req.full_url,req.get_header('Authorization')));return Res()
        self.save_network(port=13305,lan=True,api_key='k3y')
        m.atomic_json(m.DATA/'process.json',{'identity':ident,'adopted':False,'host':'0.0.0.0','port':13305,'api_key':'k3y',
                                             'profile':{'prompt_cache_disk':True},'command':'llama-server.exe --host 0.0.0.0 --port 13305 --api-key ***'})
        with patch.object(m,'process_identity',return_value=ident),patch.object(m.HTTP,'open',side_effect=opener), \
             patch.object(m,'lan_addresses',return_value=['10.0.0.5']):
            s=m.status();m.slots()
            self.assertEqual((s['status'],s['endpoint'],s['lan_endpoints'],s['network_pending']),
                             ('ready','http://127.0.0.1:13305/v1',['http://10.0.0.5:13305/v1'],False))
            # a setting saved while it runs is for the next load: it is still reached where it listens, and the pages say so
            r=m.handle('save_network',{'port':14000,'lan':False,'api_key':''})
            self.assertTrue(r['restart_required'])
            self.assertEqual((r['network']['port'],r['network']['server']),(14000,{'endpoint':'http://127.0.0.1:13305/v1','api_key':'k3y'}))
            s=m.status()
            self.assertEqual((s['endpoint'],s['api_key_set'],s['network_pending']),('http://127.0.0.1:13305/v1',True,True))
        self.assertEqual({url.split('/')[2] for url,_ in calls},{'127.0.0.1:13305'});self.assertEqual({key for _,key in calls},{'Bearer k3y'})
        self.assertEqual([url.split('13305')[1] for url,_ in calls],['/health','/v1/models','/slots','/health','/v1/models'])
        # unloaded, the next load's address is the one shown
        with patch.object(m,'state',return_value={}):self.assertEqual(m.status()['endpoint'],'http://127.0.0.1:14000/v1')
    def test_a_server_an_earlier_version_started_is_still_reached_on_8080(self):
        # its process.json has no host, port or key, only the command it was launched with
        ident={'pid':123,'exe':str(m.RUNTIME.resolve()),'birth':456}
        m.atomic_json(m.DATA/'process.json',{'identity':ident,'adopted':False,'log':'x.log',
                                             'command':'llama-server.exe -m x.gguf --host 127.0.0.1 --port 8080 --jinja'})
        self.save_network(port=13305,lan=False,api_key='')
        with patch.object(m,'process_identity',return_value=ident),patch.object(m,'http_json',return_value={'status':'ok','data':[]}) as get:
            s=m.status()
        self.assertEqual(m.listening(m.read_json(m.DATA/'process.json',{})),{'host':'127.0.0.1','port':8080,'api_key':''})
        self.assertEqual((s['endpoint'],s['network_pending']),('http://127.0.0.1:8080/v1',True))
        self.assertEqual(s['failure_code'],'status_unavailable');get.assert_not_called()
    def test_a_busy_port_is_named_and_a_lan_load_needs_loopback_free_too(self):
        model=first_model()
        self.save_network(port=13305,lan=True,api_key='')
        with patch.object(m,'ROOT',self.root),patch.object(m,'discover',return_value=[]),patch.object(m.subprocess,'Popen') as popen:
            # Check the socket directly; an unknown listener must never receive a probe.
            bound=[]
            class Sock:
                def __init__(s,*a):pass
                def __enter__(s):return s
                def __exit__(s,*a):return False
                def bind(s,addr):
                    bound.append(addr)
                    if addr[0]=='127.0.0.1':raise OSError(10048,'in use')
                    if addr[0]=='192.168.1.9':raise OSError(10049,'not an address of this PC')
            with patch.object(m,'http_json',side_effect=m.urllib.error.URLError('no listener')),patch('socket.socket',Sock):
                with self.assertRaises(m.ManagerError) as caught:self.native('start',{'id':model['id'],'profile':{'mtp':False}})
                self.assertEqual((caught.exception.code,bound),('port_busy',[('0.0.0.0',13305),('127.0.0.1',13305)]))
                # Clear failed launch intent before simulating an independent start.
                (self.root/'brain/config/brain/mode.json').unlink()
                # an address RULITH_HOST names that this PC does not have is not a busy port
                bound.clear()
                with patch.dict(m.os.environ,{'RULITH_HOST':'192.168.1.9'}),self.assertRaises(m.ManagerError) as caught:
                    self.native('start',{'id':model['id'],'profile':{'mtp':False}})
                self.assertEqual((caught.exception.code,caught.exception.params,bound),('host_unavailable',{'host':'192.168.1.9'},[('192.168.1.9',13305)]))
            popen.assert_not_called()
    def test_lan_addresses_leave_out_loopback_and_link_local(self):
        class Probe:
            def __init__(s,*a):pass
            def __enter__(s):return s
            def __exit__(s,*a):return False
            def connect(s,addr):pass
            def getsockname(s):return ('192.168.1.20',50000)
        found=[(2,2,17,'',(a,0)) for a in ('127.0.0.1','169.254.3.4','10.0.0.5','192.168.1.20')]
        with patch('socket.socket',Probe),patch('socket.getaddrinfo',return_value=found):
            self.assertEqual(m.lan_addresses(),['192.168.1.20','10.0.0.5'])
        with patch('socket.socket',side_effect=OSError('no route')),patch('socket.getaddrinfo',side_effect=OSError('no name')):
            self.assertEqual(m.lan_addresses(),[])

    def test_root_in_the_pre_062_install_folder_follows_the_rename(self):
        # 0.6.2's setup renames %LOCALAPPDATA%\Strix Llama to ...\Rulith Inference; settings saved before still
        # name the old folder's runtime\models
        local=self.root/'Local';new=local/'Rulith Inference'/'runtime';(new/'models').mkdir(parents=True)
        old=str(local/'Strix Llama'/'runtime'/'models')
        m.atomic_json(m.DATA/'settings.json',{'roots':[old,str(self.root/'models')],'profiles':{}})
        with patch.object(m,'ROOT',new):
            self.assertEqual(m.settings()['roots'],[str(new/'models'),str(self.root/'models')])
        # an install still in the old folder (the rename failed) keeps it; so does any other missing folder
        with patch.object(m,'ROOT',local/'Strix Llama'/'runtime'):
            self.assertEqual(m.settings()['roots'][0],old)
        self.assertEqual(m.moved_root(str(self.root/'gone'/'models')),str(self.root/'gone'/'models'))

    # ---- Qwen3.6-35B-A3B: qwen35moe, GitHub issue #24 ----
    def qwen36(self):
        """Unsloth's MTP file with its projector; LM Studio's plain file with a draft file of the MTP block beside it"""
        mtp=self.root/'models'/'unsloth'/'Qwen3.6-35B-A3B-MTP-GGUF'/'Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf';gguf_q35(mtp)
        gguf(mtp.with_name(m.MMPROJ_NAME))
        plain=self.root/'models'/'lmstudio-community'/'Qwen3.6-35B-A3B-GGUF'/'Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf'
        gguf_q35(plain,blocks=40,nextn=0,name='Qwen_Qwen3.6 35B A3B')
        draft=plain.with_name('mtp-'+m.QWEN36_FAMILY+'-Q8_0.gguf');gguf_q35(draft,trunk=False,name='Qwen3.6-35B-A3B MTP')
        listed={x['filename']:x for x in m.catalog(True)['models']}
        return listed[mtp.name],listed[plain.name],draft
    def test_qwen36_files_are_listed_with_and_without_their_mtp_block(self):
        mtp,plain,draft=self.qwen36()
        self.assertEqual((mtp['role'],mtp['architecture'],mtp['quant'],mtp['context']),('model','qwen35moe','Q4_K_XL',262144))
        self.assertEqual((plain['role'],plain['architecture'],plain['quant'],plain['context']),('model','qwen35moe','Q4_K_M',262144))
        listed={x['filename']:x for x in m.catalog()['models']}
        self.assertEqual((listed[draft.name]['role'],listed[draft.name]['architecture']),('draft','qwen35moe'))
        self.assertTrue(m.builtin_mtp(mtp));self.assertFalse(m.builtin_mtp(plain))
        self.assertEqual(m.appended_blocks(m.metadata(Path(mtp['path'])),'qwen35moe'),{40})
        # a header is read once a request, and again once the file is another
        gguf_q35(Path(mtp['path']),blocks=40,nextn=0)
        self.assertFalse(m.builtin_mtp(mtp))
        gguf_q35(Path(mtp['path']))
        # the family by the file's name or general.name; a Qwen3.5 file of the same shape has another MTP block
        self.assertEqual((m.family_of(mtp),m.family_of(plain)),(m.QWEN36_FAMILY,m.QWEN36_FAMILY))
        self.assertEqual(m.family_of({'architecture':'qwen35moe','path':'x/model.gguf','name':'Qwen_Qwen3.6 35B A3B'}),m.QWEN36_FAMILY)
        self.assertIsNone(m.family_of({'architecture':'qwen35moe','path':'x/Qwen3.5-35B-A3B-Q4_K_M.gguf','name':'Qwen3.5-35B-A3B'}))
        self.assertEqual(m.family_of(self.model),m.MODEL_FAMILY)
    def test_qwen36_drafts_from_its_own_mtp_block_with_image_input_and_no_sparse_attention(self):
        mtp,_,_=self.qwen36()
        with patch.object(m,'dedicated_vram_bytes',return_value=None):
            cfg=m.profile(mtp)
            # MTP from the block (no draft file, not Qwen3.8-Flash-Next's beside the other model), the projector beside it
            self.assertEqual((cfg['mtp'],cfg['vision'],cfg['qsa'],cfg['draft']),(True,True,False,''))
            self.assertEqual((cfg['context'],cfg['parallel'],cfg['kv'],cfg['ubatch'],cfg['kv_pool']),(262144,8,'f16',8192,0))
            run=m.validate_profile({},mtp)
            args=m.argv(mtp,run)
            self.assertNotIn('-md',args)                                                   # the draft context is the model's
            self.assertEqual(args[args.index('--spec-type')+1],'draft-mtp')
            self.assertEqual(args[args.index('--spec-draft-n-max')+1],'3')
            self.assertEqual(Path(args[args.index('--mmproj')+1]),Path(mtp['path']).with_name(m.MMPROJ_NAME))
            env=m.runtime_environment(run)
            self.assertEqual((env['LLAMA_QSA_SPARSE'],env['LLAMA_QSA_QUERY_STRIP'],env['STRIX_SPEC_DRAFT_UBATCH']),('0','0','2048'))
            self.assertEqual(env['STRIX_SPEC_DRAFT_BY_SLOTS'],'3,2,2,2,0')
            with self.assertRaisesRegex(ValueError,'qwen4exp'):m.validate_profile({'qsa':True},mtp)
            # a profile an earlier version saved with Qwen3.8-Flash-Next's draft does not keep it
            s=m.settings();s['profiles'][mtp['id']]={'draft':str(self.draft)};m.atomic_json(m.DATA/'settings.json',s)
            self.assertEqual(m.profile(mtp)['draft'],'')
            # the page: MTP from the model's own layer, no draft file to pick
            c=m.handle('profile',{'id':mtp['id']})['companions']
            self.assertEqual((c['mtp_builtin'],c['mtp_file'],c['draft'],c['family'],c['mmproj']),(True,False,None,m.QWEN36_FAMILY,True))
            Path(mtp['path']).with_name(m.MMPROJ_NAME).unlink()
            self.assertFalse(m.profile(mtp)['vision'])                                     # no projector beside it: off
    def test_a_qwen36_file_without_its_mtp_block_drafts_from_a_draft_file_of_its_family(self):
        mtp,plain,draft=self.qwen36()
        with patch.object(m,'dedicated_vram_bytes',return_value=None):
            self.assertEqual(Path(m.family_draft(plain)).resolve(),draft.resolve())        # not Qwen3.8-Flash-Next's
            self.assertIsNone(m.family_draft(mtp))                                         # its own block needs none
            cfg=m.profile(plain)
            self.assertTrue(cfg['mtp']);self.assertEqual(Path(cfg['draft']).resolve(),draft.resolve())
            run=m.validate_profile({},plain)
            args=m.argv(plain,run)
            self.assertEqual(Path(args[args.index('-md')+1]).resolve(),draft.resolve())
            self.assertEqual(args[args.index('--spec-type')+1],'draft-mtp')
            c=m.handle('profile',{'id':plain['id']})['companions']
            self.assertEqual((c['mtp_builtin'],c['mtp_file'],c['family']),(False,True,m.QWEN36_FAMILY))
            # on the GPU: the draft file's head and block (its embeddings stay in system memory), the draft's rows to roll
            # back per conversation (8 x 3 x 30 delta-net layers) and the draft context: f16 K/V of one layer, its mask
            # and rows at the draft ubatch
            tb=m.tensor_bytes(m.model_shards(plain))
            extra=m.gpu_need_raw(plain,run,tb)-m.gpu_need_raw(plain,dict(run,mtp=False),tb)
            state=((4-1)*(4096+2*16*128)+128*4096)*4
            self.assertAlmostEqual(extra,3*32*1.01+8*3*30*state+262144*2*(256+256)*2+2048*51200*4+262144*2048*2,delta=1)
            # another family's draft cannot run beside it
            with self.assertRaises(m.ManagerError) as caught:m.validate_profile({'mtp':True,'draft':str(self.draft)},plain)
            self.assertEqual((caught.exception.code,caught.exception.params),('draft_mismatch',{'name':self.draft.name}))
            # without a draft file MTP is off, and cannot be turned on
            draft.unlink();m.catalog(True)
            self.assertFalse(m.profile(plain)['mtp'])
            with self.assertRaises(m.ManagerError) as caught:m.validate_profile({'mtp':True},plain)
            self.assertEqual(caught.exception.code,'draft_missing')
    def test_qwen36_pool_holds_as_many_full_conversations_as_the_carve_has_room_for(self):
        mtp,_,_=self.qwen36()
        real={**mtp,'size':22853663008}                                                    # UD-Q4_K_XL's 22.85 GB
        GiB=1<<30
        # ~42 KiB a cell with MTP at ubatch 8192: the 96 GB carve holds four conversations, the 64 GB one two
        # shipped off (pool = context) until measured: no KV regions in qwen35moe's hybrid memory
        with patch.object(m,'dedicated_vram_bytes',return_value=96*GiB):
            self.assertEqual(m.POOL_CONVERSATIONS,())
            self.assertEqual(m.profile(real)['kv_pool'],0)
        for carve,pool in ((96*GiB,1048576),(64*GiB,524288),(48*GiB,0),(32*GiB,0),(None,0)):
            with self.subTest(carve=carve),patch.object(m,'dedicated_vram_bytes',return_value=carve),\
                    patch.object(m,'POOL_CONVERSATIONS',(4,2)):
                self.assertEqual(m.profile(real)['kv_pool'],pool)
        with patch.object(m,'dedicated_vram_bytes',return_value=64*GiB),patch.object(m,'other_programs_dedicated',return_value=0),\
                patch.object(m,'POOL_CONVERSATIONS',(4,2)):
            args=m.argv(real,m.validate_profile({},real))
            self.assertEqual((args[args.index('-c')+1],args[args.index('--kv-unified-per-slot')+1]),('524288','262144'))
            self.assertNotIn('-ot',args)                                                   # all of it on the GPU
            # with one slot there is no pool; a saved pool is the user's
            s=m.settings();s['profiles'][real['id']]={'parallel':1};m.atomic_json(m.DATA/'settings.json',s)
            self.assertEqual(m.profile(real)['kv_pool'],0)
            s['profiles'][real['id']]={'kv_pool':300000};m.atomic_json(m.DATA/'settings.json',s)
            self.assertEqual(m.profile(real)['kv_pool'],300000)
    def test_qwen35moe_estimate_counts_its_attention_layers_states_mask_and_mtp_block(self):
        # 8 trunk blocks - attention in 3 and 7, a gated delta net in the others - and the MTP block 8
        meta={'general.architecture':'qwen35moe','qwen35moe.block_count':9,'qwen35moe.nextn_predict_layers':1,
              'qwen35moe.embedding_length':16,'qwen35moe.attention.head_count':4,'qwen35moe.attention.head_count_kv':2,
              'qwen35moe.attention.key_length':16,'qwen35moe.attention.value_length':16,'qwen35moe.full_attention_interval':4,
              'qwen35moe.ssm.inner_size':32,'qwen35moe.ssm.state_size':4,'qwen35moe.ssm.group_count':2,'qwen35moe.ssm.conv_kernel':4,
              'qwen35moe.expert_used_count':2,'qwen35moe.expert_feed_forward_length':8}
        tb={'token_embd.weight':1000,'blk.0.attn_qkv.weight':100,'blk.3.attn_q.weight':100,'blk.1.ffn_up_exps.weight':300,
            'blk.8.ffn_up_exps.weight':300,'blk.8.nextn.eh_proj.weight':50}
        model={**self.model,'id':'q35','architecture':'qwen35moe'}
        cfg={'kv':'f16','ubatch':8,'parallel':2,'kv_pool':0,'context':256,'vision':False,'mtp':False,'draft_max':3,'flash_attention':'on'}
        rows=(3*(32+2*2*4)+3*32+2*16)*4                                                     # the delta-net layer's: wider than the MoE's
        state=((4-1)*(32+2*2*4)+4*32)*4                                                     # conv rows and state, f32
        kv=256*2*2*(16+16)*2.0                                                              # blocks 3 and 7
        growth=m.PROMPT_GROWTH_BYTES_PER_UBATCH_TOKEN
        with patch.object(m,'metadata',return_value=meta):
            self.assertEqual(m.qwen35_token_rows(meta,'qwen35moe')*4,rows)
            off=(100+100+300)*1.01+kv+2*6*state+8*(rows+growth)+256*8*2                      # no embeddings, no MTP block
            self.assertAlmostEqual(m.gpu_need_raw(model,cfg,tb),off,places=3)
            # with MTP: its block, a draft's rows to roll back per conversation, the draft context's K/V, mask and rows
            on=(100+100+300+350)*1.01+kv+2*(1+3)*6*state+8*(rows+growth)+256*8*2+256*2*(16+16)*2+8*rows+256*8*2
            self.assertAlmostEqual(m.gpu_need_raw(model,dict(cfg,mtp=True),tb),on,places=3)
            # without flash attention the mask is f32 and every head's scores are a tensor of their own
            self.assertAlmostEqual(m.gpu_need_raw(model,dict(cfg,flash_attention='off'),tb)-off,256*8*(4+4*4-2),places=3)
            # placement: the MTP block's experts move first while it drafts; otherwise it is not loaded at all
            with patch.object(m,'tensor_bytes',return_value=tb),patch.object(m,'gpu_need_bytes',return_value=1000):
                self.assertEqual(m.host_expert_layers(model,dict(cfg,mtp=True),dedicated=800),[8])
                self.assertEqual(m.host_expert_layers(model,cfg,dedicated=800),[1])
    def test_the_download_list_offers_qwen36_and_recommends_it_where_the_big_model_does_not_fit(self):
        D=m._dl();cat=D.load_catalog()
        q=next(x for x in cat['models'] if x['id']=='qwen3.6-35b-a3b-mtp-ud-q4_k_xl')
        self.assertEqual([(f['name'],f['role'],f['required']) for f in q['files']],
                         [('Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf','model',True),('mmproj-F16.gguf','projection',False)])
        self.assertEqual((q['owner'],q['repo'],q['capabilities']),('unsloth','Qwen3.6-35B-A3B-MTP-GGUF',['images','tools','mtp']))
        for f in q['files']:
            spec=D.SPEC.fullmatch(f['hf'])
            self.assertEqual((spec[1],spec[2],len(spec[3]),spec[4]),('unsloth','Qwen3.6-35B-A3B-MTP-GGUF',40,f['name']))  # pinned
            self.assertEqual(len(f['sha256']),64)
            self.assertTrue(all(D.allowed(u) for s in ('hf','hfm') for u in D.entry_urls(cat,f,s)))
        # the recommended list's first entry still Qwen3.8-Flash-Next's: the page recommends the first that fits
        self.assertTrue(cat['models'][0]['id'].startswith('qwen3.8'))
        # a 64 GB PC (32 GB carve): none of Qwen3.8-Flash-Next's files fit, Qwen3.6-35B-A3B's do
        with patch.object(m,'total_ram_bytes',return_value=32<<30),patch.object(m,'dedicated_vram_bytes',return_value=32<<30):
            fits={x['id']:x['fits'] for x in m.dl_catalog()['models']}
        self.assertTrue(fits['qwen3.6-35b-a3b-mtp-ud-q4_k_xl'])
        self.assertFalse(any(v for k,v in fits.items() if k.startswith('qwen3.8')))

    def nemo_files(self):
        folder = self.file.parent / 'nano'
        target = folder / 'renamed.gguf'
        heads = [int(layer in (3,7,12,17,22,27,32,36,40)) for layer in range(41)]
        shape = {'block_count':41,'context_length':1048576,'embedding_length':3072,'attention.head_count':16,
                 'attention.head_count_kv':heads,'attention.key_length':256,'attention.value_length':256,
                 'attention.indexer.key_length':128,'nextn_predict_layers':1,'expert_used_count':10,
                 'expert_feed_forward_length':[0,0,0]+[4096]*38,'ssm.conv_kernel':4,'ssm.inner_size':1536,
                 'ssm.state_size':128,'ssm.group_count':24}
        tiny_header(target,{'general.architecture':'nemochonk','general.file_type':7,**{'nemochonk.'+key:value for key,value in shape.items()}},
                    ['token_embd.weight','output.weight','blk.40.nextn.eh_proj.weight'])
        projector = folder / 'renamed-vision.gguf'
        vision = {'general.architecture':'clip','general.name':'NemoChonk Nano 95B A7B Preview','general.file_type':32,
                  'clip.vision.projection_dim':3072,'clip.projector_type':'pixtral'}
        tiny_header(projector,vision)
        tiny_header(folder/'mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf',{**vision,'general.name':'Other'})
        tiny_header(folder/'mmproj-F32.gguf',{**vision,'general.file_type':0})
        tiny_header(folder/'mmproj-wrong.gguf',{**vision,'clip.vision.projection_dim':2048})
        return target,projector

    @patch.object(m,'dedicated_vram_bytes',return_value=64<<30)
    def test_nano_metadata_only_first_shard_and_single_file_use_the_same_profile(self, carve):
        target, projector = self.nemo_files()
        parts = [target.with_name(f'other-{part:05}-of-00004.gguf') for part in range(1,5)]
        tiny_header(parts[0],dict(m.metadata(target), **{'split.count':4, 'split.no':0}))
        for number, name in enumerate(('token_embd.weight','output.weight','blk.40.nextn.eh_proj.weight'),1):
            tiny_header(parts[number],{'split.count':4,'split.no':number},[name])
        m.catalog(True)
        model = m.model_by_id(m.identifier(parts[0]))
        single = m.model_by_id(m.identifier(target))
        self.assertEqual((model['shards'],model['size']),(4,sum(path.stat().st_size for path in parts)))
        self.assertEqual(m.model_shards(model),parts)
        self.assertEqual(m.tensor_bytes(parts),m.tensor_bytes([target]))
        cfg = m.validate_profile({},model)
        self.assertEqual(cfg,m.validate_profile({},single))
        self.assertTrue(cfg['mtp'])
        self.assertEqual(m.mmproj_path(cfg,model),projector)
        args = m.argv(model,cfg)
        self.assertEqual(args[args.index('-m')+1],str(parts[0]))
        parts[2].unlink()
        m.catalog(True)
        with self.assertRaises(m.ManagerError) as caught: m.model_by_id(model['id'])
        self.assertEqual(caught.exception.code,'model_incomplete')

    def test_nemo_local_catalog_release_gates_invalidate_cached_entries(self):
        target,projector=self.nemo_files()
        self.assertIs(m.NEMO_PROFILE['enabled'],True)
        self.assertIs(m.NEMO_PROFILE['mtp_enabled'],True)
        def scanned(): return {Path(entry['path']):entry for entry in m.catalog()['models']}
        with patch.dict(m.NEMO_PROFILE,enabled=False):
            self.assertNotIn(target,scanned())
            self.assertNotIn(projector,scanned())
        with patch.dict(m.NEMO_PROFILE,mtp_enabled=False):
            model=scanned()[target]
            self.assertEqual((model['family'],model['name'],model['quant']),(m.NEMO_FAMILY,'Mistral 5 Nano','MXFP4-Q8_0'))
            result=m.handle('profile',dict(id=model['id']))
            self.assertEqual(result['companions']['projector_paths'],[str(projector)])
            self.assertEqual(result['companions']['thinking_levels'],['low','high','max'])
            self.assertFalse(result['companions']['mtp_builtin'])
            cfg=result['profile']
            self.assertEqual((cfg['thinking'],cfg['mtp'],cfg['vision'],cfg['context'],cfg['parallel'],cfg['qsa']),
                             ('high',False,True,32768,1,False))
            self.assertGreater(result['gpu_budget'],50 * (1 << 30))
            self.assertFalse(m.projector_matches(first_model(),projector))
            with self.assertRaises(m.ManagerError): m.validate_profile({'mtp':True},model)
            with self.assertRaises(m.ManagerError): m.validate_profile({'mmproj':str(self.mmproj)},model)
        with patch.dict(m.NEMO_PROFILE,enabled=False):
            self.assertNotIn(target,scanned())
            with self.assertRaises(m.ManagerError): m.model_by_id(model['id'])
            with self.assertRaises(m.ManagerError): m.argv(model,cfg)

    def test_nemo_launch_and_effort_with_and_without_the_draft_layer(self):
        target,projector=self.nemo_files()
        with patch.object(m,'dedicated_vram_bytes',return_value=64<<30):
            model=m.model_by_id(m.identifier(target))
            cfg=m.validate_profile({},model)
            self.assertEqual((cfg['mtp'],cfg['draft_max'],cfg['draft'],cfg['context'],cfg['thinking'],cfg['ubatch']),
                             (True,2,'',32768,'high',1024))
            for level,effort in ((False,'low'),(True,'high'),('low','low'),('high','high'),('max','max')):
                args=m.argv(model,m.validate_profile({'thinking':level},model))
                self.assertEqual(args[args.index('--reasoning-effort')+1],effort)
            for level in ('off','medium','xhigh'):
                with self.assertRaises(m.ManagerError): m.validate_profile({'thinking':level},model)
            prefs=m.settings()
            prefs['profiles'][model['id']]={'thinking':'off','draft':str(self.draft)}
            m.atomic_json(m.DATA/'settings.json',prefs)
            self.assertEqual(m.profile(model)['thinking'],'low')
            self.assertEqual(m.profile(model)['draft'],'')
            args=m.argv(model,m.validate_profile(dict(mtp=False,vision=False),model))
            for flag in ('-md','--mmproj','--load-mode','-ot'): self.assertNotIn(flag,args)
            self.assertIn('--no-mmproj',args)
            self.assertEqual(args[args.index('--spec-type')+1],'none')
            ident=dict(pid=123,exe=str(m.RUNTIME.resolve()),birth=456)
            stack,popen=self.running([ident])
            with stack:
                self.native('start',dict(id=model['id']))
                args=popen.call_args.args[0]
                env=popen.call_args.kwargs['env']
                self.assertEqual([args[args.index(key)+1] for key in ('-ngl','--mmproj','--spec-type')],
                                 ['99',str(projector),'draft-mtp'])
                for flag in ('-md','-ot','--chat-template-kwargs'): self.assertNotIn(flag,args)
                self.assertEqual([args[args.index(key)+1] for key in ('--temp','--top-p','--top-k','--min-p','--spec-draft-n-max')],
                                 ['1','1','0','0.005','2'])
                for flag in ('STRIX_GDN_WY','STRIX_SPEC_DRAFT_CAP','LLAMA_MTP_QSA'): self.assertNotIn(flag,env)
            self.assertNotIn('STRIX_GDN_WY',m.runtime_environment(cfg,self.model))
            with patch.dict(m.NEMO_PROFILE,mtp_enabled=False):
                self.assertFalse(m.profile(model)['mtp'])
                with self.assertRaises(m.ManagerError): m.argv(model,cfg)

    def test_nemo_drafting_requires_exactly_one_embedded_layer(self):
        target,_=self.nemo_files()
        with patch.dict(m.NEMO_PROFILE,enabled=True,mtp_enabled=True):
            header=m.metadata(target)
            for count in (0,2):
                with self.subTest(count=count):
                    variant=target.with_name(f'nextn-{count}.gguf')
                    tiny_header(variant,{**header,'nemochonk.nextn_predict_layers':count})
                    m.catalog(True)
                    model=m.model_by_id(m.identifier(variant))
                    self.assertFalse(m.builtin_mtp(model))
                    self.assertFalse(m.profile(model)['mtp'])
                    with self.assertRaises(m.ManagerError): m.validate_profile({'mtp':True},model)

    def test_nemo_budget_with_bf16_projector_and_embedded_draft(self):
        from unittest.mock import Mock
        target,_=self.nemo_files()
        with patch.dict(m.NEMO_PROFILE,enabled=True,mtp_enabled=True):
            model=m.model_by_id(m.identifier(target))
            cfg=dict(m.profile(model),ubatch=512,draft_max=3)
            spans={'trunk':52507934624,'blk.40.mtp':1800026112}
            projector=Mock()
            projector.stat.return_value.st_size=3375478816
            limit=64*(1<<30)*m.CARVE_USABLE-m.OTHERS_GROWTH
            with patch.object(m,'mmproj_path',return_value=projector):
                def budget(context,draft=False,kv='f16',vision=True):
                    return m.gpu_need_bytes(model,dict(cfg,context=context,mtp=draft,kv=kv,vision=vision),spans)
                self.assertAlmostEqual(budget(131072)/(1<<30),58.266,places=3)
                self.assertAlmostEqual(budget(65536,True)/(1<<30),59.990,places=3)
                self.assertAlmostEqual(budget(131072)-budget(131072,vision=False),3375478816+m.VISION_EXTRA,places=3)
                for draft,kv,last in ((False,'f16',262144),(True,'f16',65536),(False,'q8_0',262144),(True,'q8_0',131072)):
                    self.assertLess(budget(last,draft,kv),limit)
                    self.assertGreater(budget(last*2,draft,kv),limit)

    def test_nano_context_options_follow_placement_and_small_carve_blocks_start(self):
        target, projector = self.nemo_files()
        renamed = projector.with_name('picture.gguf')
        projector.rename(renamed)
        model = m.model_by_id(m.identifier(target))
        stack, launch = self.running([None],dedicated=32<<30)
        with stack:
            response = m.handle('profile',{'id':model['id']})
            self.assertEqual(response['companions']['fit']['contexts'], [])
            self.assertEqual(response['companions']['projector_paths'], [str(renamed)])
            with self.assertRaisesRegex(m.ManagerError,'64 GiB'): self.native('start',{'id':model['id']})
            launch.assert_not_called()
        with patch.object(m,'dedicated_vram_bytes',return_value=64<<30):
            cfg = m.profile(model)
            self.assertTrue(cfg['mtp'])
            with patch.object(m,'tensor_bytes',return_value={'trunk':52507934624,'blk.40.mtp':1800026112}):
                plan = m.context_plan(model,cfg)
                self.assertIn(65536,plan['contexts'])
                self.assertNotIn(1048576,plan['contexts'])
                with self.assertRaisesRegex(m.ManagerError,'budget'): m.validate_profile({'context':1048576},model)
            saved = m.handle('save',dict(id=model['id'],profile=dict(cfg,thinking='max',draft_max=2)))
            self.assertEqual(m.profile(model),saved['profile'])

    def glimmer_files(self):
        folder = self.file.parent/'glimmer'
        target, draft, projector = (folder/name for name in ('mtp-misleading.gguf','renamed.gguf','vision.gguf'))
        shape = {'block_count':52,'context_length':1048576,'embedding_length':6656,'attention.head_count':32,
                 'attention.head_count_kv':2,'attention.key_length':128,'attention.value_length':128,
                 'attention.sliding_window':2048,'attention.sliding_window_pattern':[1,1,1,0]*13,'feed_forward_length':19968}
        tiny_header(target,{'general.architecture':'muse-glimmer','tokenizer.ggml.pre':'inkling2','general.file_type':14,
                            **{'muse-glimmer.'+key:value for key,value in shape.items()}},['output.weight'])
        tiny_header(projector,{'general.architecture':'clip','clip.vision.projector_type':'muse-glimmer-1.5',
                               'clip.vision.projection_dim':6656})
        header = {'general.architecture':'dflash','dflash.embedding_length':6656,'dflash.block_size':16,
                  'dflash.target_layers':[2,14,26,38,50],'dflash.block_count':5,'dflash.attention.head_count_kv':8,
                  'dflash.attention.key_length':128,'dflash.attention.value_length':128,'dflash.attention.sliding_window':2048}
        tiny_header(draft, header)
        tiny_header(folder/'dflash-wrong.gguf',{**header,'dflash.target_layers':[2,14,26,38,49]})
        return m.model_by_id(m.identifier(target)), draft, projector

    @patch.object(m,'dedicated_vram_bytes',return_value=32<<30)
    def test_glimmer_header_pairing_defaults_save_and_draft_opt_in(self, carve):
        model, draft, projector = self.glimmer_files()
        response = m.handle('profile',{'id':model['id']})
        cfg, companions = response['profile'], response['companions']
        self.assertEqual((model['role'],model['family'],model['quant']),('model',m.GLIMMER_FAMILY,'INT4-Q4_K'))
        self.assertEqual(companions['draft_paths'],[str(draft)])
        self.assertEqual(companions['projector_paths'],[str(projector)])
        self.assertEqual(companions['thinking_levels'],['low','medium','high','xhigh'])
        self.assertEqual((cfg['mtp'],cfg['draft'],cfg['vision'],cfg['thinking'],cfg['draft_max']),(False,str(draft),True,'xhigh',15))
        args = m.argv(model,m.validate_profile({},model))
        self.assertEqual(args[args.index('--spec-type')+1],'none')
        self.assertIn('--offline',args)
        self.assertIn('--no-ui',args)
        self.assertEqual([args[args.index(key)+1] for key in ('-b','-ub')],['2048','2048'])
        with patch.dict(os.environ,{'FORK_TEST':'1','GLIM_DRAFT_TRACE':'1','GLIM_RESIDENT':'1','GLIM_BLAS':'1','NEMO_TEST':'1','STRIX_GDN_WY':'0'}):
            env = m.runtime_environment(cfg,model)
            self.assertFalse(any(key.startswith(('FORK_','GLIM_','NEMO_','STRIX_','LLAMA_','GGML_')) for key in env))
            os.environ['GLIM_BLAS'] = '0'
            env = m.runtime_environment(cfg,model)
            self.assertEqual({key:value for key,value in env.items() if key.startswith('GLIM_')},{'GLIM_BLAS':'0'})
            self.assertNotIn('GLIM_BLAS',m.runtime_environment(cfg,{'architecture':'nemochonk'}))
        self.assertEqual([args[args.index(key)+1] for key in ('--temp','--top-p','--top-k','--mmproj','--reasoning-effort')],
                         ['1','0.95','64',str(projector),'xhigh'])
        for level in companions['thinking_levels']:
            saved = m.handle('save',dict(id=model['id'],profile=dict(cfg,mtp=True,thinking=level)))
            self.assertEqual(m.profile(model),saved['profile'])
            args = saved['argv']
            self.assertEqual([args[args.index(key)+1] for key in ('--spec-type','--spec-draft-model','--spec-draft-n-max','--reasoning-effort')],
                             ['draft-dflash',str(draft),'15',level])
        for raw in ({'draft_max':16},{'thinking':'off'},{'draft':str(draft.with_name('dflash-wrong.gguf'))},
                    {'mmproj':str(self.mmproj)},{'host_experts':True},{'kv':'q8_0'},{'parallel':2}):
            with self.assertRaises(m.ManagerError): m.validate_profile(raw,model)
        draft.unlink()
        m.catalog(True)
        self.assertFalse(m.profile(model)['mtp'])
        self.assertFalse(m.projector_matches(self.model,projector))

    @patch.object(m,'dedicated_vram_bytes',return_value=32<<30)
    def test_glimmer_local_and_global_pools_and_preview(self, carve):
        model, draft, projector = self.glimmer_files()
        cfg, meta = m.profile(model), m.metadata(Path(model['path']))
        stale = dict(cfg,batch=512,ubatch=512)
        prefs = m.settings()
        prefs['profiles'][model['id']] = stale
        m.atomic_json(m.DATA/'settings.json',prefs)
        self.assertEqual((cfg['batch'],cfg['ubatch']),(2048,2048))
        self.assertEqual(m.profile(model),cfg)
        self.assertEqual(m.validate_profile(stale,model),cfg)
        self.assertEqual(m.argv(model,stale),m.argv(model,cfg))
        self.assertEqual(m.context_plan(model,stale),m.context_plan(model,cfg))
        for cells, slots, local in ((1024,1,1024),(131072,1,4096),(131072,3,8192)):
            profile = dict(cfg,context=cells,parallel=slots)
            self.assertEqual(m.glimmer_cache(meta,profile),(13*cells+39*local)*1024)
            self.assertEqual(m.glimmer_cache(meta,dict(profile,kv='q8_0')),(13*cells+39*local)*544)
        with patch.object(m,'tensor_bytes',return_value={'trunk':15686273440}):
            for enabled in (False,True):
                plan = m.handle('profile',{'id':model['id'],'preview':dict(cfg,mtp=enabled)})['companions']['fit']
                self.assertIn(cfg['context'],plan['contexts'])
                self.assertNotIn(1048576,plan['contexts'])
                if not enabled: base = plan['gpu_budget']
                else: self.assertGreater(plan['gpu_budget'],base+draft.stat().st_size)
        self.assertEqual(m.profile(model),cfg)

    def test_glimmer_download_manifest(self):
        with patch.object(m,'dedicated_vram_bytes',return_value=32<<30):
            cards = m.dl_catalog()['models']
        card = next(card for card in cards if card['name']=='Muse Glimmer 1.5 30B')
        self.assertTrue(card['fits'])
        with patch.object(m,'dl_launch') as worker, patch.object(m._dl(),'free_bytes',return_value=50<<30):
            m.dl_start({'model':card['id'],'include':['projection'],'source':'hfm','folder':str(self.root/'download')},present=set())
            files = m.read_json(worker.call_args.args[0]/'job.json',{})['files']
            self.assertEqual([entry['size'] for entry in files],[15686273440,1664293760])
            self.assertTrue(all(entry['urls'][0].startswith('https://hf-mirror.com/meta-models/') for entry in files))

    def test_nano_download_requires_a_pin_and_checks_the_gpu_setting(self):
        downloader = m._dl()
        raw = json.loads(downloader.CATALOG.read_text(encoding='utf-8'))
        model = next(item for item in raw['models'] if item['id']=='mistral-5-nano-preview-mxfp4-q8_0')
        pin = downloader.SPEC.fullmatch(model['files'][0]['hf'])[3]
        model['license'] = model['license'].replace('/'+pin+'/', '/REVISION/')
        for entry in model['files']: entry['hf'] = entry['hf'].replace('@'+pin+':','@REVISION:')
        data = {'model':model['id'],'source':'hfm','folder':str(self.root/'download')}
        with patch.object(downloader,'CATALOG') as catalog, patch.object(m,'dl_launch') as worker, \
                patch.object(downloader,'free_bytes',return_value=100<<30), patch.object(m,'dedicated_vram_bytes',return_value=32<<30) as carve:
            catalog.read_text.return_value = json.dumps(raw)
            self.assertNotIn(model['id'],[card['id'] for card in m.dl_catalog()['models']])
            with self.assertRaises(m.ManagerError) as caught: m.dl_start(data,present=set())
            self.assertEqual(caught.exception.code,'dl_model')
            worker.assert_not_called()
            catalog.read_text.return_value = json.dumps(raw).replace('REVISION','a'*40)
            def card(): return next(item for item in m.dl_catalog()['models'] if item['id']==model['id'])
            self.assertFalse(card()['fits'])
            carve.return_value = 64<<30
            self.assertTrue(card()['fits'])
            self.assertEqual((card()['commit'],card()['missing']),('a'*40,58558326176))
            m.dl_start(data,present=set())
            files = m.read_json(worker.call_args.args[0]/'job.json',{})['files']
            self.assertEqual([entry['name'] for entry in files],[entry['name'] for entry in model['files']])
            for entry in files:
                self.assertTrue(entry['urls'][0].startswith('https://hf-mirror.com/Rulith/'))
                self.assertTrue(entry['urls'][1].startswith('https://huggingface.co/Rulith/'))
                self.assertTrue(all('/resolve/'+'a'*40+'/' in url for url in entry['urls']))

    def qwen4_files(self):
        # (resolved: the catalogue lists long path names, and a temp folder can be given in its short 8.3 form)
        root = self.file.parent.resolve()
        folder = root / 'renamed'
        target = folder / 'Qwen3.8-Flash-Next-Q4_K_M.gguf'  # misleading filename and general.name
        gguf_q35(target, blocks=40, nextn=0, name='renamed', arch='qwen4exp')
        draft = folder / 'mtp-Qwen4-35B-A3B-Q4_K_M.gguf'
        gguf_q35(draft, trunk=False, arch='qwen4exp')
        proj = folder / 'mmproj-Qwen4-35B-A3B-BF16.gguf'
        tiny_header(proj, {'general.architecture':'clip', 'general.name':'Qwen4 35B A3B',
                           'clip.vision.embedding_length':1152, 'clip.vision.feed_forward_length':4304,
                           'clip.vision.spatial_merge_size':2, 'clip.vision.image_size':768, 'clip.vision.patch_size':16,
                           'clip.vision.projection_dim':2048, 'clip.projector_type':'qwen3vl_merger'},
                    ['vision.weight'])
        return target, draft, proj

    def test_qwen4_scan_cache_and_family_from_header(self):
        target, draft, proj = self.qwen4_files()
        first = target.parent / 'split-Q8_0-00001-of-00002.gguf'
        second = first.with_name(first.name.replace('00001','00002'))
        gguf_q35(first, arch='qwen4exp')
        tiny_header(second, {}, ['per_layer_token_embd.weight'])
        # A pre-upgrade snapshot with the same roots is refreshed once even without clicking Rescan.
        m.atomic_json(m.DATA/'catalog.json', {'roots':m.settings()['roots'], 'models':[]})
        found = {Path(x['path']).resolve():x for x in m.catalog()['models']}
        self.assertEqual(m.family_of(found[target.resolve()]), m.QWEN4_FAMILY)
        self.assertEqual(m.family_of(found[self.file.resolve()]), m.MODEL_FAMILY)
        md = m.metadata(target)
        self.assertIsNone(m.qwen4exp_family({**md, 'qwen4exp.embedding_length':1024}))
        self.assertIsNone(m.qwen4exp_family({**md, 'qwen4exp.nextn_predict_layers':40}))
        self.assertEqual((found[first]['family'], found[first]['shards'], found[first]['size']),
                         (m.QWEN4_FAMILY, 2, first.stat().st_size + second.stat().st_size))
        self.assertNotIn(second, found)
        self.assertEqual((found[draft]['role'], found[proj]['role']), ('draft','projection'))

    def test_qwen_windows_command_lines_match_v090(self):
        target, draft, projector = self.qwen4_files()
        models = {entry['family']:entry for entry in m.catalog(True)['models'] if entry['role']=='model'}
        network = dict(host='127.0.0.1',port=11111,api_key='')
        for family, path, head, vision, context, batch, slots, kv, alias in (
                (m.QWEN4_FAMILY,target,draft,projector,'262144','2048','1','q8_0','Qwen3.8-Flash-Next-Q4_K_M'),
                (m.MODEL_FAMILY,self.file,self.draft,self.mmproj,'32768','8192','8','f16','model-Q8_0')):
            model = models[family]
            profile = m.validate_profile({'host_experts':False},model)
            expected = [str(m.RUNTIME),'-m',str(path),'-ngl','999','-c',context,'-b',batch,'-ub',batch,'-t','16',
                        '--poll','0','--fit','off','-np',slots,'-fa','on','-ctk',kv,'-ctv',kv,'--jinja','--host',
                        '127.0.0.1','--port','11111','--alias',alias]
            if slots=='8': expected.append('-kvu')
            expected += ['--cache-prompt','--cache-ram','1024','--no-cache-idle-slots','--ctx-checkpoints','8',
                         '--checkpoint-min-step','4096','--reasoning','off','--mmproj',str(vision),'--image-min-tokens',
                         '1024','--load-mode','none','--lazy-mode','on-direct','-md',str(head),'-ngld','999',
                         '--spec-draft-n-max','3','--spec-draft-p-min','0','--spec-type','draft-mtp']
            actual = m.argv(model,profile,network)
            self.assertEqual(actual,expected)
            self.assertEqual(subprocess.list2cmdline(actual).encode('utf-16le'),subprocess.list2cmdline(expected).encode('utf-16le'))

    def test_qwen4_companions_default_local_first_and_family_isolation(self):
        target, draft, proj = self.qwen4_files()
        copies = self.file.parent / 'aaa'
        copies.mkdir()
        far_draft, far_proj = copies/draft.name, copies/proj.name
        far_draft.write_bytes(draft.read_bytes()); far_proj.write_bytes(proj.read_bytes())
        found = {Path(x['path']).resolve():x for x in m.catalog(True)['models']}
        new, old = found[target.resolve()], found[self.file.resolve()]
        for model, own_draft, own_proj, other_draft, other_proj in (
                (new,draft,proj,self.draft,self.mmproj), (old,self.draft,self.mmproj,draft,proj)):
            with self.subTest(family=m.family_of(model)):
                self.assertEqual(Path(m.family_draft(model)), own_draft)
                self.assertEqual(m.mmproj_path({}, model), own_proj)
                companions = m.handle('profile', {'id':model['id']})['companions']
                self.assertIn(str(own_draft), companions['draft_paths'])
                self.assertIn(str(own_proj), companions['projector_paths'])
                self.assertNotIn(str(other_draft), companions['draft_paths'])
                self.assertNotIn(str(other_proj), companions['projector_paths'])
                for bad, code in [({'mtp':True,'draft':str(other_draft)},'draft_mismatch'),
                                  ({'vision':True,'mmproj':str(other_proj)},'mmproj_mismatch')]:
                    with self.assertRaises(m.ManagerError) as err: m.validate_profile(bad, model)
                    self.assertEqual(err.exception.code, code)
        # Before this release a qwen4exp profile could save the other family's files.
        s = m.settings()
        s['profiles'][new['id']] = {'mtp':True,'draft':str(self.draft),'vision':True,'mmproj':str(self.mmproj),'thinking':'medium'}
        m.atomic_json(m.DATA/'settings.json',s)
        cfg = m.validate_profile({}, new)
        # the saved switch stays on and moves to this family's draft file
        self.assertEqual((cfg['mtp'], cfg['draft'], cfg['vision'], m.mmproj_path(cfg,new)), (True,str(draft),True,proj))
        self.assertEqual(cfg['thinking'],'high')
        s['profiles'][new['id']]['vision'] = False
        m.atomic_json(m.DATA/'settings.json',s)
        self.assertFalse(m.profile(new)['vision'])
        # A renamed clip file retains its true dimensions and type in the header.
        for mismatch in ({'clip.vision.projection_dim':2560}, {'clip.projector_type':'other'}):
            wrong = target.parent/'mmproj-Qwen4-35B-A3B-F16.gguf'
            tiny_header(wrong, {**m.metadata(proj), **mismatch})
            self.assertFalse(m.projector_matches(new, wrong))
        draft.unlink(); proj.unlink(); m.catalog(True)
        self.assertEqual((m.family_draft(new),m.mmproj_path({}, new)), (str(far_draft),far_proj))

    def test_qwen4_profile_limits_argv_and_embedded_head(self):
        target, draft, proj = self.qwen4_files()
        gguf_q35(target, arch='qwen4exp')  # the 41-block Unsloth layout
        x = next(x for x in m.catalog(True)['models'] if Path(x['path']).resolve()==target.resolve())
        response = m.handle('profile',{'id':x['id']})
        c, cfg = response['companions'], response['profile']
        self.assertEqual((c['mtp_builtin'], c['mtp_file'], c['embedded_draft_pending']), (False,True,True))
        self.assertGreater(response['gpu_budget'], m.HOST_EXPERT_MARGIN)
        # MTP is on with the draft file beside the model: one drafted token a step, a micro-batch of 2048
        self.assertEqual((cfg['context'],cfg['parallel'],cfg['kv_pool'],cfg['kv'],cfg['qsa'],cfg['host_experts'],
                          cfg['vision'],cfg['mtp'],cfg['draft'],cfg['draft_max'],cfg['batch'],cfg['ubatch']),
                         (262144,1,0,'q8_0',True,False,True,True,str(draft),1,2048,2048))
        cfg = m.validate_profile({},x)
        args = m.argv(x, cfg)
        self.assertEqual(args[args.index('--mmproj')+1],str(proj))
        self.assertEqual([args[args.index(key)+1] for key in ('-md','--spec-type','--spec-draft-n-max','-b','-ub')],
                         [str(draft),'draft-mtp','3','2048','2048'])
        # the server starts with room for three and is capped at the profile's one
        self.assertEqual(m.runtime_environment(cfg)['STRIX_SPEC_DRAFT_CAP'],'1')
        self.assertNotIn('-ot',args)
        args = m.argv(x, m.validate_profile({'mtp':False},x))
        for key in ('-md','--spec-type','-ot'): self.assertNotIn(key,args)
        cfg = m.validate_profile({'mtp':True,'context':1048576},x)
        args = m.argv(x,cfg)
        self.assertEqual([args[args.index(key)+1] for key in ('-md','--spec-type','--spec-draft-n-max','-c')],
                         [str(draft),'draft-mtp','3','1048576'])
        for level in ('off','low','high','xhigh'):
            args = m.argv(x,m.validate_profile({'thinking':level},x))
            if level=='off': self.assertEqual(args[args.index('--reasoning')+1],'off')
            else: self.assertEqual(args[args.index('--reasoning-effort')+1],level)
        for invalid in ({'thinking':'medium'},{'context':1048577},{'context':511}):
            with self.assertRaises(m.ManagerError): m.validate_profile(invalid,x)
        draft.unlink(); proj.unlink(); m.catalog(True)
        cfg = m.profile(x)
        self.assertEqual((cfg['mtp'],cfg['draft'],cfg['vision']), (False,'',False))
        with self.assertRaisesRegex(m.ManagerError,'draft'): m.validate_profile({'mtp':True},x)

    def test_qwen4_budget_from_tensor_directory_and_cache_dimensions(self):
        target, draft, proj = self.qwen4_files()
        gguf_q35(target, arch='qwen4exp')
        x = next(x for x in m.catalog(True)['models'] if Path(x['path']).resolve()==target.resolve())
        tb = m.tensor_bytes([target])
        cfg = dict(m.profile(x),vision=False,mtp=False,batch=8192,ubatch=8192,context=8192)
        cells, ub = 8192, 8192
        # 40 trunk tensors + output, 32 bytes each. The appended head and both embeddings are absent from GPU weights.
        weights = 41 * 32 * 1.01
        cache = 10 * (cells * (1088+256) + (cells+4)*256)
        state = (30 * (4096*128 + 3*8192) + 3*3*4*2048) * 4
        records = 30 * 2 * 8 * (4096+2048+32) * 4
        stream = 4*4*2048
        rows = 4*51200 + stream
        scratch = max(ub*rows, ub*stream + 4*4*512*(cells//4)) + ub*stream
        base = m.gpu_need_raw(x,cfg,tb)
        measured = cells*m.QWEN4_CELL_BYTES + m.QWEN4_FIXED_BYTES  # the terms the loads of 2026-12-04 showed
        self.assertAlmostEqual(base, weights + cache + state + records + scratch + measured, delta=0.001)
        self.assertEqual(m.gpu_need_raw(x,dict(cfg,parallel=2),tb)-base, state+records)
        self.assertEqual(m.gpu_need_raw(x,dict(cfg,ngram_spec=True),tb)-base, 8*state + records//8)
        self.assertEqual(m.gpu_need_raw(x,dict(cfg,kv='f16'),tb)-base, cells*10*(2048-1088))
        self.assertEqual(m.gpu_need_raw(x,dict(cfg,context=cells-1),tb),base)  # pool padding
        self.assertEqual(m.gpu_need_raw(x,dict(cfg,qsa=False),tb)-base,
                         max(ub*rows,ub*stream+2*cells*ub)+ub*stream-scratch - 10*(cells+4)*256 - measured)
        draft_cache = cells*(2048+256)+(cells+4)*256
        draft_extra = 3*32*1.01 + draft_cache + cells*m.QWEN4_DRAFT_CELL_BYTES + (2048+3)*(8+2)*4 + 2048*rows + 3*state
        self.assertAlmostEqual(m.gpu_need_raw(x,dict(cfg,mtp=True),tb)-base, draft_extra, delta=0.001)
        vision = 32*1.01 + 4*4096*(4*1152+2*4304)
        self.assertAlmostEqual(m.gpu_need_raw(x,dict(cfg,vision=True),tb)-base, vision, delta=0.001)
        self.assertEqual(m.gpu_need_bytes(x,cfg,tb),base+m.HOST_EXPERT_MARGIN)
        self.assertNotEqual(m.mem_key(x,cfg),m.mem_key(x,dict(cfg,ngram_spec=True)))
        with_vision = dict(cfg,vision=True)
        self.assertNotEqual(m.mem_key(x,with_vision),m.mem_key(x,dict(with_vision,image_min_tokens=2048)))
        self.assertNotEqual(m.mem_key(x,dict(cfg,mtp=True)),m.mem_key(x,dict(cfg,mtp=True,draft_max=6)))

    def test_qwen4_download_plan_reaches_the_worker_manifest(self):
        model_id = 'qwen4-35b-a3b-q4_k_m'
        card = next(card for card in m.dl_catalog()['models'] if card['id']==model_id)
        self.assertIsNone(card['fits'])  # disk bytes alone cannot answer for this lazy table
        self.assertEqual(card['missing'],34581903456)
        self.assertTrue(card['catalog_variants_only'])
        with patch.object(m,'dl_launch') as worker, patch.object(m._dl(),'free_bytes',return_value=100<<30):
            plan = {'model':model_id,'folder':str(self.root/'download'),'source':'hfm'}
            m.dl_start(plan, present=set())
            files = m.read_json(worker.call_args.args[0]/'job.json',{})['files']
            expected = next(x for x in m._dl().load_catalog()['models'] if x['id']==model_id)
            self.assertEqual([(f['name'], f['size'], f['sha256']) for f in files],
                             [(f['name'], f['size'], f['sha256']) for f in expected['files']])
            self.assertTrue(all(f['urls'][0].startswith('https://hf-mirror.com/') for f in files))
        with patch.object(m,'dl_fallback',return_value=([{'repo':'Qwen4-35B-A3B-GGUF'}],'hf')):
            self.assertTrue(m.dl_search({'query':'Qwen4'})['results'][0]['family'])

    def test_flash_next_estimate_from_recorded_installed_tensor_spans(self):
        # Captured from the six EXL3 4.05-bpw shards before #36. Runs on machines without the model.
        tb = {'gpu':64566981120,'per_layer_token_embd.weight':39040187392,
              'per_layer_token_embd.bias':5120,'token_embd.weight':675430400}
        meta = {'general.architecture':'qwen4exp', 'qwen4exp.block_count':48, 'qwen4exp.embedding_length':2560,
                'qwen4exp.attention.head_count':24, 'qwen4exp.full_attention_interval':4, 'qwen4exp.attention.head_count_kv':2,
                'qwen4exp.attention.key_length':256,'qwen4exp.attention.value_length':256,'qwen4exp.attention.indexer.key_length':128}
        cfg = dict(m.DEFAULTS,context=8192,parallel=1,mtp=False,vision=False,qsa=True,kv='q8_0')
        with patch.object(m,'metadata',return_value=meta):
            self.assertEqual(m.gpu_need_raw(self.model,cfg,tb),70482245292.2368)
            self.assertEqual(m.gpu_need_bytes(self.model,cfg,tb),73166599852.2368)

    @unittest.skipUnless(Path('D:/models/rulith/EXL3-4.05bpw').is_dir(), 'installed Flash-Next GGUFs')
    def test_installed_flash_next_default_and_8k_budgets_are_byte_exact(self):
        root = 'D:/models/rulith/EXL3-4.05bpw'
        with patch.object(m,'settings',return_value={'roots':[root],'profiles':{}}):
            x = next(x for x in m.catalog()['models'] if x['role']=='model')
            tb = m.tensor_bytes(m.model_shards(x))
            cfg = m.profile(x)
            self.assertEqual((m.gpu_need_raw(x,cfg,tb),m.gpu_need_bytes(x,cfg,tb)),(87409737404.2368,90094091964.2368))
            cfg.update(context=8192,parallel=1,kv='q8_0',mtp=False,vision=False)
            self.assertEqual((m.gpu_need_raw(x,cfg,tb),m.gpu_need_bytes(x,cfg,tb)),(70482245292.2368,73166599852.2368))
            cfg.update(mtp=True,vision=True)
            self.assertEqual((m.gpu_need_raw(x,cfg,tb),m.gpu_need_bytes(x,cfg,tb)),(75486379708.2368,78170734268.2368))

    def test_waiting_ready_worker_retries_a_stalled_direct_load_once(self):
        model=first_model()
        log=self.root/'stalled.log'
        log.write_bytes(b'load_all_data: loading weights: 1.0 of 50.1 GiB\n...')
        old=m.time.time()-m.LOAD_STALL_S-5
        os.utime(log,(old,old))
        launches=[]
        def launch(target,cfg,ctx):
            launches.append(m.loader_of(target))
            current.return_value=('inference',dict(owner=ctx['owner'],launch_id=ctx['launch_id'],
                identity=dict(pid=100+len(launches),birth=1,exe='fixture.exe'),model_id=target['id'],
                model_path=target['path'],profile=cfg,log=str(log),loader=launches[-1]))
            return {}
        def stop(mode,record):
            self.assertEqual((mode,record['identity']['pid']),('inference',101))
            current.return_value=(None,None)
        with patch.object(Engines,'current',return_value=(None,None)) as current, patch.object(m,'launch',side_effect=launch), \
             patch.object(Engines,'stop',side_effect=stop) as stopped, patch.object(Engines,'request',side_effect=[
                 {'status':'loading'},{'status':'ok'},{'data':[{'id':model['id']}]}]):
            m.host_request('start',dict(id=model['id']),self.context)
            tid=self.journal()['transition_id']
            result=m.host_request('host_finish_start',{},self.context)
            self.assertEqual((result['state'],result['target'],result['transition_id']),('inference_ready',None,tid))
            self.assertEqual(launches,['direct','mmap'])
            stopped.assert_called_once()
            self.assertEqual(self.journal()['dest_identity']['pid'],102)

    def test_stalled_load_cannot_stop_a_replacement_process(self):
        model=first_model()
        def launch(target,cfg,ctx):
            current.return_value=('inference',dict(owner=ctx['owner'],launch_id=ctx['launch_id'],
                identity=dict(pid=101,birth=1,exe='fixture.exe'),model_id=target['id'],
                model_path=target['path'],profile=cfg,loader='direct'))
            return {}
        def stalled(record):
            current.return_value=('inference',{**record,'identity':{**record['identity'],'birth':2}})
            return True
        with patch.object(Engines,'current',return_value=(None,None)) as current, patch.object(m,'launch',side_effect=launch), \
             patch.object(Engines,'stop') as stopped, patch.object(Engines,'request',return_value={'status':'loading'}), \
             patch.object(m,'load_stalled',side_effect=stalled):
            m.host_request('start',dict(id=model['id']),self.context)
            result=m.host_request('host_finish_start',{},self.context)
            self.assertEqual((result['state'],result['error']['code']),('blocked','owner_busy'))
            stopped.assert_not_called()
            self.assertEqual(m.loader_of(model),'direct')

    def test_stalled_direct_load_switches_the_model_to_mmap(self):
        # issue #29: a direct-read load whose log stops growing after "loading weights" is judged stalled; the model
        # then loads through mmap on this PC, and older runtimes (no such line) are never judged
        cfg=m.validate_profile({'mtp':False},self.model)
        args=m.argv(self.model,cfg)
        self.assertEqual(args[args.index('--load-mode')+1],'none');self.assertEqual(args[args.index('--lazy-mode')+1],'on-direct')
        self.assertEqual(m.loader_of(self.model),'direct')
        log=self.root/'run.log'
        log.write_bytes(b'load_model: loading model\nload_all_data: loading weights: 0.0 of 100.4 GiB\n')
        old=m.time.time()-m.LOAD_STALL_S-5
        os.utime(log,(old,old))
        self.assertTrue(m.load_stalled({'log':str(log)}))
        with log.open('ab') as stream: stream.write(b'load complete\n')
        os.utime(log,(old,old))
        self.assertFalse(m.load_stalled({'log':str(log)}))
        os.utime(log,None)
        self.assertFalse(m.load_stalled({'log':str(log)}))
        quiet=self.root/'old.log';quiet.write_bytes(b'load_model: loading model\n');os.utime(quiet,(old,old))
        self.assertFalse(m.load_stalled({'log':str(quiet)}))
        self.assertFalse(m.load_stalled({'log':str(self.root/'missing.log')}))
        m.remember_loader(self.model,'mmap')
        self.assertEqual(m.loader_of(self.model),'mmap')
        args=m.argv(self.model,cfg)
        self.assertEqual(args[args.index('--load-mode')+1],'mmap');self.assertEqual(args[args.index('--lazy-mode')+1],'on')

if __name__=='__main__':unittest.main()
