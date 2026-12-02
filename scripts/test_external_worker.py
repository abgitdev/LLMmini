#!/usr/bin/env python3
"""Run shipped worker functions against a fake model; no MLX/model allocation."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import textwrap
import threading
import time
import types
import unittest
from unittest.mock import patch

SOURCE=Path(os.environ.get('LLMINI_TEST_WORKER_SOURCE', Path(__file__).resolve().parents[1]/'LLMini/Services/ExternalMLXEngine.swift'))
CODE=textwrap.dedent(SOURCE.read_text().split('static let workerProgram = #"""\n',1)[1].split('        """#',1)[0])
TREE=ast.parse(CODE)
FUNCTIONS=ast.Module(body=[node for node in TREE.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))],type_ignores=[])
TOOLS=[{'type':'function','function':{'name':'read_file','description':'Read the selected file','parameters':{'type':'object','properties':{'path':{'type':'string'}}}}}]

class Tokenizer:
    eos_token_id=256
    eos_token_ids={256}
    def __init__(self): self.renders=0
    def apply_chat_template(self,messages,**kwargs):
        self.renders+=1
        return list(json.dumps([messages,kwargs],sort_keys=True).encode())
    def decode(self, tokens, **kwargs): return bytes(tokens).decode(errors='replace')
    def encode(self, text, **kwargs): return list(text.encode())
    def get_vocab(self): return {}

class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.events=[]; self.predictions=[]; self.generations=[]; self.clears=[]; self.resets=[]
        self.stop=threading.Event(); self.choice='read_file'; self.calls=[{'name':'read_file','arguments':{'path':'note.txt'}}]
        self.codec='fake'; self.raw='fake text'; self.finish='stop'
        self.ns={'json':json,'hashlib':hashlib,'time':time,'stop_requested':self.stop,
                 'preserve_checkpoint_requested':threading.Event(),'CHECKPOINT_BYTES':3*1024**3}
        exec(compile(FUNCTIONS,str(SOURCE),'exec'),self.ns)
        self.adapter=types.SimpleNamespace(reset_session=lambda:self.resets.append('reset'),unload=lambda:self.resets.append('unload'))
        self.state={'model':(lambda inputs,cache=None:None),'tokenizer':Tokenizer(),
                    'adapter':self.adapter,'path':'same-package','prompt_cache':None}
        self.ns.update(state=self.state,verified_adapter=lambda:None,
            reply=lambda **event:self.events.append(event),codec_id=lambda state:'qwen3_coder',
            codec_interrupted_prefix=lambda *args:None,
            codec_prompt=lambda wire,state:(wire['messages'],dict(wire['template'],tools=wire['tools'])),
            codec_response=lambda *args:{'functions':copy.deepcopy(self.calls),'visible':self.raw,'version':3,'codec':self.codec})
        import test_external_agent_codecs as codecs
        self.ns['codec_harmony_history'] = codecs.NS['codec_harmony_history']
        self.mx=types.ModuleType('mlx.core'); self.mx.synchronize=lambda:None
        self.mx.array=lambda values:{None:values}; self.mx.eval=lambda *args:None
        self.mx.clear_cache=lambda:self.clears.append('clear'); self.mx.random=types.SimpleNamespace(seed=lambda seed:None)
        mlx=types.ModuleType('mlx'); mlx.core=self.mx
        lm=types.ModuleType('mlx_lm'); lm.stream_generate=self.generate
        tokenizer_utils=types.ModuleType('mlx_lm.tokenizer_utils'); tokenizer_utils.TokenizerWrapper=Tokenizer
        caches=types.ModuleType('mlx_lm.models.cache'); caches.make_prompt_cache=lambda *args,**kw:[types.SimpleNamespace(state=[],nbytes=0)]
        caches.can_trim_prompt_cache=lambda cache:False; caches.trim_prompt_cache=lambda *args:None
        sampling=types.ModuleType('mlx_lm.sample_utils'); sampling.make_sampler=lambda **kw:None
        sampling.make_logits_processors=lambda **kw:[]
        self.modules=patch.dict(sys.modules,{'mlx':mlx,'mlx.core':self.mx,'mlx_lm':lm,
            'mlx_lm.models':types.ModuleType('mlx_lm.models'),'mlx_lm.models.cache':caches,'mlx_lm.sample_utils':sampling,'mlx_lm.tokenizer_utils':tokenizer_utils})
        self.modules.start()
    def tearDown(self): self.modules.stop()
    def request(self):
        return {'id':'one','max_tokens':32,'context_limit':32768,'prompt':{'version':3,'dialect':'tokenizer-codec-v1',
            'messages':[{'role':'user','content':'Read note.txt'}],'tools':copy.deepcopy(TOOLS),'template':{}}}
    def predict(self,messages,tools,**kwargs):
        self.predictions.append((copy.deepcopy(messages),copy.deepcopy(tools),self.state['prompt_cache']))
        return {'choice':self.choice,'probabilities':{self.choice:1.0},'input_tokens':42}
    def generate(self,model,tokenizer,**kwargs):
        self.generations.append((model,kwargs))
        yield types.SimpleNamespace(token=42,text=self.raw,generation_tokens=1,generation_tps=1,finish_reason=self.finish)

    def test_harmony_handoff_retains_eos_piece_closes_generator_and_reports_successful_stop(self):
        self.ns['codec_id'] = lambda state: 'harmony-v1'
        import test_external_agent_codecs as codecs
        self.ns['codec_harmony_terminal'] = codecs.NS['codec_harmony_terminal']
        self.ns['codec_harmony_generation_tokenizer'] = codecs.NS['codec_harmony_generation_tokenizer']
        self.state['tokenizer'].encode = lambda text, **kw: [257] if text == '<|call|>' else [258] if text == '<|return|>' else list(text.encode())
        original = self.state['tokenizer'].decode
        self.state['tokenizer'].decode = lambda ids, **kw: '<|call|>' if ids == [257] else original(ids, **kw)
        sampled, closed = [], []
        def generate(*args, **kwargs):
            try:
                for index, (token, text) in enumerate([(65, '<|channel|>commentary to=functions.read_file<|message|>{"path":"note.txt"}'), (257, ''), (66, 'invented result')]):
                    sampled.append(token)
                    yield types.SimpleNamespace(token=token, text=text, generation_tokens=index + 1, generation_tps=10, finish_reason=None)
            finally: closed.append(True)
        sys.modules['mlx_lm'].stream_generate = generate
        observed = []
        self.ns['codec_response'] = lambda raw, wire, state, finish: observed.append((raw, finish)) or {'version': 3, 'codec': 'harmony-v1', 'functions': self.calls, 'visible': ''}
        result = self.ns['op_generate'](self.request())
        self.assertEqual(sampled, [65, 257]); self.assertEqual(closed, [True])
        self.assertFalse(result['stopped']); self.assertEqual(result['finish_reason'], 'stop')
        self.assertTrue(observed[0][0].endswith('<|call|>')); self.assertEqual(observed[0][1], 'stop')
        self.assertEqual(''.join(e['text'] for e in self.events if e.get('event') == 'token'), observed[0][0])
        self.assertNotIn('invented result', observed[0][0])
        token_events = [event for event in self.events if event.get('event') == 'token']
        self.assertEqual(token_events[0]['output_protocol'], 'harmony-v1')
        self.assertIsNone(token_events[1]['output_protocol'])

    def test_harmony_ordinary_chat_prompt_and_context_render_drop_previous_final_analysis(self):
        self.ns['codec_id'] = lambda state: 'harmony-v1'
        self.ns['diagnostic_cancel_requested'] = threading.Event()
        self.ns['inbox'] = types.SimpleNamespace(empty=lambda: True)
        rendered = []
        def render(messages, **kwargs):
            rendered.append(copy.deepcopy(messages))
            text = json.dumps(messages, sort_keys=True)
            return list(text.encode()) if kwargs.get('tokenize') else text
        self.state['tokenizer'].apply_chat_template = render
        self.state['adapter'] = None
        request = {'messages': [{'role': 'user', 'content': 'Previous question'},
            {'role': 'assistant', 'content': '<think>Private completed reasoning</think>Previous answer'},
            {'role': 'user', 'content': 'Next question'}], 'template': {}}
        prompt = self.ns['prepare_prompt'](request)
        self.assertIsNotNone(self.ns['context_token_breakdown'](request, prompt))
        self.assertGreaterEqual(len(rendered), 2)
        for messages in rendered:
            assistant = messages[1]
            self.assertEqual(assistant['content'], 'Previous answer')
            self.assertEqual(assistant['reasoning_content'], '')
            self.assertNotIn('thinking', assistant)
        self.assertIn('Private completed reasoning', request['messages'][1]['content'])

    def test_harmony_literal_control_tokens_survive_until_the_real_outside_string_handoff(self):
        import test_external_agent_codecs as codecs
        self.ns['codec_id'] = lambda state: 'harmony-v1'
        self.ns['codec_harmony_terminal'] = codecs.NS['codec_harmony_terminal']
        self.ns['codec_harmony_generation_tokenizer'] = codecs.NS['codec_harmony_generation_tokenizer']
        self.state['tokenizer'].encode = lambda text, **kw: [257] if text == '<|call|>' else [258] if text == '<|return|>' else list(text.encode())
        self.state['tokenizer'].eos_token_ids = {256, 257, 258}
        original = self.state['tokenizer'].decode
        self.state['tokenizer'].decode = lambda ids, **kw: '<|call|>' if ids == [257] else '<|return|>' if ids == [258] else original(ids, **kw)
        sampled, closed = [], []
        chunks = [(65, '<|channel|>commentary to=functions.read_file<|message|>{"path":"'),
                  (257, '<|call|>'), (258, '<|return|>'), (66, '"}'), (257, ''), (67, 'invented result')]
        def generate(model, tokenizer, **kwargs):
            self.assertEqual(tokenizer.eos_token_ids, {256})
            self.assertEqual(self.state['tokenizer'].eos_token_ids, {256, 257, 258})
            try:
                for index, (token, text) in enumerate(chunks):
                    sampled.append(token)
                    yield types.SimpleNamespace(token=token, text=text, generation_tokens=index + 1, generation_tps=10, finish_reason=None)
            finally: closed.append(True)
        sys.modules['mlx_lm'].stream_generate = generate
        raw = []
        self.ns['codec_response'] = lambda text, *args: raw.append(text) or {'version': 3, 'codec': 'harmony-v1', 'functions': self.calls, 'visible': ''}
        result = self.ns['op_generate'](self.request())
        self.assertEqual(sampled, [65, 257, 258, 66, 257]); self.assertEqual(closed, [True])
        self.assertEqual(result['finish_reason'], 'stop'); self.assertFalse(result['stopped'])
        self.assertIn('"path":"<|call|><|return|>"}', raw[0])
        self.assertEqual([e['counts_as_token'] for e in self.events if e.get('event') == 'token'], [True, True, True, True, False])

    def test_harmony_unreadable_fallback_never_returns_raw_control_or_tool_payload(self):
        import test_external_agent_codecs as codecs
        self.ns['codec_id'] = lambda state: 'harmony-v1'
        self.ns['codec_harmony_terminal'] = codecs.NS['codec_harmony_terminal']
        self.ns['codec_harmony_generation_tokenizer'] = codecs.NS['codec_harmony_generation_tokenizer']
        self.state['tokenizer'].encode = lambda text, **kw: [257] if text == '<|call|>' else [258] if text == '<|return|>' else list(text.encode())
        self.ns['codec_safe_visible'] = lambda raw, state: codecs.NS['codec_harmony'](raw, strict=False)[0]
        def unreadable(*args): raise ValueError('incomplete_generation')
        self.ns['codec_response'] = unreadable
        self.raw = '<|channel|>analysis<|message|>Private plan.<|end|><|start|>assistant to=functions.read_file<|channel|>commentary<|message|>{"path":"unfinished'
        result = self.ns['op_generate'](self.request())
        self.assertEqual(result['codec_response']['functions'], [])
        self.assertEqual(result['codec_response']['visible'], '<think>Private plan.</think>')
        self.assertNotIn('<|', result['codec_response']['visible'])

    def test_exact_cycle_thresholds_negatives_and_producer_join(self):
        for period in (1, 5, 200, 512):
            detector = self.ns['new_cycle_detector']()
            threshold = max(3072, 16 * period)
            receipt = None
            for index in range(threshold + 128):
                receipt = self.ns['consume_cycle'](detector, index % period, index + 1)
                if receipt: break
            self.assertIsNotNone(receipt)
            self.assertEqual(receipt['period'], period)
            self.assertEqual(receipt['cut_byte'], period)
            self.assertLess(index + 1, threshold + 128)
        for values in (range(30000), (i % 513 for i in range(30000)), (i if i % 200 == 199 else i % 200 for i in range(30000))):
            detector = self.ns['new_cycle_detector']()
            self.assertTrue(all(self.ns['consume_cycle'](detector, value, index + 1) is None for index, value in enumerate(values)))
        for opening, expected in (('normal ', 'answer'), ('<think>reasoning ', 'reasoning'),
                ('<tool_call><function=write_file><parameter=content>', 'tool_arguments'),
                ('<llmmini_tool_calls>[{"name":"write_file","arguments":{"content":"', 'tool_arguments')):
            sampled, closed = [], []
            prefix = opening
            def generate(*args, **kwargs):
                try:
                    for index in range(10000):
                        sampled.append(index)
                        yield types.SimpleNamespace(token=index % 5 + 48, text=(prefix if index == 0 else '') + 'abcde'[index % 5],
                            generation_tokens=index + 1, generation_tps=10, finish_reason=None)
                finally: closed.append(True)
            sys.modules['mlx_lm'].stream_generate = generate
            self.stop.clear(); self.ns['preserve_checkpoint_requested'].clear()
            request = self.request(); request.update(detect_repetition=True, max_tokens=20000)
            result = self.ns['op_generate'](request)
            self.assertTrue(result['stopped'])
            # A loop of at most eight tokens is cut once 256 repeated tokens are seen.
            self.assertEqual(len(sampled), 256)
            self.assertEqual(closed, [True])
            self.assertTrue(self.ns['preserve_checkpoint_requested'].is_set())
            self.assertEqual(result['repetition']['period'], 5)
            self.assertEqual(result['repetition']['zone'], expected)
            self.assertEqual(result['repetition']['cut_byte'], len((prefix + 'abcde').encode()))
            self.assertIsNone(result.get('codec_response'))

    def test_raw_text_count_has_no_template_or_cache_side_effects(self):
        sentinel = self.state['prompt_cache']
        tokenizer = self.state['tokenizer']
        reply = self.ns['op_count_text']({'text': 'retained answer'})
        self.assertEqual(reply, {'ok': True, 'raw_token_count': len(b'retained answer')})
        self.assertIs(self.state['prompt_cache'], sentinel)
        self.assertEqual(tokenizer.renders, 0)
        with self.assertRaisesRegex(ValueError, 'invalid_diagnostic_text'):
            self.ns['op_count_text']({'text': 'x' * (65536 + 65)})

    def test_metrics_use_raw_token_boundaries_and_exclude_final_eos(self):
        raw_pieces={65:'<think>',66:'reason',67:'</think>',68:'answer'}
        class DelayedTokenizer(Tokenizer):
            def decode(self,tokens,**kwargs):
                if len(tokens)==1 and tokens[0] in raw_pieces: return raw_pieces[tokens[0]]
                return super().decode(tokens,**kwargs)
        self.state['tokenizer']=DelayedTokenizer()
        def streamed(*args,**kwargs):
            for index,token in enumerate([65,66,67,68,256],1):
                # Display text intentionally has no boundaries until the final flush.
                yield types.SimpleNamespace(token=token,text='buffered final' if token==256 else '',
                    generation_tokens=index,generation_tps=10,finish_reason='stop' if token==256 else None)
        sys.modules['mlx_lm'].stream_generate=streamed
        request=self.request(); request['generation_metrics']=True
        result=self.ns['op_generate'](request)
        tokens=[event for event in self.events if event.get('event')=='token']
        prepared=[event for event in self.events if event.get('event')=='prepared_metrics']
        self.assertEqual(len(prepared),1)
        self.assertEqual(prepared[0]['prompt_tokens'],result['prompt_tokens'])
        self.assertEqual(prepared[0]['reused_tokens'],result['reused_tokens'])
        self.assertEqual(result['tokens'],4)
        self.assertEqual([event['decoded_token'] for event in tokens],list(raw_pieces.values())+[None])
        self.assertEqual([event['counts_as_token'] for event in tokens],[True]*4+[False])
        self.assertAlmostEqual(sum(event['token_seconds'] for event in tokens),result['generate_seconds'])
        self.assertEqual(tokens[-1]['text'],'buffered final')
    def test_final_flush_repeating_previous_index_does_not_add_a_token(self):
        def streamed(*args,**kwargs):
            yield types.SimpleNamespace(token=65,text='a',generation_tokens=1,generation_tps=10,finish_reason=None)
            yield types.SimpleNamespace(token=65,text='tail',generation_tokens=1,generation_tps=5,finish_reason='length')
        sys.modules['mlx_lm'].stream_generate=streamed
        result=self.ns['op_generate'](self.request())
        tokens=[event for event in self.events if event.get('event')=='token']
        self.assertEqual(result['tokens'],1)
        self.assertEqual([event['counts_as_token'] for event in tokens],[True,False])
        self.assertAlmostEqual(result['generate_seconds'],0.2)

    def test_stopped_prefill_reports_elapsed_work_before_first_token(self):
        def interrupted(*args,**kwargs):
            raise InterruptedError('generation_stopped')
            yield
        self.ns['time']=types.SimpleNamespace(time=iter([10.0, 20.0, 25.0, 26.0]).__next__)
        sys.modules['mlx_lm'].stream_generate=interrupted
        request=self.request(); request['prompt']['tools']=[]; request['generation_metrics']=True
        result=self.ns['op_generate'](request)
        self.assertTrue(result['stopped'])
        self.assertEqual(result['tokens'],0)
        self.assertEqual(result['generate_seconds'],0)
        self.assertGreater(result['prompt_seconds'],0)

    def test_selected_64k_window_reaches_generation_without_a_32k_clamp(self):
        request=self.request(); request['context_limit']=65536
        request['prompt']['messages'][0]['content']='x'*40000
        self.assertGreater(self.ns['op_count'](request)['prompt_tokens'],32768)
        result=self.ns['op_generate'](request)
        self.assertEqual(len(self.generations),1)
        request['context_limit']=32768
        refused=self.ns['op_generate'](request)
        self.assertEqual(refused['error'],'context_limit')
        self.assertEqual(len(self.generations),1)
    def test_exact_prompt_memo_avoids_render_and_invalidates_history_template_catalog(self):
        request=self.request(); first=self.ns['prepare_prompt'](request)
        first[0]=0
        self.assertNotEqual(first,self.ns['prepare_prompt'](request))
        self.assertEqual(self.state['tokenizer'].renders,1)
        request['prompt']['messages'][0]['content']='Changed observation'
        self.ns['prepare_prompt'](request)
        request['prompt']['template']['enable_thinking']=True
        self.ns['prepare_prompt'](request)
        request['prompt']['tools'][0]['function']['description']='Changed schema'
        self.ns['prepare_prompt'](request)
        self.assertEqual(self.state['tokenizer'].renders,4)
        self.ns['prepare_prompt'](request,generation=False)
        self.assertEqual(self.state['tokenizer'].renders,5)
        self.assertEqual(len(self.state['rendered_prompts']),4)
    def test_count_memo_is_exact_and_reset_drops_it(self):
        request=self.request()
        first=self.ns['op_count'](request);self.assertEqual(first, self.ns['op_count'](request))
        self.assertEqual(self.state['tokenizer'].renders, 1, 'The user template is memoized exactly once')
        self.assertEqual(self.predictions,[])
        self.assertEqual(self.generations,[])
        self.ns['op_generate'](request)
        self.assertEqual(len(self.predictions), 0)
        self.assertEqual(len(self.generations), 1)
        request['prompt']['messages'][0]['content']='New observation'
        self.ns['op_count'](request);self.ns['op_count'](request)
        self.assertEqual(self.state['tokenizer'].renders, 3, 'Generation also renders its stable prefix once')
        self.assertEqual(len(self.predictions), 0, 'Counting never invokes inference')
        self.ns['op_generate'](request)
        self.assertEqual(len(self.predictions), 0)
        self.assertEqual(len(self.generations), 2)
        self.ns['op_reset_session']({})
        self.assertNotIn('rendered_prompts',self.state)
        self.ns['op_count'](request)
        self.assertEqual(self.state['tokenizer'].renders, 5, 'Reset requires fresh exact renders')
        self.assertEqual(len(self.predictions), 0)
        self.assertEqual(self.resets, ['reset'])
    def test_cache_break_reports_first_differing_token_and_is_scoped_to_one_run(self):
        request=self.request();request.update(generation_metrics=True,metrics_run_id='first-run')
        self.ns['op_generate'](request)
        before=list(self.state['inspection_prompt'][1])
        first=[event for event in self.events if event.get('event')=='prepared_metrics'][-1]
        self.assertIsNone(first['cache_break_at_token'])
        request['prompt']['messages'][0]['content']='Different observation'
        self.ns['op_generate'](request)
        after=self.state['inspection_prompt'][1]
        expected=next(index for index,(left,right) in enumerate(zip(before,after)) if left!=right)
        changed=[event for event in self.events if event.get('event')=='prepared_metrics'][-1]
        self.assertEqual(changed['cache_break_at_token'],expected)
        request['metrics_run_id']='another-run'
        request['prompt']['messages'][0]['content']='New task'
        self.ns['op_generate'](request)
        next_run=[event for event in self.events if event.get('event')=='prepared_metrics'][-1]
        self.assertIsNone(next_run['cache_break_at_token'])
        self.ns['op_reset_session']({})
        self.assertNotIn('inspection_prompt',self.state)
    def test_unreadable_zero_calls_preserve_residual_for_host_repair(self):
        self.calls=[]; self.codec='unreadable'; self.finish='length'
        self.raw='<tool_call>\n<function=read_file>\n<parameter=path>note.txt'
        result=self.ns['op_generate'](self.request())
        self.assertEqual(result['codec_response']['functions'],[])
        self.assertEqual(result['codec_response']['visible'],self.raw)
        self.assertEqual(result['finish_reason'],'length')
    def test_reset_and_unload_notify_adapter(self):
        self.ns['op_reset_session']({}); self.ns['op_unload']({})
        self.assertEqual(self.resets,['reset','unload']); self.assertIsNone(self.state['model'])
        self.assertNotIn('adapter',self.state)
        self.assertNotIn('rendered_prompts',self.state)
    def test_sampling_epoch_retires_live_checkpoint_and_suspended_refs_before_fresh_allocation(self):
        import gc, weakref
        class Leaf:
            nbytes = 1
        old = Leaf(); old_ref = weakref.ref(old); old_refs = [old_ref]
        self.state.update(generation_cache_epoch=1,
            prompt_cache={'key': ('same-package', None, 'cache_epoch', 1), 'live': [old], 'checkpoint': ([1], [old]), 'tokens': [1]},
            suspended_agent_cache={'live': [old]})
        del old
        allocations = []
        def fresh(*args, **kwargs):
            gc.collect()
            self.assertTrue(all(reference() is None for reference in old_refs), 'Rejected live/checkpoint/suspended refs must precede fresh allocation')
            allocations.append(True)
            return [Leaf()]
        cache_module = sys.modules['mlx_lm.models.cache']
        cache_module.make_prompt_cache = fresh
        cache_module.trim_prompt_cache = lambda *args: None
        self.ns['prefill'] = lambda cache, tokens, progress, *args: progress(len(tokens)) if tokens else None
        request = self.request(); request['cache_epoch'] = 2
        original_model, original_tokenizer = self.state['model'], self.state['tokenizer']
        sampler, processors, seeds = [], [], []
        sys.modules['mlx_lm.sample_utils'].make_sampler = lambda **values: sampler.append(values)
        sys.modules['mlx_lm.sample_utils'].make_logits_processors = lambda **values: processors.append(values) or []
        self.mx.random.seed = seeds.append
        request['sampling'] = {'temperature': .42, 'top_p': .73, 'top_k': 17, 'min_p': .08, 'seed': 77,
            'repetition_penalty': 1.13, 'repetition_context_size': 19, 'presence_penalty': .24,
            'presence_context_size': 23, 'frequency_penalty': .31, 'frequency_context_size': 29}
        cold = self.ns['op_generate'](request)
        self.assertEqual(cold['reused_tokens'], 0); self.assertEqual(len(allocations), 1)
        self.assertNotIn('suspended_agent_cache', self.state)
        warm = self.ns['op_generate'](request)
        self.assertGreater(warm['reused_tokens'], 0); self.assertEqual(len(allocations), 1)
        request['cache_epoch'] = 3
        self.assertEqual(self.ns['op_generate'](request)['reused_tokens'], 0)
        self.assertEqual(len(allocations), 2)
        # A divergent prefix with the SAME epoch must not leave prior_entry
        # holding the rejected live/checkpoint while fresh cache is allocated.
        old = Leaf(); old_refs.append(weakref.ref(old))
        self.state['prompt_cache'] = {'key': ('same-package', None, 'cache_epoch', 3),
            'live': [old], 'checkpoint': ([999], [old]), 'tokens': [999]}
        del old
        request['prompt']['messages'][0]['content'] = 'different prefix'
        self.assertEqual(self.ns['op_generate'](request)['reused_tokens'], 0)
        self.assertEqual(len(allocations), 3)
        self.assertEqual(sampler[-1], {'temp': .42, 'top_p': .73, 'top_k': 17, 'min_p': .08})
        self.assertEqual(processors[-1], {key: value for key, value in request['sampling'].items() if 'penalty' in key or 'context_size' in key})
        self.assertEqual(seeds, [77] * 4); self.assertEqual(self.resets, [])
        self.assertIs(self.state['model'], original_model); self.assertIs(self.state['tokenizer'], original_tokenizer)

    def test_same_epoch_empty_and_equal_checkpoints_release_rejected_arrays_before_allocation(self):
        import gc, weakref
        class Leaf:
            nbytes = 1
        original_model, original_tokenizer = self.state['model'], self.state['tokenizer']
        self.ns['prepare_prompt'] = lambda request, generation=True: [1, 2, 3] if generation else [1, 2]
        self.ns['prefill'] = lambda cache, tokens, progress, *args: progress(len(tokens)) if tokens else None
        cache_module = sys.modules['mlx_lm.models.cache']
        request = self.request(); request['cache_epoch'] = 7
        cache_module.trim_prompt_cache = lambda *args: self.fail('These fixtures cannot trim their live cache')
        for checkpoint_tokens in ([], [1, 2, 3]):
            with self.subTest(checkpoint_tokens=checkpoint_tokens):
                old = Leaf(); reference = weakref.ref(old)
                self.state.update(generation_cache_epoch=7,
                    prompt_cache={'key': ('same-package', None, 'cache_epoch', 7),
                        'live': [old], 'checkpoint': (checkpoint_tokens, [old]), 'tokens': checkpoint_tokens})
                del old
                allocations = []
                def fresh(*args, **kwargs):
                    gc.collect()
                    self.assertIsNone(reference(), 'An ineligible checkpoint must be released before fresh allocation')
                    allocations.append(True)
                    return [Leaf()]
                cache_module.make_prompt_cache = fresh
                result = self.ns['op_generate'](request)
                self.assertEqual(result['reused_tokens'], 0)
                self.assertEqual(allocations, [True])
                self.assertIs(self.state['model'], original_model)
                self.assertIs(self.state['tokenizer'], original_tokenizer)
                self.assertEqual(self.resets, [])

    def test_same_epoch_proper_checkpoint_prefix_still_reuses_without_allocation(self):
        class Leaf:
            nbytes = 1
        leaf = Leaf()
        self.state.update(generation_cache_epoch=7,
            prompt_cache={'key': ('same-package', None, 'cache_epoch', 7),
                'live': [leaf], 'checkpoint': ([1, 2], [leaf]), 'tokens': [1, 2]})
        self.ns['prepare_prompt'] = lambda request, generation=True: [1, 2, 3] if generation else [1, 2]
        self.ns['prefill'] = lambda *args: self.fail('The checkpoint already contains the stable prefix')
        sys.modules['mlx_lm.models.cache'].trim_prompt_cache = lambda *args: self.fail('This fixture cannot trim its live cache')
        request = self.request(); request['cache_epoch'] = 7
        result = self.ns['op_generate'](request)
        self.assertEqual(result['reused_tokens'], 2)
        self.assertEqual(self.generations[-1][1]['prompt'], [3])
        self.assertEqual(self.resets, [])

if __name__=='__main__': unittest.main()
