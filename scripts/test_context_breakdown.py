#!/usr/bin/env python3
"""Exercise production external context attribution with a tiny tokenizer; no model/network."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap
import types
import threading
import queue
import unittest

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / 'LLMini/Services/ExternalMLXEngine.swift').read_text()
block = source[source.index('        def scaled_context_fallback('):source.index('        def op_count_text(')]
codec = textwrap.dedent((ROOT / 'LLMini/Services/ExternalAgentProtocol.swift').read_text().split('static let codecProgram = #"""\n', 1)[1].split('        """#', 1)[0])
namespace = {'json': json, 'hashlib': hashlib, 'diagnostic_cancel_requested': threading.Event(), 'stop_requested': threading.Event(), 'inbox': queue.Queue()}
exec(compile(codec, 'production-codec', 'exec'), namespace)
exec(compile(textwrap.dedent(block), 'production-context-measurement', 'exec'), namespace)
namespace['codec_id'] = lambda state: 'fixture-native'

class Tokenizer:
    chat_template = 'fixture'
    def __init__(self, keep_reasoning=True): self.keep_reasoning = keep_reasoning; self.renders = 0
    def encode(self, text, add_special_tokens=False): return list(text.encode('utf-8'))
    def get_chat_template(self, chat_template=None, tools=None): return chat_template or ('tool-use' if tools else 'default')
    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, tools=None, chat_template=None, **kwargs):
        self.renders += 1
        selected = self.get_chat_template(chat_template, tools)
        rendered = ''.join('<definition>' + tool['function']['name'] + '</definition>' for tool in tools or []) if selected == 'tool-use' else 'DEFAULT|'
        for message in messages:
            rendered += message['role'] + ':' + message.get('content', '')
            if self.keep_reasoning and message['role'] == 'assistant': rendered += message.get('reasoning_content', '')
            rendered += '|'
        return self.encode(rendered) if tokenize else rendered

class ContextBreakdown(unittest.TestCase):
    def setUp(self):
        namespace['diagnostic_cancel_requested'].clear()
        namespace['stop_requested'].clear()
        namespace['inbox'] = queue.Queue()
        self.tokenizer = Tokenizer()
        namespace['state'] = {'tokenizer': self.tokenizer, 'adapter': None}
    def measure(self, request):
        wire = request['prompt']
        messages, kwargs = namespace['codec_prompt'](wire, namespace['state'])
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=True, **kwargs)
        result = namespace['context_token_breakdown'](request, prompt)
        self.assertEqual(sum(result['counts'].values()), len(prompt))
        return result
    def wire(self, messages, tools=None, dialect='tokenizer-codec-v1'):
        return {'prompt': {'version': 3, 'dialect': dialect, 'messages': messages, 'tools': tools or [], 'template': {}}, 'context_snippets': [], 'context_hints_omitted': False}
    def test_actual_custom_tool_serialization_and_retained_reasoning(self):
        request = self.wire([{'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'answer', 'reasoning_content': 'thought'}],
                            [{'type': 'function', 'function': {'name': 'echo'}}])
        result = self.measure(request)
        self.assertEqual(result['counts']['tools'], len('<definition>echo</definition>'))
        self.assertEqual(result['counts']['reasoning'], len('thought'))
        self.assertFalse(result['approximate'])
    def test_dropped_reasoning_identical_to_user_text_is_not_reasoning(self):
        self.tokenizer.keep_reasoning = False
        request = self.wire([{'role': 'user', 'content': 'thought'}, {'role': 'assistant', 'content': 'answer', 'reasoning_content': 'thought'}])
        result = self.measure(request)
        self.assertNotIn('reasoning', result['counts'])
    def test_default_codec_definitions_and_escaped_observation_are_attributed(self):
        request = self.wire([{'role': 'user', 'content': 'read'}, {'role': 'tool', 'content': 'line\n"quoted"', 'tool_call_id': 'c'}],
                            [{'type': 'function', 'function': {'name': 'read_file'}}], 'default-json-v1')
        result = self.measure(request)
        self.assertGreater(result['counts']['tools'], 20)
        self.assertGreater(result['counts']['results'], len('line\n"quoted"'))
    def test_nonrepeatable_template_uses_disclosed_engine_scaled_fallback(self):
        request = self.wire([{'role': 'user', 'content': 'hello'}])
        result = namespace['context_token_breakdown'](request, [1, 2, 3])
        self.assertTrue(result['scaled']); self.assertTrue(result['approximate'])
        self.assertEqual(sum(result['counts'].values()), 3)
        self.assertEqual(result['counts'], {'other': 3})
    def test_custom_adapter_is_not_invoked_again_for_diagnostics(self):
        calls = []
        namespace['state']['adapter'] = types.SimpleNamespace(encode_agent=lambda wire: calls.append(wire))
        result = namespace['context_token_breakdown'](self.wire([{'role': 'user', 'content': 'hello'}]), [1, 2])
        self.assertTrue(result['scaled']); self.assertEqual(calls, [])

    def test_only_two_counterfactuals_and_none_above_512_kib(self):
        for size, renders in ((100, 4), (600 * 1024, 2)):
            with self.subTest(size=size):
                self.tokenizer.renders = 0
                request = self.wire([{'role': 'user', 'content': 'x' * size},
                    {'role': 'assistant', 'content': 'answer', 'reasoning_content': 'thought'}],
                    [{'type': 'function', 'function': {'name': 'echo'}}])
                result = self.measure(request)
                self.assertEqual(self.tokenizer.renders, renders)
                if size > 512 * 1024: self.assertTrue(result['approximate'])

    def test_production_dispatch_flushes_done_before_measurement_and_skips_queued_work(self):
        worker = textwrap.dedent(source.split('static let workerProgram = #"""\n', 1)[1].split('        """#', 1)[0])
        loop = [node for node in ast.parse(worker).body if isinstance(node, ast.While)][-1]
        for queued in (False, True):
            with self.subTest(queued=queued):
                request = self.wire([{'role': 'user', 'content': 'hello'}])
                request.update(id=1, op='generate', generation_metrics=True)
                prompt = self.tokenizer.apply_chat_template(request['prompt']['messages'], tokenize=True)
                namespace['state'].update(path='fixture', inspection_prompt=(('fixture', None), prompt))
                inbox = queue.Queue(); inbox.put(request)
                if queued: inbox.put({'id': 2, 'op': 'shutdown'})
                events, calls = [], []
                original = namespace['context_token_breakdown']
                def measured(*args):
                    self.assertEqual(events[-1]['event'], 'done')
                    calls.append(True)
                    return original(*args)
                def reply(**event):
                    events.append(event)
                    if event.get('event') == 'context_measurement' and not queued:
                        inbox.put({'id': 2, 'op': 'shutdown'})
                namespace.update(inbox=inbox, OPS={'generate': lambda request: {'ok': True, 'event': 'done'}},
                                 reply=reply, context_token_breakdown=measured)
                try: exec(compile(ast.Module(body=[loop], type_ignores=[]), 'production-worker-dispatch', 'exec'), namespace)
                finally: namespace['context_token_breakdown'] = original
                self.assertEqual(calls, [] if queued else [True])
                self.assertEqual([e['event'] for e in events], ['done', 'context_measurement', 'shutdown'])
                if queued: self.assertIsNone(events[1]['context_measurement'])

    def test_one_render_proves_all_forty_disjoint_reasoning_blocks(self):
        messages = [value for step in range(60) for value in (
            {'role': 'user', 'content': 'question-' + str(step)},
            {'role': 'assistant', 'content': 'answer-' + str(step), 'reasoning_content': ('thought-' + str(step) + ';') if step < 40 else ''})]
        request = self.wire(messages, [{'type': 'function', 'function': {'name': 'echo'}}])
        result = self.measure(request)
        self.assertEqual(result['counts']['reasoning'], sum(len(value.get('reasoning_content', '')) for value in messages))
        self.assertEqual(self.tokenizer.renders, 4)
        self.assertFalse(result['approximate'])

    def test_deletion_proof_rejects_ambiguity_overlap_and_exhaustion(self):
        proof = namespace['reasoning_deletions']
        self.assertIsNone(proof(b'xx', b'x', ['x']))
        self.assertIsNone(proof(b'ababa', b'aba', ['ab', 'ba']))
        self.assertEqual(proof(b'AB', b'', ['A', 'B', 'AB']), [(0, 2)])
        self.assertEqual(proof(b'user thought', b'user thought', ['thought']), [])
        self.assertIsNone(proof(b'x' * 513, b'', ['x']))
        self.assertIsNone(proof(b'A', b'', ['A'] * 257))
        self.assertIsNone(proof(b'A', b'', ['x' * (2 * 1024 * 1024 + 1)]))

    def test_long_agent_transcript_keeps_system_reasoning_and_results_after_256_snippets(self):
        for passes in (5, 31, 100):
            for keep_reasoning in (False, True):
                with self.subTest(passes=passes, keep_reasoning=keep_reasoning):
                    self.tokenizer.keep_reasoning = keep_reasoning
                    system = 'Fixed system instructions ' * 180
                    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': 'Implement and test the feature'}]
                    thoughts, results = [], []
                    for step in range(passes):
                        thought = 'THOUGHT-' + str(step) + ' word' * (10000 // passes)
                        thoughts.append(thought)
                        messages.append({'role': 'assistant', 'content': '<tool_call>{"name":"read_file","arguments":{"path":"Step' + str(step) + '.swift"}}</tool_call>', 'reasoning_content': thought})
                        for tool in range(3):
                            result = 'RESULT-' + str(step) + '-' + str(tool) + ' data' * (27000 // (passes * 3))
                            results.append(result)
                            messages.append({'role': 'tool', 'content': result, 'tool_call_id': str(step) + '-' + str(tool)})
                    request = self.wire(messages, [{'type': 'function', 'function': {'name': 'read_file'}}])
                    # Swift capture supplies duplicate provenance and reasoning
                    # hints; canonical projected messages must retain every turn.
                    request['context_snippets'] = [dict(text=text, category='reasoning', priority=5) for text in thoughts]
                    request['context_snippets'] += [dict(text=text, category='results', priority=3, container=text) for text in results[:156]]
                    measured = self.measure(request)
                    self.assertEqual(measured['counts']['system'], len(system))
                    self.assertEqual(measured['counts'].get('reasoning', 0), sum(map(len, thoughts)) if keep_reasoning else 0)
                    self.assertEqual(measured['counts']['results'], sum(map(len, results)))
                    self.assertGreater(measured['counts']['other'], 0)
                    self.assertFalse(measured['approximate'])

    def test_markup_and_empty_unrenderable_input_are_other(self):
        result = self.measure(self.wire([{'role': 'system', 'content': 'SYS'}, {'role': 'user', 'content': 'hello'}]))
        self.assertEqual(result['counts']['system'], 3)
        self.assertEqual(result['counts']['messages'], 5)
        self.assertEqual(result['counts']['other'], len('DEFAULT|system:|user:|'))
        fallback = namespace['scaled_context_fallback'](self.wire([]), [1, 2])
        self.assertEqual(fallback['counts'], {'other': 2})

    def test_located_system_container_can_enclose_codec_tool_definitions(self):
        request = self.wire([{'role': 'system', 'content': 'SYS'}, {'role': 'user', 'content': 'hello'}],
                            [{'type': 'function', 'function': {'name': 'echo'}}], 'default-json-v1')
        result = self.measure(request)
        # The system count is the request's own system text. The separator and
        # the definitions the codec appends to that message count as tools.
        self.assertEqual(result['counts']['system'], len('SYS'))
        self.assertEqual(result['counts']['messages'], len('hello'))
        self.assertGreater(result['counts']['tools'], len('echo'))
        self.assertFalse(result['approximate'])

    def test_large_plain_text_without_optional_comparisons_is_exact(self):
        content = 'x' * (512 * 1024 + 1)
        result = self.measure(self.wire([{'role': 'user', 'content': content}]))
        self.assertEqual(result['counts']['messages'], len(content))
        self.assertFalse(result['approximate'])

    def test_terminal_diagnostic_never_clears_a_stop_or_cancel_received_after_done(self):
        request = self.wire([{'role': 'user', 'content': 'hello'}])
        namespace['state'].update(path='fixture', inspection_prompt=(('fixture', None), [1]))
        for key in ('stop_requested', 'diagnostic_cancel_requested'):
            namespace[key].set()
            self.assertIsNone(namespace['terminal_context_measurement'](request, {'event': 'done', 'stopped': False}))
            self.assertTrue(namespace[key].is_set())
            namespace[key].clear()

    def test_reader_consumes_diagnostic_cancel_without_generation_or_cache_control(self):
        import io
        worker = textwrap.dedent(source.split('static let workerProgram = #"""\n', 1)[1].split('        """#', 1)[0])
        reader = next(node for node in ast.parse(worker).body if isinstance(node, ast.FunctionDef) and node.name == 'read_stdin')
        inbox, stop, preserve, diagnostic = queue.Queue(), threading.Event(), threading.Event(), threading.Event()
        events = []
        local = dict(json=json, sys=types.SimpleNamespace(stdin=io.StringIO('{"op":"cancel_context"}\n')),
                     inbox=inbox, stop_requested=stop, preserve_checkpoint_requested=preserve,
                     diagnostic_cancel_requested=diagnostic, reply=lambda **event: events.append(event))
        exec(compile(ast.Module(body=[reader], type_ignores=[]), 'production-worker-reader', 'exec'), local)
        local['read_stdin']()
        self.assertIsNone(inbox.get_nowait()); self.assertTrue(inbox.empty())
        self.assertFalse(stop.is_set()); self.assertFalse(preserve.is_set())
        self.assertTrue(diagnostic.is_set()); self.assertEqual(events, [])

if __name__ == '__main__': unittest.main()
