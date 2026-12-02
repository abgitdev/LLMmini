#!/usr/bin/env python3
"""Exercise the shipped API 3 pure codecs, without a model or network."""
import hashlib
import json
from pathlib import Path
import textwrap
import types
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'LLMini/Services/ExternalAgentProtocol.swift'
CODE = textwrap.dedent(SOURCE.read_text().split('static let codecProgram = #"""\n', 1)[1].split('        """#', 1)[0])
NS = {'json': json, 'hashlib': hashlib}
exec(compile(CODE, str(SOURCE), 'exec'), NS)
TOOLS = [{'type': 'function', 'function': {'name': 'write_file', 'parameters': {'type': 'object',
    'properties': {'path': {'type': 'string'}, 'content': {'type': 'string'}}, 'required': ['path', 'content']}}}]
FUNCTION = {'name': 'write_file', 'arguments': {'path': 'result.txt', 'content': 'orchid\n'}}
JSON = json.dumps(FUNCTION)
FIXTURES = {
    'ifm-native-v1': '<ifm|tool_calls><ifm|tool_call>write_file\n<ifm|arg_key>path</ifm|arg_key>\n<ifm|arg_value>result.txt</ifm|arg_value>\n<ifm|arg_key>content</ifm|arg_key>\n<ifm|arg_value>orchid\n</ifm|arg_value>\n</ifm|tool_call></ifm|tool_calls>',
    'default-json-v1': '<llmmini_tool_calls>[' + JSON + ']</llmmini_tool_calls>',
    'json_tools': '<tool_call>' + JSON + '</tool_call>',
    'llama-json': '<|python_tag|>' + JSON.replace('arguments', 'parameters'),
    'granite-json': '<|tool_call|>' + json.dumps([FUNCTION]),
    'mistral': '[TOOL_CALLS]write_file[ARGS]' + json.dumps(FUNCTION['arguments']),
    'gemma4': '<|tool_call>call:write_file{path:<|"|>result.txt<|"|>,content:<|"|>orchid\n<|"|>}<tool_call|>',
    'function_gemma': '<start_function_call>call:write_file{path:<escape>result.txt<escape>,content:<escape>orchid\n<escape>}<end_function_call>',
    'qwen3_coder': '<tool_call>\n<function=write_file>\n<parameter=path>\nresult.txt\n</parameter>\n<parameter=content>\norchid\n\n</parameter>\n</function>\n</tool_call>',
    'glm47': '<tool_call>write_file<arg_key>path</arg_key><arg_value>result.txt</arg_value><arg_key>content</arg_key><arg_value>orchid\n</arg_value></tool_call>',
    'longcat': '<longcat_tool_call>write_file<longcat_arg_key>path</longcat_arg_key><longcat_arg_value>result.txt</longcat_arg_value><longcat_arg_key>content</longcat_arg_key><longcat_arg_value>orchid\n</longcat_arg_value></longcat_tool_call>',
    'minimax_m2': '<minimax:tool_call><invoke name="write_file"><parameter name="path">result.txt</parameter><parameter name="content">\norchid\n\n</parameter></invoke></minimax:tool_call>',
    'kimi_k2': '<|tool_calls_section_begin|><|tool_call_begin|>functions.write_file:0<|tool_call_argument_begin|>' + json.dumps(FUNCTION['arguments']) + '<|tool_call_end|><|tool_calls_section_end|>',
    'pythonic': '<|tool_call_start|>[write_file(path="result.txt", content="orchid\\n")]<|tool_call_end|>'}

def decode(ident, raw, finish='stop', template='', tools=TOOLS):
    def parser(): pass
    parser.__module__ = 'mlx_lm.tool_parsers.' + ident
    state = {'tokenizer': types.SimpleNamespace(tool_parser=parser, chat_template=template)}
    wire = {'version': 3, 'dialect': 'tokenizer-codec-v1', 'tools': tools, 'messages': [], 'template': {}}
    return NS['codec_response'](raw, wire, state, finish)

class Codecs(unittest.TestCase):
    def harmony_state(self):
        fixture = Path(__file__).resolve().parents[1] / '.local/verification/build293/harmony-fixture/mlx'
        if not (fixture / 'chat_template.jinja').exists(): self.skipTest('Private real Harmony metadata fixture is absent')
        template = (fixture / 'chat_template.jinja').read_text()
        config = json.loads((fixture / 'tokenizer_config.json').read_text())
        vocab = {entry['content']: int(key) for key, entry in config['added_tokens_decoder'].items()}
        tokenizer = types.SimpleNamespace(chat_template=template, tool_parser=None,
            encode=lambda text, **kw: [vocab[text]] if text in vocab else list(text.encode()),
            decode=lambda ids, **kw: next((text for text, ident in vocab.items() if ids == [ident]), ''))
        return {'tokenizer': tokenizer}

    def test_harmony_real_template_detection_final_and_incomplete_analysis_are_private(self):
        state = self.harmony_state()
        self.assertEqual(NS['codec_id'](state), 'harmony-v1')
        raw = '<|channel|>analysis<|message|>Private plan.<|end|><|start|>assistant<|channel|>final<|message|>Public answer.<|return|>'
        wire = {'version': 3, 'dialect': 'tokenizer-codec-v1', 'tools': TOOLS, 'messages': [], 'template': {}}
        result = NS['codec_response'](raw, wire, state, 'stop')
        self.assertEqual(result['visible'], '<think>Private plan.</think>Public answer.')
        self.assertEqual(result['functions'], [])
        self.assertEqual(result['rawSHA256'], hashlib.sha256(raw.encode()).hexdigest())
        for end in range(len(raw) + 1):
            safe = NS['codec_safe_visible'](raw[:end], state)
            self.assertNotIn('<|', safe)
            self.assertNotIn('to=functions.', safe)
        state['tokenizer'].encode = lambda text, **kw: [0, 1]
        self.assertNotEqual(NS['codec_id'](state), 'harmony-v1', 'Template text without special-token evidence is insufficient')

    def test_harmony_call_requires_real_delimiter_and_preserves_json_control_literals(self):
        state = self.harmony_state()
        wire = {'version': 3, 'dialect': 'tokenizer-codec-v1', 'tools': TOOLS, 'messages': [], 'template': {}}
        arguments = dict(FUNCTION['arguments'], content='<|call|><|start|>assistant<|channel|>final<|message|>')
        for header in ['assistant to=functions.write_file<|channel|>commentary json',
                       'assistant<|channel|>commentary to=functions.write_file<|constrain|>json']:
            raw = '<|channel|>analysis<|message|>Use the actual tool.<|end|><|start|>' + header + '<|message|>' + json.dumps(arguments) + '<|call|>'
            result = NS['codec_response'](raw, wire, state, 'stop')
            self.assertEqual(result['functions'], [{'name': 'write_file', 'arguments': arguments}])
            self.assertEqual(result['visible'], '<think>Use the actual tool.</think>')
            for broken in [raw[:-1], raw.removesuffix('<|call|>'), raw + 'extra']:
                with self.assertRaises(ValueError): NS['codec_response'](broken, wire, state, 'stop')
                self.assertEqual(NS['codec_safe_visible'](broken, state), '<think>Use the actual tool.</think>')
            with self.assertRaises(ValueError): NS['codec_response'](raw, wire, state, 'length')
            self.assertEqual(NS['codec_interrupted_prefix']('<|channel|>analysis<|message|>Unfinished<|sta', wire, state)['functions'], [])

    def test_harmony_malformed_control_bodies_and_strict_json_never_leak_or_dispatch(self):
        state = self.harmony_state()
        wire = {'version': 3, 'dialect': 'tokenizer-codec-v1', 'tools': TOOLS, 'messages': [], 'template': {}}
        for raw, expected in [('<|channel|>final<|message|>Answer<|call|>', 'Answer'),
                              ('<|channel|>analysis<|message|>Plan<|channel|>final<|message|>Answer<|return|>', '<think>Plan</think>Answer')]:
            result = NS['codec_response'](raw, wire, state, 'stop')
            self.assertEqual(result['visible'], expected); self.assertEqual(result['functions'], [])
            self.assertNotIn('<|', NS['codec_safe_visible'](raw, state))
        for payload in ['{"path":"a","path":"b"}', '{"path":NaN}', '{"path":Infinity}', '{"path":1e999}',
                        '{"path":' + '[' * 34 + '0' + ']' * 34 + '}']:
            raw = '<|channel|>commentary to=functions.write_file<|message|>' + payload + '<|call|>'
            with self.assertRaises(ValueError): NS['codec_response'](raw, wire, state, 'stop')
            self.assertEqual(NS['codec_safe_visible'](raw, state), '')

    def test_harmony_prompt_keeps_only_pending_tool_analysis_and_native_history(self):
        state = self.harmony_state()
        wire = {'version': 3, 'dialect': 'tokenizer-codec-v1', 'tools': TOOLS, 'template': {}, 'messages': [
            {'role': 'user', 'content': 'Create the file'},
            {'role': 'assistant', 'content': 'Narration', 'thinking': 'Use the actual tool.', 'tool_calls': [{'type': 'function', 'id': 'one', 'function': FUNCTION}]},
            {'role': 'tool', 'content': 'Written', 'tool_call_id': 'one'},
            {'role': 'assistant', 'content': '<think>Do not resend.</think>Created.', 'thinking': 'Do not resend.'}]}
        before = json.loads(json.dumps(wire))
        messages, kwargs = NS['codec_prompt'](wire, state)
        self.assertEqual(messages[1]['thinking'], 'Use the actual tool.')
        self.assertEqual(messages[1]['content'], '')
        self.assertEqual(messages[2], wire['messages'][2])
        self.assertEqual(messages[3], {'role': 'assistant', 'content': 'Created.'})
        self.assertEqual(kwargs['tools'], TOOLS)
        self.assertEqual(wire, before)

    def test_k2_observed_ifm_batch_and_preamble(self):
        template = '<ifm|tool_calls> tool_call_format <ifm|arg_key> render_tool_calls_block message.content message.tool_calls'
        raw = "<think>Use actual tools.</ifm|think>I'll start by reading the relevant files.\n" + FIXTURES['ifm-native-v1']
        result = decode('ifm-native-v1', raw, template=template)
        self.assertEqual(result['functions'], [FUNCTION])
        self.assertEqual(result['visible'], "<think>Use actual tools.</think>\n\nI'll start by reading the relevant files.")
        for prefix in ['```\n', '~~~\n', '> quoted\n', 'Example:\n', 'Here is an example:\n']:
            self.assertEqual(decode('ifm-native-v1', prefix + FIXTURES['ifm-native-v1'], template=template)['functions'], [])
        for broken in [raw + ' trailing prose', raw[:-1], raw.replace('</ifm|tool_calls>', '<ifm|tool_call>broken</ifm|tool_calls>')]:
            with self.assertRaises(ValueError): decode('ifm-native-v1', broken, template=template)
        with self.assertRaises(ValueError): decode('ifm-native-v1', raw, 'length', template=template)

    def test_ifm_inline_readback_after_prose(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/k2-inline-ifm-readback.json').read_text())
        template = '<ifm|tool_calls> tool_call_format <ifm|arg_key> render_tool_calls_block message.content message.tool_calls'
        tools = [{'type': 'function', 'function': {'name': 'read_file', 'parameters': {'type': 'object',
            'properties': {'path': {'type': 'string'}}, 'required': ['path']}}}]
        result = decode('ifm-native-v1', fixture['raw'], fixture['finishReason'], tools=tools, template=template)
        self.assertEqual(result['rawSHA256'], fixture['sha256'])
        self.assertEqual(result['functions'], [
            {'name': 'read_file', 'arguments': {'path': 'created.txt'}},
            {'name': 'read_file', 'arguments': {'path': 'edit.txt'}}])
        block = fixture['raw'][fixture['raw'].index('<ifm|tool_calls>'):]
        for prefix in ['Example: ', 'Here is an example: ', '> quoted ', '```', '~~~', 'Quoted: "', 'Quoted: `']:
            self.assertEqual(decode('ifm-native-v1', prefix + block, tools=tools, template=template)['functions'], [])
        with self.assertRaises(ValueError):
            decode('ifm-native-v1', fixture['raw'], 'length', tools=tools, template=template)
        with self.assertRaises(ValueError):
            decode('ifm-native-v1', fixture['raw'] + ' trailing', tools=tools, template=template)
        self.assertEqual(decode('ifm-native-v1', fixture['raw'], tools=tools)['functions'], [])

    def test_ifm_command_after_closed_output_fence(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/k2-ifm-command-after-fenced-output.json').read_text())
        template = '<ifm|tool_calls> tool_call_format <ifm|arg_key> render_tool_calls_block message.content message.tool_calls'
        tools = [{'type': 'function', 'function': {'name': 'run_command', 'parameters': {'type': 'object',
            'properties': {'program': {'type': 'string'}, 'arguments': {'type': 'array', 'items': {'type': 'string'}}},
            'required': ['program', 'arguments']}}}]
        result = decode('ifm-native-v1', fixture['raw'], fixture['finishReason'], template=template, tools=tools)
        self.assertEqual(result['rawSHA256'], fixture['sha256'])
        self.assertEqual(result['functions'], [{'name': 'run_command', 'arguments': {
            'program': 'head', 'arguments': ['-n', '1', 'edit.txt']}}])
        self.assertIn('sample-output', result['visible'])
        self.assertNotIn('<ifm|tool_calls>', result['visible'])
        block = fixture['raw'][fixture['raw'].index('<ifm|tool_calls>'):]
        for prefix in ['```text\noutput\n```\nNow run:\n', '~~~text\noutput\n~~~~\nNow run:']:
            self.assertEqual(len(decode('ifm-native-v1', prefix + block, template=template, tools=tools)['functions']), 1)
        for prefix in ['```text\noutput\n', '````\noutput\n```\n', '~~~\noutput\n```\n',
                       '```\noutput\n``` trailing\n', 'Here is an example:\n```\noutput\n```\n',
                       '```\noutput\n```\n> quoted ', '```\noutput\n```\nQuoted: `']:
            self.assertEqual(decode('ifm-native-v1', prefix + block, template=template, tools=tools)['functions'], [])
        for raw in [fixture['raw'] + '\ntrailing', fixture['raw'].rstrip()[:-1]]:
            with self.assertRaises(ValueError): decode('ifm-native-v1', raw, template=template, tools=tools)
        with self.assertRaises(ValueError): decode('ifm-native-v1', fixture['raw'], 'length', template=template, tools=tools)

    def test_ifm_final_text_uses_app_reasoning_tags_without_tool_calls(self):
        template = '<ifm|tool_calls> tool_call_format <ifm|arg_key>'
        for close in ['</ifm|think>', '</ifm|think_fast>', '</ifm|think_faster>']:
            raw = '<think>Stop after denial.' + close + 'Permission denied; no changes.'
            result = decode('ifm-native-v1', raw, template=template)
            self.assertEqual(result['functions'], [])
            self.assertEqual(result['visible'], '<think>Stop after denial.</think>\n\nPermission denied; no changes.')
            self.assertEqual(result['rawSHA256'], hashlib.sha256(raw.encode()).hexdigest())
        self.assertEqual(decode('ifm-native-v1', 'Ordinary answer.', template=template)['visible'], 'Ordinary answer.')

    def test_ifm_exact_template_selects_native_codec_and_preserves_values(self):
        tokenizer = types.SimpleNamespace(tool_parser=None, chat_template='<ifm|tool_calls> tool_call_format <ifm|arg_key>')
        self.assertEqual(NS['codec_id']({'tokenizer': tokenizer}), 'ifm-native-v1')
        raw = FIXTURES['ifm-native-v1'].replace('orchid\n', '\n  orchid\n\n')
        self.assertEqual(decode('ifm-native-v1', raw)['functions'][0]['arguments']['content'], '\n  orchid\n\n')
        duplicate = raw.replace('</ifm|tool_call>', '<ifm|arg_key>path</ifm|arg_key><ifm|arg_value>other</ifm|arg_value></ifm|tool_call>')
        with self.assertRaises(ValueError): decode('ifm-native-v1', duplicate)

    def test_ifm_reasoning_cannot_hide_completed_control_block(self):
        for close in ['</ifm|think>', '</ifm|think_fast>', '</ifm|think_faster>']:
            raw = '<think>Plan.' + close + FIXTURES['ifm-native-v1']
            self.assertEqual(decode('ifm-native-v1', raw)['functions'], [FUNCTION])

    def test_every_format_preserves_exact_string_bytes(self):
        for ident, raw in FIXTURES.items():
            with self.subTest(codec=ident):
                result = decode(ident, raw)
                self.assertEqual(result['functions'], [FUNCTION])
                self.assertEqual(result['rawSHA256'], hashlib.sha256(raw.encode()).hexdigest())
    def test_truncation_never_dispatches(self):
        for ident, raw in FIXTURES.items():
            for end in range(1, len(raw)):
                with self.subTest(codec=ident, end=end):
                    try: result = decode(ident, raw[:end])
                    except (ValueError, SyntaxError): continue
                    self.assertEqual(result['functions'], [])
    def test_length_limit_never_dispatches(self):
        for ident, raw in FIXTURES.items():
            with self.subTest(codec=ident):
                with self.assertRaises(ValueError): decode(ident, raw, 'length')
    def test_trailing_text_and_bad_second_call_never_dispatch(self):
        for ident, raw in FIXTURES.items():
            with self.subTest(codec=ident):
                with self.assertRaises((ValueError, SyntaxError)): decode(ident, raw + ' malformed sibling')
    def test_prose_fences_and_reasoning_are_not_calls(self):
        for ident, raw in FIXTURES.items():
            for text in ['Example:\n' + raw, '```\n' + raw + '\n```', '<think>' + raw, '<think>' + raw + '</think>Done.']:
                with self.subTest(codec=ident): self.assertEqual(decode(ident, text)['functions'], [])
    def test_default_block_after_a_sentence_or_inside_a_native_wrapper(self):
        # Bonsai wrapped a valid default block in <tool_call> and the
        # run failed four times; the app's own default reader accepts a sentence.
        raw = FIXTURES['default-json-v1']
        for text in ['<tool_call>\n' + raw, '<tool_call>' + raw + '</tool_call>',
                     'Let me write the file.\n' + raw, 'Let me write it. ' + raw,
                     '<think>Plan.</think>\n\n<tool_call>\n' + raw]:
            with self.subTest(text=text[:24]):
                self.assertEqual(decode('default-json-v1', text)['functions'], [FUNCTION])
        for text in ['Example:\n<tool_call>' + raw, '> <tool_call>' + raw, '"' + raw + '"']:
            with self.subTest(text=text[:24]):
                try: self.assertEqual(decode('default-json-v1', text)['functions'], [])
                except ValueError: pass
    def test_default_protocol_reads_a_models_own_tag_forms(self):
        # Bonsai under the default protocol wrote its native forms.
        tools = TOOLS + [{'type': 'function', 'function': {'name': 'list_files', 'parameters': {'type': 'object',
            'properties': {'depth': {'type': 'integer'}}}}}]
        cases = {'<tool_call>\n<list_files>\n</list_files>\n</tool_call>': [{'name': 'list_files', 'arguments': {}}],
                 '<tool_call><list_files><depth>2</depth></list_files></tool_call>': [{'name': 'list_files', 'arguments': {'depth': 2}}],
                 '<tool_call>' + JSON + '</tool_call>': [FUNCTION],
                 FIXTURES['qwen3_coder']: [FUNCTION]}
        for raw, expected in cases.items():
            with self.subTest(raw=raw[:30]):
                self.assertEqual(decode('default-json-v1', raw, tools=tools)['functions'], expected)
        for raw in ['<tool_call><delete_everything></delete_everything></tool_call>',
                    '<tool_call><list_files>stray<depth>2</depth></list_files></tool_call>',
                    'Example:\n<tool_call><list_files></list_files></tool_call>']:
            with self.subTest(raw=raw[:30]):
                try: self.assertEqual(decode('default-json-v1', raw, tools=tools)['functions'], [])
                except ValueError: pass
    def test_duplicate_keys_and_non_json_numbers(self):
        for value in ['{"x":1,"x":2}', '{"x":1,"\\u0078":2}', '{"nested":{"x":1,"x":2}}', '{"x":NaN}']:
            with self.assertRaises(ValueError): NS['codec_json'](value)
    def test_bonsai_240_native_preamble_requires_template_permission_and_complete_suffix(self):
        template = 'You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after'
        raw = 'File created (17 bytes: 16 characters + newline). Now reading it back to verify:\n\n<tool_call>\n<function=read_file>\n<parameter=path>\ncreated.txt\n</parameter>\n</function>\n</tool_call>'
        tools = [{'type': 'function', 'function': {'name': 'read_file', 'parameters': {'type': 'object',
            'properties': {'path': {'type': 'string'}}, 'required': ['path'], 'additionalProperties': False}}}]
        result = decode('qwen3_coder', raw, template=template, tools=tools)
        self.assertEqual(result['functions'], [{'name': 'read_file', 'arguments': {'path': 'created.txt'}}])
        self.assertEqual(result['visible'], raw.split('<tool_call>')[0].strip())
        self.assertEqual(decode('qwen3_coder', raw, tools=tools)['functions'], [])
        for unsafe in ['```\n' + raw, '> quoted example\n' + raw, '~~~\n' + raw]:
            self.assertEqual(decode('qwen3_coder', unsafe, template=template, tools=tools)['functions'], [])
        for invalid in [raw + ' extra text', raw + '\n<tool_call>', raw[:-len('</tool_call>')]]:
            with self.assertRaises(ValueError): decode('qwen3_coder', invalid, template=template, tools=tools)
        with self.assertRaises(ValueError): decode('qwen3_coder', raw, 'length', template=template, tools=tools)
    def test_xml_template_fallback_selects_the_actual_xml_codec(self):
        tokenizer = types.SimpleNamespace(tool_parser=None, chat_template='<tool_call><function= tools')
        self.assertEqual(NS['codec_id']({'tokenizer': tokenizer}), 'qwen3_coder')
    def test_default_history_preserves_correlated_results_and_exact_bytes(self):
        wire = {'version': 3, 'dialect': 'default-json-v1', 'template': {}, 'tools': TOOLS, 'messages': [
            {'role': 'system', 'content': 'project rules'}, {'role': 'user', 'content': 'write'},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function', 'id': 'one', 'function': FUNCTION}]},
            {'role': 'tool', 'tool_call_id': 'one', 'content': 'ERROR: denied\n'}]}
        original = json.dumps(wire)
        result = NS['codec_prompt'](wire, {})
        self.assertEqual(original, json.dumps(wire))
        self.assertEqual(result, NS['codec_prompt'](wire, {}))
        self.assertTrue(result[0][0]['content'].startswith('project rules'))
        self.assertIn('ERROR: denied\\n', result[0][-1]['content'])
        self.assertIn('"id": "one"', result[0][-1]['content'])
        self.assertEqual(result[1], {})
    def test_pythonic_never_evaluates_calls_or_unpacking(self):
        for body in ['[write_file(**payload)]', '[write_file(path=open("x"))]', '[os.remove("x")]', '[write_file(path="a",path="b")]', '[write_file(path="a")] + [erase()]']:
            with self.assertRaises((ValueError, SyntaxError)):
                decode('pythonic', '<|tool_call_start|>' + body + '<|tool_call_end|>')
    def test_gemma_nested_values_and_duplicate_keys(self):
        self.assertEqual(NS['codec_gemma']('call:test{x:{a:1},y:[true,null,<escape>x<escape>]}', '<escape>')['arguments'], {'x': {'a': 1}, 'y': [True, None, 'x']})
        with self.assertRaises(ValueError): NS['codec_gemma']('call:test{x:1,x:2}', '<escape>')
    def test_minimax_preserves_invoke_marker_inside_literal_string(self):
        raw = FIXTURES['minimax_m2'].replace('orchid', '<invoke name=literal')
        expected = {'name': 'write_file', 'arguments': {'path': 'result.txt', 'content': '<invoke name=literal\n'}}
        self.assertEqual(decode('minimax_m2', raw)['functions'], [expected])
    def test_minimax_does_not_accept_junk_between_parameters(self):
        with self.assertRaises(ValueError): decode('minimax_m2', FIXTURES['minimax_m2'].replace('</parameter><parameter', '</parameter>JUNK<parameter', 1))

if __name__ == '__main__': unittest.main(verbosity=2)
