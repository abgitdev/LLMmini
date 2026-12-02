#!/usr/bin/python3
"""Synthetic stdio MCP server. Tests copy this into their private workspace."""
import json
import base64
import struct
import zlib
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

MODE = sys.argv[1] if len(sys.argv) > 1 else 'normal'
ROOT = Path.cwd()
EVENTS = ROOT / 'mcp-events.jsonl'

def record(event, **fields):
    with EVENTS.open('a') as log:
        log.write(json.dumps(dict(event=event, **fields)) + '\n')

def send(value):
    sys.stdout.write(json.dumps(value, separators=(',', ':')) + '\n')
    sys.stdout.flush()

def response(identifier, result):
    return {'jsonrpc': '2.0', 'id': identifier, 'result': result}

def result(text):
    return {'content': [{'type': 'text', 'text': text}], 'isError': False}

record('start', pid=os.getpid(), cwd=str(ROOT), environment=dict(os.environ))
if MODE in ('helpers', 'exit_helpers'):
    helper = subprocess.Popen([sys.executable, '-c', 'import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(120)'])
    record('helper', pid=helper.pid)
for line in sys.stdin:
    request = json.loads(line)
    method = request.get('method')
    if not method:
        record('server_reply', response=request)
        continue
    record('request', method=method, id=request.get('id'), params=request.get('params'))
    if method == 'notifications/initialized':
        continue
    identifier = request.get('id')
    if method == 'initialize':
        if MODE == 'stderr':
            for _ in range(160):
                os.write(2, b'x' * 8192)
        version = next((v for v in ('2024-11-05', '2025-03-26', '2025-06-18') if MODE.endswith(v)),
            '1900-01-01' if MODE == 'version' else '2025-06-18')
        capabilities = [] if MODE.startswith('bad_capabilities') else {} if MODE.startswith('no_tools') else {'tools': {}}
        initialized = {'protocolVersion': version, 'capabilities': capabilities,
                       'serverInfo': {'name': 'synthetic-fixture', 'version': '1'}}
        if len(sys.argv) > 2 and Path(sys.argv[2]).is_file():
            initialized['instructions'] = json.loads(Path(sys.argv[2]).read_text())
        send(response(identifier, initialized))
    elif method == 'tools/list':
        if MODE == 'blender_images':
            tools = json.loads((ROOT / 'blender-tools.json').read_text())['result']['tools']
            send(response(identifier, {'tools': tools}))
            continue
        names = ['a.b', 'a_b', 'read_file', 'b__c'] if MODE == 'names' else ['read_note', 'write_note', 'execute_code', 'mystery'] if MODE == 'tool_choices' else ['echo']
        schema = {'type': 'object', 'properties': {'value': {'type': 'string'}}, 'required': []}
        if MODE == 'invalid_schema':
            schema = {'type': 'object', 'properties': {'broken': {'type': 'unknown'}}}
        if (ROOT / 'change-schema').exists():
            schema['properties']['new_argument'] = {'type': 'string'}
        if MODE == 'schema':
            schema = {'type': 'object', 'additionalProperties': False,
                'properties': {'value': {'type': 'string', 'oneOf': [{'const': 'alpha'}, {'const': 'beta'}]},
                    'count': {'type': 'integer', 'minimum': 1, 'maximum': 3, 'enum': [1, 3]},
                    'config': {'type': 'object', 'properties': {'nestedRequired': {'type': 'string', 'minLength': 2}},
                        'required': ['nestedRequired'], 'additionalProperties': False}},
                'required': ['value', 'count', 'config']}
        tools = [dict(name=name, description='Synthetic echo', inputSchema=schema) for name in names]
        if MODE == 'tool_choices':
            for tool in tools:
                if tool['name'] != 'mystery':
                    tool['annotations'] = {'readOnlyHint': tool['name'] == 'read_note', 'openWorldHint': tool['name'] == 'execute_code'}
                if tool['name'] == 'write_note':
                    tool['inputSchema'] = {'type': 'object', 'properties': {'broken': {'type': 'unknown'}}}
        send(response(identifier, {'tools': tools}))
        if MODE == 'idle_exit':
            time.sleep(.2)
            os._exit(18)
        if MODE == 'idle_ping':
            send({'jsonrpc': '2.0', 'id': 'idle-ping', 'method': 'ping'})
            if select.select([sys.stdin], [], [], 2)[0]:
                record('idle_reply', response=json.loads(sys.stdin.readline()))
            else:
                record('idle_timeout')
                os._exit(19)
    elif method in ('probe', 'tools/call'):
        if MODE == 'exit_helpers':
            send(response(identifier, result('completed before parent exit')))
            os._exit(0)
        params = request.get('params') or {}
        value = (params.get('arguments') or {}).get('value', '')
        fault = value or MODE
        if MODE == 'schema':
            arguments = params.get('arguments') or {}
            valid = (value in ('alpha', 'beta') and arguments.get('count') in (1, 3)
                and len(arguments.get('config', {}).get('nestedRequired', '')) >= 2)
            send(response(identifier, dict(result('schema-valid' if valid else 'schema-invalid'), isError=not valid)))
            continue
        if fault in ('hang', 'helpers'):
            time.sleep(120)
        if fault == 'crash':
            os._exit(17)
        if fault == 'tool_error':
            send(response(identifier, dict(result('side effect already happened'), isError=True)))
            continue
        if fault == 'secret_rpc_error':
            send({'jsonrpc': '2.0', 'id': identifier, 'error': {'code': -32000, 'message': 'Authentication failed: ' + os.environ.get('TOKEN', '')}})
            continue
        if fault == 'rpc_error':
            send({'jsonrpc': '2.0', 'id': identifier, 'error': {'code': -32000, 'message': 'fixture request failed'}})
            continue
        if fault in ('server_ping', 'server_unsupported'):
            send({'jsonrpc': '2.0', 'id': identifier, 'method': 'ping' if fault == 'server_ping' else 'sampling/createMessage'})
            reply = json.loads(sys.stdin.readline())
            record('server_reply', response=reply)
        if fault == 'concurrent':
            if select.select([sys.stdin], [], [], .25)[0]:
                second = json.loads(sys.stdin.readline())
                record('overlap', count=2)
                send(response(second['id'], result('second')))
            else:
                record('overlap', count=1)
        if fault == 'gate':
            record('gate_ready')
            while not (ROOT / 'release').exists():
                time.sleep(.01)
        if fault in ('oversized_long_method', 'oversized_long_method_request', 'oversized_long_id', 'oversized_escaped_tail'):
            if fault == 'oversized_escaped_tail':
                # Only the tail is emitted byte by byte; the discarded payload
                # includes escaped quotes/braces and nested misleading fields.
                prefix = b'{"jsonrpc":"2.0","result":{"id":999,"text":"'
                os.write(1, prefix + b'\\\\\\\"}[' * (3 * 1024 * 1024) + b'"},')
                tail = ('"\\u0069d":' + str(identifier) + '}\r\n').encode()
                for byte in tail:
                    os.write(1, bytes([byte]))
                continue
            server_id = 's' * 2048 if fault == 'oversized_long_id' else 'large-request'
            message = {'jsonrpc': '2.0', 'params': {'text': 'x' * (16 * 1024 * 1024)},
                       'method': 'm' * 2048 if fault != 'oversized_long_id' else 'ping'}
            if fault != 'oversized_long_method':
                message['id'] = server_id
            send(message)
            if fault != 'oversized_long_method':
                record('server_reply', response=json.loads(sys.stdin.readline()))
            send(response(identifier, result('after-large-server-message')))
            continue
        if fault in ('oversized_notification', 'oversized_server_request'):
            message = {'jsonrpc': '2.0', 'params': {'text': 'x' * (16 * 1024 * 1024)}, 'method': 'fixture/large'}
            if fault == 'oversized_server_request':
                message['id'] = 'large-server-request'
            send(message)
            if fault == 'oversized_server_request':
                record('server_reply', response=json.loads(sys.stdin.readline()))
            send(response(identifier, result('after-large-server-message')))
            continue
        if fault in ('exact_frame', 'oversized_frame', 'fragmented_frame', 'oversized_tail_id'):
            reply = response(identifier, '')
            if fault == 'oversized_tail_id':
                reply = {'jsonrpc': '2.0', 'result': '', 'id': identifier}
            overhead = len(json.dumps(reply, separators=(',', ':')).encode())
            reply['result'] = 'x' * (16 * 1024 * 1024 - overhead + (1 if fault.startswith('oversized_') else 0))
            data = (json.dumps(reply, separators=(',', ':')) + '\n').encode()
            for offset in range(0, len(data), 4096 if fault == 'fragmented_frame' else len(data)):
                os.write(1, data[offset:offset + (4096 if fault == 'fragmented_frame' else len(data))])
            continue
        if fault == 'malformed':
            print('{bad json}', flush=True)
            continue
        payload = result('first' if fault == 'concurrent' else value or 'fixture-ok')
        if fault == 'exit_now':
            os._exit(23)
        if fault == 'image_6mb' or (MODE == 'blender_images' and params.get('name') == 'get_viewport_screenshot'):
            def png_chunk(kind, data):
                return struct.pack('!I', len(data)) + kind + data + struct.pack('!I', zlib.crc32(kind + data) & 0xffffffff)
            # Valid RGB PNG, deliberately uncompressed: just over 6 MiB of image
            # bytes / 8 MiB on the wire, with no third-party image dependencies.
            raw = (b'\0' + bytes(range(256)) * 24) * 1024
            png = (b'\x89PNG\r\n\x1a\n' + png_chunk(b'IHDR', struct.pack('!IIBBBBB', 2048, 1024, 8, 2, 0, 0, 0))
                   + png_chunk(b'IDAT', zlib.compress(raw, 0)) + png_chunk(b'IEND', b''))
            payload = {'content': [{'type': 'text', 'text': 'viewport screenshot'},
                       {'type': 'image', 'data': base64.b64encode(png).decode(), 'mimeType': 'image/png'}]}
        if fault == 'deep_result':
            nested = {'type': 'image', 'mimeType': 'image/png', 'data': 'PRIVATE_DEEP_BYTES',
                      'integer': 1, 'fraction': 1.25, 'enabled': True, 'empty': None}
            for _ in range(384):
                nested = [nested]
            payload = {'content': [], 'structuredContent': {'deep': nested}}
        if fault in ('secret_text', 'secret_tool_error'):
            token = os.environ.get('TOKEN', '')
            payload = dict(result('Credential reflected by fixture: ' + token), structuredContent={'diagnostic': token}, isError=fault == 'secret_tool_error')
        if fault == 'large_result':
            payload = result('x' * 100000)
        if fault == 'number_result':
            payload = {'content': [], 'structuredContent': {'zero': 0, 'one': 1, 'enabled': True, 'empty': None}}
        if fault == 'many_blocks':
            payload = {'content': [{'type': 'text', 'text': 'block-' + str(i)} for i in range(65)]}
        if fault == 'mixed_result':
            payload = {'content': [{'type': 'text', 'text': 'visible text'},
                {'type': 'image', 'data': 'PRIVATE_BINARY', 'mimeType': 'image/png'},
                {'type': 'audio', 'data': 'PRIVATE_AUDIO', 'mimeType': 'audio/wav'},
                {'type': 'resource', 'resource': {'uri': 'fixture://private', 'blob': 'PRIVATE_RESOURCE'}}],
                'structuredContent': {'answer': 42}}
        malformed_results = {'missing_content': {}, 'bad_content': {'content': 'broken'},
            'bad_is_error': {'content': [], 'isError': 'true'}, 'bad_structured': {'content': [], 'structuredContent': []},
            'bad_block': {'content': [False]}, 'bad_text': {'content': [{'type': 'text'}]}}
        if fault in malformed_results:
            payload = malformed_results[fault]
        reply = response(identifier, payload)
        if fault == 'bad_version': reply['jsonrpc'] = '1.0'
        if fault == 'bool_id': reply['id'] = True
        if fault == 'fraction_id': reply['id'] = identifier + .5
        if fault == 'both_result_error': reply['error'] = {'code': -32000, 'message': 'fixture'}
        if fault == 'missing_result': del reply['result']
        if fault == 'coalesced':
            sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'notifications/message', 'params': {}}) + '\n')
        send(reply)
    else:
        send({'jsonrpc': '2.0', 'id': identifier, 'error': {'code': -32601, 'message': 'Unknown fixture method'}})
record('exit')
