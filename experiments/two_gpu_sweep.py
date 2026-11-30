"""Compute-node TP=1/TP=2 sweep. All requests traverse one isolated TokenFlow gateway."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
from time import perf_counter


CONCURRENCIES = [1, 2, 4, 8, 16, 32]


def device_mask(assigned, tp):
    ids = assigned.split(',')
    if len(ids) != 2 or len(set(ids)) != 2 or any(not i.isascii() or not i.isdecimal() for i in ids):
        raise ValueError(f'Expected two distinct numeric Slurm GPU selectors, got {assigned!r}')
    return ','.join(ids[:tp])


def verify_devices(env, expected, directory):
    code = """import json, torch
print(json.dumps(['GPU-' + str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-')
                  for i in range(torch.cuda.device_count())]))
"""
    path = directory / 'device-check.log'
    with path.open('w') as log:
        probe = subprocess.run([sys.executable, '-c', code], env=env, stdout=log,
                               stderr=subprocess.STDOUT, timeout=60)
    lines = path.read_text().splitlines()
    if probe.returncode or not lines or json.loads(lines[-1]) != expected:
        raise RuntimeError(f'CUDA selection does not match {expected}: {path}')


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (pos - lo)


def payload(index):
    # Identical corpus and decoding policy for every configuration and trial.
    rng = random.Random(431 + index)
    records = '\n'.join(f'Record {i}: queue={rng.randrange(1000)}, latency={rng.randrange(500)} ms.'
                        for i in range(16))
    return dict(model='tokenflow-model', messages=[dict(role='user', content=records +
        '\nExplain the patterns in these records in detail.')], max_tokens=256,
        temperature=0, top_p=1, seed=431, ignore_eos=True, stream=True,
        stream_options=dict(include_usage=True))


def summarize(rows, elapsed):
    good = [r for r in rows if r.get('success')]
    tokens = sum(r['usage']['completion_tokens'] for r in good)
    return dict(requests=len(rows), successes=len(good), failures=len(rows)-len(good),
        error_rate=(len(rows)-len(good))/len(rows) if rows else None,
        elapsed_seconds=elapsed, output_tokens=tokens, output_tokens_per_second=tokens/elapsed,
        p95_latency_seconds=percentile([r['latency_seconds'] for r in good], .95),
        p50_ttft_seconds=percentile([r['ttft_seconds'] for r in good], .5),
        p95_ttft_seconds=percentile([r['ttft_seconds'] for r in good], .95),
        p50_mean_time_per_output_token_seconds=percentile(
            [r['mean_time_per_output_token_seconds'] for r in good], .5),
        p95_inter_chunk_seconds=percentile(
            [gap for r in good for gap in r['inter_chunk_seconds']], .95))


async def request_once(client, gateway, index):
    start = perf_counter()
    row = dict(index=index, started_monotonic=start, events=[])
    try:
        async def stream_response():
            async with client.stream('POST', gateway + '/v1/chat/completions', json=payload(index)) as response:
                row['status_code'] = response.status_code
                row['request_id'] = response.headers.get('X-Request-ID')
                response.raise_for_status()
                data = []
                done = False
                async def event(lines):
                    nonlocal done
                    value = '\n'.join(lines)
                    now = perf_counter() - start
                    if value == '[DONE]':
                        done = True
                        return
                    item = json.loads(value)
                    row['events'].append(dict(seconds=now, data=item))
                    if 'error' in item:
                        raise ValueError(str(item['error']))
                    if item.get('usage'):
                        row['usage'] = item['usage']
                    for choice in item.get('choices', []):
                        if choice.get('finish_reason'):
                            row['finish_reason'] = choice['finish_reason']
                        text = choice.get('delta', {}).get('content')
                        if text:
                            row.setdefault('content_times', []).append(now)
                async for line in response.aiter_lines():
                    if line.startswith('data:'):
                        data.append(line[5:].lstrip())
                    elif not line and data:
                        await event(data)
                        data = []
                if data:
                    await event(data)
                times = row.get('content_times', [])
                count = row.get('usage', {}).get('completion_tokens')
                if not done or not times or count != 256 or row.get('finish_reason') != 'length':
                    raise ValueError('Missing DONE/content/usage or output length differs from 256')
                row['ttft_seconds'] = times[0]
                row['inter_chunk_seconds'] = [b-a for a, b in zip(times, times[1:])]
                # This is request-level TPOT, NOT a distribution of true token gaps.
                row['mean_time_per_output_token_seconds'] = (times[-1]-times[0])/(count-1)
                row['content_chunk_count'] = len(times)
                row['success'] = True
        await asyncio.wait_for(stream_response(), timeout=300)
    except Exception as exc:
        row.update(success=False, error=f'{type(exc).__name__}: {exc}')
    row['latency_seconds'] = perf_counter() - start
    return row


async def cell(client, gateway, directory, concurrency, duration, minimum):
    directory.mkdir()
    rows = []
    index = 0
    start = perf_counter()
    with (directory / 'requests.jsonl').open('x') as handle:
        async def consumer():
            nonlocal index
            while perf_counter()-start < duration or index < minimum:
                current = index
                index += 1
                row = await request_once(client, gateway, current % 128)
                row['sequence'] = current
                handle.write(json.dumps(row) + '\n')
                handle.flush()
                rows.append(row)
                if not row['success']:
                    await asyncio.sleep(.1)
        await asyncio.gather(*(consumer() for _ in range(concurrency)))
    result = dict(concurrency=concurrency, load_model='closed-loop total system concurrency',
                  **summarize(rows, perf_counter()-start))
    (directory / 'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


async def wait_url(client, url, process):
    async with asyncio.timeout(900):
        while True:
            if process.poll() is not None:
                raise RuntimeError(f'Process exited with code {process.returncode} while waiting for {url}')
            try:
                if (await client.get(url)).is_success:
                    return
            except Exception:
                pass
            await asyncio.sleep(2)


async def run(args):
    import httpx
    from smoke import register_worker, wait_worker
    from vllm_metrics import MetricsRecorder

    out = Path(args.output)
    out.mkdir(exist_ok=False)
    for port in (18000, 18001):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', port))
    (out / 'corpus.json').write_text(json.dumps([payload(i) for i in range(128)], indent=2))
    manifest = dict(arguments=vars(args), concurrencies=CONCURRENCIES,
        note='Closed loop; end-to-end TTFT is first nonempty content. Chunk gaps are not true token gaps. '
             'Request-level TPOT=(last content-first content)/(completion tokens-1). '
             'GPU busy percentage does not identify bottlenecks. No collective profiling collected.',
        files={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path(args.model).glob('*.json')})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    results = []
    assigned = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    worker, gateway = 'http://127.0.0.1:18000', 'http://127.0.0.1:18001'
    async with httpx.AsyncClient(timeout=300, trust_env=False,
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=64)) as client:
        for trial in range(args.trials):
            for tp in ([1, 2] if trial % 2 == 0 else [2, 1]):
                directory = out / f'trial-{trial}-tp-{tp}'
                directory.mkdir()
                processes, handles = [], []
                commands = []
                try:
                    env = os.environ.copy()
                    env['CUDA_VISIBLE_DEVICES'] = device_mask(assigned, tp)
                    (directory / 'device-mask.txt').write_text(env['CUDA_VISIBLE_DEVICES'] + '\n')
                    verify_devices(env, args.gpu_uuids[:tp], directory)
                    command = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
                        '--model', args.model, '--served-model-name', 'tokenflow-model',
                        '--host', '127.0.0.1', '--port', '18000', '--dtype', 'bfloat16',
                        '--tensor-parallel-size', str(tp), '--pipeline-parallel-size', '1',
                        '--max-model-len', '2048', '--gpu-memory-utilization', '0.9',
                        '--max-num-seqs', '32', '--max-num-batched-tokens', '2048', '--seed', '431',
                        '--no-enable-prefix-caching']
                    commands.append(command)
                    handle = (directory / 'vllm.log').open('x'); handles.append(handle)
                    engine = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                              start_new_session=True)
                    processes.append(engine)
                    await wait_url(client, worker + '/health', engine)
                    env = os.environ.copy()
                    env['PYTHONPATH'] = str(Path(__file__).resolve().parent.parent / 'src')
                    env['TOKENFLOW_WORKER_REQUEST_TIMEOUT_SECONDS'] = '300'
                    env['TOKENFLOW_WORKER_HEALTH_INTERVAL_SECONDS'] = '1'
                    command = [sys.executable, '-m', 'uvicorn', 'tokenflow.main:app',
                               '--host', '127.0.0.1', '--port', '18001']
                    commands.append(command)
                    handle = (directory / 'gateway.log').open('x'); handles.append(handle)
                    gw = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                          start_new_session=True)
                    processes.append(gw)
                    await wait_url(client, gateway + '/healthz', gw)
                    worker_id = await register_worker(client, gateway, worker, 'tokenflow-model')
                    await wait_worker(client, gateway, worker_id, 60)
                    counts = []
                    for i in range(1 if args.smoke else 128):
                        response = await client.post(worker + '/tokenize', json=dict(model='tokenflow-model',
                            messages=payload(i)['messages'], add_generation_prompt=True))
                        response.raise_for_status()
                        item = response.json()
                        assert item['count'] + 256 <= item['max_model_len']
                        counts.append(item)
                    (directory / 'tokenization.json').write_text(json.dumps(counts))
                    # A restart makes warmup/cache policy identical for each configuration/trial.
                    async with MetricsRecorder(worker, directory / 'engine-metrics.jsonl'):
                        warm = [await request_once(client, gateway, i) for i in range(1 if args.smoke else 8)]
                        (directory / 'warmup.json').write_text(json.dumps(warm))
                        if not all(r['success'] for r in warm):
                            raise RuntimeError(f'Smoke/warmup failed: {next(r["error"] for r in warm if not r["success"])}')
                        print(f'TP={tp} trial={trial}: streaming smoke passed (256 tokens and DONE)', flush=True)
                        if args.smoke:
                            response = await client.get(worker + '/metrics', timeout=10)
                            response.raise_for_status()
                            if 'vllm:' not in response.text:
                                raise RuntimeError('No vLLM metrics in the worker response')
                            continue
                        await asyncio.sleep(5)
                        for c in CONCURRENCIES:
                            result = await cell(client, gateway, directory / f'c-{c}', c,
                                                args.seconds, args.minimum_requests)
                            result.update(tp=tp, trial=trial,
                                output_tokens_per_allocated_gpu_second=result['output_tokens_per_second']/2,
                                output_tokens_per_assigned_gpu_second=result['output_tokens_per_second']/tp)
                            results.append(result)
                            (out / 'summary.json').write_text(json.dumps(results, indent=2))
                            await asyncio.sleep(5)
                except Exception as exc:
                    print(f'TP={tp} trial={trial} failed: {type(exc).__name__}: {exc}',
                          file=sys.stderr, flush=True)
                    for name in ('device-check.log', 'vllm.log', 'gateway.log'):
                        path = directory / name
                        if path.exists():
                            print(f'--- {path} ---', file=sys.stderr)
                            print('\n'.join(path.read_text(errors='replace').splitlines()[-40:]), file=sys.stderr)
                    raise
                finally:
                    (directory / 'commands.json').write_text(json.dumps(commands, indent=2))
                    for p in reversed(processes):
                        try:
                            os.killpg(p.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            await asyncio.to_thread(p.wait, timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(p.pid, signal.SIGKILL)
                            await asyncio.to_thread(p.wait, timeout=10)
                        # Worker subprocesses can outlive their parent.
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    for h in handles:
                        h.close()
                    await asyncio.sleep(10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--gpu-uuids', nargs=2, required=True)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--seconds', type=float, default=120)
    parser.add_argument('--minimum-requests', type=int, default=96)
    parser.add_argument('--smoke', action='store_true', help='One complete streaming request per TP mode; no timed cells')
    args = parser.parse_args()
    if args.trials < 1 or args.seconds <= 0 or args.minimum_requests < 32:
        parser.error('Need positive trials/duration and at least 32 requests per cell')
    if args.smoke:
        args.trials = 1
    asyncio.run(run(args))
