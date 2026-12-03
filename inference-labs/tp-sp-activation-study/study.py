"""Compare TP-only and TP + sequence parallel forward execution on two CPU processes."""

import json
import multiprocessing as mp
import platform
import traceback

import numpy as np


def rms_norm(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)


def local_mlp(x, up, down):
    return np.maximum(x @ up, 0) @ down


def exchange(conn, rank, outgoing):
    # Opposite ordering avoids pipe backpressure deadlock for large messages.
    if rank == 0:
        conn.send(outgoing)
        return conn.recv()
    incoming = conn.recv()
    conn.send(outgoing)
    return incoming


def forward(rank, conn, residual, up, down, sequence_parallel):
    with conn:
        normalized = rms_norm(residual)
        if sequence_parallel:
            peer = exchange(conn, rank, normalized)
            normalized = np.concatenate((normalized, peer) if rank == 0 else (peer, normalized))
        partial = local_mlp(normalized, up, down)
        if sequence_parallel:
            chunks = np.split(partial, 2)
            reduced = chunks[rank] + exchange(conn, rank, chunks[1 - rank])
        else:
            reduced = partial + exchange(conn, rank, partial)
        output = residual + reduced
        return output, residual.nbytes, output.nbytes


def worker(result_pipe, *args):
    with result_pipe:
        try:
            result_pipe.send((True, forward(*args)))
        except Exception:
            result_pipe.send((False, traceback.format_exc()))


def trial(tokens, seed):
    width, hidden = 128, 512
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((tokens, width), dtype=np.float32)
    up = rng.standard_normal((width, hidden), dtype=np.float32) / np.float32(np.sqrt(width))
    down = rng.standard_normal((hidden, width), dtype=np.float32) / np.float32(np.sqrt(hidden))
    oracle = x + local_mlp(rms_norm(x), up, down)
    row = {"tokens": tokens, "seed": seed}
    for mode in ("tp", "tp_sp"):
        sp = mode == "tp_sp"
        endpoints = mp.Pipe()
        inputs = np.split(x, 2) if sp else [x, x]
        children = []
        results = []
        try:
            for rank, (up_i, down_i) in enumerate(zip(np.split(up, 2, axis=1), np.split(down, 2))):
                receiver, sender = mp.Pipe(duplex=False)
                child = mp.get_context("spawn").Process(
                    target=worker, args=(sender, rank, endpoints[rank], inputs[rank], up_i, down_i, sp)
                )
                child.start()
                sender.close()
                children.append((child, receiver))
            for child, receiver in children:
                if not receiver.poll(60):
                    raise TimeoutError("CPU rank timed out")
                good, result = receiver.recv()
                if not good:
                    raise RuntimeError(result)
                results.append(result)
        finally:
            for conn in endpoints:
                conn.close()
            for child, receiver in children:
                receiver.close()
                child.join(1)
                if child.is_alive():
                    child.terminate()
                    child.join()
        outputs = [result[0] for result in results]
        if not sp:
            np.testing.assert_array_equal(outputs[0], outputs[1])
        actual = np.concatenate(outputs) if sp else outputs[0]
        np.testing.assert_allclose(actual, oracle, atol=1e-5, rtol=1e-5)
        row[mode] = {
            "input_residual_bytes_by_rank": [r[1] for r in results],
            "output_residual_bytes_by_rank": [r[2] for r in results],
            "max_abs_error_vs_dense": float(np.max(np.abs(actual - oracle))),
        }
    return row


if __name__ == "__main__":
    runs = [trial(tokens, seed) for tokens in (128, 512, 1024) for seed in (7, 19, 41)]
    print(json.dumps({"python": platform.python_version(), "numpy": np.__version__, "runs": runs}, indent=2))
