"""Convert a WarpInfer legacy FP32 or NVM1 checkpoint to row-wise INT8 (NVQ1)."""

import argparse
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory


def write_matrix(src, dst, name, rows, columns):
    floats = struct.Struct(f'<{columns}f')
    signed_bytes = struct.Struct(f'<{columns}b')
    scales = bytearray(rows * 4)
    for row in range(rows):
        values = floats.unpack(src.read(floats.size))
        if not all(map(math.isfinite, values)):
            raise ValueError(f'{name}: non-finite weight in row {row}')
        peak = max(map(abs, values))
        if peak:
            scale = max(peak / 127, 2.0 ** -149)
            dst.write(signed_bytes.pack(*(round(value / scale) for value in values)))
            struct.pack_into('<f', scales, row * 4, scale)
        else:
            dst.write(bytes(columns))
    dst.write(bytes((-rows * columns) % 4))
    dst.write(scales)


def convert(src, dst):
    magic = src.read(4)
    if magic == b'NVQ1':
        raise ValueError('input is already an NVQ1 checkpoint')
    moe = magic == b'NVM1'
    if not moe:
        src.seek(0)
    header = src.read(28)
    d, h, layers, heads, kv_heads, vocab, context = struct.unpack('<7i', header)
    if (min(d, h, layers, heads, kv_heads, context) <= 0 or
            not 259 <= abs(vocab) <= 2**31 - 1 or d % heads or
            (d // heads) % 2 or heads % kv_heads):
        raise ValueError('invalid FP32 model configuration')

    experts, epsilon, theta = struct.unpack('<i2f', src.read(12)) if moe else (0, 1e-5, 10000)
    if moe and (not 2 <= experts <= 32 or not math.isfinite(epsilon) or epsilon <= 0 or
                not math.isfinite(theta) or theta <= 0):
        raise ValueError('invalid NVM1 expert count or RMSNorm/RoPE configuration')
    dst.write(b'NVQ1' + header + struct.pack('<i2f', experts, epsilon, theta))

    kv = d // heads * kv_heads
    expert_layers = layers * max(1, experts)
    tensors = [
        ('embedding', abs(vocab), d, 'int8'),
        ('att_norm', layers, d, 'f32'),
        ('wq', layers * d, d, 'int8'),
        ('wk', layers * kv, d, 'int8'),
        ('wv', layers * kv, d, 'int8'),
        ('wo', layers * d, d, 'int8'),
        ('ffn_norm', layers, d, 'f32'),
    ]
    if moe:
        tensors.append(('router', expert_layers, d, 'f32'))
    tensors.extend([
        ('w1', expert_layers * h, d, 'int8'),
        ('w2', expert_layers * d, h, 'int8'),
        ('w3', expert_layers * h, d, 'int8'),
        ('final_norm', 1, d, 'f32'),
    ])
    if not moe:
        tensors.append(('legacy RoPE tables', context, d // heads, 'skip'))
    if vocab < 0:
        tensors.append(('classifier', -vocab, d, 'int8'))

    size = os.fstat(src.fileno()).st_size
    for name, rows, cols, mode in tensors:
        length = rows * cols * 4
        if length > size - src.tell():
            raise ValueError(f'truncated checkpoint at {name}')
        if mode == 'int8':
            write_matrix(src, dst, name, rows, cols)
        elif mode == 'skip':
            src.seek(length, os.SEEK_CUR)
        else:
            while length:
                chunk = src.read(min(length, 1024 * 1024))
                if not chunk:
                    raise ValueError(f'truncated checkpoint at {name}')
                dst.write(chunk)
                length -= len(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error('source and output must be different files')
    try:
        with args.source.open('rb') as src, TemporaryDirectory(dir=args.output.parent) as tmp:
            partial = Path(tmp) / 'model.nvq'
            with partial.open('wb') as dst:
                convert(src, dst)
            partial.replace(args.output)
    except (OSError, ValueError, struct.error) as error:
        parser.exit(1, f'Quantization failed: {error}\n')
    original, quantized = args.source.stat().st_size, args.output.stat().st_size
    print(f'{args.output}: {original:,} -> {quantized:,} bytes ({quantized / original:.1%})')


if __name__ == '__main__':
    main()
