"""Export a supported Mixtral checkpoint to NVM1, or generate with its tokenizer."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile


def export(source, target):
    import numpy as np
    from safetensors import safe_open

    cfg = json.loads((source / 'config.json').read_text())
    d = cfg['hidden_size']
    hidden = cfg['intermediate_size']
    layers = cfg['num_hidden_layers']
    heads = cfg['num_attention_heads']
    kv_heads = cfg['num_key_value_heads']
    experts = cfg['num_local_experts']
    vocab = cfg['vocab_size']
    context = cfg['max_position_embeddings']
    tied = cfg['tie_word_embeddings']
    head_dim = d // heads
    if (cfg['model_type'] != 'mixtral' or cfg['hidden_act'] != 'silu' or
            cfg['num_experts_per_tok'] != 2 or not 2 <= experts <= 32 or
            cfg['bos_token_id'] != 1 or cfg['eos_token_id'] != 2 or cfg.get('rope_scaling') or
            (cfg.get('sliding_window') or context) < context or
            (cfg.get('head_dim') or head_dim) != head_dim or
            d % heads or head_dim % 2 or heads % kv_heads):
        raise ValueError('unsupported Mixtral configuration for NVM1')

    prefix = [f'model.layers.{i}.' for i in range(layers)]
    kv = kv_heads * head_dim
    header = struct.pack('<4s8i2f', b'NVM1', d, hidden, layers, heads, kv_heads,
                         vocab if tied else -vocab, context, experts,
                         cfg['rms_norm_eps'], cfg['rope_theta'])
    with safe_open(source / 'model.safetensors', framework='numpy') as weights:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
            temporary = Path(output.name)
            def write(key, shape, rope_heads=0):
                values = weights.get_tensor(key)
                if values.shape != shape:
                    raise ValueError(f'{key}: expected {shape}, got {values.shape}')
                if rope_heads:
                    # The HF kernel rotates split halves. NVM1 rotates adjacent pairs.
                    values = values.reshape(rope_heads, 2, head_dim // 2, d).transpose(0, 2, 1, 3)
                np.asarray(values, dtype='<f4', order='C').tofile(output)

            try:
                output.write(header)
                output.flush()
                write('model.embed_tokens.weight', (vocab, d))
                for suffix, shape, rope_heads in [
                    ('input_layernorm.weight', (d,), 0),
                    ('self_attn.q_proj.weight', (d, d), heads),
                    ('self_attn.k_proj.weight', (kv, d), kv_heads),
                    ('self_attn.v_proj.weight', (kv, d), 0),
                    ('self_attn.o_proj.weight', (d, d), 0),
                    ('post_attention_layernorm.weight', (d,), 0),
                    ('block_sparse_moe.gate.weight', (experts, d), 0),
                ]:
                    for layer in prefix:
                        write(layer + suffix, shape, rope_heads)
                for name, shape in [('w1', (hidden, d)), ('w2', (d, hidden)), ('w3', (hidden, d))]:
                    for layer in prefix:
                        for expert in range(experts):
                            write(f'{layer}block_sparse_moe.experts.{expert}.{name}.weight', shape)
                write('model.norm.weight', (d,))
                if not tied:
                    write('lm_head.weight', (vocab, d))
                output.close()
                temporary.replace(target)
            finally:
                output.close()
                temporary.unlink(missing_ok=True)
    print(f'Exported {target}')


def generate(binary, model, tokenizer_path, prompt, runtime_args):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokens = tokenizer.encode(prompt).ids
    result = subprocess.run([str(binary.resolve()), str(model), *runtime_args, '--input-ids', '-i',
                             ' '.join(map(str, tokens))],
                            check=True, text=True, stdout=subprocess.PIPE)
    generated = [int(token) for token in result.stdout.split()[1:]]
    print(tokenizer.decode(tokens + generated))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    convert = commands.add_parser('export')
    convert.add_argument('source', type=Path)
    convert.add_argument('target', type=Path)
    run = commands.add_parser('generate')
    run.add_argument('binary', type=Path)
    run.add_argument('model', type=Path)
    run.add_argument('tokenizer', type=Path)
    run.add_argument('prompt')
    run.add_argument('runtime_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == 'export':
        export(args.source, args.target)
    else:
        generate(args.binary, args.model, args.tokenizer, args.prompt, args.runtime_args)


if __name__ == '__main__':
    main()
