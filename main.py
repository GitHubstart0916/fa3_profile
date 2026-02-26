from flash_attn_interface import flash_attn_with_kvcache
# from sgl_kernel.flash_attn import flash_attn_with_kvcache
import torch
import torch.nn.functional as F

batch_size = 1
num_heads = 32
num_kv_heads = 2
q_len = 8192
num_q_tokens = batch_size * q_len
kv_len = 8192
head_dim = 128
block_size = 1
num_blocks = batch_size * kv_len // block_size
q = torch.randn(num_q_tokens, num_heads, head_dim, dtype=torch.bfloat16).cuda()
# All 1.0 q
# q = torch.randn(num_q_tokens, num_heads, head_dim, dtype=torch.bfloat16).cuda()
# All 1.0 key_cache
key_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.bfloat16).cuda()
# All 1.0 value_cache
# value_cache = torch.ones(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.bfloat16).cuda()
value_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.bfloat16).cuda()
page_table = torch.arange(num_blocks, dtype=torch.int32).cuda()
cache_seqlens = torch.full((batch_size,), kv_len, dtype=torch.int32).cuda()
cu_seqlens_q = torch.arange(batch_size + 1, dtype=torch.int32).cuda()
# cu_seqlens_q = torch.zeros((batch_size + 1), dtype=torch.int32).cuda()
cu_seqlens_q[1] = q_len
cu_seqlens_k = F.pad(cache_seqlens.cumsum(dim=0), (1, 0)).cuda()
# cu_seqlens_k = torch.zeros((batch_size + 1), dtype=torch.int32).cuda()
# cu_seqlens_k[1] = kv_len
softmax_scale = 1.0 / (head_dim ** 0.5)
window_size = (-1, -1)

# q_reshape = q.reshape(batch_size, q_len, num_heads, head_dim).transpose(1, 2).contiguous()
# k_reshape = key_cache.reshape(batch_size, kv_len, num_kv_heads, head_dim).transpose(1, 2).contiguous()
# v_reshape = value_cache.reshape(batch_size, kv_len, num_kv_heads, head_dim).transpose(1, 2).contiguous()
# golden = F.scaled_dot_product_attention(q_reshape, k_reshape, v_reshape, scale=softmax_scale, enable_gqa=True, is_causal=True).transpose(1, 2).reshape(num_q_tokens, num_heads, head_dim).contiguous()

#using torch.profiler to profile this code

torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()

prefill_res = flash_attn_with_kvcache(
    q=q,
    k_cache=key_cache,
    v_cache=value_cache,
    page_table=page_table.reshape(batch_size, -1),
    cache_seqlens=cache_seqlens,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_k_new=cu_seqlens_k,
    max_seqlen_q=q_len,
    softmax_scale=softmax_scale,
    causal=True,
    window_size=window_size,
    softcap=0.0,
    k_descale=None,
    v_descale=None,
    return_softmax_lse=False,
)

torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()


batch_size = 8192*2
num_heads = 16
num_kv_heads = 1
q_len = 1
cache_seqlens = torch.arange(kv_len, dtype=torch.int32).cuda() + 1
cache_seqlens = cache_seqlens.repeat_interleave(2, dim=0)
cu_seqlens_k = F.pad(cache_seqlens.cumsum(dim=0), (1, 0)).cuda()
cu_seqlens_q = torch.arange(batch_size + 1, dtype=torch.int32).cuda()
q = q.reshape(batch_size, num_heads, head_dim)

page_table = page_table.reshape(1, -1)
page_table_decode = torch.full((batch_size, num_blocks), -1, dtype=torch.int32).cuda()
for j in range(num_blocks):
    page_table_decode[j*2:j*2+1, :j+1] = page_table[0, :j+1] * 2
    page_table_decode[j*2+1:j*2+2, :j+1] = page_table[0, :j+1] * 2 + 1

key_cache = key_cache.reshape(num_blocks * 2, block_size, num_kv_heads, head_dim)
value_cache = value_cache.reshape(num_blocks * 2, block_size, num_kv_heads, head_dim)

torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()

decode_res = flash_attn_with_kvcache(
    q=q,
    k_cache=key_cache,
    v_cache=value_cache,
    page_table=page_table_decode,
    cache_seqlens=cache_seqlens,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_k_new=cu_seqlens_k,
    max_seqlen_q=q_len,
    softmax_scale=softmax_scale,
    causal=False,
    window_size=window_size,
    softcap=0.0,
    k_descale=None,
    v_descale=None,
    return_softmax_lse=False,
)

torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()

decode_res = decode_res.reshape(prefill_res.shape)

assert torch.allclose(prefill_res, decode_res, rtol=1e-2, atol=1e-2), (
    f"Outputs differ. Max abs diff: {(prefill_res - decode_res).abs().max().item()}"
)