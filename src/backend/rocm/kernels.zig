//! Pure-Zig AMDGPU Wave32 compute kernels for RDNA2 (`amdgcn-amdhsa-none`, e.g. `-mcpu=gfx1030`).
//! Compiled directly by `build.zig` with zero ROCm SDK dependency and loaded at runtime via `amdhip64`.
//!
//! Covers all 15 GGUF tensor formats (`F32`, `F16` via `fdot2`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`,
//! `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) plus fused Wave32
//! transformer ops for Llama, Qwen2/3, Gemma 3, and Gemma 4 (including SWA ring buffer, sandwich
//! norms, weightless V-norm, GeGLU, softcap, generalized Flash-Prefill, Split-KV decode, and
//! indirect-pos kernels for zero-recapture HIP Graphs).

extern fn @"llvm.amdgcn.sdot4"(a: i32, b: i32, c: i32, clamp: bool) i32;
extern fn @"llvm.amdgcn.fdot2"(a: @Vector(2, f16), b: @Vector(2, f16), c: f32, clamp: bool) f32;
extern fn @"llvm.amdgcn.perm"(hi: u32, lo: u32, sel: u32) u32;
extern fn @"llvm.amdgcn.update.dpp.i32"(old: i32, src: i32, dpp_ctrl: i32, row_mask: i32, bank_mask: i32, bound_ctrl: bool) i32;
extern fn @"llvm.amdgcn.readlane"(src: i32, lane: i32) i32;
extern fn @"llvm.amdgcn.ds.bpermute"(addr: i32, src: i32) i32;
extern fn @"llvm.amdgcn.s.barrier"() void;

const Q8_1_Block = extern struct {
    d: f32,
    s: f32,
    q: [8]u32,
};

inline fn sdot4(a: u32, b: u32, acc: i32) i32 {
    return @"llvm.amdgcn.sdot4"(@bitCast(a), @bitCast(b), acc, false);
}

inline fn fdot2(a: @Vector(2, f16), b: @Vector(2, f16), acc: f32) f32 {
    return @"llvm.amdgcn.fdot2"(a, b, acc, false);
}

inline fn packF16x2(a: f32, b: f32) @Vector(2, f16) {
    return .{ @floatCast(a), @floatCast(b) };
}

inline fn u32ToF16x2(v: u32) @Vector(2, f16) {
    return @bitCast(v);
}

inline fn f16x2ToU32(v: @Vector(2, f16)) u32 {
    return @bitCast(v);
}

/// RDNA2 memory-ordered workgroup barrier: waits for outstanding LDS writes (`lgkmcnt(0)`)
/// and uses the LLVM `s.barrier` intrinsic so `SIInsertWaitcnts` tracks it properly.
inline fn barrier() void {
    asm volatile ("s_waitcnt lgkmcnt(0)" ::: .{ .memory = true });
    @"llvm.amdgcn.s.barrier"();
}

/// RDNA2 hardware DPP wave32 sum reduction (zero LDS traffic, broadcasts scalar result to all 32 lanes).
inline fn waveReduceSum32(val: f32) f32 {
    var v = val;
    inline for (.{ 0x111, 0x112, 0x114, 0x118 }) |ctrl| {
        const other: f32 = @bitCast(@"llvm.amdgcn.update.dpp.i32"(0, @bitCast(v), ctrl, 0xf, 0xf, true));
        v += other;
    }
    const lo: f32 = @bitCast(@"llvm.amdgcn.readlane"(@bitCast(v), 15));
    const hi: f32 = @bitCast(@"llvm.amdgcn.readlane"(@bitCast(v), 31));
    return lo + hi;
}

/// RDNA2 hardware DPP wave32 max reduction (zero LDS traffic, broadcasts scalar result to all 32 lanes).
inline fn waveReduceMax32(val: f32) f32 {
    var v = val;
    inline for (.{ 0x111, 0x112, 0x114, 0x118 }) |ctrl| {
        const bits: i32 = @bitCast(v);
        const other: f32 = @bitCast(@"llvm.amdgcn.update.dpp.i32"(bits, bits, ctrl, 0xf, 0xf, false));
        if (other > v) v = other;
    }
    const lo: f32 = @bitCast(@"llvm.amdgcn.readlane"(@bitCast(v), 15));
    const hi: f32 = @bitCast(@"llvm.amdgcn.readlane"(@bitCast(v), 31));
    return if (hi > lo) hi else lo;
}

inline fn loadU16A2(p: [*]addrspace(.global) const u8, off: usize) u16 {
    return @as(*align(2) addrspace(.global) const u16, @ptrCast(@alignCast(p + off))).*;
}

inline fn loadU32A2(p: [*]addrspace(.global) const u8, off: usize) u32 {
    return @as(*align(2) addrspace(.global) const u32, @ptrCast(@alignCast(p + off))).*;
}

inline fn loadU32x2A2(p: [*]addrspace(.global) const u8, off: usize) @Vector(2, u32) {
    return @as(*align(2) addrspace(.global) const @Vector(2, u32), @ptrCast(@alignCast(p + off))).*;
}

inline fn loadU32A4(p: [*]addrspace(.global) const u8, off: usize) u32 {
    return @as(*align(4) addrspace(.global) const u32, @ptrCast(@alignCast(p + off))).*;
}

inline fn loadU32x2A4(p: [*]addrspace(.global) const u8, off: usize) @Vector(2, u32) {
    return @as(*align(4) addrspace(.global) const @Vector(2, u32), @ptrCast(@alignCast(p + off))).*;
}

inline fn loadU32x4A4(p: [*]addrspace(.global) const u8, off: usize) @Vector(4, u32) {
    return @as(*align(4) addrspace(.global) const @Vector(4, u32), @ptrCast(@alignCast(p + off))).*;
}

inline fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn sub32Bytes(x: u32) u32 {
    return (x +% 0x60606060) ^ 0x80808080;
}

/// 2-instruction spread of bits `[3:0]` into bytes `[0x01010101]` for Q5_0/Q5_1 `qh`.
inline fn spread4Bits(bits: u32) u32 {
    return ((bits & 0x0F) *% 0x00204081) & 0x01010101;
}

/// 6-instruction hardware `v_perm_b32` LUT unpack for 8 packed IQ4_NL/IQ4_XS nibbles.
inline fn unpackIq4Pair(q4: u32) struct { lo: u32, hi: u32 } {
    const q_odd = q4 >> 4;
    const sel_e = q4 & 0x07070707;
    const sel_o = q_odd & 0x07070707;
    const el = @"llvm.amdgcn.perm"(0xF6EADDCF, 0xBFAD9881, sel_e);
    const ol = @"llvm.amdgcn.perm"(0xF6EADDCF, 0xBFAD9881, sel_o);
    const eh = @"llvm.amdgcn.perm"(0x71594535, 0x26190D01, sel_e);
    const oh = @"llvm.amdgcn.perm"(0x71594535, 0x26190D01, sel_o);
    return .{
        .lo = @"llvm.amdgcn.perm"(eh, el, 0x03020100 | ((q4 & 0x08080808) >> 1)),
        .hi = @"llvm.amdgcn.perm"(oh, ol, 0x03020100 | ((q_odd & 0x08080808) >> 1)),
    };
}

inline fn scaleMinK4PairA2(scales: [*]addrspace(.global) const u8, chunk: u32) struct { sc0: u32, sc1: u32, mn0: u32, mn1: u32 } {
    const jm = chunk & 1;
    const w0: u32 = loadU16A2(scales, @as(usize, jm) * 2);
    const w2: u32 = loadU16A2(scales, @as(usize, jm + 2) * 2);
    const w4: u32 = loadU16A2(scales, @as(usize, jm + 4) * 2);
    const hi: u32 = if (chunk >= 2) 0xFFFF else 0;
    const sc_pair = ((w0 & 0x3F3F) & ~hi) | (((w4 & 0x0F0F) | ((w0 & 0xC0C0) >> 2)) & hi);
    const mn_pair = ((w2 & 0x3F3F) & ~hi) | ((((w4 >> 4) & 0x0F0F) | ((w2 & 0xC0C0) >> 2)) & hi);
    return .{
        .sc0 = sc_pair & 0xFF,
        .sc1 = sc_pair >> 8,
        .mn0 = mn_pair & 0xFF,
        .mn1 = mn_pair >> 8,
    };
}

inline fn scaleK3(scales: [*]addrspace(.global) const u8, is: usize) i32 {
    const lo: u8 = if (is < 8) (scales[is] & 0x0F) else (scales[is - 8] >> 4);
    const hi: u8 = (scales[8 + (is % 4)] >> @as(u3, @intCast(2 * (is / 4)))) & 3;
    return @as(i32, lo | (hi << 4)) - 32;
}

inline fn storeResult(out: [*]addrspace(.global) f32, idx: usize, val: f32, accumulate: u32, scale: f32) void {
    const scaled = val * scale;
    if (accumulate != 0) {
        out[idx] += scaled;
    } else {
        out[idx] = scaled;
    }
}

inline fn storeQ8Block32(v: f32, lane: u32, dst: [*]addrspace(.global) Q8_1_Block, idx: usize) void {
    const amax = waveReduceMax32(@abs(v));
    const sum_x = waveReduceSum32(v);
    const d = amax / 127.0;
    const id = if (amax > 0.0) 127.0 / amax else 0.0;
    var qi: i32 = @intFromFloat(@round(v * id));
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    const dst_bytes: [*]addrspace(.global) u8 = @ptrCast(&dst[idx].q);
    dst_bytes[lane] = @bitCast(@as(i8, @intCast(qi)));
    if (lane == 0) {
        dst[idx].d = d;
        dst[idx].s = sum_x;
    }
}

// ---------------------------------------------------------------------------
// Core fused Wave32 activation / norm / bias / softcap kernels

var lds_rms8: [8]f32 addrspace(.shared) = undefined;

/// Quantize FP32 activation matrix `x[ntok][cols]` into `Q8_1_Block[ntok][cols/32]`.
/// Grid: `(cols / 32, ntok, 1)`, Block: `(32, 1, 1)` (0 barriers).
pub export fn quantize_q8_1(
    x: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) Q8_1_Block,
    cols: u32,
) callconv(.kernel) void {
    const b: u32 = @intCast(@workGroupId(0));
    const t: usize = @workGroupId(1);
    const lane: u32 = @intCast(@workItemId(0));
    const nb = cols / 32;
    const v = x[t * @as(usize, cols) + @as(usize, b) * 32 + @as(usize, lane)];
    storeQ8Block32(v, lane, out, t * @as(usize, nb) + @as(usize, b));
}

/// Fused 8-wave RMSNorm + Q8_1 quantization (`dim % 32 == 0`, optional `src_off_f32`).
/// Grid: `(ntok, 1, 1)`, Block: `(32, 8, 1)`.
pub export fn rmsnorm_q8_1(
    src: [*]addrspace(.global) const f32,
    w: [*]addrspace(.global) const f32,
    dst_f32: [*]addrspace(.global) f32,
    dst_q8: [*]addrspace(.global) Q8_1_Block,
    src_off_f32: u32,
    dim: u32,
    eps: f32,
) callconv(.kernel) void {
    const tok: usize = @workGroupId(0);
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const nb = dim / 32;
    const src_base = @as(usize, src_off_f32) + tok * @as(usize, dim);
    const dst_base = tok * @as(usize, dim);
    const q_base = tok * @as(usize, nb);

    var ss: f32 = 0.0;
    var b: u32 = wy;
    while (b < nb) : (b += 8) {
        const v = src[src_base + @as(usize, b) * 32 + lane];
        ss += v * v;
    }
    const wss = waveReduceSum32(ss);
    if (lane == 0) lds_rms8[wy] = wss;
    barrier();
    var tot_ss: f32 = 0.0;
    inline for (0..8) |i| tot_ss += lds_rms8[i];
    const inv = 1.0 / @sqrt(tot_ss / @as(f32, @floatFromInt(dim)) + eps);

    b = wy;
    while (b < nb) : (b += 8) {
        const idx = @as(usize, b) * 32 + lane;
        const nv = src[src_base + idx] * inv * w[idx];
        dst_f32[dst_base + idx] = nv;
        storeQ8Block32(nv, lane, dst_q8, q_base + b);
    }
}

/// Plain 8-wave RMSNorm (supports any `dim`, optional `src_off_f32`).
/// Grid: `(ntok, 1, 1)`, Block: `(32, 8, 1)`.
pub export fn rmsnorm_f32(
    src: [*]addrspace(.global) const f32,
    w: [*]addrspace(.global) const f32,
    dst: [*]addrspace(.global) f32,
    src_off_f32: u32,
    dim: u32,
    eps: f32,
) callconv(.kernel) void {
    const tok: usize = @workGroupId(0);
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const tid: u32 = wy * 32 + lane;
    const src_base = @as(usize, src_off_f32) + tok * @as(usize, dim);
    const dst_base = tok * @as(usize, dim);

    var ss: f32 = 0.0;
    var i: u32 = tid;
    while (i < dim) : (i += 256) {
        const v = src[src_base + i];
        ss += v * v;
    }
    const wss = waveReduceSum32(ss);
    if (lane == 0) lds_rms8[wy] = wss;
    barrier();
    var tot_ss: f32 = 0.0;
    inline for (0..8) |k| tot_ss += lds_rms8[k];
    const inv = 1.0 / @sqrt(tot_ss / @as(f32, @floatFromInt(dim)) + eps);

    var j: u32 = tid;
    while (j < dim) : (j += 256) {
        dst[dst_base + j] = src[src_base + j] * inv * w[j];
    }
}

/// Fused Gemma 3/4 sandwich residual: `x += rmsnorm(tmp) * w_post`, then `dst = rmsnorm(x) * w_next` (+ Q8_1).
/// Grid: `(ntok, 1, 1)`, Block: `(32, 8, 1)`, requires `dim % 32 == 0`.
pub export fn post_norm_add_rmsnorm_q8(
    x: [*]addrspace(.global) f32,
    tmp: [*]addrspace(.global) const f32,
    w_post: [*]addrspace(.global) const f32,
    w_next: [*]addrspace(.global) const f32,
    dst_f32: [*]addrspace(.global) f32,
    dst_q8: [*]addrspace(.global) Q8_1_Block,
    dim: u32,
    eps: f32,
) callconv(.kernel) void {
    const tok: usize = @workGroupId(0);
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const tid: u32 = wy * 32 + lane;
    const nb = dim / 32;
    const base = tok * @as(usize, dim);
    const q_base = tok * @as(usize, nb);

    // Pass 1: RMSNorm factor of `tmp`
    var ss_tmp: f32 = 0.0;
    var i: u32 = tid;
    while (i < dim) : (i += 256) {
        const v = tmp[base + i];
        ss_tmp += v * v;
    }
    const wss_tmp = waveReduceSum32(ss_tmp);
    if (lane == 0) lds_rms8[wy] = wss_tmp;
    barrier();
    var tot_tmp: f32 = 0.0;
    inline for (0..8) |k| tot_tmp += lds_rms8[k];
    const inv_tmp = 1.0 / @sqrt(tot_tmp / @as(f32, @floatFromInt(dim)) + eps);

    // Pass 2: Residual add `x += tmp * inv_tmp * w_post` and accumulate `ss_x`
    var ss_x: f32 = 0.0;
    var j: u32 = tid;
    while (j < dim) : (j += 256) {
        const xn = x[base + j] + tmp[base + j] * inv_tmp * w_post[j];
        x[base + j] = xn;
        ss_x += xn * xn;
    }
    const wss_x = waveReduceSum32(ss_x);
    barrier(); // ensure all waves finished reading lds_rms8 from pass 1
    if (lane == 0) lds_rms8[wy] = wss_x;
    barrier();
    var tot_x: f32 = 0.0;
    inline for (0..8) |k| tot_x += lds_rms8[k];
    const inv_x = 1.0 / @sqrt(tot_x / @as(f32, @floatFromInt(dim)) + eps);

    // Pass 3: Next pre-norm + fused Q8_1 quantization
    var b: u32 = wy;
    while (b < nb) : (b += 8) {
        const idx = @as(usize, b) * 32 + lane;
        const nv = x[base + idx] * inv_x * w_next[idx];
        dst_f32[base + idx] = nv;
        storeQ8Block32(nv, lane, dst_q8, q_base + b);
    }
}

/// Fused Gemma 3/4 sandwich post-norm + residual add: `x += rmsnorm(tmp, post_w)`.
/// Grid: `(ntok, 1, 1)`, Block: `(32, 8, 1)`.
pub export fn post_norm_add(
    x: [*]addrspace(.global) f32,
    tmp: [*]addrspace(.global) const f32,
    w: [*]addrspace(.global) const f32,
    dim: u32,
    eps: f32,
) callconv(.kernel) void {
    const tok: usize = @workGroupId(0);
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const tid: u32 = wy * 32 + lane;
    const base = tok * @as(usize, dim);

    var ss: f32 = 0.0;
    var i: u32 = tid;
    while (i < dim) : (i += 256) {
        const v = tmp[base + i];
        ss += v * v;
    }
    const wss = waveReduceSum32(ss);
    if (lane == 0) lds_rms8[wy] = wss;
    barrier();
    var tot_ss: f32 = 0.0;
    inline for (0..8) |k| tot_ss += lds_rms8[k];
    const inv = 1.0 / @sqrt(tot_ss / @as(f32, @floatFromInt(dim)) + eps);

    var j: u32 = tid;
    while (j < dim) : (j += 256) {
        x[base + j] += tmp[base + j] * inv * w[j];
    }
}

/// Per-head RMSNorm in-place (Wave32 DPP, 0 barriers; `has_weight == 0` for Gemma 4 weightless V-norm).
/// Grid: `(ntok * n_heads, 1, 1)`, Block: `(32, 1, 1)`.
pub export fn rmsnorm_heads(
    x: [*]addrspace(.global) f32,
    w: [*]addrspace(.global) const f32,
    head_dim: u32,
    eps: f32,
    has_weight: u32,
) callconv(.kernel) void {
    const bh: u32 = @intCast(@workGroupId(0));
    const lane: u32 = @intCast(@workItemId(0));
    const base = @as(usize, bh) * @as(usize, head_dim);

    var ss: f32 = 0.0;
    var i: u32 = lane;
    while (i < head_dim) : (i += 32) {
        const v = x[base + i];
        ss += v * v;
    }
    const total = waveReduceSum32(ss);
    const inv = 1.0 / @sqrt(total / @as(f32, @floatFromInt(head_dim)) + eps);
    var j: u32 = lane;
    while (j < head_dim) : (j += 32) {
        const nv = x[base + j] * inv;
        x[base + j] = if (has_weight != 0) nv * w[j] else nv;
    }
}

/// Broadcast bias add: `x[t][d] += bias[d]`.
/// Grid: `((dim + 63) / 64, ntok, 1)`, Block: `(64, 1, 1)`.
pub export fn add_bias_rows(
    x: [*]addrspace(.global) f32,
    bias: [*]addrspace(.global) const f32,
    dim: u32,
) callconv(.kernel) void {
    const d: u32 = @intCast(@workGroupId(0) * @workGroupSize(0) + @workItemId(0));
    if (d >= dim) return;
    const tok: usize = @workGroupId(1);
    x[tok * @as(usize, dim) + d] += bias[d];
}

inline fn siluOrGelu(g: f32, is_gelu: u32) f32 {
    if (is_gelu != 0) {
        if (g <= -10.0) return 0.0;
        if (g >= 10.0) return g;
        const k0: f32 = 1.5957691216057307; // 2 * sqrt(2 / pi)
        const k1: f32 = 0.044715;
        return g / (1.0 + @exp(-k0 * g * (1.0 + k1 * g * g)));
    }
    if (g < -88.0) return 0.0;
    return g / (1.0 + @exp(-g));
}

/// Fused Wave32 SiLU/GeLU-mul + Q8_1 quantization (`dim % 32 == 0`, 0 barriers).
/// Grid: `(dim / 32, ntok, 1)`, Block: `(32, 1, 1)`.
pub export fn silu_gelu_mul_q8_1(
    g: [*]addrspace(.global) const f32,
    u: [*]addrspace(.global) const f32,
    out_f32: [*]addrspace(.global) f32,
    out_q8: [*]addrspace(.global) Q8_1_Block,
    dim: u32,
    is_gelu: u32,
) callconv(.kernel) void {
    const b: u32 = @intCast(@workGroupId(0));
    const tok: usize = @workGroupId(1);
    const lane: u32 = @intCast(@workItemId(0));
    const nb = dim / 32;
    const idx = tok * @as(usize, dim) + @as(usize, b) * 32 + lane;
    const v = siluOrGelu(g[idx], is_gelu) * u[idx];
    out_f32[idx] = v;
    storeQ8Block32(v, lane, out_q8, tok * @as(usize, nb) + b);
}

/// Plain SiLU/GeLU-mul (any `dim`).
/// Grid: `((n + 63) / 64, 1, 1)`, Block: `(64, 1, 1)`.
pub export fn silu_gelu_mul(
    g: [*]addrspace(.global) f32,
    u: [*]addrspace(.global) const f32,
    n: u32,
    is_gelu: u32,
) callconv(.kernel) void {
    const tid: u32 = @intCast(@workGroupId(0) * @workGroupSize(0) + @workItemId(0));
    if (tid < n) g[tid] = siluOrGelu(g[tid], is_gelu) * u[tid];
}

/// Gemma 4 final logit softcapping: `logits[i] = cap * tanh(logits[i] / cap)`.
/// Grid: `((n + 63) / 64, 1, 1)`, Block: `(64, 1, 1)`.
pub export fn softcap_inplace(
    logits: [*]addrspace(.global) f32,
    n: u32,
    cap: f32,
) callconv(.kernel) void {
    const tid: u32 = @intCast(@workGroupId(0) * @workGroupSize(0) + @workItemId(0));
    if (tid >= n) return;
    const z = logits[tid] / cap;
    const t: f32 = if (z >= 10.0) 1.0 else if (z <= -10.0) -1.0 else blk: {
        const e = @exp(-2.0 * @abs(z));
        const mag = (1.0 - e) / (1.0 + e);
        break :blk if (z < 0.0) -mag else mag;
    };
    logits[tid] = cap * t;
}

// ---------------------------------------------------------------------------
// RoPE, FP16 KV Cache (with SWA ring-buffer), and Attention (fdot2 / Flash-Prefill / Split-KV)

inline fn ropeImpl(
    v: [*]addrspace(.global) f32,
    inv_freq: [*]addrspace(.global) const f32,
    head_dim: u32,
    n_heads: u32,
    n_rot: u32,
    pos0: u32,
    neox: u32,
) void {
    const h: usize = @workGroupId(0);
    if (h >= n_heads) return;
    const t: usize = @workGroupId(1);
    const lane: u32 = @intCast(@workItemId(0));
    const half = n_rot / 2;
    const base = (t * @as(usize, n_heads) + h) * @as(usize, head_dim);
    const pos: f32 = @floatFromInt(pos0 + @as(u32, @intCast(t)));

    var i: u32 = lane;
    while (i < half) : (i += 32) {
        const angle = pos * inv_freq[i];
        const c = @cos(angle);
        const s = @sin(angle);
        const ia: usize = if (neox != 0) i else 2 * i;
        const ib: usize = if (neox != 0) i + half else 2 * i + 1;
        const a = v[base + ia];
        const b = v[base + ib];
        v[base + ia] = a * c - b * s;
        v[base + ib] = a * s + b * c;
    }
}

pub export fn rope_inplace(v: [*]addrspace(.global) f32, inv_freq: [*]addrspace(.global) const f32, head_dim: u32, n_heads: u32, n_rot: u32, pos0: u32, neox: u32) callconv(.kernel) void {
    ropeImpl(v, inv_freq, head_dim, n_heads, n_rot, pos0, neox);
}
pub export fn rope_inplace_pos(v: [*]addrspace(.global) f32, inv_freq: [*]addrspace(.global) const f32, pos_ptr: [*]addrspace(.global) const u32, head_dim: u32, n_heads: u32, n_rot: u32, neox: u32) callconv(.kernel) void {
    ropeImpl(v, inv_freq, head_dim, n_heads, n_rot, pos_ptr[0], neox);
}

inline fn kvStoreImpl(
    k_in: [*]addrspace(.global) const f32,
    v_in: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) f16,
    v_cache: [*]addrspace(.global) f16,
    n_kv: u32,
    head_dim: u32,
    slot_max_pos: u32,
    pos0: u32,
    is_swa: u32,
) void {
    const kh: usize = @workGroupId(0);
    if (kh >= n_kv) return;
    const t: usize = @workGroupId(1);
    const lane: u32 = @intCast(@workItemId(0));
    const src_base = (t * @as(usize, n_kv) + kh) * @as(usize, head_dim);
    var p: u32 = pos0 + @as(u32, @intCast(t));
    if (is_swa != 0) p = p % slot_max_pos;
    const dst_base = (kh * @as(usize, slot_max_pos) + @as(usize, p)) * @as(usize, head_dim);
    var d: u32 = lane;
    while (d < head_dim) : (d += 32) {
        k_cache[dst_base + d] = @floatCast(k_in[src_base + d]);
        v_cache[dst_base + d] = @floatCast(v_in[src_base + d]);
    }
}

pub export fn kv_store_f16(k_in: [*]addrspace(.global) const f32, v_in: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) f16, v_cache: [*]addrspace(.global) f16, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, is_swa: u32) callconv(.kernel) void {
    kvStoreImpl(k_in, v_in, k_cache, v_cache, n_kv, head_dim, slot_max_pos, pos0, is_swa);
}
pub export fn kv_store_f16_pos(k_in: [*]addrspace(.global) const f32, v_in: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) f16, v_cache: [*]addrspace(.global) f16, pos_ptr: [*]addrspace(.global) const u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, is_swa: u32) callconv(.kernel) void {
    kvStoreImpl(k_in, v_in, k_cache, v_cache, n_kv, head_dim, slot_max_pos, pos_ptr[0], is_swa);
}

/// Fused Q/K/V per-head RMSNorm + full-head RoPE + FP16 KV-cache store (5 kernels -> 1).
/// Requires `head_dim <= 256`, `head_dim % 64 == 0`, `n_rot == head_dim`.
/// Grid: `(n_heads + (if has_kv != 0 then n_kv else 0), ntok, 1)`, Block: `(32, 1, 1)`.
inline fn qkvNormRopeKvImpl(
    q: [*]addrspace(.global) f32,
    k_in: [*]addrspace(.global) const f32,
    v_in: [*]addrspace(.global) const f32,
    q_norm: [*]addrspace(.global) const f32,
    k_norm: [*]addrspace(.global) const f32,
    inv_freq: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) f16,
    v_cache: [*]addrspace(.global) f16,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    slot_max_pos: u32,
    pos0: u32,
    eps: f32,
    neox: u32,
    is_swa: u32,
    has_kv: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    has_v_norm: u32,
) void {
    const wg0: u32 = @intCast(@workGroupId(0));
    const t: usize = @workGroupId(1);
    const lane: u32 = @intCast(@workItemId(0));
    const half: u32 = head_dim / 2;
    const n_iter: u32 = half / 32; // 1 (hd=64), 2 (hd=128), 4 (hd=256)
    const p_abs: u32 = pos0 + @as(u32, @intCast(t));
    const pos_f: f32 = @floatFromInt(p_abs);

    if (wg0 < n_heads) {
        const base = (t * @as(usize, n_heads) + @as(usize, wg0)) * @as(usize, head_dim);
        var va: [4]f32 = undefined;
        var vb: [4]f32 = undefined;
        var ss: f32 = 0.0;
        inline for (0..4) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_iter) {
                const i = lane + k * 32;
                const ia: usize = if (neox != 0) i else 2 * i;
                const ib: usize = if (neox != 0) i + half else 2 * i + 1;
                const a = q[base + ia];
                const b = q[base + ib];
                va[ku] = a;
                vb[ku] = b;
                ss += a * a + b * b;
            }
        }
        var inv: f32 = 1.0;
        if (has_q_norm != 0) {
            const total = waveReduceSum32(ss);
            inv = 1.0 / @sqrt(total / @as(f32, @floatFromInt(head_dim)) + eps);
        }
        inline for (0..4) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_iter) {
                const i = lane + k * 32;
                const ia: usize = if (neox != 0) i else 2 * i;
                const ib: usize = if (neox != 0) i + half else 2 * i + 1;
                const a = if (has_q_norm != 0) va[ku] * inv * q_norm[ia] else va[ku];
                const b = if (has_q_norm != 0) vb[ku] * inv * q_norm[ib] else vb[ku];
                const angle = pos_f * inv_freq[i];
                const c = @cos(angle);
                const s = @sin(angle);
                q[base + ia] = a * c - b * s;
                q[base + ib] = a * s + b * c;
            }
        }
    } else if (has_kv != 0) {
        const kh: u32 = wg0 - n_heads;
        if (kh >= n_kv) return;
        const src_base = (t * @as(usize, n_kv) + @as(usize, kh)) * @as(usize, head_dim);
        const p_ring: u32 = if (is_swa != 0) (p_abs % slot_max_pos) else p_abs;
        const dst_base = (@as(usize, kh) * @as(usize, slot_max_pos) + @as(usize, p_ring)) * @as(usize, head_dim);

        // K: norm + RoPE + FP16 store directly into k_cache
        var ka: [4]f32 = undefined;
        var kb: [4]f32 = undefined;
        var ssk: f32 = 0.0;
        inline for (0..4) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_iter) {
                const i = lane + k * 32;
                const ia: usize = if (neox != 0) i else 2 * i;
                const ib: usize = if (neox != 0) i + half else 2 * i + 1;
                const a = k_in[src_base + ia];
                const b = k_in[src_base + ib];
                ka[ku] = a;
                kb[ku] = b;
                ssk += a * a + b * b;
            }
        }
        var inv_k: f32 = 1.0;
        if (has_k_norm != 0) {
            const total = waveReduceSum32(ssk);
            inv_k = 1.0 / @sqrt(total / @as(f32, @floatFromInt(head_dim)) + eps);
        }
        inline for (0..4) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_iter) {
                const i = lane + k * 32;
                const ia: usize = if (neox != 0) i else 2 * i;
                const ib: usize = if (neox != 0) i + half else 2 * i + 1;
                const a = if (has_k_norm != 0) ka[ku] * inv_k * k_norm[ia] else ka[ku];
                const b = if (has_k_norm != 0) kb[ku] * inv_k * k_norm[ib] else kb[ku];
                const angle = pos_f * inv_freq[i];
                const c = @cos(angle);
                const s = @sin(angle);
                k_cache[dst_base + ia] = @floatCast(a * c - b * s);
                k_cache[dst_base + ib] = @floatCast(a * s + b * c);
            }
        }

        // V: optional weightless RMSNorm + FP16 store directly into v_cache
        const n_v: u32 = head_dim / 32;
        var vv: [8]f32 = undefined;
        var ssv: f32 = 0.0;
        inline for (0..8) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_v) {
                const d = lane + k * 32;
                const val = v_in[src_base + d];
                vv[ku] = val;
                ssv += val * val;
            }
        }
        var inv_v: f32 = 1.0;
        if (has_v_norm != 0) {
            const total = waveReduceSum32(ssv);
            inv_v = 1.0 / @sqrt(total / @as(f32, @floatFromInt(head_dim)) + eps);
        }
        inline for (0..8) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_v) {
                const d = lane + k * 32;
                v_cache[dst_base + d] = @floatCast(if (has_v_norm != 0) vv[ku] * inv_v else vv[ku]);
            }
        }
    }
}

pub export fn qkv_norm_rope_kv_store(
    q: [*]addrspace(.global) f32,
    k_in: [*]addrspace(.global) const f32,
    v_in: [*]addrspace(.global) const f32,
    q_norm: [*]addrspace(.global) const f32,
    k_norm: [*]addrspace(.global) const f32,
    inv_freq: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) f16,
    v_cache: [*]addrspace(.global) f16,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    slot_max_pos: u32,
    pos0: u32,
    eps: f32,
    neox: u32,
    is_swa: u32,
    has_kv: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    has_v_norm: u32,
) callconv(.kernel) void {
    qkvNormRopeKvImpl(q, k_in, v_in, q_norm, k_norm, inv_freq, k_cache, v_cache, n_heads, n_kv, head_dim, slot_max_pos, pos0, eps, neox, is_swa, has_kv, has_q_norm, has_k_norm, has_v_norm);
}

pub export fn qkv_norm_rope_kv_store_pos(
    q: [*]addrspace(.global) f32,
    k_in: [*]addrspace(.global) const f32,
    v_in: [*]addrspace(.global) const f32,
    q_norm: [*]addrspace(.global) const f32,
    k_norm: [*]addrspace(.global) const f32,
    inv_freq: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) f16,
    v_cache: [*]addrspace(.global) f16,
    pos_ptr: [*]addrspace(.global) const u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    slot_max_pos: u32,
    eps: f32,
    neox: u32,
    is_swa: u32,
    has_kv: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    has_v_norm: u32,
) callconv(.kernel) void {
    qkvNormRopeKvImpl(q, k_in, v_in, q_norm, k_norm, inv_freq, k_cache, v_cache, n_heads, n_kv, head_dim, slot_max_pos, pos_ptr[0], eps, neox, is_swa, has_kv, has_q_norm, has_k_norm, has_v_norm);
}

var lds_attn_m: [4]f32 addrspace(.shared) = undefined;
var lds_attn_l: [4]f32 addrspace(.shared) = undefined;
var lds_attn_o_w: [4 * 512]f32 addrspace(.shared) = undefined;

inline fn attnCausalF16Impl(
    comptime MAX_HD: u32,
    q: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) const f16,
    v_cache: [*]addrspace(.global) const f16,
    out: [*]addrspace(.global) f32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    slot_max_pos: u32,
    pos0: u32,
    swa_window: u32,
    is_swa: u32,
    scale: f32,
) void {
    const N_P: usize = MAX_HD / 64; // 4 for hd<=256, 8 for hd<=512
    const h: u32 = @intCast(@workGroupId(0));
    const t: u32 = @intCast(@workGroupId(1));
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const g = n_heads / n_kv;
    const kh = h / g;
    const pairs = head_dim / 2;
    const q_base = (@as(usize, t) * @as(usize, n_heads) + @as(usize, h)) * @as(usize, head_dim);
    const kv_base = @as(usize, kh) * @as(usize, slot_max_pos) * @as(usize, pairs);
    const k_u32: [*]addrspace(.global) const u32 = @ptrCast(@alignCast(k_cache));
    const v_u32: [*]addrspace(.global) const u32 = @ptrCast(@alignCast(v_cache));

    const np: u32 = pos0 + t + 1;
    const lo: u32 = if (swa_window > 0 and np > swa_window) np - swa_window else 0;

    var q_h2: [N_P]@Vector(2, f16) = @splat(.{ 0, 0 });
    var o_reg: [N_P * 2]f32 = @splat(0.0);
    inline for (0..N_P) |i| {
        const d2 = lane + @as(u32, i) * 32;
        if (d2 < pairs) {
            const d = d2 * 2;
            q_h2[i] = packF16x2(q[q_base + d], q[q_base + d + 1]);
        }
    }

    var m_val: f32 = -3.402823466e+38;
    var l_val: f32 = 0.0;

    var p: u32 = lo + wy;
    while (p < np) : (p += 4) {
        const pr: u32 = if (is_swa != 0) (p % slot_max_pos) else p;
        const row2 = kv_base + @as(usize, pr) * @as(usize, pairs);
        var dot_part: f32 = 0.0;
        inline for (0..N_P) |i| {
            const d2 = lane + @as(u32, i) * 32;
            if (d2 < pairs) dot_part = fdot2(q_h2[i], u32ToF16x2(k_u32[row2 + d2]), dot_part);
        }
        const score = waveReduceSum32(dot_part) * scale;
        const m_new = if (score > m_val) score else m_val;
        const corr = @exp(m_val - m_new);
        const w_p = @exp(score - m_new);
        l_val = l_val * corr + w_p;
        m_val = m_new;

        inline for (0..N_P) |i| {
            const d2 = lane + @as(u32, i) * 32;
            if (d2 < pairs) {
                const vh = u32ToF16x2(v_u32[row2 + d2]);
                o_reg[i * 2] = o_reg[i * 2] * corr + w_p * @as(f32, @floatCast(vh[0]));
                o_reg[i * 2 + 1] = o_reg[i * 2 + 1] * corr + w_p * @as(f32, @floatCast(vh[1]));
            }
        }
    }

    if (lane == 0) {
        lds_attn_m[wy] = m_val;
        lds_attn_l[wy] = l_val;
    }
    inline for (0..N_P) |i| {
        const d2 = lane + @as(u32, i) * 32;
        if (d2 < pairs) {
            const d = d2 * 2;
            lds_attn_o_w[@as(usize, wy) * MAX_HD + d] = o_reg[i * 2];
            lds_attn_o_w[@as(usize, wy) * MAX_HD + d + 1] = o_reg[i * 2 + 1];
        }
    }
    barrier();

    if (wy == 0) {
        var m_all: f32 = lds_attn_m[0];
        if (lds_attn_m[1] > m_all) m_all = lds_attn_m[1];
        if (lds_attn_m[2] > m_all) m_all = lds_attn_m[2];
        if (lds_attn_m[3] > m_all) m_all = lds_attn_m[3];
        var c_w: [4]f32 = undefined;
        var l_all: f32 = 0.0;
        inline for (0..4) |w| {
            const lw = lds_attn_l[w];
            if (lw > 0.0) {
                c_w[w] = @exp(lds_attn_m[w] - m_all);
                l_all += lw * c_w[w];
            } else c_w[w] = 0.0;
        }
        const inv_l: f32 = if (l_all > 0.0) 1.0 / l_all else 0.0;
        inline for (0..N_P) |i| {
            const d2 = lane + @as(u32, i) * 32;
            if (d2 < pairs) {
                const d = d2 * 2;
                inline for (0..2) |j| {
                    const dd = d + j;
                    const ov = lds_attn_o_w[0 * MAX_HD + dd] * c_w[0] +
                        lds_attn_o_w[1 * MAX_HD + dd] * c_w[1] +
                        lds_attn_o_w[2 * MAX_HD + dd] * c_w[2] +
                        lds_attn_o_w[3 * MAX_HD + dd] * c_w[3];
                    out[q_base + dd] = ov * inv_l;
                }
            }
        }
    }
}

pub export fn attn_causal_f16(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, out: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, swa_window: u32, is_swa: u32, scale: f32) callconv(.kernel) void {
    attnCausalF16Impl(256, q, k_cache, v_cache, out, n_heads, n_kv, head_dim, slot_max_pos, pos0, swa_window, is_swa, scale);
}
pub export fn attn_causal_f16_pos(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, out: [*]addrspace(.global) f32, pos_ptr: [*]addrspace(.global) const u32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, swa_window: u32, is_swa: u32, scale: f32) callconv(.kernel) void {
    attnCausalF16Impl(256, q, k_cache, v_cache, out, n_heads, n_kv, head_dim, slot_max_pos, pos_ptr[0], swa_window, is_swa, scale);
}
pub export fn attn_causal_f16_d512(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, out: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, swa_window: u32, is_swa: u32, scale: f32) callconv(.kernel) void {
    attnCausalF16Impl(512, q, k_cache, v_cache, out, n_heads, n_kv, head_dim, slot_max_pos, pos0, swa_window, is_swa, scale);
}
pub export fn attn_causal_f16_d512_pos(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, out: [*]addrspace(.global) f32, pos_ptr: [*]addrspace(.global) const u32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, swa_window: u32, is_swa: u32, scale: f32) callconv(.kernel) void {
    attnCausalF16Impl(512, q, k_cache, v_cache, out, n_heads, n_kv, head_dim, slot_max_pos, pos_ptr[0], swa_window, is_swa, scale);
}

var lds_ap_k: [16 * 128]u32 addrspace(.shared) = undefined;
var lds_ap_v: [16 * 128]u32 addrspace(.shared) = undefined;

/// Generalized 32-Query LDS-Tiled `fdot2` Flash-Prefill Causal Attention (`HD in {64, 128, 256}`, ANY GQA, SWA ring-buffer!).
/// Grid: `(n_kv, (ntok + 3) / 4, (g + 7) / 8)`, Block: `(32, 8, 1)`.
inline fn attnPrefillImpl(
    comptime HD: u32,
    q: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) const f16,
    v_cache: [*]addrspace(.global) const f16,
    out: [*]addrspace(.global) f32,
    n_heads: u32,
    n_kv: u32,
    slot_max_pos: u32,
    pos0: u32,
    ntok: u32,
    swa_window: u32,
    is_swa: u32,
    scale: f32,
) void {
    const PAIRS: u32 = HD / 2;
    const Q_P: usize = HD / 64;
    const P_PER_T: u32 = (16 * PAIRS) / 256;

    const kh: u32 = @intCast(@workGroupId(0));
    if (kh >= n_kv) return;
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const tid: u32 = wy * 32 + lane;
    const g: u32 = n_heads / n_kv;
    const g_w: u32 = if (g < 8) g else 8;
    const t_waves: u32 = 8 / g_w;
    const t_block: u32 = t_waves * 4;
    const tw: u32 = wy / g_w;
    const gw: u32 = wy % g_w;
    const g_idx: u32 = @intCast(@workGroupId(2) * g_w + gw);
    const active: bool = (tw < t_waves) and (g_idx < g);
    const h: u32 = if (active) (kh * g + g_idx) else 0;
    const t_wg0: u32 = @intCast(@workGroupId(1) * t_block);
    const t0: u32 = t_wg0 + tw * 4;
    const kv_base = @as(usize, kh) * @as(usize, slot_max_pos) * @as(usize, PAIRS);
    const k_u32: [*]addrspace(.global) const u32 = @ptrCast(@alignCast(k_cache));
    const v_u32: [*]addrspace(.global) const u32 = @ptrCast(@alignCast(v_cache));

    var q_h2: [4][Q_P]@Vector(2, f16) = undefined;
    var o_reg: [4][Q_P * 2]f32 = @splat(@splat(0.0));
    var m_val: [4]f32 = .{ -3.402823466e+38, -3.402823466e+38, -3.402823466e+38, -3.402823466e+38 };
    var l_val: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    var np_q: [4]u32 = undefined;
    var lo_q: [4]u32 = undefined;

    inline for (0..4) |qi| {
        const t = t0 + @as(u32, qi);
        if (active and t < ntok) {
            const qb = (@as(usize, t) * @as(usize, n_heads) + @as(usize, h)) * @as(usize, HD);
            inline for (0..Q_P) |i| {
                const d = (lane + @as(u32, i) * 32) * 2;
                q_h2[qi][i] = packF16x2(q[qb + d], q[qb + d + 1]);
            }
            const np = pos0 + t + 1;
            np_q[qi] = np;
            lo_q[qi] = if (swa_window > 0 and np > swa_window) np - swa_window else 0;
        } else {
            inline for (0..Q_P) |i| q_h2[qi][i] = .{ 0, 0 };
            np_q[qi] = 0;
            lo_q[qi] = 0;
        }
    }

    const t_wg_last = if (t_wg0 + t_block <= ntok) (t_wg0 + t_block - 1) else (ntok - 1);
    const max_np = pos0 + t_wg_last + 1;
    const first_np = pos0 + t_wg0 + 1;
    const min_lo = if (swa_window > 0 and first_np > swa_window) first_np - swa_window else 0;

    const l_krow: u32 = tid >> 4;
    const l_p0: usize = @as(usize, tid & 15) * P_PER_T;

    var k_base: u32 = min_lo;
    while (k_base < max_np) : (k_base += 16) {
        const p_load = k_base + l_krow;
        const lds_off = @as(usize, l_krow) * @as(usize, PAIRS) + l_p0;
        if (p_load < max_np) {
            const pr: u32 = if (is_swa != 0) (p_load % slot_max_pos) else p_load;
            const g_off = kv_base + @as(usize, pr) * @as(usize, PAIRS) + l_p0;
            inline for (0..P_PER_T) |k| {
                lds_ap_k[lds_off + k] = k_u32[g_off + k];
                lds_ap_v[lds_off + k] = v_u32[g_off + k];
            }
        } else {
            inline for (0..P_PER_T) |k| {
                lds_ap_k[lds_off + k] = 0;
                lds_ap_v[lds_off + k] = 0;
            }
        }
        barrier();

        if (active) {
            const tile_len: u32 = if (max_np - k_base >= 16) 16 else (max_np - k_base);
            var kk: u32 = 0;
            while (kk < tile_len) : (kk += 1) {
                const p = k_base + kk;
                const row_off = @as(usize, kk) * @as(usize, PAIRS) + lane;
                var kh2: [Q_P]@Vector(2, f16) = undefined;
                var vh2: [Q_P]@Vector(2, f16) = undefined;
                inline for (0..Q_P) |i| {
                    kh2[i] = u32ToF16x2(lds_ap_k[row_off + i * 32]);
                    vh2[i] = u32ToF16x2(lds_ap_v[row_off + i * 32]);
                }
                inline for (0..4) |qi| {
                    if (p < np_q[qi] and p >= lo_q[qi]) {
                        var dot_part: f32 = 0.0;
                        inline for (0..Q_P) |i| dot_part = fdot2(q_h2[qi][i], kh2[i], dot_part);
                        const score = waveReduceSum32(dot_part) * scale;
                        const m_new = if (score > m_val[qi]) score else m_val[qi];
                        const corr = @exp(m_val[qi] - m_new);
                        const w_p = @exp(score - m_new);
                        l_val[qi] = l_val[qi] * corr + w_p;
                        m_val[qi] = m_new;
                        inline for (0..Q_P) |i| {
                            o_reg[qi][i * 2] = o_reg[qi][i * 2] * corr + w_p * @as(f32, @floatCast(vh2[i][0]));
                            o_reg[qi][i * 2 + 1] = o_reg[qi][i * 2 + 1] * corr + w_p * @as(f32, @floatCast(vh2[i][1]));
                        }
                    }
                }
            }
        }
        barrier();
    }

    if (active) {
        inline for (0..4) |qi| {
            const t = t0 + @as(u32, qi);
            if (t < ntok) {
                const inv_l: f32 = if (l_val[qi] > 0.0) 1.0 / l_val[qi] else 0.0;
                const ob = (@as(usize, t) * @as(usize, n_heads) + @as(usize, h)) * @as(usize, HD);
                inline for (0..Q_P) |i| {
                    const d = (lane + @as(u32, i) * 32) * 2;
                    out[ob + d] = o_reg[qi][i * 2] * inv_l;
                    out[ob + d + 1] = o_reg[qi][i * 2 + 1] * inv_l;
                }
            }
        }
    }
}

pub export fn attn_prefill_f16_d64(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, out: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, slot_max_pos: u32, pos0: u32, ntok: u32, swa_window: u32, is_swa: u32, scale: f32) callconv(.kernel) void {
    attnPrefillImpl(64, q, k_cache, v_cache, out, n_heads, n_kv, slot_max_pos, pos0, ntok, swa_window, is_swa, scale);
}
pub export fn attn_prefill_f16_d128(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, out: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, slot_max_pos: u32, pos0: u32, ntok: u32, swa_window: u32, is_swa: u32, scale: f32) callconv(.kernel) void {
    attnPrefillImpl(128, q, k_cache, v_cache, out, n_heads, n_kv, slot_max_pos, pos0, ntok, swa_window, is_swa, scale);
}
pub export fn attn_prefill_f16_d256(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, out: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, slot_max_pos: u32, pos0: u32, ntok: u32, swa_window: u32, is_swa: u32, scale: f32) callconv(.kernel) void {
    attnPrefillImpl(256, q, k_cache, v_cache, out, n_heads, n_kv, slot_max_pos, pos0, ntok, swa_window, is_swa, scale);
}

inline fn attnSplitF16Impl(
    q: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) const f16,
    v_cache: [*]addrspace(.global) const f16,
    part_o: [*]addrspace(.global) f32,
    part_ml: [*]addrspace(.global) f32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    slot_max_pos: u32,
    pos0: u32,
    ntok: u32,
    swa_window: u32,
    is_swa: u32,
    n_splits: u32,
    scale: f32,
) void {
    const h: u32 = @intCast(@workGroupId(0));
    const t: u32 = @intCast(@workGroupId(1));
    const s: u32 = @intCast(@workGroupId(2));
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const g = n_heads / n_kv;
    const kh = h / g;
    const pairs = head_dim / 2;
    const q_base = (@as(usize, t) * @as(usize, n_heads) + @as(usize, h)) * @as(usize, head_dim);
    const kv_base = @as(usize, kh) * @as(usize, slot_max_pos) * @as(usize, pairs);
    const k_u32: [*]addrspace(.global) const u32 = @ptrCast(@alignCast(k_cache));
    const v_u32: [*]addrspace(.global) const u32 = @ptrCast(@alignCast(v_cache));
    const slot_idx = (@as(usize, s) * @as(usize, ntok) + @as(usize, t)) * @as(usize, n_heads) + @as(usize, h);

    const np: u32 = pos0 + t + 1;
    const lo: u32 = if (swa_window > 0 and np > swa_window) np - swa_window else 0;
    const total = np - lo;
    const chunk = (total + n_splits - 1) / n_splits;
    const s_lo = lo + s * chunk;
    const s_hi = if (s_lo + chunk < np) s_lo + chunk else np;

    if (s_lo >= np) {
        if (wy == 0 and lane == 0) {
            part_ml[slot_idx * 2] = -3.402823466e+38;
            part_ml[slot_idx * 2 + 1] = 0.0;
        }
        return;
    }

    var q_h2: [4]@Vector(2, f16) = @splat(.{ 0, 0 });
    var o_reg: [8]f32 = @splat(0.0);
    inline for (0..4) |i| {
        const d2 = lane + @as(u32, i) * 32;
        if (d2 < pairs) {
            const d = d2 * 2;
            q_h2[i] = packF16x2(q[q_base + d], q[q_base + d + 1]);
        }
    }

    var m_val: f32 = -3.402823466e+38;
    var l_val: f32 = 0.0;

    var p: u32 = s_lo + wy;
    while (p < s_hi) : (p += 4) {
        const pr: u32 = if (is_swa != 0) (p % slot_max_pos) else p;
        const row2 = kv_base + @as(usize, pr) * @as(usize, pairs);
        var dot_part: f32 = 0.0;
        inline for (0..4) |i| {
            const d2 = lane + @as(u32, i) * 32;
            if (d2 < pairs) dot_part = fdot2(q_h2[i], u32ToF16x2(k_u32[row2 + d2]), dot_part);
        }
        const score = waveReduceSum32(dot_part) * scale;
        const m_new = if (score > m_val) score else m_val;
        const corr = @exp(m_val - m_new);
        const w_p = @exp(score - m_new);
        l_val = l_val * corr + w_p;
        m_val = m_new;
        inline for (0..4) |i| {
            const d2 = lane + @as(u32, i) * 32;
            if (d2 < pairs) {
                const vh = u32ToF16x2(v_u32[row2 + d2]);
                o_reg[i * 2] = o_reg[i * 2] * corr + w_p * @as(f32, @floatCast(vh[0]));
                o_reg[i * 2 + 1] = o_reg[i * 2 + 1] * corr + w_p * @as(f32, @floatCast(vh[1]));
            }
        }
    }

    if (lane == 0) {
        lds_attn_m[wy] = m_val;
        lds_attn_l[wy] = l_val;
    }
    inline for (0..4) |i| {
        const d2 = lane + @as(u32, i) * 32;
        if (d2 < pairs) {
            const d = d2 * 2;
            lds_attn_o_w[@as(usize, wy) * 256 + d] = o_reg[i * 2];
            lds_attn_o_w[@as(usize, wy) * 256 + d + 1] = o_reg[i * 2 + 1];
        }
    }
    barrier();

    if (wy == 0) {
        var m_all: f32 = lds_attn_m[0];
        if (lds_attn_m[1] > m_all) m_all = lds_attn_m[1];
        if (lds_attn_m[2] > m_all) m_all = lds_attn_m[2];
        if (lds_attn_m[3] > m_all) m_all = lds_attn_m[3];
        var c_w: [4]f32 = undefined;
        var l_all: f32 = 0.0;
        inline for (0..4) |w| {
            const lw = lds_attn_l[w];
            if (lw > 0.0) {
                c_w[w] = @exp(lds_attn_m[w] - m_all);
                l_all += lw * c_w[w];
            } else c_w[w] = 0.0;
        }
        if (lane == 0) {
            part_ml[slot_idx * 2] = m_all;
            part_ml[slot_idx * 2 + 1] = l_all;
        }
        const po_base = slot_idx * @as(usize, head_dim);
        inline for (0..4) |i| {
            const d2 = lane + @as(u32, i) * 32;
            if (d2 < pairs) {
                const d = d2 * 2;
                inline for (0..2) |j| {
                    const dd = d + j;
                    part_o[po_base + dd] = lds_attn_o_w[0 * 256 + dd] * c_w[0] +
                        lds_attn_o_w[1 * 256 + dd] * c_w[1] +
                        lds_attn_o_w[2 * 256 + dd] * c_w[2] +
                        lds_attn_o_w[3 * 256 + dd] * c_w[3];
                }
            }
        }
    }
}

pub export fn attn_split_f16(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, part_o: [*]addrspace(.global) f32, part_ml: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, ntok: u32, swa_window: u32, is_swa: u32, n_splits: u32, scale: f32) callconv(.kernel) void {
    attnSplitF16Impl(q, k_cache, v_cache, part_o, part_ml, n_heads, n_kv, head_dim, slot_max_pos, pos0, ntok, swa_window, is_swa, n_splits, scale);
}
pub export fn attn_split_f16_pos(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, part_o: [*]addrspace(.global) f32, part_ml: [*]addrspace(.global) f32, pos_ptr: [*]addrspace(.global) const u32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, swa_window: u32, is_swa: u32, n_splits: u32, scale: f32) callconv(.kernel) void {
    attnSplitF16Impl(q, k_cache, v_cache, part_o, part_ml, n_heads, n_kv, head_dim, slot_max_pos, pos_ptr[0], 1, swa_window, is_swa, n_splits, scale);
}

/// GQA-grouped Split-KV decode: loads each K/V row ONCE for `G_BLK` query heads sharing the same KV head.
/// Grid: `(n_kv * ((g + G_BLK - 1) / G_BLK), ntok, n_splits)`, Block: `(32, 4, 1)`.
inline fn attnSplitGqaImpl(
    comptime G_BLK: u32,
    comptime MAX_HD: u32,
    q: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) const f16,
    v_cache: [*]addrspace(.global) const f16,
    part_o: [*]addrspace(.global) f32,
    part_ml: [*]addrspace(.global) f32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    slot_max_pos: u32,
    pos0: u32,
    ntok: u32,
    swa_window: u32,
    is_swa: u32,
    n_splits: u32,
    scale: f32,
) void {
    const Q_P: usize = MAX_HD / 64;
    const wg0: u32 = @intCast(@workGroupId(0));
    const t: u32 = @intCast(@workGroupId(1));
    const s: u32 = @intCast(@workGroupId(2));
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const g: u32 = n_heads / n_kv;
    const g_tiles: u32 = (g + G_BLK - 1) / G_BLK;
    const kh: u32 = wg0 / g_tiles;
    const g_base: u32 = (wg0 % g_tiles) * G_BLK;
    const pairs = head_dim / 2;
    const kv_base = @as(usize, kh) * @as(usize, slot_max_pos) * @as(usize, pairs);
    const k_u32: [*]addrspace(.global) const u32 = @ptrCast(@alignCast(k_cache));
    const v_u32: [*]addrspace(.global) const u32 = @ptrCast(@alignCast(v_cache));

    const np: u32 = pos0 + t + 1;
    const lo: u32 = if (swa_window > 0 and np > swa_window) np - swa_window else 0;
    const total = np - lo;
    const chunk = (total + n_splits - 1) / n_splits;
    const s_lo = lo + s * chunk;
    const s_hi = if (s_lo + chunk < np) s_lo + chunk else np;

    if (s_lo >= np) {
        if (wy == 0 and lane == 0) {
            inline for (0..G_BLK) |gi| {
                const gl = g_base + @as(u32, gi);
                if (gl < g) {
                    const h = kh * g + gl;
                    const slot_idx = (@as(usize, s) * @as(usize, ntok) + @as(usize, t)) * @as(usize, n_heads) + @as(usize, h);
                    part_ml[slot_idx * 2] = -3.402823466e+38;
                    part_ml[slot_idx * 2 + 1] = 0.0;
                }
            }
        }
        return;
    }

    var q_h2: [G_BLK][Q_P]@Vector(2, f16) = @splat(@splat(.{ 0, 0 }));
    var o_reg: [G_BLK][Q_P * 2]f32 = @splat(@splat(0.0));
    var m_val: [G_BLK]f32 = @splat(-3.402823466e+38);
    var l_val: [G_BLK]f32 = @splat(0.0);

    inline for (0..G_BLK) |gi| {
        const gl = g_base + @as(u32, gi);
        if (gl < g) {
            const h = kh * g + gl;
            const q_base = (@as(usize, t) * @as(usize, n_heads) + @as(usize, h)) * @as(usize, head_dim);
            inline for (0..Q_P) |i| {
                const d2 = lane + @as(u32, i) * 32;
                if (d2 < pairs) {
                    const d = d2 * 2;
                    q_h2[gi][i] = packF16x2(q[q_base + d], q[q_base + d + 1]);
                }
            }
        }
    }

    var p: u32 = s_lo + wy;
    while (p < s_hi) : (p += 4) {
        const pr: u32 = if (is_swa != 0) (p % slot_max_pos) else p;
        const row2 = kv_base + @as(usize, pr) * @as(usize, pairs);
        var kh2: [Q_P]@Vector(2, f16) = undefined;
        var vh2: [Q_P]@Vector(2, f16) = undefined;
        inline for (0..Q_P) |i| {
            const d2 = lane + @as(u32, i) * 32;
            if (d2 < pairs) {
                kh2[i] = u32ToF16x2(k_u32[row2 + d2]);
                vh2[i] = u32ToF16x2(v_u32[row2 + d2]);
            } else {
                kh2[i] = .{ 0, 0 };
                vh2[i] = .{ 0, 0 };
            }
        }
        inline for (0..G_BLK) |gi| {
            if (g_base + @as(u32, gi) < g) {
                var dot_part: f32 = 0.0;
                inline for (0..Q_P) |i| dot_part = fdot2(q_h2[gi][i], kh2[i], dot_part);
                const score = waveReduceSum32(dot_part) * scale;
                const m_new = if (score > m_val[gi]) score else m_val[gi];
                const corr = @exp(m_val[gi] - m_new);
                const w_p = @exp(score - m_new);
                l_val[gi] = l_val[gi] * corr + w_p;
                m_val[gi] = m_new;
                inline for (0..Q_P) |i| {
                    o_reg[gi][i * 2] = o_reg[gi][i * 2] * corr + w_p * @as(f32, @floatCast(vh2[i][0]));
                    o_reg[gi][i * 2 + 1] = o_reg[gi][i * 2 + 1] * corr + w_p * @as(f32, @floatCast(vh2[i][1]));
                }
            }
        }
    }

    inline for (0..G_BLK) |gi| {
        const gl = g_base + @as(u32, gi);
        if (gl < g) {
            if (lane == 0) {
                lds_attn_m[wy] = m_val[gi];
                lds_attn_l[wy] = l_val[gi];
            }
            inline for (0..Q_P) |i| {
                const d2 = lane + @as(u32, i) * 32;
                if (d2 < pairs) {
                    const d = d2 * 2;
                    lds_attn_o_w[@as(usize, wy) * @as(usize, MAX_HD) + d] = o_reg[gi][i * 2];
                    lds_attn_o_w[@as(usize, wy) * @as(usize, MAX_HD) + d + 1] = o_reg[gi][i * 2 + 1];
                }
            }
            barrier();

            if (wy == 0) {
                const h = kh * g + gl;
                const slot_idx = (@as(usize, s) * @as(usize, ntok) + @as(usize, t)) * @as(usize, n_heads) + @as(usize, h);
                var m_all: f32 = lds_attn_m[0];
                if (lds_attn_m[1] > m_all) m_all = lds_attn_m[1];
                if (lds_attn_m[2] > m_all) m_all = lds_attn_m[2];
                if (lds_attn_m[3] > m_all) m_all = lds_attn_m[3];
                var c_w: [4]f32 = undefined;
                var l_all: f32 = 0.0;
                inline for (0..4) |w| {
                    const lw = lds_attn_l[w];
                    if (lw > 0.0) {
                        c_w[w] = @exp(lds_attn_m[w] - m_all);
                        l_all += lw * c_w[w];
                    } else c_w[w] = 0.0;
                }
                if (lane == 0) {
                    part_ml[slot_idx * 2] = m_all;
                    part_ml[slot_idx * 2 + 1] = l_all;
                }
                const po_base = slot_idx * @as(usize, head_dim);
                inline for (0..Q_P) |i| {
                    const d2 = lane + @as(u32, i) * 32;
                    if (d2 < pairs) {
                        const d = d2 * 2;
                        inline for (0..2) |j| {
                            const dd = d + j;
                            part_o[po_base + dd] = lds_attn_o_w[0 * @as(usize, MAX_HD) + dd] * c_w[0] +
                                lds_attn_o_w[1 * @as(usize, MAX_HD) + dd] * c_w[1] +
                                lds_attn_o_w[2 * @as(usize, MAX_HD) + dd] * c_w[2] +
                                lds_attn_o_w[3 * @as(usize, MAX_HD) + dd] * c_w[3];
                        }
                    }
                }
            }
            if (gi + 1 < G_BLK) barrier();
        }
    }
}

pub export fn attn_split_f16_g2_d256(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, part_o: [*]addrspace(.global) f32, part_ml: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, ntok: u32, swa_window: u32, is_swa: u32, n_splits: u32, scale: f32) callconv(.kernel) void {
    attnSplitGqaImpl(2, 256, q, k_cache, v_cache, part_o, part_ml, n_heads, n_kv, head_dim, slot_max_pos, pos0, ntok, swa_window, is_swa, n_splits, scale);
}
pub export fn attn_split_f16_g2_d256_pos(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, part_o: [*]addrspace(.global) f32, part_ml: [*]addrspace(.global) f32, pos_ptr: [*]addrspace(.global) const u32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, swa_window: u32, is_swa: u32, n_splits: u32, scale: f32) callconv(.kernel) void {
    attnSplitGqaImpl(2, 256, q, k_cache, v_cache, part_o, part_ml, n_heads, n_kv, head_dim, slot_max_pos, pos_ptr[0], 1, swa_window, is_swa, n_splits, scale);
}
pub export fn attn_split_f16_g4_d128(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, part_o: [*]addrspace(.global) f32, part_ml: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, ntok: u32, swa_window: u32, is_swa: u32, n_splits: u32, scale: f32) callconv(.kernel) void {
    attnSplitGqaImpl(4, 128, q, k_cache, v_cache, part_o, part_ml, n_heads, n_kv, head_dim, slot_max_pos, pos0, ntok, swa_window, is_swa, n_splits, scale);
}
pub export fn attn_split_f16_g4_d128_pos(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const f16, v_cache: [*]addrspace(.global) const f16, part_o: [*]addrspace(.global) f32, part_ml: [*]addrspace(.global) f32, pos_ptr: [*]addrspace(.global) const u32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, swa_window: u32, is_swa: u32, n_splits: u32, scale: f32) callconv(.kernel) void {
    attnSplitGqaImpl(4, 128, q, k_cache, v_cache, part_o, part_ml, n_heads, n_kv, head_dim, slot_max_pos, pos_ptr[0], 1, swa_window, is_swa, n_splits, scale);
}

pub export fn attn_split_join(
    part_o: [*]addrspace(.global) const f32,
    part_ml: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) f32,
    n_heads: u32,
    head_dim: u32,
    ntok: u32,
    n_splits: u32,
) callconv(.kernel) void {
    const h: u32 = @intCast(@workGroupId(0));
    const t: u32 = @intCast(@workGroupId(1));
    const tid: u32 = @intCast(@workItemId(0));
    if (tid >= head_dim) return;

    var m_all: f32 = -3.402823466e+38;
    var s: u32 = 0;
    while (s < n_splits) : (s += 1) {
        const idx = (@as(usize, s) * @as(usize, ntok) + @as(usize, t)) * @as(usize, n_heads) + @as(usize, h);
        const ms = part_ml[idx * 2];
        if (part_ml[idx * 2 + 1] > 0.0 and ms > m_all) m_all = ms;
    }

    var l_all: f32 = 0.0;
    var o_acc: f32 = 0.0;
    s = 0;
    while (s < n_splits) : (s += 1) {
        const idx = (@as(usize, s) * @as(usize, ntok) + @as(usize, t)) * @as(usize, n_heads) + @as(usize, h);
        const ls = part_ml[idx * 2 + 1];
        if (ls > 0.0) {
            const c = @exp(part_ml[idx * 2] - m_all);
            l_all += ls * c;
            o_acc += part_o[idx * @as(usize, head_dim) + tid] * c;
        }
    }
    const inv_l: f32 = if (l_all > 0.0) 1.0 / l_all else 0.0;
    out[(@as(usize, t) * @as(usize, n_heads) + @as(usize, h)) * @as(usize, head_dim) + tid] = o_acc * inv_l;
}

// ---------------------------------------------------------------------------
// Wave32 F32 / F16 (fdot2) / BF16 MMVQ + 64x64 Tiled MMQ

const MMQ_STRIDE: usize = 68;
const M128_W_STRIDE: usize = 132;

inline fn loadLdsU32x4(p: [*]addrspace(.shared) const u32, idx: usize) @Vector(4, u32) {
    return @as(*align(16) addrspace(.shared) const @Vector(4, u32), @ptrCast(@alignCast(p + idx))).*;
}

inline fn loadLdsF32x4(p: [*]addrspace(.shared) const f32, idx: usize) @Vector(4, f32) {
    return @as(*align(16) addrspace(.shared) const @Vector(4, f32), @ptrCast(@alignCast(p + idx))).*;
}

inline fn swizzleTile2D(comptime TILE_M: u32, rows: u32, ntok: u32) struct { r0: u32, t0: u32 } {
    const wg_x: u32 = @intCast(@workGroupId(0));
    const wg_y: u32 = @intCast(@workGroupId(1));
    const grid_m: u32 = (rows + TILE_M - 1) / TILE_M;
    const grid_n: u32 = (ntok + 63) / 64;
    const lin: u32 = wg_y * grid_m + wg_x;
    const grp_m: u32 = 8;
    const grp_sz: u32 = grp_m * grid_n;
    const grp_id: u32 = lin / grp_sz;
    const first_m: u32 = grp_id * grp_m;
    const rem_m: u32 = grid_m - first_m;
    const cur_m: u32 = if (rem_m < grp_m) rem_m else grp_m;
    const in_grp: u32 = lin % grp_sz;
    const tile_m: u32 = first_m + (in_grp % cur_m);
    const tile_n: u32 = in_grp / cur_m;
    return .{ .r0 = tile_m * TILE_M, .t0 = tile_n * 64 };
}

var lds_mmq_wq: [16 * MMQ_STRIDE]u32 align(16) addrspace(.shared) = undefined;
var lds_mmq_wd: [2 * 64]f32 align(16) addrspace(.shared) = undefined;
var lds_mmq_wm: [2 * 64]f32 align(16) addrspace(.shared) = undefined;
var lds_mmq_q2m: [4 * 64]f32 align(16) addrspace(.shared) = undefined;
var lds_mmq_xq: [16 * MMQ_STRIDE]u32 align(16) addrspace(.shared) = undefined;
var lds_mmq_xd: [2 * 64]f32 align(16) addrspace(.shared) = undefined;
var lds_mmq_xs: [2 * 64]f32 align(16) addrspace(.shared) = undefined;

pub export fn mmvq_f32(w: [*]addrspace(.global) const f32, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * 8);
    const nt_here: u32 = if (ntok - t0 >= 8) 8 else ntok - t0;
    const w_row = w + @as(usize, r) * @as(usize, cols);

    if (nt_here == 1) {
        const x_row = x + @as(usize, t0) * @as(usize, cols);
        var acc: f32 = 0.0;
        var c: u32 = lane * 4;
        while (c + 3 < cols) : (c += 128) {
            acc += w_row[c] * x_row[c] + w_row[c + 1] * x_row[c + 1] + w_row[c + 2] * x_row[c + 2] + w_row[c + 3] * x_row[c + 3];
        }
        var cr: u32 = (cols & ~@as(u32, 3)) + lane;
        while (cr < cols) : (cr += 32) acc += w_row[cr] * x_row[cr];
        const sum = waveReduceSum32(acc);
        if (lane == 0) storeResult(out, @as(usize, t0) * @as(usize, out_stride) + r, sum, accumulate, scale);
    } else {
        var acc: [8]f32 = @splat(0.0);
        var c: u32 = lane;
        while (c < cols) : (c += 32) {
            const wv = w_row[c];
            inline for (0..8) |ti| {
                if (ti < nt_here) acc[ti] += wv * x[(@as(usize, t0) + ti) * @as(usize, cols) + c];
            }
        }
        inline for (0..8) |ti| {
            if (ti < nt_here) {
                const sum = waveReduceSum32(acc[ti]);
                if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
            }
        }
    }
}

inline fn mmvqF16Impl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const pairs = cols / 2;
    const w_row = w_bytes + @as(usize, r) * @as(usize, cols) * 2;
    var acc: [NC]f32 = @splat(0.0);
    var p: u32 = lane;
    while (p < pairs) : (p += 32) {
        const wh = u32ToF16x2(loadU32A4(w_row, @as(usize, p) * 4));
        const c: usize = @as(usize, p) * 2;
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xr = x + (@as(usize, t0) + ti) * @as(usize, cols) + c;
                acc[ti] = fdot2(wh, packF16x2(xr[0], xr[1]), acc[ti]);
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}
pub export fn mmvq_f16_n1(w: [*]addrspace(.global) const u8, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqF16Impl(1, w, x, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_f16_n4(w: [*]addrspace(.global) const u8, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqF16Impl(4, w, x, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_f16_n8(w: [*]addrspace(.global) const u8, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqF16Impl(8, w, x, out, rows, cols, ntok, out_stride, accumulate, scale);
}

pub export fn mmq_f16(w_bytes: [*]addrspace(.global) const u8, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    const tx: u32 = @intCast(@workItemId(0));
    const ty: u32 = @intCast(@workItemId(1));
    const tid: u32 = ty * 16 + tx;
    const tile = swizzleTile2D(64, rows, ntok);
    const r0 = tile.r0;
    const t0 = tile.t0;
    const nb32 = cols / 32;
    const load_q: usize = tid & 3;
    const load_idx: usize = tid >> 2;
    const wr = r0 + @as(u32, @intCast(load_idx));
    const wt = t0 + @as(u32, @intCast(load_idx));
    var acc: [4][4]f32 = @splat(@splat(0.0));
    var b32: u32 = 0;
    while (b32 < nb32) : (b32 += 1) {
        const c0 = @as(usize, b32) * 32 + load_q * 8;
        if (wr < rows) {
            const wv = loadU32x4A4(w_bytes + @as(usize, wr) * @as(usize, cols) * 2, c0 * 2);
            inline for (0..4) |k| lds_mmq_wq[(load_q * 4 + k) * MMQ_STRIDE + load_idx] = wv[k];
        } else {
            inline for (0..4) |k| lds_mmq_wq[(load_q * 4 + k) * MMQ_STRIDE + load_idx] = 0;
        }
        if (wt < ntok) {
            const xr = x + @as(usize, wt) * @as(usize, cols) + c0;
            inline for (0..4) |k| lds_mmq_xq[(load_q * 4 + k) * MMQ_STRIDE + load_idx] = f16x2ToU32(packF16x2(xr[k * 2], xr[k * 2 + 1]));
        } else {
            inline for (0..4) |k| lds_mmq_xq[(load_q * 4 + k) * MMQ_STRIDE + load_idx] = 0;
        }
        barrier();
        inline for (0..16) |k| {
            const wv4 = loadLdsU32x4(&lds_mmq_wq, k * MMQ_STRIDE + @as(usize, ty) * 4);
            const xv4 = loadLdsU32x4(&lds_mmq_xq, k * MMQ_STRIDE + @as(usize, tx) * 4);
            var wv: [4]@Vector(2, f16) = undefined;
            var xv: [4]@Vector(2, f16) = undefined;
            inline for (0..4) |i| {
                wv[i] = u32ToF16x2(wv4[i]);
                xv[i] = u32ToF16x2(xv4[i]);
            }
            inline for (0..4) |rr| {
                inline for (0..4) |tt| acc[rr][tt] = fdot2(wv[rr], xv[tt], acc[rr][tt]);
            }
        }
        barrier();
    }
    inline for (0..4) |rr| {
        const r = r0 + ty * 4 + @as(u32, rr);
        if (r < rows) {
            inline for (0..4) |tt| {
                const t = t0 + tx * 4 + @as(u32, tt);
                if (t < ntok) storeResult(out, @as(usize, t) * @as(usize, out_stride) + r, acc[rr][tt], accumulate, scale);
            }
        }
    }
}

inline fn mmvqBf16Impl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const pairs = cols / 2;
    const w_row = w_bytes + @as(usize, r) * @as(usize, cols) * 2;
    var acc: [NC]f32 = @splat(0.0);
    var p: u32 = lane;
    while (p < pairs) : (p += 32) {
        const wp = loadU32A4(w_row, @as(usize, p) * 4);
        const w0 = bf16ToF32(@truncate(wp));
        const w1 = bf16ToF32(@truncate(wp >> 16));
        const c: usize = @as(usize, p) * 2;
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xr = x + (@as(usize, t0) + ti) * @as(usize, cols) + c;
                acc[ti] = @mulAdd(f32, w0, xr[0], @mulAdd(f32, w1, xr[1], acc[ti]));
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}
pub export fn mmvq_bf16_n1(w: [*]addrspace(.global) const u8, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqBf16Impl(1, w, x, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_bf16_n4(w: [*]addrspace(.global) const u8, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqBf16Impl(4, w, x, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_bf16_n8(w: [*]addrspace(.global) const u8, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqBf16Impl(8, w, x, out, rows, cols, ntok, out_stride, accumulate, scale);
}

pub export fn mmq_bf16(w_bytes: [*]addrspace(.global) const u8, x: [*]addrspace(.global) const f32, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    const tx: u32 = @intCast(@workItemId(0));
    const ty: u32 = @intCast(@workItemId(1));
    const tid: u32 = ty * 16 + tx;
    const tile = swizzleTile2D(64, rows, ntok);
    const r0 = tile.r0;
    const t0 = tile.t0;
    const nb16 = cols / 16;
    const load_q: usize = tid & 3;
    const load_idx: usize = tid >> 2;
    const wr = r0 + @as(u32, @intCast(load_idx));
    const wt = t0 + @as(u32, @intCast(load_idx));
    var acc: [4][4]f32 = @splat(@splat(0.0));
    var b16: u32 = 0;
    while (b16 < nb16) : (b16 += 1) {
        const c0 = @as(usize, b16) * 16 + load_q * 4;
        if (wr < rows) {
            const wv = loadU32x2A4(w_bytes + @as(usize, wr) * @as(usize, cols) * 2, c0 * 2);
            lds_mmq_wq[(load_q * 4 + 0) * MMQ_STRIDE + load_idx] = @bitCast(bf16ToF32(@truncate(wv[0])));
            lds_mmq_wq[(load_q * 4 + 1) * MMQ_STRIDE + load_idx] = @bitCast(bf16ToF32(@truncate(wv[0] >> 16)));
            lds_mmq_wq[(load_q * 4 + 2) * MMQ_STRIDE + load_idx] = @bitCast(bf16ToF32(@truncate(wv[1])));
            lds_mmq_wq[(load_q * 4 + 3) * MMQ_STRIDE + load_idx] = @bitCast(bf16ToF32(@truncate(wv[1] >> 16)));
        } else {
            inline for (0..4) |k| lds_mmq_wq[(load_q * 4 + k) * MMQ_STRIDE + load_idx] = 0;
        }
        if (wt < ntok) {
            const xr = x + @as(usize, wt) * @as(usize, cols) + c0;
            inline for (0..4) |k| lds_mmq_xq[(load_q * 4 + k) * MMQ_STRIDE + load_idx] = @bitCast(xr[k]);
        } else {
            inline for (0..4) |k| lds_mmq_xq[(load_q * 4 + k) * MMQ_STRIDE + load_idx] = 0;
        }
        barrier();
        inline for (0..16) |k| {
            const wv4 = loadLdsU32x4(&lds_mmq_wq, k * MMQ_STRIDE + @as(usize, ty) * 4);
            const xv4 = loadLdsU32x4(&lds_mmq_xq, k * MMQ_STRIDE + @as(usize, tx) * 4);
            var wv: [4]f32 = undefined;
            var xv: [4]f32 = undefined;
            inline for (0..4) |i| {
                wv[i] = @bitCast(wv4[i]);
                xv[i] = @bitCast(xv4[i]);
            }
            inline for (0..4) |rr| {
                inline for (0..4) |tt| acc[rr][tt] = @mulAdd(f32, wv[rr], xv[tt], acc[rr][tt]);
            }
        }
        barrier();
    }
    inline for (0..4) |rr| {
        const r = r0 + ty * 4 + @as(u32, rr);
        if (r < rows) {
            inline for (0..4) |tt| {
                const t = t0 + tx * 4 + @as(u32, tt);
                if (t < ntok) storeResult(out, @as(usize, t) * @as(usize, out_stride) + r, acc[rr][tt], accumulate, scale);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wave32 DP4A (v_dot4_i32_i8) MMVQ for ALL 12 quantized GGUF formats

const MmvqExport = fn ([*]addrspace(.global) const u8, [*]addrspace(.global) const Q8_1_Block, [*]addrspace(.global) f32, u32, u32, u32, u32, u32, f32) callconv(.kernel) void;

inline fn mmvqQ8_0Impl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 34;
    const total_h = nb * 2;
    var acc: [NC]f32 = @splat(0.0);
    var hi: u32 = lane;
    while (hi < total_h) : (hi += 32) {
        const b = hi >> 1;
        const k0: usize = @as(usize, hi & 1) * 4;
        const blk = w_row + @as(usize, b) * 34;
        const d_w = f16ToF32(loadU16A2(blk, 0));
        var ww: [4]u32 = undefined;
        inline for (0..4) |k| ww[k] = loadU32A2(blk, 2 + (k0 + k) * 4);
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb = &qx[(@as(usize, t0) + ti) * @as(usize, nb) + b];
                var isum: i32 = 0;
                inline for (0..4) |k| isum = sdot4(ww[k], xb.q[k0 + k], isum);
                acc[ti] += (d_w * xb.d) * @as(f32, @floatFromInt(isum));
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqQ4_0Impl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 18;
    var acc: [NC]f32 = @splat(0.0);
    var b: u32 = lane;
    while (b < nb) : (b += 32) {
        const blk = w_row + @as(usize, b) * 18;
        const d = f16ToF32(loadU16A2(blk, 0));
        var wlo: [4]u32 = undefined;
        var whi: [4]u32 = undefined;
        inline for (0..4) |k| {
            const w = loadU32A2(blk, 2 + k * 4);
            wlo[k] = w & 0x0F0F0F0F;
            whi[k] = (w >> 4) & 0x0F0F0F0F;
        }
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb = &qx[(@as(usize, t0) + ti) * @as(usize, nb) + b];
                var isum: i32 = 0;
                inline for (0..4) |k| {
                    isum = sdot4(wlo[k], xb.q[k], isum);
                    isum = sdot4(whi[k], xb.q[4 + k], isum);
                }
                acc[ti] += (d * xb.d) * @as(f32, @floatFromInt(isum)) - (8.0 * d) * xb.s;
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqQ4_1Impl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 20;
    var acc: [NC]f32 = @splat(0.0);
    var b: u32 = lane;
    while (b < nb) : (b += 32) {
        const blk = w_row + @as(usize, b) * 20;
        const dm = loadU32A4(blk, 0);
        const d = f16ToF32(@truncate(dm));
        const m = f16ToF32(@truncate(dm >> 16));
        const qv = loadU32x4A4(blk, 4);
        var wlo: [4]u32 = undefined;
        var whi: [4]u32 = undefined;
        inline for (0..4) |k| {
            wlo[k] = qv[k] & 0x0F0F0F0F;
            whi[k] = (qv[k] >> 4) & 0x0F0F0F0F;
        }
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb = &qx[(@as(usize, t0) + ti) * @as(usize, nb) + b];
                var isum: i32 = 0;
                inline for (0..4) |k| {
                    isum = sdot4(wlo[k], xb.q[k], isum);
                    isum = sdot4(whi[k], xb.q[4 + k], isum);
                }
                acc[ti] += (d * xb.d) * @as(f32, @floatFromInt(isum)) + m * xb.s;
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqQ5_0Impl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 22;
    var acc: [NC]f32 = @splat(0.0);
    var b: u32 = lane;
    while (b < nb) : (b += 32) {
        const blk = w_row + @as(usize, b) * 22;
        const d = f16ToF32(loadU16A2(blk, 0));
        const qh = loadU32A2(blk, 2);
        var wlo: [4]u32 = undefined;
        var whi: [4]u32 = undefined;
        inline for (0..4) |k| {
            const w = loadU32A2(blk, 6 + k * 4);
            wlo[k] = (w & 0x0F0F0F0F) | (spread4Bits(qh >> @as(u5, @intCast(k * 4))) << 4);
            whi[k] = ((w >> 4) & 0x0F0F0F0F) | (spread4Bits(qh >> @as(u5, @intCast(16 + k * 4))) << 4);
        }
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb = &qx[(@as(usize, t0) + ti) * @as(usize, nb) + b];
                var isum: i32 = 0;
                inline for (0..4) |k| {
                    isum = sdot4(wlo[k], xb.q[k], isum);
                    isum = sdot4(whi[k], xb.q[4 + k], isum);
                }
                acc[ti] += (d * xb.d) * @as(f32, @floatFromInt(isum)) - (16.0 * d) * xb.s;
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqQ5_1Impl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 24;
    var acc: [NC]f32 = @splat(0.0);
    var b: u32 = lane;
    while (b < nb) : (b += 32) {
        const blk = w_row + @as(usize, b) * 24;
        const dm = loadU32A4(blk, 0);
        const d = f16ToF32(@truncate(dm));
        const m = f16ToF32(@truncate(dm >> 16));
        const qh = loadU32A4(blk, 4);
        const qv = loadU32x4A4(blk, 8);
        var wlo: [4]u32 = undefined;
        var whi: [4]u32 = undefined;
        inline for (0..4) |k| {
            wlo[k] = (qv[k] & 0x0F0F0F0F) | (spread4Bits(qh >> @as(u5, @intCast(k * 4))) << 4);
            whi[k] = ((qv[k] >> 4) & 0x0F0F0F0F) | (spread4Bits(qh >> @as(u5, @intCast(16 + k * 4))) << 4);
        }
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb = &qx[(@as(usize, t0) + ti) * @as(usize, nb) + b];
                var isum: i32 = 0;
                inline for (0..4) |k| {
                    isum = sdot4(wlo[k], xb.q[k], isum);
                    isum = sdot4(whi[k], xb.q[4 + k], isum);
                }
                acc[ti] += (d * xb.d) * @as(f32, @floatFromInt(isum)) + m * xb.s;
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqIq4NlImpl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 18;
    var acc: [NC]f32 = @splat(0.0);
    var b: u32 = lane;
    while (b < nb) : (b += 32) {
        const blk = w_row + @as(usize, b) * 18;
        const d = f16ToF32(loadU16A2(blk, 0));
        var wlo: [4]u32 = undefined;
        var whi: [4]u32 = undefined;
        inline for (0..4) |k| {
            const pair = unpackIq4Pair(loadU32A2(blk, 2 + k * 4));
            wlo[k] = pair.lo;
            whi[k] = pair.hi;
        }
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb = &qx[(@as(usize, t0) + ti) * @as(usize, nb) + b];
                var isum: i32 = 0;
                inline for (0..4) |k| {
                    isum = sdot4(wlo[k], xb.q[k], isum);
                    isum = sdot4(whi[k], xb.q[4 + k], isum);
                }
                acc[ti] += (d * xb.d) * @as(f32, @floatFromInt(isum));
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqQ2KImpl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 256;
    const nb_q8 = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 84;
    const total_sub = nb * 16;
    var acc: [NC]f32 = @splat(0.0);
    var sub: u32 = lane;
    while (sub < total_sub) : (sub += 32) {
        const b = sub >> 4;
        const is = sub & 15;
        const blk = w_row + @as(usize, b) * 84;
        const dm = loadU32A4(blk, 80);
        const d = f16ToF32(@truncate(dm));
        const dmin = f16ToF32(@truncate(dm >> 16));
        const sc_b = blk[is];
        const dl = d * @as(f32, @floatFromInt(sc_b & 0x0F));
        const ml = dmin * @as(f32, @floatFromInt(sc_b >> 4));
        const half = is >> 3;
        const in_half = is & 7;
        const sh: u5 = @intCast((in_half >> 1) * 2);
        const q_off: usize = 16 + @as(usize, half) * 32 + (if ((in_half & 1) != 0) @as(usize, 16) else 0);
        const qv = loadU32x4A4(blk, q_off);
        var qw: [4]u32 = undefined;
        inline for (0..4) |k| qw[k] = (qv[k] >> sh) & 0x03030303;
        const sb32 = @as(usize, b) * 8 + (is >> 1);
        const k_base: usize = @as(usize, is & 1) * 4;
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb = &qx[(@as(usize, t0) + ti) * @as(usize, nb_q8) + sb32];
                var isum: i32 = 0;
                var xsum: i32 = 0;
                inline for (0..4) |k| {
                    const xw = xb.q[k_base + k];
                    isum = sdot4(qw[k], xw, isum);
                    xsum = sdot4(0x01010101, xw, xsum);
                }
                acc[ti] += (dl * @as(f32, @floatFromInt(isum)) - ml * @as(f32, @floatFromInt(xsum))) * xb.d;
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqQ3KImpl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 256;
    const nb_q8 = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 110;
    const total_sub = nb * 16;
    var acc: [NC]f32 = @splat(0.0);
    var sub: u32 = lane;
    while (sub < total_sub) : (sub += 32) {
        const b = sub >> 4;
        const is = sub & 15;
        const blk = w_row + @as(usize, b) * 110;
        const d = f16ToF32(loadU16A2(blk, 108));
        const dl = d * @as(f32, @floatFromInt(scaleK3(blk + 96, is)));
        const half = is >> 3;
        const in_half = is & 7;
        const j = in_half >> 1;
        const sh: u5 = @intCast(j * 2);
        const hsh: u5 = @intCast(half * 4 + j);
        const od: usize = if ((in_half & 1) != 0) 16 else 0;
        const q_off: usize = 32 + @as(usize, half) * 32 + od;
        var qw: [4]u32 = undefined;
        inline for (0..4) |k| {
            const q2 = (loadU32A2(blk, q_off + k * 4) >> sh) & 0x03030303;
            const inv_hm = ((loadU32A2(blk, od + k * 4) ^ 0xFFFFFFFF) >> hsh) & 0x01010101;
            qw[k] = q2 | (inv_hm * 0xFC);
        }
        const sb32 = @as(usize, b) * 8 + (is >> 1);
        const k_base: usize = @as(usize, is & 1) * 4;
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb = &qx[(@as(usize, t0) + ti) * @as(usize, nb_q8) + sb32];
                var isum: i32 = 0;
                inline for (0..4) |k| isum = sdot4(qw[k], xb.q[k_base + k], isum);
                acc[ti] += (dl * xb.d) * @as(f32, @floatFromInt(isum));
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqQ4KImpl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 256;
    const nb_q8 = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 144;
    const total_q = nb * 16;
    var acc: [NC]f32 = @splat(0.0);
    var qi: u32 = lane;
    while (qi < total_q) : (qi += 32) {
        const b = qi >> 4;
        const chq = qi & 15;
        const chunk = chq >> 2;
        const qpart = chq & 3;
        const k0: usize = @as(usize, qpart) * 2;
        const blk = w_row + @as(usize, b) * 144;
        const dm = loadU32A4(blk, 0);
        const d = f16ToF32(@truncate(dm));
        const dmin = if (qpart == 0) f16ToF32(@truncate(dm >> 16)) else 0.0;
        const sm = scaleMinK4PairA2(blk + 4, chunk);
        const dl0 = d * @as(f32, @floatFromInt(sm.sc0));
        const dl1 = d * @as(f32, @floatFromInt(sm.sc1));
        const ml0 = dmin * @as(f32, @floatFromInt(sm.mn0));
        const ml1 = dmin * @as(f32, @floatFromInt(sm.mn1));
        const wv = loadU32x2A4(blk + 16 + @as(usize, chunk) * 32 + k0 * 4, 0);
        const lo0 = wv[0] & 0x0F0F0F0F;
        const lo1 = wv[1] & 0x0F0F0F0F;
        const hi0 = (wv[0] >> 4) & 0x0F0F0F0F;
        const hi1 = (wv[1] >> 4) & 0x0F0F0F0F;
        const sb_base = @as(usize, b) * 8 + @as(usize, chunk) * 2;
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb0 = &qx[(@as(usize, t0) + ti) * @as(usize, nb_q8) + sb_base];
                const xb1 = &qx[(@as(usize, t0) + ti) * @as(usize, nb_q8) + sb_base + 1];
                const is0 = sdot4(lo1, xb0.q[k0 + 1], sdot4(lo0, xb0.q[k0], 0));
                const is1 = sdot4(hi1, xb1.q[k0 + 1], sdot4(hi0, xb1.q[k0], 0));
                acc[ti] += (dl0 * xb0.d) * @as(f32, @floatFromInt(is0)) + (dl1 * xb1.d) * @as(f32, @floatFromInt(is1)) - ml0 * xb0.s - ml1 * xb1.s;
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqQ5KImpl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 256;
    const nb_q8 = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 176;
    const total_q = nb * 16;
    var acc: [NC]f32 = @splat(0.0);
    var qi: u32 = lane;
    while (qi < total_q) : (qi += 32) {
        const b = qi >> 4;
        const chq = qi & 15;
        const chunk = chq >> 2;
        const qpart = chq & 3;
        const k0: usize = @as(usize, qpart) * 2;
        const blk = w_row + @as(usize, b) * 176;
        const dm = loadU32A4(blk, 0);
        const d = f16ToF32(@truncate(dm));
        const dmin = if (qpart == 0) f16ToF32(@truncate(dm >> 16)) else 0.0;
        const sm = scaleMinK4PairA2(blk + 4, chunk);
        const dl0 = d * @as(f32, @floatFromInt(sm.sc0));
        const dl1 = d * @as(f32, @floatFromInt(sm.sc1));
        const ml0 = dmin * @as(f32, @floatFromInt(sm.mn0));
        const ml1 = dmin * @as(f32, @floatFromInt(sm.mn1));
        const sh0: u5 = @intCast(chunk * 2);
        const wv = loadU32x2A4(blk + 48 + @as(usize, chunk) * 32 + k0 * 4, 0);
        const hv = loadU32x2A4(blk + 16 + k0 * 4, 0);
        const h0 = hv[0] >> sh0;
        const h1 = hv[1] >> sh0;
        const lo0 = (wv[0] & 0x0F0F0F0F) | ((h0 & 0x01010101) << 4);
        const lo1 = (wv[1] & 0x0F0F0F0F) | ((h1 & 0x01010101) << 4);
        const hi0 = ((wv[0] >> 4) & 0x0F0F0F0F) | (((h0 >> 1) & 0x01010101) << 4);
        const hi1 = ((wv[1] >> 4) & 0x0F0F0F0F) | (((h1 >> 1) & 0x01010101) << 4);
        const sb_base = @as(usize, b) * 8 + @as(usize, chunk) * 2;
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb0 = &qx[(@as(usize, t0) + ti) * @as(usize, nb_q8) + sb_base];
                const xb1 = &qx[(@as(usize, t0) + ti) * @as(usize, nb_q8) + sb_base + 1];
                const is0 = sdot4(lo1, xb0.q[k0 + 1], sdot4(lo0, xb0.q[k0], 0));
                const is1 = sdot4(hi1, xb1.q[k0 + 1], sdot4(hi0, xb1.q[k0], 0));
                acc[ti] += (dl0 * xb0.d) * @as(f32, @floatFromInt(is0)) + (dl1 * xb1.d) * @as(f32, @floatFromInt(is1)) - ml0 * xb0.s - ml1 * xb1.s;
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqQ6KImpl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 256;
    const nb_q8 = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 210;
    const total_c = nb * 32;
    var acc: [NC]f32 = @splat(0.0);
    var ci: u32 = lane;
    while (ci < total_c) : (ci += 32) {
        const g = ci >> 1;
        const sub8: usize = @as(usize, ci & 1) * 8;
        const b = g / 16;
        const g_in = g % 16;
        const half = g_in / 8;
        const m = (g_in % 8) / 2;
        const off16: usize = @as(usize, g_in & 1) * 16;
        const blk = w_row + @as(usize, b) * 210;
        const d = f16ToF32(loadU16A2(blk, 208));
        const sc_pair = loadU16A2(blk, 192 + @as(usize, g_in & ~@as(u32, 1)));
        const sc_b: u8 = @truncate(if ((g_in & 1) != 0) (sc_pair >> 8) else sc_pair);
        const ds = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_b))));
        const ql = blk + @as(usize, half) * 64 + (if (m == 1 or m == 3) @as(usize, 32) else 0) + off16 + sub8;
        const qh = blk + 128 + @as(usize, half) * 32 + off16 + sub8;
        const msh: u5 = @intCast(m * 2);
        const k0: usize = @as(usize, g_in & 1) * 4 + @as(usize, ci & 1) * 2;
        var qw: [2]u32 = undefined;
        inline for (0..2) |k| {
            const wl = loadU32A2(ql, k * 4);
            const nib = if (m < 2) (wl & 0x0F0F0F0F) else ((wl >> 4) & 0x0F0F0F0F);
            const hb = ((loadU32A2(qh, k * 4) >> msh) & 0x03030303) << 4;
            qw[k] = sub32Bytes(nib | hb);
        }
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb = &qx[(@as(usize, t0) + ti) * @as(usize, nb_q8) + @as(usize, b) * 8 + @as(usize, half) * 4 + m];
                var isum: i32 = 0;
                inline for (0..2) |k| isum = sdot4(qw[k], xb.q[k0 + k], isum);
                acc[ti] += (ds * xb.d) * @as(f32, @floatFromInt(isum));
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

inline fn mmvqIq4XsImpl(comptime NC: u32, w_bytes: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const t0: u32 = @intCast(@workGroupId(1) * NC);
    const nt_here: u32 = if (NC == 1) 1 else (if (ntok - t0 >= NC) NC else ntok - t0);
    const nb = cols / 256;
    const nb_q8 = cols / 32;
    const w_row = w_bytes + @as(usize, r) * @as(usize, nb) * 136;
    const total_sub = nb * 8;
    var acc: [NC]f32 = @splat(0.0);
    var sub: u32 = lane;
    while (sub < total_sub) : (sub += 32) {
        const b = sub >> 3;
        const ib = sub & 7;
        const blk = w_row + @as(usize, b) * 136;
        const hdr0 = loadU32A4(blk, 0);
        const hdr1 = loadU32A4(blk, 4);
        const d = f16ToF32(@truncate(hdr0));
        const lo: u32 = (hdr1 >> @as(u5, @intCast(ib * 4))) & 0x0F;
        const hi: u32 = ((hdr0 >> 16) >> @as(u5, @intCast(ib * 2))) & 3;
        const dl = d * @as(f32, @floatFromInt(@as(i32, @intCast(lo | (hi << 4))) - 32));
        const qv = loadU32x4A4(blk + 8 + @as(usize, ib) * 16, 0);
        var wlo: [4]u32 = undefined;
        var whi: [4]u32 = undefined;
        inline for (0..4) |k| {
            const pair = unpackIq4Pair(qv[k]);
            wlo[k] = pair.lo;
            whi[k] = pair.hi;
        }
        inline for (0..NC) |ti| {
            if (NC == 1 or ti < nt_here) {
                const xb = &qx[(@as(usize, t0) + ti) * @as(usize, nb_q8) + sub];
                var isum: i32 = 0;
                inline for (0..4) |k| {
                    isum = sdot4(wlo[k], xb.q[k], isum);
                    isum = sdot4(whi[k], xb.q[4 + k], isum);
                }
                acc[ti] += (dl * xb.d) * @as(f32, @floatFromInt(isum));
            }
        }
    }
    inline for (0..NC) |ti| {
        if (NC == 1 or ti < nt_here) {
            const sum = waveReduceSum32(acc[ti]);
            if (lane == 0) storeResult(out, (@as(usize, t0) + ti) * @as(usize, out_stride) + r, sum, accumulate, scale);
        }
    }
}

pub export fn mmvq_q8_0_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ8_0Impl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q8_0_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ8_0Impl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q8_0_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ8_0Impl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q4_0_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ4_0Impl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q4_0_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ4_0Impl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q4_0_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ4_0Impl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q4_1_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ4_1Impl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q4_1_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ4_1Impl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q4_1_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ4_1Impl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q5_0_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ5_0Impl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q5_0_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ5_0Impl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q5_0_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ5_0Impl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q5_1_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ5_1Impl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q5_1_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ5_1Impl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q5_1_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ5_1Impl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_iq4_nl_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqIq4NlImpl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_iq4_nl_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqIq4NlImpl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_iq4_nl_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqIq4NlImpl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q2_k_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ2KImpl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q2_k_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ2KImpl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q2_k_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ2KImpl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q3_k_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ3KImpl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q3_k_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ3KImpl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q3_k_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ3KImpl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q4_k_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ4KImpl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q4_k_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ4KImpl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q4_k_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ4KImpl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q5_k_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ5KImpl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q5_k_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ5KImpl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q5_k_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ5KImpl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q6_k_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ6KImpl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q6_k_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ6KImpl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_q6_k_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqQ6KImpl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_iq4_xs_n1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqIq4XsImpl(1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_iq4_xs_n4(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqIq4XsImpl(4, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmvq_iq4_xs_n8(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmvqIq4XsImpl(8, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}

// ---------------------------------------------------------------------------
// 64x64x64 Zero-Bank-Conflict 8-Wave DP4A MMQ for Prefill (ntok >= 12)

const MmqKind = enum { q8_0, q4_0, q4_1, q5_0, q5_1, iq4_nl, q2_k, q3_k, q4_k, q5_k, q6_k, iq4_xs };

inline fn mmqImpl(
    comptime kind: MmqKind,
    w_bytes: [*]addrspace(.global) const u8,
    qx: [*]addrspace(.global) const Q8_1_Block,
    out: [*]addrspace(.global) f32,
    rows: u32,
    cols: u32,
    ntok: u32,
    out_stride: u32,
    accumulate: u32,
    scale: f32,
) void {
    const tx: u32 = @intCast(@workItemId(0));
    const ty: u32 = @intCast(@workItemId(1));
    const tid: u32 = ty * 16 + tx;
    const tile = swizzleTile2D(64, rows, ntok);
    const r0 = tile.r0;
    const t0 = tile.t0;
    const nb_q8 = cols / 32;
    const nb_k = cols / 256;
    const nb64 = cols / 64;
    const row_bytes: usize = switch (kind) {
        .q8_0 => @as(usize, nb_q8) * 34,
        .q4_0, .iq4_nl => @as(usize, nb_q8) * 18,
        .q4_1 => @as(usize, nb_q8) * 20,
        .q5_0 => @as(usize, nb_q8) * 22,
        .q5_1 => @as(usize, nb_q8) * 24,
        .q2_k => @as(usize, nb_k) * 84,
        .q3_k => @as(usize, nb_k) * 110,
        .q4_k => @as(usize, nb_k) * 144,
        .q5_k => @as(usize, nb_k) * 176,
        .q6_k => @as(usize, nb_k) * 210,
        .iq4_xs => @as(usize, nb_k) * 136,
    };

    var acc: [4][4]f32 = @splat(@splat(0.0));
    const load_q: usize = tid & 3;
    const load_idx: usize = tid >> 2;
    const k0: usize = load_q * 2;

    var b64: u32 = 0;
    while (b64 < nb64) : (b64 += 1) {
        const b32_0 = b64 * 2;
        const wr = r0 + @as(u32, @intCast(load_idx));
        if (wr < rows) {
            const w_row = w_bytes + @as(usize, wr) * row_bytes;
            switch (kind) {
                .q8_0 => inline for (0..2) |p| {
                    const blk = w_row + @as(usize, b32_0 + p) * 34;
                    const wv = loadU32x2A2(blk, 2 + k0 * 4);
                    inline for (0..2) |k| lds_mmq_wq[(p * 8 + k0 + k) * MMQ_STRIDE + load_idx] = wv[k];
                    if (load_q == 0) {
                        lds_mmq_wd[p * 64 + load_idx] = f16ToF32(loadU16A2(blk, 0));
                        lds_mmq_wm[p * 64 + load_idx] = 0.0;
                    }
                },
                .q4_0 => inline for (0..2) |p| {
                    const blk = w_row + @as(usize, b32_0 + p) * 18;
                    const w = loadU32A2(blk, 2 + load_q * 4);
                    lds_mmq_wq[(p * 8 + load_q) * MMQ_STRIDE + load_idx] = w & 0x0F0F0F0F;
                    lds_mmq_wq[(p * 8 + 4 + load_q) * MMQ_STRIDE + load_idx] = (w >> 4) & 0x0F0F0F0F;
                    if (load_q == 0) {
                        const d = f16ToF32(loadU16A2(blk, 0));
                        lds_mmq_wd[p * 64 + load_idx] = d;
                        lds_mmq_wm[p * 64 + load_idx] = 8.0 * d;
                    }
                },
                .q4_1 => inline for (0..2) |p| {
                    const blk = w_row + @as(usize, b32_0 + p) * 20;
                    const w = loadU32A4(blk, 4 + load_q * 4);
                    lds_mmq_wq[(p * 8 + load_q) * MMQ_STRIDE + load_idx] = w & 0x0F0F0F0F;
                    lds_mmq_wq[(p * 8 + 4 + load_q) * MMQ_STRIDE + load_idx] = (w >> 4) & 0x0F0F0F0F;
                    if (load_q == 0) {
                        const dm = loadU32A4(blk, 0);
                        lds_mmq_wd[p * 64 + load_idx] = f16ToF32(@truncate(dm));
                        lds_mmq_wm[p * 64 + load_idx] = -f16ToF32(@truncate(dm >> 16));
                    }
                },
                .q5_0 => inline for (0..2) |p| {
                    const blk = w_row + @as(usize, b32_0 + p) * 22;
                    const qh = loadU32A2(blk, 2);
                    const w = loadU32A2(blk, 6 + load_q * 4);
                    lds_mmq_wq[(p * 8 + load_q) * MMQ_STRIDE + load_idx] = (w & 0x0F0F0F0F) | (spread4Bits(qh >> @as(u5, @intCast(load_q * 4))) << 4);
                    lds_mmq_wq[(p * 8 + 4 + load_q) * MMQ_STRIDE + load_idx] = ((w >> 4) & 0x0F0F0F0F) | (spread4Bits(qh >> @as(u5, @intCast(16 + load_q * 4))) << 4);
                    if (load_q == 0) {
                        const d = f16ToF32(loadU16A2(blk, 0));
                        lds_mmq_wd[p * 64 + load_idx] = d;
                        lds_mmq_wm[p * 64 + load_idx] = 16.0 * d;
                    }
                },
                .q5_1 => inline for (0..2) |p| {
                    const blk = w_row + @as(usize, b32_0 + p) * 24;
                    const qh = loadU32A4(blk, 4);
                    const w = loadU32A4(blk, 8 + load_q * 4);
                    lds_mmq_wq[(p * 8 + load_q) * MMQ_STRIDE + load_idx] = (w & 0x0F0F0F0F) | (spread4Bits(qh >> @as(u5, @intCast(load_q * 4))) << 4);
                    lds_mmq_wq[(p * 8 + 4 + load_q) * MMQ_STRIDE + load_idx] = ((w >> 4) & 0x0F0F0F0F) | (spread4Bits(qh >> @as(u5, @intCast(16 + load_q * 4))) << 4);
                    if (load_q == 0) {
                        const dm = loadU32A4(blk, 0);
                        lds_mmq_wd[p * 64 + load_idx] = f16ToF32(@truncate(dm));
                        lds_mmq_wm[p * 64 + load_idx] = -f16ToF32(@truncate(dm >> 16));
                    }
                },
                .iq4_nl => inline for (0..2) |p| {
                    const blk = w_row + @as(usize, b32_0 + p) * 18;
                    const pair = unpackIq4Pair(loadU32A2(blk, 2 + load_q * 4));
                    lds_mmq_wq[(p * 8 + load_q) * MMQ_STRIDE + load_idx] = pair.lo;
                    lds_mmq_wq[(p * 8 + 4 + load_q) * MMQ_STRIDE + load_idx] = pair.hi;
                    if (load_q == 0) {
                        lds_mmq_wd[p * 64 + load_idx] = f16ToF32(loadU16A2(blk, 0));
                        lds_mmq_wm[p * 64 + load_idx] = 0.0;
                    }
                },
                .q2_k => {
                    const b = b64 >> 2;
                    const blk = w_row + @as(usize, b) * 84;
                    const half = (b64 >> 1) & 1;
                    const m0 = (b64 & 1) * 2;
                    const is0 = (b64 & 3) * 4;
                    const od: usize = if (load_q >= 2) 16 else 0;
                    const off8: usize = (load_q & 1) * 8;
                    inline for (0..2) |p| {
                        const m = m0 + p;
                        const q_off = 16 + @as(usize, half) * 32 + od + off8;
                        const sh: u5 = @intCast(m * 2);
                        inline for (0..2) |k| lds_mmq_wq[(p * 8 + k0 + k) * MMQ_STRIDE + load_idx] = (loadU32A4(blk, q_off + k * 4) >> sh) & 0x03030303;
                    }
                    if (load_q == 0) {
                        const dm = loadU32A4(blk, 80);
                        const d = f16ToF32(@truncate(dm));
                        const dmin = f16ToF32(@truncate(dm >> 16));
                        inline for (0..2) |p| {
                            const s0 = blk[is0 + p * 2];
                            const s1 = blk[is0 + p * 2 + 1];
                            lds_mmq_wd[p * 64 + load_idx] = d * @as(f32, @floatFromInt(s0 & 0x0F));
                            lds_mmq_wm[p * 64 + load_idx] = d * @as(f32, @floatFromInt(s1 & 0x0F));
                            lds_mmq_q2m[(p * 2 + 0) * 64 + load_idx] = dmin * @as(f32, @floatFromInt(s0 >> 4));
                            lds_mmq_q2m[(p * 2 + 1) * 64 + load_idx] = dmin * @as(f32, @floatFromInt(s1 >> 4));
                        }
                    }
                },
                .q3_k => {
                    const b = b64 >> 2;
                    const blk = w_row + @as(usize, b) * 110;
                    const half = (b64 >> 1) & 1;
                    const j0 = (b64 & 1) * 2;
                    const is0 = (b64 & 3) * 4;
                    const od: usize = if (load_q >= 2) 16 else 0;
                    const off8: usize = (load_q & 1) * 8;
                    inline for (0..2) |p| {
                        const j = j0 + p;
                        const q_off = 32 + @as(usize, half) * 32 + od + off8;
                        const sh: u5 = @intCast(j * 2);
                        const hsh: u5 = @intCast(half * 4 + j);
                        inline for (0..2) |k| {
                            const q2 = (loadU32A2(blk, q_off + k * 4) >> sh) & 0x03030303;
                            const inv_hm = ((loadU32A2(blk, od + off8 + k * 4) ^ 0xFFFFFFFF) >> hsh) & 0x01010101;
                            lds_mmq_wq[(p * 8 + k0 + k) * MMQ_STRIDE + load_idx] = q2 | (inv_hm * 0xFC);
                        }
                    }
                    if (load_q == 0) {
                        const d = f16ToF32(loadU16A2(blk, 108));
                        inline for (0..2) |p| {
                            lds_mmq_wd[p * 64 + load_idx] = d * @as(f32, @floatFromInt(scaleK3(blk + 96, is0 + p * 2)));
                            lds_mmq_wm[p * 64 + load_idx] = d * @as(f32, @floatFromInt(scaleK3(blk + 96, is0 + p * 2 + 1)));
                        }
                    }
                },
                .q4_k => {
                    const b = b64 >> 2;
                    const chunk = b64 & 3;
                    const blk = w_row + @as(usize, b) * 144;
                    const wv = loadU32x2A4(blk + 16 + @as(usize, chunk) * 32 + k0 * 4, 0);
                    inline for (0..2) |k| {
                        lds_mmq_wq[(k0 + k) * MMQ_STRIDE + load_idx] = wv[k] & 0x0F0F0F0F;
                        lds_mmq_wq[(8 + k0 + k) * MMQ_STRIDE + load_idx] = (wv[k] >> 4) & 0x0F0F0F0F;
                    }
                    if (load_q == 0) {
                        const dm = loadU32A4(blk, 0);
                        const d = f16ToF32(@truncate(dm));
                        const dmin = f16ToF32(@truncate(dm >> 16));
                        const sm = scaleMinK4PairA2(blk + 4, chunk);
                        lds_mmq_wd[0 * 64 + load_idx] = d * @as(f32, @floatFromInt(sm.sc0));
                        lds_mmq_wd[1 * 64 + load_idx] = d * @as(f32, @floatFromInt(sm.sc1));
                        lds_mmq_wm[0 * 64 + load_idx] = dmin * @as(f32, @floatFromInt(sm.mn0));
                        lds_mmq_wm[1 * 64 + load_idx] = dmin * @as(f32, @floatFromInt(sm.mn1));
                    }
                },
                .q5_k => {
                    const b = b64 >> 2;
                    const chunk = b64 & 3;
                    const blk = w_row + @as(usize, b) * 176;
                    const sh0: u5 = @intCast(chunk * 2);
                    const wv = loadU32x2A4(blk + 48 + @as(usize, chunk) * 32 + k0 * 4, 0);
                    const hv = loadU32x2A4(blk + 16 + k0 * 4, 0);
                    inline for (0..2) |k| {
                        const h = hv[k] >> sh0;
                        lds_mmq_wq[(k0 + k) * MMQ_STRIDE + load_idx] = (wv[k] & 0x0F0F0F0F) | ((h & 0x01010101) << 4);
                        lds_mmq_wq[(8 + k0 + k) * MMQ_STRIDE + load_idx] = ((wv[k] >> 4) & 0x0F0F0F0F) | (((h >> 1) & 0x01010101) << 4);
                    }
                    if (load_q == 0) {
                        const dm = loadU32A4(blk, 0);
                        const d = f16ToF32(@truncate(dm));
                        const dmin = f16ToF32(@truncate(dm >> 16));
                        const sm = scaleMinK4PairA2(blk + 4, chunk);
                        lds_mmq_wd[0 * 64 + load_idx] = d * @as(f32, @floatFromInt(sm.sc0));
                        lds_mmq_wd[1 * 64 + load_idx] = d * @as(f32, @floatFromInt(sm.sc1));
                        lds_mmq_wm[0 * 64 + load_idx] = dmin * @as(f32, @floatFromInt(sm.mn0));
                        lds_mmq_wm[1 * 64 + load_idx] = dmin * @as(f32, @floatFromInt(sm.mn1));
                    }
                },
                .q6_k => {
                    const b = b64 >> 2;
                    const blk = w_row + @as(usize, b) * 210;
                    const half = (b64 >> 1) & 1;
                    const m0 = (b64 & 1) * 2;
                    inline for (0..2) |p| {
                        const m = m0 + p;
                        const ql = blk + @as(usize, half) * 64 + (if (m == 1 or m == 3) @as(usize, 32) else 0) + k0 * 4;
                        const qh = blk + 128 + @as(usize, half) * 32 + k0 * 4;
                        const msh: u5 = @intCast(m * 2);
                        const wlv = loadU32x2A2(ql, 0);
                        const qhv = loadU32x2A2(qh, 0);
                        inline for (0..2) |k| {
                            const nib = if (m < 2) (wlv[k] & 0x0F0F0F0F) else ((wlv[k] >> 4) & 0x0F0F0F0F);
                            const hb = ((qhv[k] >> msh) & 0x03030303) << 4;
                            lds_mmq_wq[(p * 8 + k0 + k) * MMQ_STRIDE + load_idx] = sub32Bytes(nib | hb);
                        }
                    }
                    if (load_q == 0) {
                        const d = f16ToF32(loadU16A2(blk, 208));
                        inline for (0..2) |p| {
                            const sc_pair = loadU16A2(blk, 192 + @as(usize, half) * 8 + @as(usize, m0 + p) * 2);
                            const s0: i8 = @bitCast(@as(u8, @truncate(sc_pair)));
                            const s1: i8 = @bitCast(@as(u8, @truncate(sc_pair >> 8)));
                            lds_mmq_wd[p * 64 + load_idx] = d * @as(f32, @floatFromInt(s0));
                            lds_mmq_wm[p * 64 + load_idx] = d * @as(f32, @floatFromInt(s1));
                        }
                    }
                },
                .iq4_xs => {
                    const b = b64 >> 2;
                    const ib0 = (b64 & 3) * 2;
                    const blk = w_row + @as(usize, b) * 136;
                    inline for (0..2) |p| {
                        const ib = ib0 + p;
                        const pair = unpackIq4Pair(loadU32A4(blk + 8 + @as(usize, ib) * 16, load_q * 4));
                        lds_mmq_wq[(p * 8 + load_q) * MMQ_STRIDE + load_idx] = pair.lo;
                        lds_mmq_wq[(p * 8 + 4 + load_q) * MMQ_STRIDE + load_idx] = pair.hi;
                    }
                    if (load_q == 0) {
                        const hdr0 = loadU32A4(blk, 0);
                        const hdr1 = loadU32A4(blk, 4);
                        const d = f16ToF32(@truncate(hdr0));
                        inline for (0..2) |p| {
                            const ib = ib0 + p;
                            const lo: u32 = (hdr1 >> @as(u5, @intCast(ib * 4))) & 0x0F;
                            const hi: u32 = ((hdr0 >> 16) >> @as(u5, @intCast(ib * 2))) & 3;
                            lds_mmq_wd[p * 64 + load_idx] = d * @as(f32, @floatFromInt(@as(i32, @intCast(lo | (hi << 4))) - 32));
                            lds_mmq_wm[p * 64 + load_idx] = 0.0;
                        }
                    }
                },
            }
        } else {
            inline for (0..2) |p| {
                inline for (0..2) |k| lds_mmq_wq[(p * 8 + k0 + k) * MMQ_STRIDE + load_idx] = 0;
                if (load_q == 0) {
                    lds_mmq_wd[p * 64 + load_idx] = 0.0;
                    lds_mmq_wm[p * 64 + load_idx] = 0.0;
                    if (kind == .q2_k) {
                        lds_mmq_q2m[(p * 2 + 0) * 64 + load_idx] = 0.0;
                        lds_mmq_q2m[(p * 2 + 1) * 64 + load_idx] = 0.0;
                    }
                }
            }
        }

        const wt = t0 + @as(u32, @intCast(load_idx));
        if (wt < ntok) {
            inline for (0..2) |p| {
                const xb = &qx[@as(usize, wt) * @as(usize, nb_q8) + b32_0 + p];
                const xv2 = @as(*align(4) addrspace(.global) const @Vector(2, u32), @ptrCast(&xb.q[k0])).*;
                inline for (0..2) |k| lds_mmq_xq[(p * 8 + k0 + k) * MMQ_STRIDE + load_idx] = xv2[k];
                if (load_q == 0) {
                    lds_mmq_xd[p * 64 + load_idx] = xb.d;
                    lds_mmq_xs[p * 64 + load_idx] = xb.s;
                }
            }
        } else {
            inline for (0..2) |p| {
                inline for (0..2) |k| lds_mmq_xq[(p * 8 + k0 + k) * MMQ_STRIDE + load_idx] = 0;
                if (load_q == 0) {
                    lds_mmq_xd[p * 64 + load_idx] = 0.0;
                    lds_mmq_xs[p * 64 + load_idx] = 0.0;
                }
            }
        }
        barrier();

        const r_lds: usize = @as(usize, ty) * 4;
        const t_lds: usize = @as(usize, tx) * 4;
        inline for (0..2) |p| {
            const xdv = loadLdsF32x4(&lds_mmq_xd, p * 64 + t_lds);
            if (kind == .q6_k or kind == .q3_k) {
                var isum: [4][4]i32 = @splat(@splat(0));
                inline for (0..4) |k| {
                    const wv = loadLdsU32x4(&lds_mmq_wq, (p * 8 + k) * MMQ_STRIDE + r_lds);
                    const xv = loadLdsU32x4(&lds_mmq_xq, (p * 8 + k) * MMQ_STRIDE + t_lds);
                    inline for (0..4) |rr| {
                        inline for (0..4) |tt| isum[rr][tt] = sdot4(wv[rr], xv[tt], isum[rr][tt]);
                    }
                }
                const wdv0 = loadLdsF32x4(&lds_mmq_wd, p * 64 + r_lds);
                inline for (0..4) |rr| {
                    inline for (0..4) |tt| {
                        acc[rr][tt] = @mulAdd(f32, wdv0[rr] * xdv[tt], @floatFromInt(isum[rr][tt]), acc[rr][tt]);
                    }
                }
                isum = @splat(@splat(0));
                inline for (4..8) |k| {
                    const wv = loadLdsU32x4(&lds_mmq_wq, (p * 8 + k) * MMQ_STRIDE + r_lds);
                    const xv = loadLdsU32x4(&lds_mmq_xq, (p * 8 + k) * MMQ_STRIDE + t_lds);
                    inline for (0..4) |rr| {
                        inline for (0..4) |tt| isum[rr][tt] = sdot4(wv[rr], xv[tt], isum[rr][tt]);
                    }
                }
                const wdv1 = loadLdsF32x4(&lds_mmq_wm, p * 64 + r_lds);
                inline for (0..4) |rr| {
                    inline for (0..4) |tt| {
                        acc[rr][tt] = @mulAdd(f32, wdv1[rr] * xdv[tt], @floatFromInt(isum[rr][tt]), acc[rr][tt]);
                    }
                }
            } else if (kind == .q2_k) {
                var isum: [4][4]i32 = @splat(@splat(0));
                var xsum: [4]i32 = @splat(0);
                inline for (0..4) |k| {
                    const wv = loadLdsU32x4(&lds_mmq_wq, (p * 8 + k) * MMQ_STRIDE + r_lds);
                    const xv = loadLdsU32x4(&lds_mmq_xq, (p * 8 + k) * MMQ_STRIDE + t_lds);
                    inline for (0..4) |tt| xsum[tt] = sdot4(0x01010101, xv[tt], xsum[tt]);
                    inline for (0..4) |rr| {
                        inline for (0..4) |tt| isum[rr][tt] = sdot4(wv[rr], xv[tt], isum[rr][tt]);
                    }
                }
                const wdv0 = loadLdsF32x4(&lds_mmq_wd, p * 64 + r_lds);
                const mnv0 = loadLdsF32x4(&lds_mmq_q2m, (p * 2 + 0) * 64 + r_lds);
                inline for (0..4) |rr| {
                    inline for (0..4) |tt| {
                        acc[rr][tt] = @mulAdd(f32, @mulAdd(f32, wdv0[rr], @floatFromInt(isum[rr][tt]), -mnv0[rr] * @as(f32, @floatFromInt(xsum[tt]))), xdv[tt], acc[rr][tt]);
                    }
                }
                isum = @splat(@splat(0));
                xsum = @splat(0);
                inline for (4..8) |k| {
                    const wv = loadLdsU32x4(&lds_mmq_wq, (p * 8 + k) * MMQ_STRIDE + r_lds);
                    const xv = loadLdsU32x4(&lds_mmq_xq, (p * 8 + k) * MMQ_STRIDE + t_lds);
                    inline for (0..4) |tt| xsum[tt] = sdot4(0x01010101, xv[tt], xsum[tt]);
                    inline for (0..4) |rr| {
                        inline for (0..4) |tt| isum[rr][tt] = sdot4(wv[rr], xv[tt], isum[rr][tt]);
                    }
                }
                const wdv1 = loadLdsF32x4(&lds_mmq_wm, p * 64 + r_lds);
                const mnv1 = loadLdsF32x4(&lds_mmq_q2m, (p * 2 + 1) * 64 + r_lds);
                inline for (0..4) |rr| {
                    inline for (0..4) |tt| {
                        acc[rr][tt] = @mulAdd(f32, @mulAdd(f32, wdv1[rr], @floatFromInt(isum[rr][tt]), -mnv1[rr] * @as(f32, @floatFromInt(xsum[tt]))), xdv[tt], acc[rr][tt]);
                    }
                }
            } else {
                var isum: [4][4]i32 = @splat(@splat(0));
                inline for (0..8) |k| {
                    const wv = loadLdsU32x4(&lds_mmq_wq, (p * 8 + k) * MMQ_STRIDE + r_lds);
                    const xv = loadLdsU32x4(&lds_mmq_xq, (p * 8 + k) * MMQ_STRIDE + t_lds);
                    inline for (0..4) |rr| {
                        inline for (0..4) |tt| isum[rr][tt] = sdot4(wv[rr], xv[tt], isum[rr][tt]);
                    }
                }
                const wdv = loadLdsF32x4(&lds_mmq_wd, p * 64 + r_lds);
                const wmv = loadLdsF32x4(&lds_mmq_wm, p * 64 + r_lds);
                const xsv = loadLdsF32x4(&lds_mmq_xs, p * 64 + t_lds);
                inline for (0..4) |rr| {
                    inline for (0..4) |tt| {
                        if (kind == .q4_k or kind == .q5_k or kind == .q4_0 or kind == .q4_1 or kind == .q5_0 or kind == .q5_1) {
                            acc[rr][tt] = @mulAdd(f32, wdv[rr] * xdv[tt], @floatFromInt(isum[rr][tt]), @mulAdd(f32, -wmv[rr], xsv[tt], acc[rr][tt]));
                        } else {
                            acc[rr][tt] = @mulAdd(f32, wdv[rr] * xdv[tt], @floatFromInt(isum[rr][tt]), acc[rr][tt]);
                        }
                    }
                }
            }
        }
        barrier();
    }

    inline for (0..4) |rr| {
        const r = r0 + ty * 4 + @as(u32, rr);
        if (r < rows) {
            inline for (0..4) |tt| {
                const t = t0 + tx * 4 + @as(u32, tt);
                if (t < ntok) storeResult(out, @as(usize, t) * @as(usize, out_stride) + r, acc[rr][tt], accumulate, scale);
            }
        }
    }
}

pub export fn mmq_q8_0(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.q8_0, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_q4_0(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.q4_0, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_q4_1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.q4_1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_q5_0(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.q5_0, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_q5_1(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.q5_1, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_iq4_nl(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.iq4_nl, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_q2_k(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.q2_k, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_q3_k(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.q3_k, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_q4_k(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.q4_k, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_q5_k(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.q5_k, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_q6_k(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.q6_k, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq_iq4_xs(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmqImpl(.iq4_xs, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}

// ---------------------------------------------------------------------------
// Wide 128x64x64 Single-Buffered DP4A MMQ (halves X activation traffic vs 64x64)

var lds_m128_wq: [16 * M128_W_STRIDE]u32 align(16) addrspace(.shared) = undefined;
var lds_m128_wd: [2 * 128]f32 align(16) addrspace(.shared) = undefined;
var lds_m128_wm: [2 * 128]f32 align(16) addrspace(.shared) = undefined;
var lds_m128_xq: [16 * MMQ_STRIDE]u32 align(16) addrspace(.shared) = undefined;
var lds_m128_xd: [2 * 64]f32 align(16) addrspace(.shared) = undefined;
var lds_m128_xs: [2 * 64]f32 align(16) addrspace(.shared) = undefined;

const Mmq128Kind = enum { q4_k, q6_k, q8_0, q4_0 };

inline fn mmq128Impl(
    comptime kind: Mmq128Kind,
    w_bytes: [*]addrspace(.global) const u8,
    qx: [*]addrspace(.global) const Q8_1_Block,
    out: [*]addrspace(.global) f32,
    rows: u32,
    cols: u32,
    ntok: u32,
    out_stride: u32,
    accumulate: u32,
    scale: f32,
) void {
    @setEvalBranchQuota(10000);
    const tx: u32 = @intCast(@workItemId(0));
    const ty: u32 = @intCast(@workItemId(1));
    const tid: u32 = ty * 16 + tx;
    const tile = swizzleTile2D(128, rows, ntok);
    const r0 = tile.r0;
    const t0 = tile.t0;
    const nb_q8 = cols / 32;
    const nb_k = cols / 256;
    const nb64 = cols / 64;
    const row_bytes: usize = switch (kind) {
        .q8_0 => @as(usize, nb_q8) * 34,
        .q4_0 => @as(usize, nb_q8) * 18,
        .q4_k => @as(usize, nb_k) * 144,
        .q6_k => @as(usize, nb_k) * 210,
    };

    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));
    const load_q: usize = tid & 3;
    const load_idx: usize = tid >> 2;
    const k0: usize = load_q * 2;

    var b64: u32 = 0;
    while (b64 < nb64) : (b64 += 1) {
        const b32_0 = b64 * 2;
        inline for (0..2) |rh| {
            const dst_r: usize = rh * 64 + load_idx;
            const wr = r0 + @as(u32, @intCast(dst_r));
            if (wr < rows) {
                const w_row = w_bytes + @as(usize, wr) * row_bytes;
                switch (kind) {
                    .q8_0 => inline for (0..2) |p| {
                        const blk = w_row + @as(usize, b32_0 + p) * 34;
                        const wv = loadU32x2A2(blk, 2 + k0 * 4);
                        inline for (0..2) |k| lds_m128_wq[(p * 8 + k0 + k) * M128_W_STRIDE + dst_r] = wv[k];
                        if (load_q == 0) {
                            lds_m128_wd[p * 128 + dst_r] = f16ToF32(loadU16A2(blk, 0));
                            lds_m128_wm[p * 128 + dst_r] = 0.0;
                        }
                    },
                    .q4_0 => inline for (0..2) |p| {
                        const blk = w_row + @as(usize, b32_0 + p) * 18;
                        const w = loadU32A2(blk, 2 + load_q * 4);
                        lds_m128_wq[(p * 8 + load_q) * M128_W_STRIDE + dst_r] = w & 0x0F0F0F0F;
                        lds_m128_wq[(p * 8 + 4 + load_q) * M128_W_STRIDE + dst_r] = (w >> 4) & 0x0F0F0F0F;
                        if (load_q == 0) {
                            const d = f16ToF32(loadU16A2(blk, 0));
                            lds_m128_wd[p * 128 + dst_r] = d;
                            lds_m128_wm[p * 128 + dst_r] = 8.0 * d;
                        }
                    },
                    .q4_k => {
                        const b = b64 >> 2;
                        const chunk = b64 & 3;
                        const blk = w_row + @as(usize, b) * 144;
                        const wv = loadU32x2A4(blk + 16 + @as(usize, chunk) * 32 + k0 * 4, 0);
                        inline for (0..2) |k| {
                            lds_m128_wq[(k0 + k) * M128_W_STRIDE + dst_r] = wv[k] & 0x0F0F0F0F;
                            lds_m128_wq[(8 + k0 + k) * M128_W_STRIDE + dst_r] = (wv[k] >> 4) & 0x0F0F0F0F;
                        }
                        if (load_q == 0) {
                            const dm = loadU32A4(blk, 0);
                            const d = f16ToF32(@truncate(dm));
                            const dmin = f16ToF32(@truncate(dm >> 16));
                            const sm = scaleMinK4PairA2(blk + 4, chunk);
                            lds_m128_wd[0 * 128 + dst_r] = d * @as(f32, @floatFromInt(sm.sc0));
                            lds_m128_wd[1 * 128 + dst_r] = d * @as(f32, @floatFromInt(sm.sc1));
                            lds_m128_wm[0 * 128 + dst_r] = dmin * @as(f32, @floatFromInt(sm.mn0));
                            lds_m128_wm[1 * 128 + dst_r] = dmin * @as(f32, @floatFromInt(sm.mn1));
                        }
                    },
                    .q6_k => {
                        const b = b64 >> 2;
                        const blk = w_row + @as(usize, b) * 210;
                        const half = (b64 >> 1) & 1;
                        const m0 = (b64 & 1) * 2;
                        inline for (0..2) |p| {
                            const m = m0 + p;
                            const ql = blk + @as(usize, half) * 64 + (if (m == 1 or m == 3) @as(usize, 32) else 0) + k0 * 4;
                            const qh = blk + 128 + @as(usize, half) * 32 + k0 * 4;
                            const msh: u5 = @intCast(m * 2);
                            const wlv = loadU32x2A2(ql, 0);
                            const qhv = loadU32x2A2(qh, 0);
                            inline for (0..2) |k| {
                                const nib = if (m < 2) (wlv[k] & 0x0F0F0F0F) else ((wlv[k] >> 4) & 0x0F0F0F0F);
                                const hb = ((qhv[k] >> msh) & 0x03030303) << 4;
                                lds_m128_wq[(p * 8 + k0 + k) * M128_W_STRIDE + dst_r] = sub32Bytes(nib | hb);
                            }
                        }
                        if (load_q == 0) {
                            const d = f16ToF32(loadU16A2(blk, 208));
                            inline for (0..2) |p| {
                                const sc_pair = loadU16A2(blk, 192 + @as(usize, half) * 8 + @as(usize, m0 + p) * 2);
                                const s0: i8 = @bitCast(@as(u8, @truncate(sc_pair)));
                                const s1: i8 = @bitCast(@as(u8, @truncate(sc_pair >> 8)));
                                lds_m128_wd[p * 128 + dst_r] = d * @as(f32, @floatFromInt(s0));
                                lds_m128_wm[p * 128 + dst_r] = d * @as(f32, @floatFromInt(s1));
                            }
                        }
                    },
                }
            } else {
                inline for (0..2) |p| {
                    inline for (0..2) |k| lds_m128_wq[(p * 8 + k0 + k) * M128_W_STRIDE + dst_r] = 0;
                    if (load_q == 0) {
                        lds_m128_wd[p * 128 + dst_r] = 0.0;
                        lds_m128_wm[p * 128 + dst_r] = 0.0;
                    }
                }
            }
        }

        const wt = t0 + @as(u32, @intCast(load_idx));
        if (wt < ntok) {
            inline for (0..2) |p| {
                const xb = &qx[@as(usize, wt) * @as(usize, nb_q8) + b32_0 + p];
                const xv2 = @as(*align(4) addrspace(.global) const @Vector(2, u32), @ptrCast(&xb.q[k0])).*;
                inline for (0..2) |k| lds_m128_xq[(p * 8 + k0 + k) * MMQ_STRIDE + load_idx] = xv2[k];
                if (load_q == 0) {
                    lds_m128_xd[p * 64 + load_idx] = xb.d;
                    lds_m128_xs[p * 64 + load_idx] = xb.s;
                }
            }
        } else {
            inline for (0..2) |p| {
                inline for (0..2) |k| lds_m128_xq[(p * 8 + k0 + k) * MMQ_STRIDE + load_idx] = 0;
                if (load_q == 0) {
                    lds_m128_xd[p * 64 + load_idx] = 0.0;
                    lds_m128_xs[p * 64 + load_idx] = 0.0;
                }
            }
        }
        barrier();

        const r_lds: usize = @as(usize, ty) * 4;
        const t_lds: usize = @as(usize, tx) * 4;
        inline for (0..2) |p| {
            const xdv = loadLdsF32x4(&lds_m128_xd, p * 64 + t_lds);
            if (kind == .q6_k) {
                var isum: [4][4]i32 = undefined;
                inline for (0..2) |rh| {
                    isum = @splat(@splat(0));
                    inline for (0..4) |k| {
                        const wv = loadLdsU32x4(&lds_m128_wq, (p * 8 + k) * M128_W_STRIDE + rh * 64 + r_lds);
                        const xv = loadLdsU32x4(&lds_m128_xq, (p * 8 + k) * MMQ_STRIDE + t_lds);
                        inline for (0..4) |rr| {
                            inline for (0..4) |tt| isum[rr][tt] = sdot4(wv[rr], xv[tt], isum[rr][tt]);
                        }
                    }
                    const wdv0 = loadLdsF32x4(&lds_m128_wd, p * 128 + rh * 64 + r_lds);
                    inline for (0..4) |rr| {
                        inline for (0..4) |tt| {
                            acc[rh][rr][tt] = @mulAdd(f32, wdv0[rr] * xdv[tt], @floatFromInt(isum[rr][tt]), acc[rh][rr][tt]);
                        }
                    }
                    isum = @splat(@splat(0));
                    inline for (4..8) |k| {
                        const wv = loadLdsU32x4(&lds_m128_wq, (p * 8 + k) * M128_W_STRIDE + rh * 64 + r_lds);
                        const xv = loadLdsU32x4(&lds_m128_xq, (p * 8 + k) * MMQ_STRIDE + t_lds);
                        inline for (0..4) |rr| {
                            inline for (0..4) |tt| isum[rr][tt] = sdot4(wv[rr], xv[tt], isum[rr][tt]);
                        }
                    }
                    const wdv1 = loadLdsF32x4(&lds_m128_wm, p * 128 + rh * 64 + r_lds);
                    inline for (0..4) |rr| {
                        inline for (0..4) |tt| {
                            acc[rh][rr][tt] = @mulAdd(f32, wdv1[rr] * xdv[tt], @floatFromInt(isum[rr][tt]), acc[rh][rr][tt]);
                        }
                    }
                }
            } else {
                const xsv = loadLdsF32x4(&lds_m128_xs, p * 64 + t_lds);
                var isum: [4][4]i32 = undefined;
                inline for (0..2) |rh| {
                    isum = @splat(@splat(0));
                    inline for (0..8) |k| {
                        const wv = loadLdsU32x4(&lds_m128_wq, (p * 8 + k) * M128_W_STRIDE + rh * 64 + r_lds);
                        const xv = loadLdsU32x4(&lds_m128_xq, (p * 8 + k) * MMQ_STRIDE + t_lds);
                        inline for (0..4) |rr| {
                            inline for (0..4) |tt| isum[rr][tt] = sdot4(wv[rr], xv[tt], isum[rr][tt]);
                        }
                    }
                    const wdv = loadLdsF32x4(&lds_m128_wd, p * 128 + rh * 64 + r_lds);
                    const wmv = loadLdsF32x4(&lds_m128_wm, p * 128 + rh * 64 + r_lds);
                    inline for (0..4) |rr| {
                        inline for (0..4) |tt| {
                            if (kind == .q4_k or kind == .q4_0) {
                                acc[rh][rr][tt] = @mulAdd(f32, wdv[rr] * xdv[tt], @floatFromInt(isum[rr][tt]), @mulAdd(f32, -wmv[rr], xsv[tt], acc[rh][rr][tt]));
                            } else {
                                acc[rh][rr][tt] = @mulAdd(f32, wdv[rr] * xdv[tt], @floatFromInt(isum[rr][tt]), acc[rh][rr][tt]);
                            }
                        }
                    }
                }
            }
        }
        barrier();
    }

    inline for (0..2) |rh| {
        inline for (0..4) |rr| {
            const r = r0 + @as(u32, rh) * 64 + ty * 4 + @as(u32, rr);
            if (r < rows) {
                inline for (0..4) |tt| {
                    const t = t0 + tx * 4 + @as(u32, tt);
                    if (t < ntok) storeResult(out, @as(usize, t) * @as(usize, out_stride) + r, acc[rh][rr][tt], accumulate, scale);
                }
            }
        }
    }
}

pub export fn mmq128_q4_k(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmq128Impl(.q4_k, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq128_q6_k(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmq128Impl(.q6_k, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq128_q8_0(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmq128Impl(.q8_0, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}
pub export fn mmq128_q4_0(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out: [*]addrspace(.global) f32, rows: u32, cols: u32, ntok: u32, out_stride: u32, accumulate: u32, scale: f32) callconv(.kernel) void {
    mmq128Impl(.q4_0, w, qx, out, rows, cols, ntok, out_stride, accumulate, scale);
}

// ---------------------------------------------------------------------------
// Wave 3 (#7): Two-stage 2-bit coarse-to-fine GPU LM-head pruning

const CoarseBuildKind = enum { q6_k, q4_k, q8_0 };

inline fn dequantElem32(comptime kind: CoarseBuildKind, w_row: [*]addrspace(.global) const u8, b: u32, e: u32) f32 {
    switch (kind) {
        .q8_0 => {
            const blk = w_row + @as(usize, b) * 34;
            const d = f16ToF32(loadU16A2(blk, 0));
            return d * @as(f32, @floatFromInt(@as(i8, @bitCast(blk[2 + e]))));
        },
        .q4_k => {
            const super = b >> 3;
            const sb = b & 7;
            const chunk = sb >> 1;
            const is_hi = sb & 1;
            const blk = w_row + @as(usize, super) * 144;
            const dm = loadU32A4(blk, 0);
            const d = f16ToF32(@truncate(dm));
            const dmin = f16ToF32(@truncate(dm >> 16));
            const sm = scaleMinK4PairA2(blk + 4, chunk);
            const sc: u32 = if (is_hi == 0) sm.sc0 else sm.sc1;
            const mn: u32 = if (is_hi == 0) sm.mn0 else sm.mn1;
            const byte = blk[16 + @as(usize, chunk) * 32 + e];
            const q4: u32 = if (is_hi == 0) (byte & 0x0F) else (byte >> 4);
            return (d * @as(f32, @floatFromInt(sc))) * @as(f32, @floatFromInt(q4)) - dmin * @as(f32, @floatFromInt(mn));
        },
        .q6_k => {
            const super = b >> 3;
            const sb = b & 7;
            const half = sb >> 2;
            const m = sb & 3;
            const blk = w_row + @as(usize, super) * 210;
            const d = f16ToF32(loadU16A2(blk, 208));
            const sc_off = 192 + @as(usize, half) * 8 + @as(usize, m) * 2 + (e >> 4);
            const sc: i8 = @bitCast(blk[sc_off]);
            const ql_off = @as(usize, half) * 64 + (if (m == 1 or m == 3) @as(usize, 32) else 0) + e;
            const qh_off = 128 + @as(usize, half) * 32 + e;
            const nib: u32 = if (m < 2) (blk[ql_off] & 0x0F) else (blk[ql_off] >> 4);
            const hb: u32 = ((blk[qh_off] >> @as(u3, @intCast(m * 2))) & 3) << 4;
            const q6: i32 = @as(i32, @intCast(nib | hb)) - 32;
            return d * @as(f32, @floatFromInt(sc)) * @as(f32, @floatFromInt(q6));
        },
    }
}

inline fn buildCoarse2BitImpl(
    comptime kind: CoarseBuildKind,
    w_bytes: [*]addrspace(.global) const u8,
    out_codes: [*]addrspace(.global) u32,
    out_scales: [*]addrspace(.global) f32,
    rows: u32,
    cols: u32,
) void {
    const lane: u32 = @intCast(@workItemId(0));
    const r: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (r >= rows) return;
    const nb = cols / 32;
    const row_bytes: usize = switch (kind) {
        .q8_0 => @as(usize, nb) * 34,
        .q4_k => @as(usize, cols / 256) * 144,
        .q6_k => @as(usize, cols / 256) * 210,
    };
    const w_row = w_bytes + @as(usize, r) * row_bytes;
    const c_row = out_codes + @as(usize, r) * @as(usize, nb) * 2;

    var ss: f32 = 0.0;
    var b: u32 = lane;
    while (b < nb) : (b += 32) {
        var e: u32 = 0;
        while (e < 32) : (e += 1) {
            const w = dequantElem32(kind, w_row, b, e);
            ss += w * w;
        }
    }
    const tot_ss = waveReduceSum32(ss);
    const thresh: f32 = 0.9816 * @sqrt(tot_ss / @as(f32, @floatFromInt(cols)));

    var wc: f32 = 0.0;
    var cc: f32 = 0.0;
    b = lane;
    while (b < nb) : (b += 32) {
        inline for (0..2) |h| {
            var q_word: u32 = 0;
            inline for (0..4) |k| {
                inline for (0..4) |j| {
                    const e: u32 = @intCast(h * 16 + k * 4 + j);
                    const w = dequantElem32(kind, w_row, b, e);
                    const u: u32 = if (w < -thresh) 0 else if (w < 0.0) 1 else if (w < thresh) 2 else 3;
                    const c: f32 = @floatFromInt(@as(i32, @intCast(u)) * 2 - 3);
                    wc += c * w;
                    cc += c * c;
                    q_word |= u << @as(u5, @intCast(j * 8 + k * 2));
                }
            }
            c_row[@as(usize, b) * 2 + h] = q_word;
        }
    }
    const tot_wc = waveReduceSum32(wc);
    const tot_cc = waveReduceSum32(cc);
    if (lane == 0) out_scales[r] = if (tot_cc > 0.0) tot_wc / tot_cc else 0.0;
}

pub export fn build_coarse_2bit_q6_k(w: [*]addrspace(.global) const u8, out_codes: [*]addrspace(.global) u32, out_scales: [*]addrspace(.global) f32, rows: u32, cols: u32) callconv(.kernel) void {
    buildCoarse2BitImpl(.q6_k, w, out_codes, out_scales, rows, cols);
}
pub export fn build_coarse_2bit_q4_k(w: [*]addrspace(.global) const u8, out_codes: [*]addrspace(.global) u32, out_scales: [*]addrspace(.global) f32, rows: u32, cols: u32) callconv(.kernel) void {
    buildCoarse2BitImpl(.q4_k, w, out_codes, out_scales, rows, cols);
}
pub export fn build_coarse_2bit_q8_0(w: [*]addrspace(.global) const u8, out_codes: [*]addrspace(.global) u32, out_scales: [*]addrspace(.global) f32, rows: u32, cols: u32) callconv(.kernel) void {
    buildCoarse2BitImpl(.q8_0, w, out_codes, out_scales, rows, cols);
}

/// 2048 Wave32 waves scan the 2-bit coarse LM head and emit top-2 row indices per wave (4096 cands total).
/// Zero LDS, zero barriers, zero atomics. Grid: `(256, 1, 1)`, Block: `(32, 8, 1)`.
pub export fn lm_head_coarse_top2(
    coarse_codes: [*]addrspace(.global) const u32,
    coarse_scales: [*]addrspace(.global) const f32,
    qx: [*]addrspace(.global) const Q8_1_Block,
    out_cands: [*]addrspace(.global) u32,
    rows: u32,
    cols: u32,
) callconv(.kernel) void {
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const wg: u32 = @intCast(@workGroupId(0));
    const wid: u32 = wg * 8 + wy;
    const nb = cols / 32;

    var acc_s: f32 = 0.0;
    var bs: u32 = lane;
    while (bs < nb) : (bs += 32) acc_s += qx[bs].s;
    const sum_s = waveReduceSum32(acc_s);

    var best0_v: f32 = -3.402823466e+38;
    var best0_r: u32 = 0;
    var best1_v: f32 = -3.402823466e+38;
    var best1_r: u32 = 0;

    var r: u32 = wid;
    while (r < rows) : (r += 2048) {
        const c_row = coarse_codes + @as(usize, r) * @as(usize, nb) * 2;
        var acc_d: f32 = 0.0;
        var b: u32 = lane;
        while (b < nb) : (b += 32) {
            const w0 = c_row[@as(usize, b) * 2];
            const w1 = c_row[@as(usize, b) * 2 + 1];
            const xb = &qx[b];
            var isum: i32 = 0;
            inline for (0..4) |k| {
                isum = sdot4((w0 >> @as(u5, @intCast(2 * k))) & 0x03030303, xb.q[k], isum);
                isum = sdot4((w1 >> @as(u5, @intCast(2 * k))) & 0x03030303, xb.q[4 + k], isum);
            }
            acc_d += xb.d * @as(f32, @floatFromInt(isum));
        }
        const score = coarse_scales[r] * (2.0 * waveReduceSum32(acc_d) - 3.0 * sum_s);
        if (score > best0_v) {
            best1_v = best0_v;
            best1_r = best0_r;
            best0_v = score;
            best0_r = r;
        } else if (score > best1_v) {
            best1_v = score;
            best1_r = r;
        }
    }
    if (lane == 0) {
        out_cands[@as(usize, wid) * 2] = best0_r;
        out_cands[@as(usize, wid) * 2 + 1] = best1_r;
    }
}

inline fn softcapScalar(v: f32, cap: f32) f32 {
    if (cap <= 0.0) return v;
    const z = v / cap;
    const t: f32 = if (z >= 10.0) 1.0 else if (z <= -10.0) -1.0 else blk: {
        const e = @exp(-2.0 * @abs(z));
        const mag = (1.0 - e) / (1.0 + e);
        break :blk if (z < 0.0) -mag else mag;
    };
    return cap * t;
}

inline fn lmHeadFineCandsImpl(
    comptime kind: CoarseBuildKind,
    w_bytes: [*]addrspace(.global) const u8,
    qx: [*]addrspace(.global) const Q8_1_Block,
    cands: [*]addrspace(.global) const u32,
    out_vals: [*]addrspace(.global) f32,
    out_logits: [*]addrspace(.global) f32,
    n_cands: u32,
    cols: u32,
    softcap: f32,
    scatter_logits: u32,
) void {
    const lane: u32 = @intCast(@workItemId(0));
    const ci: u32 = @intCast(@workGroupId(0) * 8 + @workItemId(1));
    if (ci >= n_cands) return;
    const r = cands[ci];
    const nb_q8 = cols / 32;
    const nb_k = cols / 256;
    const row_bytes: usize = switch (kind) {
        .q8_0 => @as(usize, nb_q8) * 34,
        .q4_k => @as(usize, nb_k) * 144,
        .q6_k => @as(usize, nb_k) * 210,
    };
    const w_row = w_bytes + @as(usize, r) * row_bytes;
    var acc: f32 = 0.0;

    switch (kind) {
        .q6_k => {
            const total_c = nb_k * 32;
            var c_i: u32 = lane;
            while (c_i < total_c) : (c_i += 32) {
                const g = c_i >> 1;
                const sub8: usize = @as(usize, c_i & 1) * 8;
                const b = g / 16;
                const g_in = g % 16;
                const half = g_in / 8;
                const m = (g_in % 8) / 2;
                const off16: usize = @as(usize, g_in & 1) * 16;
                const blk = w_row + @as(usize, b) * 210;
                const d = f16ToF32(loadU16A2(blk, 208));
                const sc_pair = loadU16A2(blk, 192 + @as(usize, g_in & ~@as(u32, 1)));
                const sc_b: u8 = @truncate(if ((g_in & 1) != 0) (sc_pair >> 8) else sc_pair);
                const ds = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_b))));
                const ql = blk + @as(usize, half) * 64 + (if (m == 1 or m == 3) @as(usize, 32) else 0) + off16 + sub8;
                const qh = blk + 128 + @as(usize, half) * 32 + off16 + sub8;
                const msh: u5 = @intCast(m * 2);
                const k0: usize = @as(usize, g_in & 1) * 4 + @as(usize, c_i & 1) * 2;
                const xb = &qx[@as(usize, b) * 8 + @as(usize, half) * 4 + m];
                var isum: i32 = 0;
                inline for (0..2) |k| {
                    const wl = loadU32A2(ql, k * 4);
                    const nib = if (m < 2) (wl & 0x0F0F0F0F) else ((wl >> 4) & 0x0F0F0F0F);
                    const hb = ((loadU32A2(qh, k * 4) >> msh) & 0x03030303) << 4;
                    isum = sdot4(sub32Bytes(nib | hb), xb.q[k0 + k], isum);
                }
                acc += (ds * xb.d) * @as(f32, @floatFromInt(isum));
            }
        },
        .q4_k => {
            const total_q = nb_k * 16;
            var qi: u32 = lane;
            while (qi < total_q) : (qi += 32) {
                const b = qi >> 4;
                const chq = qi & 15;
                const chunk = chq >> 2;
                const qpart = chq & 3;
                const k0: usize = @as(usize, qpart) * 2;
                const blk = w_row + @as(usize, b) * 144;
                const dm = loadU32A4(blk, 0);
                const d = f16ToF32(@truncate(dm));
                const dmin = if (qpart == 0) f16ToF32(@truncate(dm >> 16)) else 0.0;
                const sm = scaleMinK4PairA2(blk + 4, chunk);
                const wv = loadU32x2A4(blk + 16 + @as(usize, chunk) * 32 + k0 * 4, 0);
                const sb_base = @as(usize, b) * 8 + @as(usize, chunk) * 2;
                const xb0 = &qx[sb_base];
                const xb1 = &qx[sb_base + 1];
                const is0 = sdot4(wv[1] & 0x0F0F0F0F, xb0.q[k0 + 1], sdot4(wv[0] & 0x0F0F0F0F, xb0.q[k0], 0));
                const is1 = sdot4((wv[1] >> 4) & 0x0F0F0F0F, xb1.q[k0 + 1], sdot4((wv[0] >> 4) & 0x0F0F0F0F, xb1.q[k0], 0));
                acc += (d * @as(f32, @floatFromInt(sm.sc0)) * xb0.d) * @as(f32, @floatFromInt(is0)) +
                    (d * @as(f32, @floatFromInt(sm.sc1)) * xb1.d) * @as(f32, @floatFromInt(is1)) -
                    dmin * @as(f32, @floatFromInt(sm.mn0)) * xb0.s -
                    dmin * @as(f32, @floatFromInt(sm.mn1)) * xb1.s;
            }
        },
        .q8_0 => {
            const total_h = nb_q8 * 2;
            var hi: u32 = lane;
            while (hi < total_h) : (hi += 32) {
                const b = hi >> 1;
                const k0: usize = @as(usize, hi & 1) * 4;
                const blk = w_row + @as(usize, b) * 34;
                const dw = f16ToF32(loadU16A2(blk, 0));
                const xb = &qx[b];
                var isum: i32 = 0;
                inline for (0..4) |k| isum = sdot4(loadU32A2(blk, 2 + (k0 + k) * 4), xb.q[k0 + k], isum);
                acc += (dw * xb.d) * @as(f32, @floatFromInt(isum));
            }
        },
    }

    const val = softcapScalar(waveReduceSum32(acc), softcap);
    if (lane == 0) {
        out_vals[ci] = val;
        if (scatter_logits != 0) out_logits[r] = val;
    }
}

pub export fn lm_head_fine_cands_q6_k(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, cands: [*]addrspace(.global) const u32, out_vals: [*]addrspace(.global) f32, out_logits: [*]addrspace(.global) f32, n_cands: u32, cols: u32, softcap: f32, scatter_logits: u32) callconv(.kernel) void {
    lmHeadFineCandsImpl(.q6_k, w, qx, cands, out_vals, out_logits, n_cands, cols, softcap, scatter_logits);
}
pub export fn lm_head_fine_cands_q4_k(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, cands: [*]addrspace(.global) const u32, out_vals: [*]addrspace(.global) f32, out_logits: [*]addrspace(.global) f32, n_cands: u32, cols: u32, softcap: f32, scatter_logits: u32) callconv(.kernel) void {
    lmHeadFineCandsImpl(.q4_k, w, qx, cands, out_vals, out_logits, n_cands, cols, softcap, scatter_logits);
}
pub export fn lm_head_fine_cands_q8_0(w: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, cands: [*]addrspace(.global) const u32, out_vals: [*]addrspace(.global) f32, out_logits: [*]addrspace(.global) f32, n_cands: u32, cols: u32, softcap: f32, scatter_logits: u32) callconv(.kernel) void {
    lmHeadFineCandsImpl(.q8_0, w, qx, cands, out_vals, out_logits, n_cands, cols, softcap, scatter_logits);
}

pub export fn fill_neg_inf(dst: [*]addrspace(.global) f32, n: u32) callconv(.kernel) void {
    const i: u32 = @intCast(@workGroupId(0) * @workGroupSize(0) + @workItemId(0));
    if (i < n) dst[i] = @bitCast(@as(u32, 0xFF800000));
}

pub export fn argmax_stage2_indirect(
    in_vals: [*]addrspace(.global) const f32,
    in_idxs: [*]addrspace(.global) const u32,
    map_cands: [*]addrspace(.global) const u32,
    out_tok: [*]addrspace(.global) u32,
    n_blocks: u32,
) callconv(.kernel) void {
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const tid: u32 = wy * 32 + lane;

    const sv: f32 = if (tid < n_blocks) in_vals[tid] else -3.402823466e+38;
    const si: u32 = if (tid < n_blocks) in_idxs[tid] else 0xFFFFFFFF;
    const wr = waveReduceArgmax32(sv, si);
    if (lane == 0) {
        lds_am_v[wy] = wr.v;
        lds_am_i[wy] = wr.i;
    }
    barrier();

    if (wy == 0) {
        const lv: f32 = if (lane < 8) lds_am_v[lane] else -3.402823466e+38;
        const li: u32 = if (lane < 8) lds_am_i[lane] else 0xFFFFFFFF;
        const br = waveReduceArgmax32(lv, li);
        if (lane == 0) out_tok[0] = map_cands[br.i];
    }
}

// ---------------------------------------------------------------------------
// Wave 3 (#8): Quantized Q8_0 GPU KV Cache (36B/32 elems, pure sdot4 + ds_bpermute)

const Q8_KV_Block = extern struct {
    d: f32,
    q: [8]u32,
};

/// Max reduction strictly inside each 8-lane sub-group using hardware `ds_bpermute_b32` (0 LDS).
inline fn subGroup8ReduceMax(val: f32, lane: u32) f32 {
    var v = val;
    inline for (.{ 1, 2, 4 }) |mask| {
        const addr: i32 = @intCast((lane ^ mask) * 4);
        const other: f32 = @bitCast(@"llvm.amdgcn.ds.bpermute"(addr, @bitCast(v)));
        if (other > v) v = other;
    }
    return v;
}

inline fn quant32ToQ8Kv(val: f32, lane: u32, dst: *addrspace(.global) Q8_KV_Block) void {
    const amax = waveReduceMax32(@abs(val));
    const d = amax / 127.0;
    const id = if (amax > 0.0) 127.0 / amax else 0.0;
    var qi: i32 = @intFromFloat(@round(val * id));
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    const db: [*]addrspace(.global) u8 = @ptrCast(&dst.q);
    db[lane] = @bitCast(@as(i8, @intCast(qi)));
    if (lane == 0) dst.d = d;
}

inline fn qkvNormRopeKvQ8Impl(
    q: [*]addrspace(.global) f32,
    k_in: [*]addrspace(.global) const f32,
    v_in: [*]addrspace(.global) const f32,
    q_norm: [*]addrspace(.global) const f32,
    k_norm: [*]addrspace(.global) const f32,
    inv_freq: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) Q8_KV_Block,
    v_cache: [*]addrspace(.global) Q8_KV_Block,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    slot_max_pos: u32,
    pos0: u32,
    eps: f32,
    neox: u32,
    is_swa: u32,
    has_kv: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    has_v_norm: u32,
) void {
    const wg0: u32 = @intCast(@workGroupId(0));
    const t: usize = @workGroupId(1);
    const lane: u32 = @intCast(@workItemId(0));
    const half: u32 = head_dim / 2;
    const n_iter: u32 = half / 32;
    const p_abs: u32 = pos0 + @as(u32, @intCast(t));
    const pos_f: f32 = @floatFromInt(p_abs);

    if (wg0 < n_heads) {
        const base = (t * @as(usize, n_heads) + @as(usize, wg0)) * @as(usize, head_dim);
        var va: [4]f32 = undefined;
        var vb: [4]f32 = undefined;
        var ss: f32 = 0.0;
        inline for (0..4) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_iter) {
                const i = lane + k * 32;
                const ia: usize = if (neox != 0) i else 2 * i;
                const ib: usize = if (neox != 0) i + half else 2 * i + 1;
                const a = q[base + ia];
                const b = q[base + ib];
                va[ku] = a;
                vb[ku] = b;
                ss += a * a + b * b;
            }
        }
        var inv: f32 = 1.0;
        if (has_q_norm != 0) inv = 1.0 / @sqrt(waveReduceSum32(ss) / @as(f32, @floatFromInt(head_dim)) + eps);
        inline for (0..4) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_iter) {
                const i = lane + k * 32;
                const ia: usize = if (neox != 0) i else 2 * i;
                const ib: usize = if (neox != 0) i + half else 2 * i + 1;
                const a = if (has_q_norm != 0) va[ku] * inv * q_norm[ia] else va[ku];
                const b = if (has_q_norm != 0) vb[ku] * inv * q_norm[ib] else vb[ku];
                const angle = pos_f * inv_freq[i];
                const c = @cos(angle);
                const s = @sin(angle);
                q[base + ia] = a * c - b * s;
                q[base + ib] = a * s + b * c;
            }
        }
    } else if (has_kv != 0) {
        const kh: u32 = wg0 - n_heads;
        if (kh >= n_kv) return;
        const n_sub: u32 = head_dim / 32;
        const src_base = (t * @as(usize, n_kv) + @as(usize, kh)) * @as(usize, head_dim);
        const p_ring: u32 = if (is_swa != 0) (p_abs % slot_max_pos) else p_abs;
        const dst_blk_base = (@as(usize, kh) * @as(usize, slot_max_pos) + @as(usize, p_ring)) * @as(usize, n_sub);

        // K: norm + RoPE in registers, write to per-32 Q8_KV_Block via sub-group shuffle
        var ka: [4]f32 = undefined;
        var kb: [4]f32 = undefined;
        var ssk: f32 = 0.0;
        inline for (0..4) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_iter) {
                const i = lane + k * 32;
                const ia: usize = if (neox != 0) i else 2 * i;
                const ib: usize = if (neox != 0) i + half else 2 * i + 1;
                const a = k_in[src_base + ia];
                const b = k_in[src_base + ib];
                ka[ku] = a;
                kb[ku] = b;
                ssk += a * a + b * b;
            }
        }
        var inv_k: f32 = 1.0;
        if (has_k_norm != 0) inv_k = 1.0 / @sqrt(waveReduceSum32(ssk) / @as(f32, @floatFromInt(head_dim)) + eps);
        // Quantize K directly per 32-elem sub-block by rotating/writing via 32-elem scratch? Even cleaner: write via `lds`? NO — `neox` maps `(ia, ib)` across different 32-elem blocks, so use per-wave 256-float LDS! (1 KB/wave, zero bank conflicts, 0 barriers!)
        // Wait: even simpler! Only 1 wave per WG (`Block=(32,1,1)`), so a single `lds_kv_tmp: [256]f32` needs ZERO barriers!
        inline for (0..4) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_iter) {
                const i = lane + k * 32;
                const ia: usize = if (neox != 0) i else 2 * i;
                const ib: usize = if (neox != 0) i + half else 2 * i + 1;
                const a = if (has_k_norm != 0) ka[ku] * inv_k * k_norm[ia] else ka[ku];
                const b = if (has_k_norm != 0) kb[ku] * inv_k * k_norm[ib] else kb[ku];
                const angle = pos_f * inv_freq[i];
                const c = @cos(angle);
                const s = @sin(angle);
                lds_q8kv_tmp[ia] = a * c - b * s;
                lds_q8kv_tmp[ib] = a * s + b * c;
            }
        }
        asm volatile ("s_waitcnt lgkmcnt(0)" ::: .{ .memory = true });
        inline for (0..8) |su| {
            const sb: u32 = @intCast(su);
            if (sb < n_sub) quant32ToQ8Kv(lds_q8kv_tmp[su * 32 + lane], lane, &k_cache[dst_blk_base + su]);
        }

        // V: optional weightless RMSNorm + Q8_0 store per 32-elem sub-block (contiguous!)
        var vv: [8]f32 = undefined;
        var ssv: f32 = 0.0;
        inline for (0..8) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_sub) {
                const val = v_in[src_base + k * 32 + lane];
                vv[ku] = val;
                ssv += val * val;
            }
        }
        var inv_v: f32 = 1.0;
        if (has_v_norm != 0) inv_v = 1.0 / @sqrt(waveReduceSum32(ssv) / @as(f32, @floatFromInt(head_dim)) + eps);
        inline for (0..8) |ku| {
            const k: u32 = @intCast(ku);
            if (k < n_sub) {
                const val = if (has_v_norm != 0) vv[ku] * inv_v else vv[ku];
                quant32ToQ8Kv(val, lane, &v_cache[dst_blk_base + ku]);
            }
        }
    }
}

var lds_q8kv_tmp: [256]f32 addrspace(.shared) = undefined;

pub export fn qkv_norm_rope_kv_store_q8(q: [*]addrspace(.global) f32, k_in: [*]addrspace(.global) const f32, v_in: [*]addrspace(.global) const f32, q_norm: [*]addrspace(.global) const f32, k_norm: [*]addrspace(.global) const f32, inv_freq: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) Q8_KV_Block, v_cache: [*]addrspace(.global) Q8_KV_Block, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, eps: f32, neox: u32, is_swa: u32, has_kv: u32, has_q_norm: u32, has_k_norm: u32, has_v_norm: u32) callconv(.kernel) void {
    qkvNormRopeKvQ8Impl(q, k_in, v_in, q_norm, k_norm, inv_freq, k_cache, v_cache, n_heads, n_kv, head_dim, slot_max_pos, pos0, eps, neox, is_swa, has_kv, has_q_norm, has_k_norm, has_v_norm);
}
pub export fn qkv_norm_rope_kv_store_q8_pos(q: [*]addrspace(.global) f32, k_in: [*]addrspace(.global) const f32, v_in: [*]addrspace(.global) const f32, q_norm: [*]addrspace(.global) const f32, k_norm: [*]addrspace(.global) const f32, inv_freq: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) Q8_KV_Block, v_cache: [*]addrspace(.global) Q8_KV_Block, pos_ptr: [*]addrspace(.global) const u32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, eps: f32, neox: u32, is_swa: u32, has_kv: u32, has_q_norm: u32, has_k_norm: u32, has_v_norm: u32) callconv(.kernel) void {
    qkvNormRopeKvQ8Impl(q, k_in, v_in, q_norm, k_norm, inv_freq, k_cache, v_cache, n_heads, n_kv, head_dim, slot_max_pos, pos_ptr[0], eps, neox, is_swa, has_kv, has_q_norm, has_k_norm, has_v_norm);
}

inline fn pack4i8(v0: f32, v1: f32, v2: f32, v3: f32, id: f32) u32 {
    var out: u32 = 0;
    inline for (.{ v0, v1, v2, v3 }, 0..) |v, j| {
        var qi: i32 = @intFromFloat(@round(v * id));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        const b: u32 = @as(u8, @bitCast(@as(i8, @intCast(qi))));
        out |= b << @as(u5, @intCast(j * 8));
    }
    return out;
}

inline fn quantizeQSub8(q: [*]addrspace(.global) const f32, q_base: usize, b: u32, w: u32, lane: u32, n_sub: u32) struct { d: f32, qw: u32 } {
    if (b >= n_sub) return .{ .d = 0.0, .qw = 0 };
    const off = q_base + @as(usize, b) * 32 + @as(usize, w) * 4;
    const f0 = q[off];
    const f1 = q[off + 1];
    const f2 = q[off + 2];
    const f3 = q[off + 3];
    const lm = @max(@max(@abs(f0), @abs(f1)), @max(@abs(f2), @abs(f3)));
    const amax = subGroup8ReduceMax(lm, lane);
    const d = amax / 127.0;
    const id = if (amax > 0.0) 127.0 / amax else 0.0;
    return .{ .d = d, .qw = pack4i8(f0, f1, f2, f3, id) };
}

inline fn attnCausalQ8Impl(
    q: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) const Q8_KV_Block,
    v_cache: [*]addrspace(.global) const Q8_KV_Block,
    out: [*]addrspace(.global) f32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    slot_max_pos: u32,
    pos0: u32,
    swa_window: u32,
    is_swa: u32,
    scale: f32,
) void {
    const h: u32 = @intCast(@workGroupId(0));
    const t: u32 = @intCast(@workGroupId(1));
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const g = n_heads / n_kv;
    const kh = h / g;
    const n_sub: u32 = head_dim / 32;
    const q_base = (@as(usize, t) * @as(usize, n_heads) + @as(usize, h)) * @as(usize, head_dim);
    const kv_base = @as(usize, kh) * @as(usize, slot_max_pos) * @as(usize, n_sub);
    const np: u32 = pos0 + t + 1;
    const lo: u32 = if (swa_window > 0 and np > swa_window) np - swa_window else 0;

    const b_base: u32 = lane >> 3; // 0..3
    const w: u32 = lane & 7; // 0..7
    var qd: [2]f32 = .{ 0.0, 0.0 };
    var qw: [2]u32 = .{ 0, 0 };
    inline for (0..2) |ps| {
        const qq = quantizeQSub8(q, q_base, b_base + @as(u32, ps) * 4, w, lane, n_sub);
        qd[ps] = qq.d;
        qw[ps] = qq.qw;
    }

    var o_reg: [2][4]f32 = @splat(@splat(0.0));
    var m_val: f32 = -3.402823466e+38;
    var l_val: f32 = 0.0;

    var p: u32 = lo + wy;
    while (p < np) : (p += 4) {
        const pr: u32 = if (is_swa != 0) (p % slot_max_pos) else p;
        const row_blk = kv_base + @as(usize, pr) * @as(usize, n_sub);
        var dot_part: f32 = 0.0;
        inline for (0..2) |ps| {
            const b = b_base + @as(u32, ps) * 4;
            if (b < n_sub) {
                const kb = &k_cache[row_blk + b];
                dot_part += (qd[ps] * kb.d) * @as(f32, @floatFromInt(sdot4(qw[ps], kb.q[w], 0)));
            }
        }
        const score = waveReduceSum32(dot_part) * scale;
        const m_new = if (score > m_val) score else m_val;
        const corr = @exp(m_val - m_new);
        const w_p = @exp(score - m_new);
        l_val = l_val * corr + w_p;
        m_val = m_new;
        inline for (0..2) |ps| {
            const b = b_base + @as(u32, ps) * 4;
            if (b < n_sub) {
                const vb = &v_cache[row_blk + b];
                const vw = vb.q[w];
                const wd = w_p * vb.d;
                inline for (0..4) |j| {
                    const qi: i8 = @bitCast(@as(u8, @truncate(vw >> @as(u5, @intCast(j * 8)))));
                    o_reg[ps][j] = o_reg[ps][j] * corr + wd * @as(f32, @floatFromInt(qi));
                }
            }
        }
    }

    if (lane == 0) {
        lds_attn_m[wy] = m_val;
        lds_attn_l[wy] = l_val;
    }
    inline for (0..2) |ps| {
        const b = b_base + @as(u32, ps) * 4;
        if (b < n_sub) {
            const d0 = @as(usize, b) * 32 + @as(usize, w) * 4;
            inline for (0..4) |j| lds_attn_o_w[@as(usize, wy) * 256 + d0 + j] = o_reg[ps][j];
        }
    }
    barrier();

    if (wy == 0) {
        var m_all: f32 = lds_attn_m[0];
        if (lds_attn_m[1] > m_all) m_all = lds_attn_m[1];
        if (lds_attn_m[2] > m_all) m_all = lds_attn_m[2];
        if (lds_attn_m[3] > m_all) m_all = lds_attn_m[3];
        var c_w: [4]f32 = undefined;
        var l_all: f32 = 0.0;
        inline for (0..4) |wv| {
            const lw = lds_attn_l[wv];
            if (lw > 0.0) {
                c_w[wv] = @exp(lds_attn_m[wv] - m_all);
                l_all += lw * c_w[wv];
            } else c_w[wv] = 0.0;
        }
        const inv_l: f32 = if (l_all > 0.0) 1.0 / l_all else 0.0;
        const ob = (@as(usize, t) * @as(usize, n_heads) + @as(usize, h)) * @as(usize, head_dim);
        inline for (0..2) |ps| {
            const b = b_base + @as(u32, ps) * 4;
            if (b < n_sub) {
                const d0 = @as(usize, b) * 32 + @as(usize, w) * 4;
                inline for (0..4) |j| {
                    const dd = d0 + j;
                    out[ob + dd] = (lds_attn_o_w[0 * 256 + dd] * c_w[0] +
                        lds_attn_o_w[1 * 256 + dd] * c_w[1] +
                        lds_attn_o_w[2 * 256 + dd] * c_w[2] +
                        lds_attn_o_w[3 * 256 + dd] * c_w[3]) * inv_l;
                }
            }
        }
    }
}

pub export fn attn_causal_q8(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const Q8_KV_Block, v_cache: [*]addrspace(.global) const Q8_KV_Block, out: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, swa_window: u32, is_swa: u32, scale: f32) callconv(.kernel) void {
    attnCausalQ8Impl(q, k_cache, v_cache, out, n_heads, n_kv, head_dim, slot_max_pos, pos0, swa_window, is_swa, scale);
}
pub export fn attn_causal_q8_pos(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const Q8_KV_Block, v_cache: [*]addrspace(.global) const Q8_KV_Block, out: [*]addrspace(.global) f32, pos_ptr: [*]addrspace(.global) const u32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, swa_window: u32, is_swa: u32, scale: f32) callconv(.kernel) void {
    attnCausalQ8Impl(q, k_cache, v_cache, out, n_heads, n_kv, head_dim, slot_max_pos, pos_ptr[0], swa_window, is_swa, scale);
}

inline fn attnSplitQ8Impl(
    comptime G_BLK: u32,
    q: [*]addrspace(.global) const f32,
    k_cache: [*]addrspace(.global) const Q8_KV_Block,
    v_cache: [*]addrspace(.global) const Q8_KV_Block,
    part_o: [*]addrspace(.global) f32,
    part_ml: [*]addrspace(.global) f32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    slot_max_pos: u32,
    pos0: u32,
    ntok: u32,
    swa_window: u32,
    is_swa: u32,
    n_splits: u32,
    scale: f32,
) void {
    const wg0: u32 = @intCast(@workGroupId(0));
    const t: u32 = @intCast(@workGroupId(1));
    const s: u32 = @intCast(@workGroupId(2));
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const g: u32 = n_heads / n_kv;
    const g_tiles: u32 = (g + G_BLK - 1) / G_BLK;
    const kh: u32 = wg0 / g_tiles;
    const g_base: u32 = (wg0 % g_tiles) * G_BLK;
    const n_sub: u32 = head_dim / 32;
    const kv_base = @as(usize, kh) * @as(usize, slot_max_pos) * @as(usize, n_sub);

    const np: u32 = pos0 + t + 1;
    const lo: u32 = if (swa_window > 0 and np > swa_window) np - swa_window else 0;
    const total = np - lo;
    const chunk = (total + n_splits - 1) / n_splits;
    const s_lo = lo + s * chunk;
    const s_hi = if (s_lo + chunk < np) s_lo + chunk else np;

    if (s_lo >= np) {
        if (wy == 0 and lane == 0) {
            inline for (0..G_BLK) |gi| {
                const gl = g_base + @as(u32, gi);
                if (gl < g) {
                    const h = kh * g + gl;
                    const slot_idx = (@as(usize, s) * @as(usize, ntok) + @as(usize, t)) * @as(usize, n_heads) + @as(usize, h);
                    part_ml[slot_idx * 2] = -3.402823466e+38;
                    part_ml[slot_idx * 2 + 1] = 0.0;
                }
            }
        }
        return;
    }

    const b_base: u32 = lane >> 3;
    const w: u32 = lane & 7;
    var qd: [G_BLK][2]f32 = @splat(@splat(0.0));
    var qw: [G_BLK][2]u32 = @splat(@splat(0));
    var o_reg: [G_BLK][2][4]f32 = @splat(@splat(@splat(0.0)));
    var m_val: [G_BLK]f32 = @splat(-3.402823466e+38);
    var l_val: [G_BLK]f32 = @splat(0.0);

    inline for (0..G_BLK) |gi| {
        const gl = g_base + @as(u32, gi);
        if (gl < g) {
            const h = kh * g + gl;
            const q_base = (@as(usize, t) * @as(usize, n_heads) + @as(usize, h)) * @as(usize, head_dim);
            inline for (0..2) |ps| {
                const qq = quantizeQSub8(q, q_base, b_base + @as(u32, ps) * 4, w, lane, n_sub);
                qd[gi][ps] = qq.d;
                qw[gi][ps] = qq.qw;
            }
        }
    }

    var p: u32 = s_lo + wy;
    while (p < s_hi) : (p += 4) {
        const pr: u32 = if (is_swa != 0) (p % slot_max_pos) else p;
        const row_blk = kv_base + @as(usize, pr) * @as(usize, n_sub);
        var kd: [2]f32 = .{ 0.0, 0.0 };
        var kw: [2]u32 = .{ 0, 0 };
        var vd: [2]f32 = .{ 0.0, 0.0 };
        var vw: [2]u32 = .{ 0, 0 };
        inline for (0..2) |ps| {
            const b = b_base + @as(u32, ps) * 4;
            if (b < n_sub) {
                const kb = &k_cache[row_blk + b];
                const vb = &v_cache[row_blk + b];
                kd[ps] = kb.d;
                kw[ps] = kb.q[w];
                vd[ps] = vb.d;
                vw[ps] = vb.q[w];
            }
        }
        inline for (0..G_BLK) |gi| {
            if (g_base + @as(u32, gi) < g) {
                var dot_part: f32 = 0.0;
                inline for (0..2) |ps| {
                    dot_part += (qd[gi][ps] * kd[ps]) * @as(f32, @floatFromInt(sdot4(qw[gi][ps], kw[ps], 0)));
                }
                const score = waveReduceSum32(dot_part) * scale;
                const m_new = if (score > m_val[gi]) score else m_val[gi];
                const corr = @exp(m_val[gi] - m_new);
                const w_p = @exp(score - m_new);
                l_val[gi] = l_val[gi] * corr + w_p;
                m_val[gi] = m_new;
                inline for (0..2) |ps| {
                    const wd = w_p * vd[ps];
                    inline for (0..4) |j| {
                        const qi: i8 = @bitCast(@as(u8, @truncate(vw[ps] >> @as(u5, @intCast(j * 8)))));
                        o_reg[gi][ps][j] = o_reg[gi][ps][j] * corr + wd * @as(f32, @floatFromInt(qi));
                    }
                }
            }
        }
    }

    inline for (0..G_BLK) |gi| {
        const gl = g_base + @as(u32, gi);
        if (gl < g) {
            if (lane == 0) {
                lds_attn_m[wy] = m_val[gi];
                lds_attn_l[wy] = l_val[gi];
            }
            inline for (0..2) |ps| {
                const b = b_base + @as(u32, ps) * 4;
                if (b < n_sub) {
                    const d0 = @as(usize, b) * 32 + @as(usize, w) * 4;
                    inline for (0..4) |j| lds_attn_o_w[@as(usize, wy) * 256 + d0 + j] = o_reg[gi][ps][j];
                }
            }
            barrier();

            if (wy == 0) {
                const h = kh * g + gl;
                const slot_idx = (@as(usize, s) * @as(usize, ntok) + @as(usize, t)) * @as(usize, n_heads) + @as(usize, h);
                var m_all: f32 = lds_attn_m[0];
                if (lds_attn_m[1] > m_all) m_all = lds_attn_m[1];
                if (lds_attn_m[2] > m_all) m_all = lds_attn_m[2];
                if (lds_attn_m[3] > m_all) m_all = lds_attn_m[3];
                var c_w: [4]f32 = undefined;
                var l_all: f32 = 0.0;
                inline for (0..4) |wv| {
                    const lw = lds_attn_l[wv];
                    if (lw > 0.0) {
                        c_w[wv] = @exp(lds_attn_m[wv] - m_all);
                        l_all += lw * c_w[wv];
                    } else c_w[wv] = 0.0;
                }
                if (lane == 0) {
                    part_ml[slot_idx * 2] = m_all;
                    part_ml[slot_idx * 2 + 1] = l_all;
                }
                const po_base = slot_idx * @as(usize, head_dim);
                inline for (0..2) |ps| {
                    const b = b_base + @as(u32, ps) * 4;
                    if (b < n_sub) {
                        const d0 = @as(usize, b) * 32 + @as(usize, w) * 4;
                        inline for (0..4) |j| {
                            const dd = d0 + j;
                            part_o[po_base + dd] = lds_attn_o_w[0 * 256 + dd] * c_w[0] +
                                lds_attn_o_w[1 * 256 + dd] * c_w[1] +
                                lds_attn_o_w[2 * 256 + dd] * c_w[2] +
                                lds_attn_o_w[3 * 256 + dd] * c_w[3];
                        }
                    }
                }
            }
            if (gi + 1 < G_BLK) barrier();
        }
    }
}

pub export fn attn_split_q8(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const Q8_KV_Block, v_cache: [*]addrspace(.global) const Q8_KV_Block, part_o: [*]addrspace(.global) f32, part_ml: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, ntok: u32, swa_window: u32, is_swa: u32, n_splits: u32, scale: f32) callconv(.kernel) void {
    attnSplitQ8Impl(1, q, k_cache, v_cache, part_o, part_ml, n_heads, n_kv, head_dim, slot_max_pos, pos0, ntok, swa_window, is_swa, n_splits, scale);
}
pub export fn attn_split_q8_pos(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const Q8_KV_Block, v_cache: [*]addrspace(.global) const Q8_KV_Block, part_o: [*]addrspace(.global) f32, part_ml: [*]addrspace(.global) f32, pos_ptr: [*]addrspace(.global) const u32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, swa_window: u32, is_swa: u32, n_splits: u32, scale: f32) callconv(.kernel) void {
    attnSplitQ8Impl(1, q, k_cache, v_cache, part_o, part_ml, n_heads, n_kv, head_dim, slot_max_pos, pos_ptr[0], 1, swa_window, is_swa, n_splits, scale);
}
pub export fn attn_split_q8_g2_d256(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const Q8_KV_Block, v_cache: [*]addrspace(.global) const Q8_KV_Block, part_o: [*]addrspace(.global) f32, part_ml: [*]addrspace(.global) f32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, ntok: u32, swa_window: u32, is_swa: u32, n_splits: u32, scale: f32) callconv(.kernel) void {
    attnSplitQ8Impl(2, q, k_cache, v_cache, part_o, part_ml, n_heads, n_kv, head_dim, slot_max_pos, pos0, ntok, swa_window, is_swa, n_splits, scale);
}
pub export fn attn_split_q8_g2_d256_pos(q: [*]addrspace(.global) const f32, k_cache: [*]addrspace(.global) const Q8_KV_Block, v_cache: [*]addrspace(.global) const Q8_KV_Block, part_o: [*]addrspace(.global) f32, part_ml: [*]addrspace(.global) f32, pos_ptr: [*]addrspace(.global) const u32, n_heads: u32, n_kv: u32, head_dim: u32, slot_max_pos: u32, swa_window: u32, is_swa: u32, n_splits: u32, scale: f32) callconv(.kernel) void {
    attnSplitQ8Impl(2, q, k_cache, v_cache, part_o, part_ml, n_heads, n_kv, head_dim, slot_max_pos, pos_ptr[0], 1, swa_window, is_swa, n_splits, scale);
}

// ---------------------------------------------------------------------------
// Two-stage GPU argmax (zero-copy greedy decode, tie prefers smaller index)

var lds_am_v: [8]f32 addrspace(.shared) = undefined;
var lds_am_i: [8]u32 addrspace(.shared) = undefined;

inline fn waveReduceArgmax32(val: f32, idx: u32) struct { v: f32, i: u32 } {
    var bv = val;
    var bi = idx;
    inline for (.{ 0x111, 0x112, 0x114, 0x118 }) |ctrl| {
        const vb: i32 = @bitCast(bv);
        const ib: i32 = @bitCast(bi);
        const ov: f32 = @bitCast(@"llvm.amdgcn.update.dpp.i32"(vb, vb, ctrl, 0xf, 0xf, false));
        const oi: u32 = @bitCast(@"llvm.amdgcn.update.dpp.i32"(ib, ib, ctrl, 0xf, 0xf, false));
        if (ov > bv or (ov == bv and oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const lo_v: f32 = @bitCast(@"llvm.amdgcn.readlane"(@bitCast(bv), 15));
    const lo_i: u32 = @bitCast(@"llvm.amdgcn.readlane"(@bitCast(bi), 15));
    const hi_v: f32 = @bitCast(@"llvm.amdgcn.readlane"(@bitCast(bv), 31));
    const hi_i: u32 = @bitCast(@"llvm.amdgcn.readlane"(@bitCast(bi), 31));
    if (hi_v > lo_v or (hi_v == lo_v and hi_i < lo_i)) {
        return .{ .v = hi_v, .i = hi_i };
    }
    return .{ .v = lo_v, .i = lo_i };
}

pub export fn argmax_stage1(
    logits: [*]addrspace(.global) const f32,
    out_vals: [*]addrspace(.global) f32,
    out_idxs: [*]addrspace(.global) u32,
    n: u32,
    n_wg: u32,
) callconv(.kernel) void {
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const wg: u32 = @intCast(@workGroupId(0));
    const tid: u32 = wy * 32 + lane;
    const stride: u32 = n_wg * 256;

    var bv: f32 = -3.402823466e+38;
    var bi: u32 = 0xFFFFFFFF;
    var i: u32 = wg * 256 + tid;
    while (i < n) : (i += stride) {
        const v = logits[i];
        if (v > bv or (v == bv and i < bi)) {
            bv = v;
            bi = i;
        }
    }

    const wr = waveReduceArgmax32(bv, bi);
    if (lane == 0) {
        lds_am_v[wy] = wr.v;
        lds_am_i[wy] = wr.i;
    }
    barrier();

    if (wy == 0) {
        const sv: f32 = if (lane < 8) lds_am_v[lane] else -3.402823466e+38;
        const si: u32 = if (lane < 8) lds_am_i[lane] else 0xFFFFFFFF;
        const br = waveReduceArgmax32(sv, si);
        if (lane == 0) {
            out_vals[wg] = br.v;
            out_idxs[wg] = br.i;
        }
    }
}

pub export fn argmax_stage2(
    in_vals: [*]addrspace(.global) const f32,
    in_idxs: [*]addrspace(.global) const u32,
    out_tok: [*]addrspace(.global) u32,
    n_blocks: u32,
) callconv(.kernel) void {
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const tid: u32 = wy * 32 + lane;

    const sv: f32 = if (tid < n_blocks) in_vals[tid] else -3.402823466e+38;
    const si: u32 = if (tid < n_blocks) in_idxs[tid] else 0xFFFFFFFF;
    const wr = waveReduceArgmax32(sv, si);
    if (lane == 0) {
        lds_am_v[wy] = wr.v;
        lds_am_i[wy] = wr.i;
    }
    barrier();

    if (wy == 0) {
        const lv: f32 = if (lane < 8) lds_am_v[lane] else -3.402823466e+38;
        const li: u32 = if (lane < 8) lds_am_i[lane] else 0xFFFFFFFF;
        const br = waveReduceArgmax32(lv, li);
        if (lane == 0) out_tok[0] = br.i;
    }
}

// ---------------------------------------------------------------------------
// Fused Single-Token Decode FFN: Gate + Up + SiLU/GeGLU + Q8_1 (3 kernels -> 1)

var lds_gu32: [32]f32 addrspace(.shared) = undefined;

const GateUpKind = enum { q4_k, q6_k, q8_0, q4_0 };

inline fn mmvqGateUpActQ8Impl(
    comptime kind: GateUpKind,
    w_gate: [*]addrspace(.global) const u8,
    w_up: [*]addrspace(.global) const u8,
    qx: [*]addrspace(.global) const Q8_1_Block,
    out_f32: [*]addrspace(.global) f32,
    out_q8: [*]addrspace(.global) Q8_1_Block,
    rows: u32,
    cols: u32,
    is_gelu: u32,
) void {
    const lane: u32 = @intCast(@workItemId(0));
    const wy: u32 = @intCast(@workItemId(1));
    const blk_id: u32 = @intCast(@workGroupId(0));
    const r_base: u32 = blk_id * 32;
    if (r_base >= rows) return;

    const nb_q8 = cols / 32;
    const nb_k = cols / 256;
    const row_bytes: usize = switch (kind) {
        .q4_k => @as(usize, nb_k) * 144,
        .q6_k => @as(usize, nb_k) * 210,
        .q8_0 => @as(usize, nb_q8) * 34,
        .q4_0 => @as(usize, nb_q8) * 18,
    };

    inline for (0..4) |ri| {
        const r = r_base + wy * 4 + @as(u32, ri);
        var acc_g: f32 = 0.0;
        var acc_u: f32 = 0.0;
        if (r < rows) {
            const wg_row = w_gate + @as(usize, r) * row_bytes;
            const wu_row = w_up + @as(usize, r) * row_bytes;
            switch (kind) {
                .q4_k => {
                    const total_q = nb_k * 16;
                    var qi: u32 = lane;
                    while (qi < total_q) : (qi += 32) {
                        const b = qi >> 4;
                        const chq = qi & 15;
                        const chunk = chq >> 2;
                        const qpart = chq & 3;
                        const k0: usize = @as(usize, qpart) * 2;
                        const sb_base = @as(usize, b) * 8 + @as(usize, chunk) * 2;
                        const xb0 = &qx[sb_base];
                        const xb1 = &qx[sb_base + 1];
                        const x00 = xb0.q[k0];
                        const x01 = xb0.q[k0 + 1];
                        const x10 = xb1.q[k0];
                        const x11 = xb1.q[k0 + 1];
                        const xd0 = xb0.d;
                        const xd1 = xb1.d;
                        const xs0 = xb0.s;
                        const xs1 = xb1.s;

                        // Gate
                        {
                            const bl = wg_row + @as(usize, b) * 144;
                            const dm = loadU32A4(bl, 0);
                            const d = f16ToF32(@truncate(dm));
                            const dmin = if (qpart == 0) f16ToF32(@truncate(dm >> 16)) else 0.0;
                            const sm = scaleMinK4PairA2(bl + 4, chunk);
                            const wv = loadU32x2A4(bl + 16 + @as(usize, chunk) * 32 + k0 * 4, 0);
                            const is0 = sdot4(wv[1] & 0x0F0F0F0F, x01, sdot4(wv[0] & 0x0F0F0F0F, x00, 0));
                            const is1 = sdot4((wv[1] >> 4) & 0x0F0F0F0F, x11, sdot4((wv[0] >> 4) & 0x0F0F0F0F, x10, 0));
                            acc_g += (d * @as(f32, @floatFromInt(sm.sc0)) * xd0) * @as(f32, @floatFromInt(is0)) +
                                (d * @as(f32, @floatFromInt(sm.sc1)) * xd1) * @as(f32, @floatFromInt(is1)) -
                                dmin * @as(f32, @floatFromInt(sm.mn0)) * xs0 -
                                dmin * @as(f32, @floatFromInt(sm.mn1)) * xs1;
                        }
                        // Up
                        {
                            const bl = wu_row + @as(usize, b) * 144;
                            const dm = loadU32A4(bl, 0);
                            const d = f16ToF32(@truncate(dm));
                            const dmin = if (qpart == 0) f16ToF32(@truncate(dm >> 16)) else 0.0;
                            const sm = scaleMinK4PairA2(bl + 4, chunk);
                            const wv = loadU32x2A4(bl + 16 + @as(usize, chunk) * 32 + k0 * 4, 0);
                            const is0 = sdot4(wv[1] & 0x0F0F0F0F, x01, sdot4(wv[0] & 0x0F0F0F0F, x00, 0));
                            const is1 = sdot4((wv[1] >> 4) & 0x0F0F0F0F, x11, sdot4((wv[0] >> 4) & 0x0F0F0F0F, x10, 0));
                            acc_u += (d * @as(f32, @floatFromInt(sm.sc0)) * xd0) * @as(f32, @floatFromInt(is0)) +
                                (d * @as(f32, @floatFromInt(sm.sc1)) * xd1) * @as(f32, @floatFromInt(is1)) -
                                dmin * @as(f32, @floatFromInt(sm.mn0)) * xs0 -
                                dmin * @as(f32, @floatFromInt(sm.mn1)) * xs1;
                        }
                    }
                },
                .q6_k => {
                    const total_c = nb_k * 32;
                    var ci: u32 = lane;
                    while (ci < total_c) : (ci += 32) {
                        const g = ci >> 1;
                        const sub8: usize = @as(usize, ci & 1) * 8;
                        const b = g / 16;
                        const g_in = g % 16;
                        const half = g_in / 8;
                        const m = (g_in % 8) / 2;
                        const off16: usize = @as(usize, g_in & 1) * 16;
                        const msh: u5 = @intCast(m * 2);
                        const k0: usize = @as(usize, g_in & 1) * 4 + @as(usize, ci & 1) * 2;
                        const xb = &qx[@as(usize, b) * 8 + @as(usize, half) * 4 + m];
                        const x0 = xb.q[k0];
                        const x1 = xb.q[k0 + 1];
                        const xd = xb.d;

                        // Gate
                        {
                            const bl = wg_row + @as(usize, b) * 210;
                            const d = f16ToF32(loadU16A2(bl, 208));
                            const sc_pair = loadU16A2(bl, 192 + @as(usize, g_in & ~@as(u32, 1)));
                            const sc_b: u8 = @truncate(if ((g_in & 1) != 0) (sc_pair >> 8) else sc_pair);
                            const ds = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_b))));
                            const ql = bl + @as(usize, half) * 64 + (if (m == 1 or m == 3) @as(usize, 32) else 0) + off16 + sub8;
                            const qh = bl + 128 + @as(usize, half) * 32 + off16 + sub8;
                            var isum: i32 = 0;
                            inline for (0..2) |k| {
                                const wl = loadU32A2(ql, k * 4);
                                const nib = if (m < 2) (wl & 0x0F0F0F0F) else ((wl >> 4) & 0x0F0F0F0F);
                                const hb = ((loadU32A2(qh, k * 4) >> msh) & 0x03030303) << 4;
                                isum = sdot4(sub32Bytes(nib | hb), if (k == 0) x0 else x1, isum);
                            }
                            acc_g += (ds * xd) * @as(f32, @floatFromInt(isum));
                        }
                        // Up
                        {
                            const bl = wu_row + @as(usize, b) * 210;
                            const d = f16ToF32(loadU16A2(bl, 208));
                            const sc_pair = loadU16A2(bl, 192 + @as(usize, g_in & ~@as(u32, 1)));
                            const sc_b: u8 = @truncate(if ((g_in & 1) != 0) (sc_pair >> 8) else sc_pair);
                            const ds = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_b))));
                            const ql = bl + @as(usize, half) * 64 + (if (m == 1 or m == 3) @as(usize, 32) else 0) + off16 + sub8;
                            const qh = bl + 128 + @as(usize, half) * 32 + off16 + sub8;
                            var isum: i32 = 0;
                            inline for (0..2) |k| {
                                const wl = loadU32A2(ql, k * 4);
                                const nib = if (m < 2) (wl & 0x0F0F0F0F) else ((wl >> 4) & 0x0F0F0F0F);
                                const hb = ((loadU32A2(qh, k * 4) >> msh) & 0x03030303) << 4;
                                isum = sdot4(sub32Bytes(nib | hb), if (k == 0) x0 else x1, isum);
                            }
                            acc_u += (ds * xd) * @as(f32, @floatFromInt(isum));
                        }
                    }
                },
                .q8_0 => {
                    const total_h = nb_q8 * 2;
                    var hi: u32 = lane;
                    while (hi < total_h) : (hi += 32) {
                        const b = hi >> 1;
                        const k0: usize = @as(usize, hi & 1) * 4;
                        const xb = &qx[b];
                        const xd = xb.d;
                        var xv: [4]u32 = undefined;
                        inline for (0..4) |k| xv[k] = xb.q[k0 + k];
                        {
                            const bl = wg_row + @as(usize, b) * 34;
                            const dw = f16ToF32(loadU16A2(bl, 0));
                            var isum: i32 = 0;
                            inline for (0..4) |k| isum = sdot4(loadU32A2(bl, 2 + (k0 + k) * 4), xv[k], isum);
                            acc_g += (dw * xd) * @as(f32, @floatFromInt(isum));
                        }
                        {
                            const bl = wu_row + @as(usize, b) * 34;
                            const dw = f16ToF32(loadU16A2(bl, 0));
                            var isum: i32 = 0;
                            inline for (0..4) |k| isum = sdot4(loadU32A2(bl, 2 + (k0 + k) * 4), xv[k], isum);
                            acc_u += (dw * xd) * @as(f32, @floatFromInt(isum));
                        }
                    }
                },
                .q4_0 => {
                    var b: u32 = lane;
                    while (b < nb_q8) : (b += 32) {
                        const xb = &qx[b];
                        const xd = xb.d;
                        const xs = xb.s;
                        var xv: [8]u32 = undefined;
                        inline for (0..8) |k| xv[k] = xb.q[k];
                        {
                            const bl = wg_row + @as(usize, b) * 18;
                            const d = f16ToF32(loadU16A2(bl, 0));
                            var isum: i32 = 0;
                            inline for (0..4) |k| {
                                const w = loadU32A2(bl, 2 + k * 4);
                                isum = sdot4(w & 0x0F0F0F0F, xv[k], isum);
                                isum = sdot4((w >> 4) & 0x0F0F0F0F, xv[4 + k], isum);
                            }
                            acc_g += (d * xd) * @as(f32, @floatFromInt(isum)) - (8.0 * d) * xs;
                        }
                        {
                            const bl = wu_row + @as(usize, b) * 18;
                            const d = f16ToF32(loadU16A2(bl, 0));
                            var isum: i32 = 0;
                            inline for (0..4) |k| {
                                const w = loadU32A2(bl, 2 + k * 4);
                                isum = sdot4(w & 0x0F0F0F0F, xv[k], isum);
                                isum = sdot4((w >> 4) & 0x0F0F0F0F, xv[4 + k], isum);
                            }
                            acc_u += (d * xd) * @as(f32, @floatFromInt(isum)) - (8.0 * d) * xs;
                        }
                    }
                },
            }
        }
        const sg = waveReduceSum32(acc_g);
        const su = waveReduceSum32(acc_u);
        if (lane == 0) {
            lds_gu32[wy * 4 + @as(u32, ri)] = siluOrGelu(sg, is_gelu) * su;
        }
    }
    barrier();
    if (wy == 0) {
        const v = lds_gu32[lane];
        out_f32[r_base + lane] = v;
        storeQ8Block32(v, lane, out_q8, blk_id);
    }
}

pub export fn mmvq_gate_up_act_q8_q4_k(wg: [*]addrspace(.global) const u8, wu: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out_f32: [*]addrspace(.global) f32, out_q8: [*]addrspace(.global) Q8_1_Block, rows: u32, cols: u32, is_gelu: u32) callconv(.kernel) void {
    mmvqGateUpActQ8Impl(.q4_k, wg, wu, qx, out_f32, out_q8, rows, cols, is_gelu);
}
pub export fn mmvq_gate_up_act_q8_q6_k(wg: [*]addrspace(.global) const u8, wu: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out_f32: [*]addrspace(.global) f32, out_q8: [*]addrspace(.global) Q8_1_Block, rows: u32, cols: u32, is_gelu: u32) callconv(.kernel) void {
    mmvqGateUpActQ8Impl(.q6_k, wg, wu, qx, out_f32, out_q8, rows, cols, is_gelu);
}
pub export fn mmvq_gate_up_act_q8_q8_0(wg: [*]addrspace(.global) const u8, wu: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out_f32: [*]addrspace(.global) f32, out_q8: [*]addrspace(.global) Q8_1_Block, rows: u32, cols: u32, is_gelu: u32) callconv(.kernel) void {
    mmvqGateUpActQ8Impl(.q8_0, wg, wu, qx, out_f32, out_q8, rows, cols, is_gelu);
}
pub export fn mmvq_gate_up_act_q8_q4_0(wg: [*]addrspace(.global) const u8, wu: [*]addrspace(.global) const u8, qx: [*]addrspace(.global) const Q8_1_Block, out_f32: [*]addrspace(.global) f32, out_q8: [*]addrspace(.global) Q8_1_Block, rows: u32, cols: u32, is_gelu: u32) callconv(.kernel) void {
    mmvqGateUpActQ8Impl(.q4_0, wg, wu, qx, out_f32, out_q8, rows, cols, is_gelu);
}
