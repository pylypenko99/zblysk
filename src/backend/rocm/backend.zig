//! Pure-Zig AMD ROCm/HIP compute backend (`RocmWeights`, `RocmWorkspace`).
//!
//! When built with `-Drocm=false` (default), compiles to zero-cost stubs with zero
//! `libc` or HSACO binary overhead. When built with `-Drocm=true`, embeds Wave32
//! AMDGPU kernels (`-Damdgpu-arch=gfx1030`) with zero compile-time ROCm SDK dependency.

const std = @import("std");
const build_options = @import("build_options");
const config_mod = @import("../../core/config.zig");
const gguf = @import("../../core/gguf.zig");
const trace = @import("../../core/trace.zig");
const plan_mod = @import("../plan.zig");

pub const enabled: bool = build_options.rocm;

const device_mod = if (enabled) @import("device.zig") else struct {};
pub const Device = if (enabled) device_mod.Device else void;
pub const GpuProps = if (enabled) device_mod.GpuProps else struct {};

pub const OptionalWeights = if (enabled) struct {
    ptr: ?*RocmWeights = null,

    pub fn deinit(self: *@This(), gpa: std.mem.Allocator) void {
        if (self.ptr) |p| {
            p.destroy(gpa);
            self.ptr = null;
        }
    }

    pub inline fn gpuLayerCount(self: *const @This()) usize {
        return if (self.ptr) |p| p.n_gpu_layers else 0;
    }

    pub inline fn isGpuLayer(self: *const @This(), il: usize) bool {
        return if (self.ptr) |p| p.layer_backends[il] == .rocm else false;
    }

    pub inline fn deviceName(self: *const @This()) []const u8 {
        return if (self.ptr) |p| p.dev.name() else "";
    }

    pub inline fn props(self: *const @This()) ?*const GpuProps {
        return if (self.ptr) |p| &p.dev.props else null;
    }

    pub inline fn hasLmHead(self: *const @This()) bool {
        return if (self.ptr) |p| p.has_lm_head else false;
    }
} else struct {
    pub fn deinit(_: *@This(), _: std.mem.Allocator) void {}
    pub inline fn gpuLayerCount(_: *const @This()) usize {
        return 0;
    }
    pub inline fn isGpuLayer(_: *const @This(), _: usize) bool {
        return false;
    }
    pub inline fn deviceName(_: *const @This()) []const u8 {
        return "";
    }
    pub inline fn props(_: *const @This()) ?*const GpuProps {
        return null;
    }
    pub inline fn hasLmHead(_: *const @This()) bool {
        return false;
    }
};

pub const OptionalWorkspace = if (enabled) struct {
    ptr: ?*RocmWorkspace = null,

    pub fn deinit(self: *@This()) void {
        if (self.ptr) |p| {
            p.destroy();
            self.ptr = null;
        }
    }

    pub inline fn hasGpu(self: *const @This()) bool {
        return self.ptr != null;
    }
} else struct {
    pub fn deinit(_: *@This()) void {}
    pub inline fn hasGpu(_: *const @This()) bool {
        return false;
    }
};

pub fn supportsLayer(L: anytype) bool {
    if (!enabled) return false;
    if (L.inp_gate != null or L.proj != null or L.layer_output_scale != null) return false;
    switch (L.mixer) {
        .attention => |*A| {
            if (A.gate != null) return false;
            if (A.head_dim == 0 or A.head_dim > 512 or A.head_dim % 2 != 0) return false;
            if (!device_mod.supportsQuant(A.wq.typ) or !device_mod.supportsCols(A.wq.typ, A.wq.cols)) return false;
            if (!device_mod.supportsQuant(A.wo.typ) or !device_mod.supportsCols(A.wo.typ, A.wo.cols)) return false;
            if (A.wk) |wk| if (!device_mod.supportsQuant(wk.typ) or !device_mod.supportsCols(wk.typ, wk.cols)) return false;
            if (A.wv) |wv| if (!device_mod.supportsQuant(wv.typ) or !device_mod.supportsCols(wv.typ, wv.cols)) return false;
        },
        .shortconv, .mla => return false,
    }
    switch (L.ffn) {
        .dense => |*d| {
            if (!device_mod.supportsQuant(d.w_gate.typ) or !device_mod.supportsCols(d.w_gate.typ, d.w_gate.cols)) return false;
            if (!device_mod.supportsQuant(d.w_up.typ) or !device_mod.supportsCols(d.w_up.typ, d.w_up.cols)) return false;
            if (!device_mod.supportsQuant(d.w_down.typ) or !device_mod.supportsCols(d.w_down.typ, d.w_down.cols)) return false;
        },
        .moe => return false,
    }
    return true;
}

const GgmlType = gguf.GgmlType;
const Config = config_mod.Config;
const LayerBackend = plan_mod.LayerBackend;
const Allocator = std.mem.Allocator;

pub const RocmWeights = if (!enabled) struct {} else struct {
    const GpuBuf = device_mod.GpuBuf;

    pub const RawGpuMat = struct {
        buf: GpuBuf,
        typ: GgmlType,
        rows: usize,
        cols: usize,
    };

    pub const LayerWeights = struct {
        attn_norm: GpuBuf,
        ffn_norm: GpuBuf,
        post_mix_norm: ?GpuBuf = null,
        post_ffn_norm: ?GpuBuf = null,
        wq: RawGpuMat,
        wk: ?RawGpuMat = null,
        wv: ?RawGpuMat = null,
        wo: RawGpuMat,
        bq: ?GpuBuf = null,
        bk: ?GpuBuf = null,
        bv: ?GpuBuf = null,
        q_norm: ?GpuBuf = null,
        k_norm: ?GpuBuf = null,
        w_gate: RawGpuMat,
        w_up: RawGpuMat,
        w_down: RawGpuMat,
        kv_slot: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        n_rot: usize,
        attn_scale: f32,
        swa: bool,
        has_kv: bool,
        v_norm: bool,

        fn deinit(self: *LayerWeights, dev: *Device) void {
            self.attn_norm.deinit(dev);
            self.ffn_norm.deinit(dev);
            if (self.post_mix_norm) |*b| b.deinit(dev);
            if (self.post_ffn_norm) |*b| b.deinit(dev);
            self.wq.buf.deinit(dev);
            if (self.wk) |*m| m.buf.deinit(dev);
            if (self.wv) |*m| m.buf.deinit(dev);
            self.wo.buf.deinit(dev);
            if (self.bq) |*b| b.deinit(dev);
            if (self.bk) |*b| b.deinit(dev);
            if (self.bv) |*b| b.deinit(dev);
            if (self.q_norm) |*b| b.deinit(dev);
            if (self.k_norm) |*b| b.deinit(dev);
            self.w_gate.buf.deinit(dev);
            self.w_up.buf.deinit(dev);
            self.w_down.buf.deinit(dev);
        }
    };

    dev: *Device,
    layer_backends: []LayerBackend,
    layers: []?LayerWeights,
    n_gpu_layers: usize,
    inv_freq: GpuBuf,
    inv_freq_swa: ?GpuBuf = null,
    out_norm: ?GpuBuf = null,
    output: ?RawGpuMat = null,
    output_coarse_codes: ?GpuBuf = null,
    output_coarse_scales: ?GpuBuf = null,
    has_lm_head: bool = false,
    has_coarse_lm_head: bool = false,
    all_layers_gpu: bool = false,

    fn uploadMat(dev: *Device, raw: anytype) !RawGpuMat {
        return .{
            .buf = try dev.allocUpload(raw.bytes()),
            .typ = raw.typ,
            .rows = raw.rows,
            .cols = raw.cols,
        };
    }

    pub fn create(
        gpa: Allocator,
        custom_dll: ?[:0]const u8,
        raw_layers: anytype,
        layer_backends: []LayerBackend,
        inv_freq_host: []const f32,
        inv_freq_swa_host: []const f32,
        out_norm_host: []const f32,
        output_raw: anytype,
        prune_vocab: bool,
    ) !*RocmWeights {
        var n_gpu: usize = 0;
        for (layer_backends) |b| if (b == .rocm) {
            n_gpu += 1;
        };

        const dev = try Device.init(gpa, custom_dll);
        errdefer dev.deinit();

        const rlayers = try gpa.alloc(?LayerWeights, raw_layers.len);
        @memset(rlayers, null);
        errdefer {
            for (rlayers) |*opt| if (opt.*) |*lw| lw.deinit(dev);
            gpa.free(rlayers);
        }

        for (raw_layers, 0..) |*RL, i| {
            if (layer_backends[i] != .rocm) continue;
            const RA = switch (RL.mixer) {
                .attention => |*a| a,
                else => unreachable,
            };
            const RD = switch (RL.ffn) {
                .dense => |*d| d,
                else => unreachable,
            };

            var lw: LayerWeights = .{
                .attn_norm = try dev.allocUpload(std.mem.sliceAsBytes(RL.attn_norm)),
                .ffn_norm = try dev.allocUpload(std.mem.sliceAsBytes(RL.ffn_norm)),
                .post_mix_norm = if (RL.post_mix_norm) |w| try dev.allocUpload(std.mem.sliceAsBytes(w)) else null,
                .post_ffn_norm = if (RL.post_ffn_norm) |w| try dev.allocUpload(std.mem.sliceAsBytes(w)) else null,
                .wq = try uploadMat(dev, &RA.wq),
                .wk = if (RA.wk) |*wk| try uploadMat(dev, wk) else null,
                .wv = if (RA.wv) |*wv| try uploadMat(dev, wv) else null,
                .wo = try uploadMat(dev, &RA.wo),
                .bq = if (RA.bq) |b| try dev.allocUpload(std.mem.sliceAsBytes(b)) else null,
                .bk = if (RA.bk) |b| try dev.allocUpload(std.mem.sliceAsBytes(b)) else null,
                .bv = if (RA.bv) |b| try dev.allocUpload(std.mem.sliceAsBytes(b)) else null,
                .q_norm = if (RA.q_norm) |w| try dev.allocUpload(std.mem.sliceAsBytes(w)) else null,
                .k_norm = if (RA.k_norm) |w| try dev.allocUpload(std.mem.sliceAsBytes(w)) else null,
                .w_gate = try uploadMat(dev, &RD.w_gate),
                .w_up = try uploadMat(dev, &RD.w_up),
                .w_down = try uploadMat(dev, &RD.w_down),
                .kv_slot = RA.kv_slot,
                .n_kv_heads = RA.n_kv_heads,
                .head_dim = RA.head_dim,
                .q_dim = RA.q_dim,
                .kv_dim = RA.kv_dim,
                .n_rot = RA.n_rot,
                .attn_scale = RA.attn_scale,
                .swa = RA.swa,
                .has_kv = RA.has_kv,
                .v_norm = RA.v_norm,
            };
            errdefer lw.deinit(dev);
            rlayers[i] = lw;
        }

        var inv_freq = try dev.allocUpload(std.mem.sliceAsBytes(inv_freq_host));
        errdefer inv_freq.deinit(dev);
        var inv_freq_swa: ?GpuBuf = if (inv_freq_swa_host.len > 0) try dev.allocUpload(std.mem.sliceAsBytes(inv_freq_swa_host)) else null;
        errdefer if (inv_freq_swa) |*b| b.deinit(dev);

        var out_norm: ?GpuBuf = null;
        var output_mat: ?RawGpuMat = null;
        var output_coarse_codes: ?GpuBuf = null;
        var output_coarse_scales: ?GpuBuf = null;
        var has_lm_head = false;
        var has_coarse_lm_head = false;
        const all_gpu = (n_gpu == raw_layers.len and n_gpu > 0);
        if (all_gpu and device_mod.supportsQuant(output_raw.typ) and device_mod.supportsCols(output_raw.typ, output_raw.cols)) {
            const need_bytes: u64 = @as(u64, output_raw.rows) * output_raw.row_bytes + @as(u64, out_norm_host.len) * 4;
            const vram = dev.vramInfo();
            if (vram.free > need_bytes + (256 << 20)) {
                if (dev.allocUpload(std.mem.sliceAsBytes(out_norm_host))) |on_buf| {
                    if (uploadMat(dev, output_raw)) |om| {
                        out_norm = on_buf;
                        output_mat = om;
                        has_lm_head = true;
                        if (prune_vocab and device_mod.supportsCoarseLmHead(om.typ, om.cols, om.rows)) {
                            const codes_b: usize = om.rows * (om.cols / 32) * 8;
                            const scales_b: usize = om.rows * 4;
                            const vram2 = dev.vramInfo();
                            if (vram2.free > @as(u64, codes_b + scales_b) + (384 << 20)) {
                                if (dev.allocBuffer(codes_b)) |cb| {
                                    if (dev.allocBuffer(scales_b)) |sb| {
                                        if (dev.buildCoarse2Bit(om.typ, om.buf, cb, sb, @intCast(om.rows), @intCast(om.cols))) |_| {
                                            output_coarse_codes = cb;
                                            output_coarse_scales = sb;
                                            has_coarse_lm_head = true;
                                        } else |_| {
                                            var tcb = cb;
                                            var tsb = sb;
                                            tcb.deinit(dev);
                                            tsb.deinit(dev);
                                        }
                                    } else |_| {
                                        var tcb = cb;
                                        tcb.deinit(dev);
                                    }
                                } else |_| {}
                            }
                        }
                    } else |_| {
                        var tmp = on_buf;
                        tmp.deinit(dev);
                    }
                } else |_| {}
            }
        }
        try dev.sync();

        const self = try gpa.create(RocmWeights);
        self.* = .{
            .dev = dev,
            .layer_backends = layer_backends,
            .layers = rlayers,
            .n_gpu_layers = n_gpu,
            .inv_freq = inv_freq,
            .inv_freq_swa = inv_freq_swa,
            .out_norm = out_norm,
            .output = output_mat,
            .output_coarse_codes = output_coarse_codes,
            .output_coarse_scales = output_coarse_scales,
            .has_lm_head = has_lm_head,
            .has_coarse_lm_head = has_coarse_lm_head,
            .all_layers_gpu = all_gpu,
        };
        return self;
    }

    pub fn destroy(self: *RocmWeights, gpa: Allocator) void {
        if (self.output_coarse_scales) |*b| b.deinit(self.dev);
        if (self.output_coarse_codes) |*b| b.deinit(self.dev);
        if (self.out_norm) |*b| b.deinit(self.dev);
        if (self.output) |*m| m.buf.deinit(self.dev);
        if (self.inv_freq_swa) |*b| b.deinit(self.dev);
        self.inv_freq.deinit(self.dev);
        for (self.layers) |*opt| if (opt.*) |*lw| lw.deinit(self.dev);
        gpa.free(self.layers);
        gpa.free(self.layer_backends);
        self.dev.deinit();
        gpa.destroy(self);
    }
};

pub const RocmWorkspace = if (!enabled) struct {} else struct {
    const GpuBuf = device_mod.GpuBuf;

    inline fn subBuf(base: GpuBuf, byte_off: usize, size: usize) GpuBuf {
        return .{ .ptr = @ptrFromInt(@intFromPtr(base.ptr.?) + byte_off), .size = size };
    }

    gpa: Allocator,
    dev: *Device,
    weights: *const RocmWeights,
    ctx: usize,
    bmax: usize,
    dim: usize,
    vocab: usize,
    max_hd: usize,

    // Owning allocations (freed in destroy).
    x: GpuBuf,
    xn: GpuBuf,
    scratch_a: GpuBuf,
    scratch_b: GpuBuf,
    scratch_q8: ?GpuBuf,
    logits: ?GpuBuf,
    d_pos: ?GpuBuf,
    d_argmax: ?GpuBuf,
    d_lm_cands: ?GpuBuf,
    d_lm_vals: ?GpuBuf,
    kv_q8: bool = false,

    // Non-owning aliased views into xn / scratch_a / scratch_b / scratch_q8.
    xn_q8: ?GpuBuf,
    q: GpuBuf,
    k: GpuBuf,
    v: GpuBuf,
    att: GpuBuf,
    att_q8: ?GpuBuf,
    hb: GpuBuf,
    hb2: GpuBuf,
    hb_q8: ?GpuBuf,
    tmp: GpuBuf,

    k_cache: GpuBuf,
    v_cache: GpuBuf,
    slot_byte_offsets: []usize,
    slot_max_pos: []u32,

    decode_graph_short: device_mod.hipGraphExec_t = null,
    decode_graph_long: device_mod.hipGraphExec_t = null,
    decode_graph_short_argmax: device_mod.hipGraphExec_t = null,
    decode_graph_long_argmax: device_mod.hipGraphExec_t = null,
    decode_graph_spec: [8]device_mod.hipGraphExec_t = @splat(null),
    graph_pruned: bool = false,
    graph_argmax_pruned: bool = false,

    pub fn create(gpa: Allocator, rw: *const RocmWeights, cfg: *const Config, n_attn_layers: usize, ctx: usize, bmax: usize, max_spec_plus1: usize, want_kv_q8: bool) !*RocmWorkspace {
        const dev = rw.dev;
        const max_hd = @max(cfg.head_dim, cfg.effectiveHeadDimSwa());
        const use_kv_q8 = want_kv_q8 and max_hd <= 256 and max_hd % 64 == 0;
        const max_q_dim = cfg.n_heads * max_hd;
        const max_kv_dim = cfg.n_kv_heads * max_hd;
        const max_ffn_dim = cfg.ffn_dim;

        const q_sz = bmax * max_q_dim * 4;
        const k_sz = bmax * max_kv_dim * 4;
        const v_sz = bmax * max_kv_dim * 4;
        const q_sz_a = std.mem.alignForward(usize, q_sz, 256);
        const k_sz_a = std.mem.alignForward(usize, k_sz, 256);
        const v_sz_a = std.mem.alignForward(usize, v_sz, 256);
        const hb_sz = bmax * max_ffn_dim * 4;
        const att_sz = q_sz;

        const xn_q8_sz: usize = if (cfg.dim % 32 == 0) bmax * (cfg.dim / 32) * 40 else 0;
        const xn_q8_sz_a: usize = std.mem.alignForward(usize, xn_q8_sz, 256);
        const att_q8_sz: usize = if (max_q_dim % 32 == 0) bmax * (max_q_dim / 32) * 40 else 0;
        const hb_q8_sz: usize = if (max_ffn_dim % 32 == 0) bmax * (max_ffn_dim / 32) * 40 else 0;
        const q8_arena_sz = xn_q8_sz_a + @max(att_q8_sz, hb_q8_sz);

        var x = try dev.allocBuffer(bmax * cfg.dim * 4);
        errdefer x.deinit(dev);
        var xn = try dev.allocBuffer(bmax * cfg.dim * 4);
        errdefer xn.deinit(dev);
        var scratch_a = try dev.allocBuffer(@max(hb_sz, q_sz_a + k_sz_a + v_sz_a));
        errdefer scratch_a.deinit(dev);
        var scratch_b = try dev.allocBuffer(@max(hb_sz, att_sz));
        errdefer scratch_b.deinit(dev);
        var scratch_q8: ?GpuBuf = if (q8_arena_sz > 0) try dev.allocBuffer(q8_arena_sz) else null;
        errdefer if (scratch_q8) |*b| b.deinit(dev);

        var logits: ?GpuBuf = if (rw.has_lm_head) try dev.allocBuffer(max_spec_plus1 * cfg.vocab * 4) else null;
        errdefer if (logits) |*b| b.deinit(dev);
        var d_pos: ?GpuBuf = if (dev.supportsGraphs()) try dev.allocBuffer(4) else null;
        errdefer if (d_pos) |*b| b.deinit(dev);
        var d_argmax: ?GpuBuf = if (rw.has_lm_head) try dev.allocBuffer(2048 + 256) else null;
        errdefer if (d_argmax) |*b| b.deinit(dev);
        var d_lm_cands: ?GpuBuf = if (rw.has_coarse_lm_head) try dev.allocBuffer(4096 * 4) else null;
        errdefer if (d_lm_cands) |*b| b.deinit(dev);
        var d_lm_vals: ?GpuBuf = if (rw.has_coarse_lm_head) try dev.allocBuffer(4096 * 4) else null;
        errdefer if (d_lm_vals) |*b| b.deinit(dev);

        const xn_q8: ?GpuBuf = if (xn_q8_sz > 0) subBuf(scratch_q8.?, 0, xn_q8_sz) else null;
        const att_q8: ?GpuBuf = if (att_q8_sz > 0) subBuf(scratch_q8.?, xn_q8_sz_a, att_q8_sz) else null;
        const hb_q8: ?GpuBuf = if (hb_q8_sz > 0) subBuf(scratch_q8.?, xn_q8_sz_a, hb_q8_sz) else null;

        const slot_byte_offsets = try gpa.alloc(usize, @max(1, n_attn_layers));
        errdefer gpa.free(slot_byte_offsets);
        @memset(slot_byte_offsets, 0);
        const slot_max_pos = try gpa.alloc(u32, @max(1, n_attn_layers));
        errdefer gpa.free(slot_max_pos);
        @memset(slot_max_pos, 0);

        var total_bytes: usize = 0;
        var seen = try gpa.alloc(bool, @max(1, n_attn_layers));
        defer gpa.free(seen);
        @memset(seen, false);
        for (rw.layers) |opt_lw| {
            if (opt_lw) |lw| {
                if (lw.has_kv and !seen[lw.kv_slot]) {
                    seen[lw.kv_slot] = true;
                    const is_swa = lw.swa and cfg.swa_window > 0;
                    const max_pos = if (is_swa and cfg.swa_window < ctx)
                        @min(cfg.swa_window + bmax + 16, ctx)
                    else
                        ctx;
                    slot_max_pos[lw.kv_slot] = @intCast(max_pos);
                    slot_byte_offsets[lw.kv_slot] = total_bytes;
                    const row_bytes: usize = if (use_kv_q8) (lw.head_dim / 32) * 36 else lw.head_dim * 2;
                    total_bytes += std.mem.alignForward(usize, lw.n_kv_heads * max_pos * row_bytes, 256);
                }
            }
        }
        var k_cache = try dev.allocBuffer(@max(256, total_bytes));
        errdefer k_cache.deinit(dev);
        var v_cache = try dev.allocBuffer(@max(256, total_bytes));
        errdefer v_cache.deinit(dev);

        const self = try gpa.create(RocmWorkspace);
        self.* = .{
            .gpa = gpa,
            .dev = dev,
            .weights = rw,
            .ctx = ctx,
            .bmax = bmax,
            .dim = cfg.dim,
            .vocab = cfg.vocab,
            .max_hd = max_hd,
            .x = x,
            .xn = xn,
            .scratch_a = scratch_a,
            .scratch_b = scratch_b,
            .scratch_q8 = scratch_q8,
            .logits = logits,
            .d_pos = d_pos,
            .d_argmax = d_argmax,
            .d_lm_cands = d_lm_cands,
            .d_lm_vals = d_lm_vals,
            .kv_q8 = use_kv_q8,
            .xn_q8 = xn_q8,
            .q = subBuf(scratch_a, 0, q_sz),
            .k = subBuf(scratch_a, q_sz_a, k_sz),
            .v = subBuf(scratch_a, q_sz_a + k_sz_a, v_sz),
            .att = subBuf(scratch_b, 0, att_sz),
            .att_q8 = att_q8,
            .hb = subBuf(scratch_a, 0, hb_sz),
            .hb2 = subBuf(scratch_b, 0, hb_sz),
            .hb_q8 = hb_q8,
            .tmp = xn,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .slot_byte_offsets = slot_byte_offsets,
            .slot_max_pos = slot_max_pos,
        };
        return self;
    }

    pub fn destroy(self: *RocmWorkspace) void {
        for (&self.decode_graph_spec) |*g| self.dev.graphDestroy(g);
        self.dev.graphDestroy(&self.decode_graph_short);
        self.dev.graphDestroy(&self.decode_graph_long);
        self.dev.graphDestroy(&self.decode_graph_short_argmax);
        self.dev.graphDestroy(&self.decode_graph_long_argmax);
        if (self.d_lm_vals) |*b| b.deinit(self.dev);
        if (self.d_lm_cands) |*b| b.deinit(self.dev);
        if (self.d_argmax) |*b| b.deinit(self.dev);
        if (self.d_pos) |*b| b.deinit(self.dev);
        if (self.logits) |*b| b.deinit(self.dev);
        self.v_cache.deinit(self.dev);
        self.k_cache.deinit(self.dev);
        self.gpa.free(self.slot_max_pos);
        self.gpa.free(self.slot_byte_offsets);
        if (self.scratch_q8) |*b| b.deinit(self.dev);
        self.scratch_b.deinit(self.dev);
        self.scratch_a.deinit(self.dev);
        self.xn.deinit(self.dev);
        self.x.deinit(self.dev);
        self.gpa.destroy(self);
    }

    pub fn uploadX(self: *RocmWorkspace, x_host: []const f32) !void {
        try self.dev.upload(self.x, std.mem.sliceAsBytes(x_host));
    }

    pub fn downloadX(self: *RocmWorkspace, x_host: []f32) !void {
        try self.dev.download(self.x, std.mem.sliceAsBytes(x_host));
    }

    fn dispatchMatmul(self: *RocmWorkspace, mat: *const RocmWeights.RawGpuMat, x_f32: GpuBuf, x_q8: ?GpuBuf, out: GpuBuf, nt: usize, accumulate: bool) !void {
        if (x_q8) |q| {
            try self.dev.matvecQ8(mat.typ, mat.buf, x_f32, q, out, @intCast(mat.rows), @intCast(mat.cols), @intCast(nt), @intCast(mat.rows), accumulate, 1.0);
        } else {
            try self.dev.matvec(mat.typ, mat.buf, x_f32, out, @intCast(mat.rows), @intCast(mat.cols), @intCast(nt), @intCast(mat.rows), accumulate, 1.0);
        }
    }

    pub fn recordLayer(
        self: *RocmWorkspace,
        cfg: *const Config,
        il: usize,
        nt: usize,
        pos0: usize,
        use_pos_buf: bool,
        use_split_kv: bool,
    ) !void {
        return self.recordLayerSplits(cfg, il, nt, pos0, use_pos_buf, use_split_kv, 8);
    }

    pub fn recordLayerSplits(
        self: *RocmWorkspace,
        cfg: *const Config,
        il: usize,
        nt: usize,
        pos0: usize,
        use_pos_buf: bool,
        use_split_kv: bool,
        n_splits: u32,
    ) !void {
        const lw = &(self.weights.layers[il] orelse return error.InvalidConfig);
        const dev = self.dev;
        const nt32: u32 = @intCast(nt);
        const dim32: u32 = @intCast(cfg.dim);
        const hd32: u32 = @intCast(lw.head_dim);
        const nh32: u32 = @intCast(cfg.n_heads);
        const nkv32: u32 = @intCast(lw.n_kv_heads);
        const nrot32: u32 = @intCast(lw.n_rot);

        // 1. Pre-attention RMSNorm (+ fused Q8_1)
        if (self.xn_q8) |q8| {
            try dev.rmsnormQ8(self.x, lw.attn_norm, self.xn, q8, 0, dim32, nt32, cfg.eps);
        } else {
            try dev.rmsnormF32(self.x, lw.attn_norm, self.xn, 0, dim32, nt32, cfg.eps);
        }

        // 2. Q / K / V projections (+ optional Qwen2 biases)
        try self.dispatchMatmul(&lw.wq, self.xn, self.xn_q8, self.q, nt, false);
        if (lw.bq) |bq| try dev.addBiasRows(self.q, bq, @intCast(lw.q_dim), nt32);
        if (lw.has_kv) {
            try self.dispatchMatmul(&lw.wk.?, self.xn, self.xn_q8, self.k, nt, false);
            if (lw.bk) |bk| try dev.addBiasRows(self.k, bk, @intCast(lw.kv_dim), nt32);
            try self.dispatchMatmul(&lw.wv.?, self.xn, self.xn_q8, self.v, nt, false);
            if (lw.bv) |bv| try dev.addBiasRows(self.v, bv, @intCast(lw.kv_dim), nt32);
        }

        // 3+4. Fused Q/K/V norm + full-head RoPE + FP16 KV store (5 kernels -> 1 when supported) + Attention
        const is_swa = lw.swa and cfg.swa_window > 0;
        const freq_buf = if (is_swa and self.weights.inv_freq_swa != null) self.weights.inv_freq_swa.? else self.weights.inv_freq;
        const slot_off = self.slot_byte_offsets[lw.kv_slot];
        const slot_max = self.slot_max_pos[lw.kv_slot];
        const win32: u32 = if (is_swa) @intCast(cfg.swa_window) else 0;
        const can_fuse_qkv = (lw.head_dim <= 256 and lw.head_dim % 64 == 0 and lw.n_rot == lw.head_dim);

        if (self.kv_q8 and can_fuse_qkv) {
            if (use_pos_buf) {
                try dev.qkvNormRopeKvStoreQ8Pos(self.q, self.k, self.v, lw.q_norm, lw.k_norm, freq_buf, self.k_cache, self.v_cache, slot_off, self.d_pos.?, nh32, nkv32, hd32, slot_max, nt32, cfg.eps, cfg.rope_neox, is_swa, lw.has_kv, lw.v_norm);
            } else {
                try dev.qkvNormRopeKvStoreQ8(self.q, self.k, self.v, lw.q_norm, lw.k_norm, freq_buf, self.k_cache, self.v_cache, slot_off, nh32, nkv32, hd32, slot_max, @intCast(pos0), nt32, cfg.eps, cfg.rope_neox, is_swa, lw.has_kv, lw.v_norm);
            }
        } else if (can_fuse_qkv) {
            if (use_pos_buf) {
                try dev.qkvNormRopeKvStorePos(self.q, self.k, self.v, lw.q_norm, lw.k_norm, freq_buf, self.k_cache, self.v_cache, slot_off, self.d_pos.?, nh32, nkv32, hd32, slot_max, nt32, cfg.eps, cfg.rope_neox, is_swa, lw.has_kv, lw.v_norm);
            } else {
                try dev.qkvNormRopeKvStore(self.q, self.k, self.v, lw.q_norm, lw.k_norm, freq_buf, self.k_cache, self.v_cache, slot_off, nh32, nkv32, hd32, slot_max, @intCast(pos0), nt32, cfg.eps, cfg.rope_neox, is_swa, lw.has_kv, lw.v_norm);
            }
        } else {
            if (lw.q_norm) |qn| try dev.rmsnormHeads(self.q, qn, hd32, nh32, nt32, cfg.eps);
            if (lw.has_kv) {
                if (lw.k_norm) |kn| try dev.rmsnormHeads(self.k, kn, hd32, nkv32, nt32, cfg.eps);
                if (lw.v_norm) try dev.rmsnormHeads(self.v, null, hd32, nkv32, nt32, cfg.eps);
            }
            if (use_pos_buf) {
                const pb = self.d_pos.?;
                try dev.ropeInplacePos(self.q, freq_buf, pb, hd32, nh32, nrot32, nt32, cfg.rope_neox);
                if (lw.has_kv) {
                    try dev.ropeInplacePos(self.k, freq_buf, pb, hd32, nkv32, nrot32, nt32, cfg.rope_neox);
                    try dev.kvStoreF16Pos(self.k, self.v, self.k_cache, self.v_cache, slot_off, pb, nkv32, hd32, slot_max, nt32, is_swa);
                }
            } else {
                try dev.ropeInplace(self.q, freq_buf, hd32, nh32, nrot32, @intCast(pos0), nt32, cfg.rope_neox);
                if (lw.has_kv) {
                    try dev.ropeInplace(self.k, freq_buf, hd32, nkv32, nrot32, @intCast(pos0), nt32, cfg.rope_neox);
                    try dev.kvStoreF16(self.k, self.v, self.k_cache, self.v_cache, slot_off, nkv32, hd32, slot_max, @intCast(pos0), nt32, is_swa);
                }
            }
        }

        if (self.kv_q8 and can_fuse_qkv) {
            if (use_pos_buf) {
                try dev.attnCausalQ8Pos(self.q, self.k_cache, self.v_cache, slot_off, self.att, self.d_pos.?, nh32, nkv32, hd32, slot_max, nt32, win32, is_swa, lw.attn_scale, use_split_kv, n_splits);
            } else {
                try dev.attnCausalQ8(self.q, self.k_cache, self.v_cache, slot_off, self.att, nh32, nkv32, hd32, slot_max, @intCast(pos0), nt32, win32, is_swa, lw.attn_scale);
            }
        } else if (use_pos_buf) {
            try dev.attnCausalF16Pos(self.q, self.k_cache, self.v_cache, slot_off, self.att, self.d_pos.?, nh32, nkv32, hd32, slot_max, nt32, win32, is_swa, lw.attn_scale, use_split_kv, n_splits);
        } else {
            try dev.attnCausalF16(self.q, self.k_cache, self.v_cache, slot_off, self.att, nh32, nkv32, hd32, slot_max, @intCast(pos0), nt32, win32, is_swa, lw.attn_scale);
        }

        // 5+6. Output projection + fused sandwich post-norm + pre-FFN RMSNorm (+ Q8_1)
        if (self.att_q8) |aq8| try dev.quantizeQ8_1(self.att, aq8, @intCast(lw.q_dim), nt32);
        if (lw.post_mix_norm) |pmn| {
            try self.dispatchMatmul(&lw.wo, self.att, self.att_q8, self.tmp, nt, false);
            if (self.xn_q8) |q8| {
                try dev.postNormAddRmsnormQ8(self.x, self.tmp, pmn, lw.ffn_norm, self.xn, q8, dim32, nt32, cfg.eps);
            } else {
                try dev.postNormAdd(self.x, self.tmp, pmn, dim32, nt32, cfg.eps);
                try dev.rmsnormF32(self.x, lw.ffn_norm, self.xn, 0, dim32, nt32, cfg.eps);
            }
        } else {
            try self.dispatchMatmul(&lw.wo, self.att, self.att_q8, self.x, nt, true);
            if (self.xn_q8) |q8| {
                try dev.rmsnormQ8(self.x, lw.ffn_norm, self.xn, q8, 0, dim32, nt32, cfg.eps);
            } else {
                try dev.rmsnormF32(self.x, lw.ffn_norm, self.xn, 0, dim32, nt32, cfg.eps);
            }
        }

        // 7. FFN Gate + Up + fused SwiGLU/GeGLU (+ Q8_1) + Down + optional sandwich norm
        const l_ffn: u32 = @intCast(lw.w_gate.rows);
        const can_fuse_gu = (nt == 1 and lw.w_gate.typ == lw.w_up.typ and self.xn_q8 != null and self.hb_q8 != null and device_mod.supportsFusedGateUp(lw.w_gate.typ, lw.w_gate.cols, lw.w_gate.rows));
        if (can_fuse_gu) {
            try dev.mmvqGateUpActQ8(lw.w_gate.typ, lw.w_gate.buf, lw.w_up.buf, self.xn_q8.?, self.hb, self.hb_q8.?, l_ffn, @intCast(lw.w_gate.cols), cfg.gelu);
        } else {
            try self.dispatchMatmul(&lw.w_gate, self.xn, self.xn_q8, self.hb, nt, false);
            try self.dispatchMatmul(&lw.w_up, self.xn, self.xn_q8, self.hb2, nt, false);
            if (self.hb_q8) |hq8| {
                try dev.siluGeluMulQ8(self.hb, self.hb2, self.hb, hq8, l_ffn, nt32, cfg.gelu);
            } else {
                var pg = self.hb.ptr;
                var pu = self.hb2.ptr;
                var pn: u32 = nt32 * l_ffn;
                var pig: u32 = @intFromBool(cfg.gelu);
                var params = [_]?*anyopaque{ @ptrCast(&pg), @ptrCast(&pu), @ptrCast(&pn), @ptrCast(&pig) };
                if (dev.api.moduleLaunchKernel(dev.kernels.silu_gelu_mul, (pn + 63) / 64, 1, 1, 64, 1, 1, 0, dev.stream, &params, null) != 0)
                    return error.HipLaunchFailed;
            }
        }
        if (lw.post_ffn_norm) |pfn| {
            try self.dispatchMatmul(&lw.w_down, self.hb, self.hb_q8, self.tmp, nt, false);
            try dev.postNormAdd(self.x, self.tmp, pfn, dim32, nt32, cfg.eps);
        } else {
            try self.dispatchMatmul(&lw.w_down, self.hb, self.hb_q8, self.x, nt, true);
        }
    }

    pub fn enqueueLmHead(self: *RocmWorkspace, cfg: *const Config, start_tok: usize, n_logits: usize) !void {
        const dev = self.dev;
        const on = self.weights.out_norm.?;
        const om = &(self.weights.output.?);
        const lbuf = self.logits.?;
        const start_off: u32 = @intCast(start_tok * cfg.dim);
        const nl32: u32 = @intCast(n_logits);
        if (self.xn_q8) |q8| {
            try dev.rmsnormQ8(self.x, on, self.xn, q8, start_off, @intCast(cfg.dim), nl32, cfg.eps);
            try self.dispatchMatmul(om, self.xn, q8, lbuf, n_logits, false);
        } else {
            try dev.rmsnormF32(self.x, on, self.xn, start_off, @intCast(cfg.dim), nl32, cfg.eps);
            try self.dispatchMatmul(om, self.xn, null, lbuf, n_logits, false);
        }
        if (cfg.final_logit_softcapping > 0) {
            try dev.softcapInplace(lbuf, @intCast(n_logits * cfg.vocab), cfg.final_logit_softcapping);
        }
    }

    pub fn enqueueLmHeadPruned(self: *RocmWorkspace, cfg: *const Config, start_tok: usize, scatter_logits: bool) !void {
        const dev = self.dev;
        const on = self.weights.out_norm.?;
        const om = &(self.weights.output.?);
        const q8 = self.xn_q8.?;
        const lbuf = self.logits.?;
        const cc = self.weights.output_coarse_codes.?;
        const cs = self.weights.output_coarse_scales.?;
        const cands = self.d_lm_cands.?;
        const vals = self.d_lm_vals.?;
        const start_off: u32 = @intCast(start_tok * cfg.dim);
        try dev.rmsnormQ8(self.x, on, self.xn, q8, start_off, @intCast(cfg.dim), 1, cfg.eps);
        if (scatter_logits) try dev.fillNegInf(lbuf, @intCast(cfg.vocab));
        try dev.lmHeadCoarseTop2(cc, cs, q8, cands, @intCast(om.rows), @intCast(om.cols));
        try dev.lmHeadFineCands(om.typ, om.buf, q8, cands, vals, lbuf, 4096, @intCast(om.cols), cfg.final_logit_softcapping, scatter_logits);
    }

    pub fn downloadLogits(self: *RocmWorkspace, dst: []f32) !void {
        try self.dev.download(self.logits.?, std.mem.sliceAsBytes(dst));
    }

    /// Full GPU-resident single-token decode with zero-recapture HIP Graphs (+ optional 2-bit LM-head pruning).
    pub fn forwardAllGpuDecode(self: *RocmWorkspace, cfg: *const Config, x_host: []const f32, pos0: usize, logits_dst: []f32, disable_prune: bool) !void {
        const dev = self.dev;
        const use_prune = self.weights.has_coarse_lm_head and !disable_prune and self.xn_q8 != null and self.d_lm_cands != null and self.d_lm_vals != null;
        try dev.upload(self.x, std.mem.sliceAsBytes(x_host));

        const can_graph = (dev.supportsGraphs() and self.d_pos != null and
            self.xn_q8 != null and self.hb_q8 != null and self.att_q8 != null);

        if (can_graph) {
            if (self.graph_pruned != use_prune) {
                dev.graphDestroy(&self.decode_graph_short);
                dev.graphDestroy(&self.decode_graph_long);
                self.graph_pruned = use_prune;
            }
            const pos_u32 = [1]u32{@intCast(pos0)};
            try dev.upload(self.d_pos.?, std.mem.sliceAsBytes(&pos_u32));
            const use_split = (pos0 >= 128 and self.max_hd <= 256);
            const decode_splits: u32 = if (cfg.n_kv_heads <= 8) 16 else 8;
            const slot = if (use_split) &self.decode_graph_long else &self.decode_graph_short;
            if (slot.* == null) {
                if (use_split) try dev.prepareAttnSplitScratch(@intCast(cfg.n_heads), @intCast(self.max_hd), decode_splits);
                if (dev.graphBeginCapture()) |_| {
                    var cap_ok = true;
                    for (0..self.weights.layers.len) |il| {
                        self.recordLayerSplits(cfg, il, 1, pos0, true, use_split, decode_splits) catch {
                            cap_ok = false;
                            break;
                        };
                    }
                    if (cap_ok) {
                        const lm_res = if (use_prune) self.enqueueLmHeadPruned(cfg, 0, true) else self.enqueueLmHead(cfg, 0, 1);
                        lm_res catch {
                            cap_ok = false;
                        };
                    }
                    const exec_res = dev.graphEndCapture();
                    if (cap_ok) {
                        if (exec_res) |ex| {
                            slot.* = ex;
                        } else |_| {
                            for (0..self.weights.layers.len) |il| try self.recordLayer(cfg, il, 1, pos0, false, false);
                            if (use_prune) try self.enqueueLmHeadPruned(cfg, 0, true) else try self.enqueueLmHead(cfg, 0, 1);
                        }
                    } else {
                        if (exec_res) |ex| {
                            var tmp = ex;
                            dev.graphDestroy(&tmp);
                        } else |_| {}
                        for (0..self.weights.layers.len) |il| try self.recordLayer(cfg, il, 1, pos0, false, false);
                        if (use_prune) try self.enqueueLmHeadPruned(cfg, 0, true) else try self.enqueueLmHead(cfg, 0, 1);
                    }
                } else |_| {
                    for (0..self.weights.layers.len) |il| try self.recordLayer(cfg, il, 1, pos0, false, false);
                    if (use_prune) try self.enqueueLmHeadPruned(cfg, 0, true) else try self.enqueueLmHead(cfg, 0, 1);
                }
            }
            if (slot.*) |ex| try dev.graphLaunch(ex);
        } else {
            for (0..self.weights.layers.len) |il| try self.recordLayer(cfg, il, 1, pos0, false, false);
            if (use_prune) try self.enqueueLmHeadPruned(cfg, 0, true) else try self.enqueueLmHead(cfg, 0, 1);
        }
        try self.downloadLogits(logits_dst);
    }

    /// Full GPU-resident single-token greedy decode with optional 2-bit LM-head pruning + in-graph argmax (downloads 4 bytes only).
    pub fn forwardAllGpuDecodeArgmax(self: *RocmWorkspace, cfg: *const Config, x_host: []const f32, pos0: usize, disable_prune: bool) !u32 {
        const dev = self.dev;
        const am_buf = self.d_argmax.?;
        const out_tok_buf = subBuf(am_buf, 2048, 4);
        const vocab32: u32 = @intCast(cfg.vocab);
        const use_prune = self.weights.has_coarse_lm_head and !disable_prune and self.xn_q8 != null and self.d_lm_cands != null and self.d_lm_vals != null;
        try dev.upload(self.x, std.mem.sliceAsBytes(x_host));

        const can_graph = (dev.supportsGraphs() and self.d_pos != null and
            self.xn_q8 != null and self.hb_q8 != null and self.att_q8 != null);

        if (can_graph) {
            if (self.graph_argmax_pruned != use_prune) {
                dev.graphDestroy(&self.decode_graph_short_argmax);
                dev.graphDestroy(&self.decode_graph_long_argmax);
                self.graph_argmax_pruned = use_prune;
            }
            const pos_u32 = [1]u32{@intCast(pos0)};
            try dev.upload(self.d_pos.?, std.mem.sliceAsBytes(&pos_u32));
            const use_split = (pos0 >= 128 and self.max_hd <= 256);
            const decode_splits: u32 = if (cfg.n_kv_heads <= 8) 16 else 8;
            const slot = if (use_split) &self.decode_graph_long_argmax else &self.decode_graph_short_argmax;
            if (slot.* == null) {
                if (use_split) try dev.prepareAttnSplitScratch(@intCast(cfg.n_heads), @intCast(self.max_hd), decode_splits);
                if (dev.graphBeginCapture()) |_| {
                    var cap_ok = true;
                    for (0..self.weights.layers.len) |il| {
                        self.recordLayerSplits(cfg, il, 1, pos0, true, use_split, decode_splits) catch {
                            cap_ok = false;
                            break;
                        };
                    }
                    if (cap_ok) {
                        if (use_prune) {
                            self.enqueueLmHeadPruned(cfg, 0, false) catch {
                                cap_ok = false;
                            };
                            if (cap_ok) {
                                dev.argmaxF32Indirect(self.d_lm_vals.?, self.d_lm_cands.?, am_buf, out_tok_buf, 4096) catch {
                                    cap_ok = false;
                                };
                            }
                        } else {
                            self.enqueueLmHead(cfg, 0, 1) catch {
                                cap_ok = false;
                            };
                            if (cap_ok) {
                                dev.argmaxF32(self.logits.?, am_buf, out_tok_buf, vocab32) catch {
                                    cap_ok = false;
                                };
                            }
                        }
                    }
                    const exec_res = dev.graphEndCapture();
                    if (cap_ok) {
                        if (exec_res) |ex| {
                            slot.* = ex;
                        } else |_| {
                            for (0..self.weights.layers.len) |il| try self.recordLayer(cfg, il, 1, pos0, false, false);
                            if (use_prune) {
                                try self.enqueueLmHeadPruned(cfg, 0, false);
                                try dev.argmaxF32Indirect(self.d_lm_vals.?, self.d_lm_cands.?, am_buf, out_tok_buf, 4096);
                            } else {
                                try self.enqueueLmHead(cfg, 0, 1);
                                try dev.argmaxF32(self.logits.?, am_buf, out_tok_buf, vocab32);
                            }
                        }
                    } else {
                        if (exec_res) |ex| {
                            var tmp = ex;
                            dev.graphDestroy(&tmp);
                        } else |_| {}
                        for (0..self.weights.layers.len) |il| try self.recordLayer(cfg, il, 1, pos0, false, false);
                        if (use_prune) {
                            try self.enqueueLmHeadPruned(cfg, 0, false);
                            try dev.argmaxF32Indirect(self.d_lm_vals.?, self.d_lm_cands.?, am_buf, out_tok_buf, 4096);
                        } else {
                            try self.enqueueLmHead(cfg, 0, 1);
                            try dev.argmaxF32(self.logits.?, am_buf, out_tok_buf, vocab32);
                        }
                    }
                } else |_| {
                    for (0..self.weights.layers.len) |il| try self.recordLayer(cfg, il, 1, pos0, false, false);
                    if (use_prune) {
                        try self.enqueueLmHeadPruned(cfg, 0, false);
                        try dev.argmaxF32Indirect(self.d_lm_vals.?, self.d_lm_cands.?, am_buf, out_tok_buf, 4096);
                    } else {
                        try self.enqueueLmHead(cfg, 0, 1);
                        try dev.argmaxF32(self.logits.?, am_buf, out_tok_buf, vocab32);
                    }
                }
            }
            if (slot.*) |ex| try dev.graphLaunch(ex);
        } else {
            for (0..self.weights.layers.len) |il| try self.recordLayer(cfg, il, 1, pos0, false, false);
            if (use_prune) {
                try self.enqueueLmHeadPruned(cfg, 0, false);
                try dev.argmaxF32Indirect(self.d_lm_vals.?, self.d_lm_cands.?, am_buf, out_tok_buf, 4096);
            } else {
                try self.enqueueLmHead(cfg, 0, 1);
                try dev.argmaxF32(self.logits.?, am_buf, out_tok_buf, vocab32);
            }
        }
        var tok: [1]u32 = undefined;
        try dev.download(out_tok_buf, std.mem.sliceAsBytes(&tok));
        return tok[0];
    }

    /// Multi-token HIP Graph verify (`nt = 2..9`) for speculative decoding.
    pub fn forwardAllGpuSpec(self: *RocmWorkspace, cfg: *const Config, x_host: []const f32, nt: usize, pos0: usize, logits_dst: []f32) !void {
        const dev = self.dev;
        try dev.upload(self.x, std.mem.sliceAsBytes(x_host));
        const can_graph = (dev.supportsGraphs() and self.d_pos != null and
            self.xn_q8 != null and self.hb_q8 != null and self.att_q8 != null and
            nt >= 2 and nt <= 9);

        if (can_graph) {
            const pos_u32 = [1]u32{@intCast(pos0)};
            try dev.upload(self.d_pos.?, std.mem.sliceAsBytes(&pos_u32));
            const slot = &self.decode_graph_spec[nt - 2];
            if (slot.* == null) {
                if (dev.graphBeginCapture()) |_| {
                    var cap_ok = true;
                    for (0..self.weights.layers.len) |il| {
                        self.recordLayerSplits(cfg, il, nt, pos0, true, false, 1) catch {
                            cap_ok = false;
                            break;
                        };
                    }
                    if (cap_ok) {
                        self.enqueueLmHead(cfg, 0, nt) catch {
                            cap_ok = false;
                        };
                    }
                    const exec_res = dev.graphEndCapture();
                    if (cap_ok) {
                        if (exec_res) |ex| {
                            slot.* = ex;
                        } else |_| {
                            for (0..self.weights.layers.len) |il| try self.recordLayerSplits(cfg, il, nt, pos0, false, false, 1);
                            try self.enqueueLmHead(cfg, 0, nt);
                        }
                    } else {
                        if (exec_res) |ex| {
                            var tmp = ex;
                            dev.graphDestroy(&tmp);
                        } else |_| {}
                        for (0..self.weights.layers.len) |il| try self.recordLayerSplits(cfg, il, nt, pos0, false, false, 1);
                        try self.enqueueLmHead(cfg, 0, nt);
                    }
                } else |_| {
                    for (0..self.weights.layers.len) |il| try self.recordLayerSplits(cfg, il, nt, pos0, false, false, 1);
                    try self.enqueueLmHead(cfg, 0, nt);
                }
            }
            if (slot.*) |ex| try dev.graphLaunch(ex);
        } else {
            for (0..self.weights.layers.len) |il| try self.recordLayerSplits(cfg, il, nt, pos0, false, false, 1);
            try self.enqueueLmHead(cfg, 0, nt);
        }
        try self.downloadLogits(logits_dst);
    }
};

// ---------------------------------------------------------------------------
// Live RX 6800 XT / ROCm hardware differential tests

test "ROCm gfx1030 kernels match CPU reference (when AMD HIP GPU present)" {
    if (!enabled) return;
    const quant = @import("../cpu/quant.zig");
    const gpa = std.testing.allocator;
    const dev = Device.init(gpa, null) catch return;
    defer dev.deinit();

    var prng = std.Random.DefaultPrng.init(2026);
    const r = prng.random();

    // 1. All 15 GGUF tensor formats at ntok = 1, 4 (mmvq) and ntok = 16 (tiled mmq)
    const rows: u32 = 40;
    const cols: u32 = 256;
    const max_ntok: u32 = 16;
    var hx: [max_ntok * cols]f32 = undefined;
    for (&hx) |*v| v.* = r.floatNorm(f32);
    var dx = try dev.allocUpload(std.mem.sliceAsBytes(&hx));
    defer dx.deinit(dev);
    var dout = try dev.allocBuffer(max_ntok * rows * 4);
    defer dout.deinit(dev);

    inline for ([_]GgmlType{
        .f32, .f16, .bf16, .q8_0, .q4_0, .q4_1, .q5_0, .q5_1, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k,
    }) |typ| {
        const l = typ.layout().?;
        const rb = cols / l.block * l.bytes;
        const w_bytes = try gpa.alloc(u8, rows * rb);
        defer gpa.free(w_bytes);
        r.bytes(w_bytes);
        const putF16 = struct {
            fn f(dst: []u8, v: f32) void {
                std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
        }.f;
        for (0..rows * (cols / l.block)) |b| {
            const blk = w_bytes[b * l.bytes ..][0..l.bytes];
            switch (typ) {
                .q4_0, .q5_0, .q8_0 => putF16(blk[0..2], 0.01 + r.float(f32) * 0.05),
                .q4_1, .q5_1, .q4_k, .q5_k => {
                    putF16(blk[0..2], 0.01 + r.float(f32) * 0.05);
                    putF16(blk[2..4], 0.01 + r.float(f32) * 0.05);
                },
                .q2_k => {
                    putF16(blk[80..82], 0.01 + r.float(f32) * 0.05);
                    putF16(blk[82..84], 0.01 + r.float(f32) * 0.05);
                },
                .q3_k => putF16(blk[108..110], 0.01 + r.float(f32) * 0.05),
                .q6_k => putF16(blk[208..210], 0.01 + r.float(f32) * 0.05),
                .f16 => putF16(blk[0..2], r.floatNorm(f32)),
                .f32 => std.mem.writeInt(u32, blk[0..4], @bitCast(r.floatNorm(f32)), .little),
                .bf16 => std.mem.writeInt(u16, blk[0..2], @truncate(@as(u32, @bitCast(r.floatNorm(f32))) >> 16), .little),
                else => unreachable,
            }
        }
        var dw = try dev.allocUpload(w_bytes);
        defer dw.deinit(dev);

        inline for ([_]u32{ 1, 4, 16 }) |ntok| {
            try dev.matvec(typ, dw, dx, dout, rows, cols, ntok, rows, false, 0.75);
            var hout: [ntok * rows]f32 = undefined;
            try dev.download(dout, std.mem.sliceAsBytes(&hout));
            var wf: [cols]f32 = undefined;
            for (0..rows) |ri| {
                quant.dequantRow(typ, w_bytes[ri * rb ..].ptr, &wf);
                for (0..ntok) |t| {
                    var ref: f64 = 0;
                    var mag: f64 = 0;
                    for (0..cols) |c| {
                        const p = @as(f64, wf[c]) * hx[t * cols + c];
                        ref += p;
                        mag += @abs(p);
                    }
                    const want = ref * 0.75;
                    const got = hout[t * rows + ri];
                    const tol = (if (typ == .f32 or typ == .bf16) @as(f64, 1e-3) else if (typ == .f16) @as(f64, 2.5e-3) else @as(f64, 1.5e-2)) * mag + 1e-3;
                    if (@abs(@as(f64, got) - want) > tol) {
                        std.debug.print("ROCm matvec {s} nt={d} t={d} r={d}: got={d} want={d}\n", .{ @tagName(typ), ntok, t, ri, got, want });
                        return error.GpuKernelMismatch;
                    }
                }
            }
        }
    }

    // 2. Generalized Flash-Prefill (hd=64, 128, 256) + SWA ring-buffer wraparound
    inline for (.{
        .{ .hd = @as(u32, 64), .nh = @as(u32, 8), .nkv = @as(u32, 4), .is_swa = false },
        .{ .hd = @as(u32, 128), .nh = @as(u32, 8), .nkv = @as(u32, 2), .is_swa = false },
        .{ .hd = @as(u32, 256), .nh = @as(u32, 16), .nkv = @as(u32, 2), .is_swa = true },
    }) |cfg_p| {
        const nseq: u32 = 12;
        const slot_max: u32 = if (cfg_p.is_swa) 8 else 32;
        const swa_win: u32 = if (cfg_p.is_swa) 6 else 0;
        const hq = try gpa.alloc(f32, nseq * cfg_p.nh * cfg_p.hd);
        defer gpa.free(hq);
        const hk = try gpa.alloc(f32, nseq * cfg_p.nkv * cfg_p.hd);
        defer gpa.free(hk);
        const hv = try gpa.alloc(f32, nseq * cfg_p.nkv * cfg_p.hd);
        defer gpa.free(hv);
        for (hq) |*v| v.* = r.floatNorm(f32) * 0.25;
        for (hk) |*v| v.* = r.floatNorm(f32) * 0.25;
        for (hv) |*v| v.* = r.floatNorm(f32) * 0.25;
        var dq = try dev.allocUpload(std.mem.sliceAsBytes(hq));
        defer dq.deinit(dev);
        var dk = try dev.allocUpload(std.mem.sliceAsBytes(hk));
        defer dk.deinit(dev);
        var dv = try dev.allocUpload(std.mem.sliceAsBytes(hv));
        defer dv.deinit(dev);
        const kv_bytes: usize = @as(usize, cfg_p.nkv) * slot_max * cfg_p.hd * 2;
        var dkc = try dev.allocBuffer(kv_bytes);
        defer dkc.deinit(dev);
        var dvc = try dev.allocBuffer(kv_bytes);
        defer dvc.deinit(dev);
        var datt = try dev.allocBuffer(hq.len * 4);
        defer datt.deinit(dev);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg_p.hd)));
        if (cfg_p.is_swa) {
            // Write tokens sequentially and verify wrapped ring-buffer read at final token
            for (0..nseq) |ti| {
                var dk_t = try dev.allocUpload(std.mem.sliceAsBytes(hk[ti * cfg_p.nkv * cfg_p.hd ..][0 .. cfg_p.nkv * cfg_p.hd]));
                defer dk_t.deinit(dev);
                var dv_t = try dev.allocUpload(std.mem.sliceAsBytes(hv[ti * cfg_p.nkv * cfg_p.hd ..][0 .. cfg_p.nkv * cfg_p.hd]));
                defer dv_t.deinit(dev);
                try dev.kvStoreF16(dk_t, dv_t, dkc, dvc, 0, cfg_p.nkv, cfg_p.hd, slot_max, @intCast(ti), 1, true);
            }
            var dq_last = try dev.allocUpload(std.mem.sliceAsBytes(hq[(nseq - 1) * cfg_p.nh * cfg_p.hd ..][0 .. cfg_p.nh * cfg_p.hd]));
            defer dq_last.deinit(dev);
            var do_last = try dev.allocBuffer(cfg_p.nh * cfg_p.hd * 4);
            defer do_last.deinit(dev);
            try dev.attnCausalF16(dq_last, dkc, dvc, 0, do_last, cfg_p.nh, cfg_p.nkv, cfg_p.hd, slot_max, nseq - 1, 1, swa_win, true, scale);
            const got_last = try gpa.alloc(f32, cfg_p.nh * cfg_p.hd);
            defer gpa.free(got_last);
            try dev.download(do_last, std.mem.sliceAsBytes(got_last));
            const lo = nseq - swa_win;
            const gr = cfg_p.nh / cfg_p.nkv;
            for (0..cfg_p.nh) |h| {
                const kh = h / gr;
                var sc: [12]f64 = undefined;
                var mx: f64 = -std.math.inf(f64);
                for (lo..nseq) |p| {
                    var dot: f64 = 0;
                    for (0..cfg_p.hd) |d| dot += @as(f64, hq[((nseq - 1) * cfg_p.nh + h) * cfg_p.hd + d]) * @as(f32, @floatCast(@as(f16, @floatCast(hk[(p * cfg_p.nkv + kh) * cfg_p.hd + d]))));
                    sc[p] = dot * scale;
                    mx = @max(mx, sc[p]);
                }
                var sm: f64 = 0;
                for (lo..nseq) |p| {
                    sc[p] = @exp(sc[p] - mx);
                    sm += sc[p];
                }
                for (0..cfg_p.hd) |d| {
                    var want: f64 = 0;
                    for (lo..nseq) |p| want += (sc[p] / sm) * @as(f32, @floatCast(@as(f16, @floatCast(hv[(p * cfg_p.nkv + kh) * cfg_p.hd + d]))));
                    try std.testing.expectApproxEqAbs(want, got_last[h * cfg_p.hd + d], 5e-3);
                }
            }
        } else {
            try dev.kvStoreF16(dk, dv, dkc, dvc, 0, cfg_p.nkv, cfg_p.hd, slot_max, 0, nseq, false);
            try dev.attnCausalF16(dq, dkc, dvc, 0, datt, cfg_p.nh, cfg_p.nkv, cfg_p.hd, slot_max, 0, nseq, 0, false, scale);
            const gatt = try gpa.alloc(f32, hq.len);
            defer gpa.free(gatt);
            try dev.download(datt, std.mem.sliceAsBytes(gatt));
            const gr = cfg_p.nh / cfg_p.nkv;
            for ([_]usize{ 0, 5, 11 }) |t_chk| {
                for (0..cfg_p.nh) |h| {
                    const kh = h / gr;
                    var sc: [12]f64 = undefined;
                    var mx: f64 = -std.math.inf(f64);
                    for (0..t_chk + 1) |p| {
                        var dot: f64 = 0;
                        for (0..cfg_p.hd) |d| dot += @as(f64, hq[(t_chk * cfg_p.nh + h) * cfg_p.hd + d]) * @as(f32, @floatCast(@as(f16, @floatCast(hk[(p * cfg_p.nkv + kh) * cfg_p.hd + d]))));
                        sc[p] = dot * scale;
                        mx = @max(mx, sc[p]);
                    }
                    var sm: f64 = 0;
                    for (0..t_chk + 1) |p| {
                        sc[p] = @exp(sc[p] - mx);
                        sm += sc[p];
                    }
                    for (0..cfg_p.hd) |d| {
                        var want: f64 = 0;
                        for (0..t_chk + 1) |p| want += (sc[p] / sm) * @as(f32, @floatCast(@as(f16, @floatCast(hv[(p * cfg_p.nkv + kh) * cfg_p.hd + d]))));
                        try std.testing.expectApproxEqAbs(want, gatt[(t_chk * cfg_p.nh + h) * cfg_p.hd + d], 5e-3);
                    }
                }
            }
        }
    }

    // 3. Gemma 3/4 ops: post_norm_add, softcap, GeGLU, and HIP Graph multi-pos replay
    {
        const dim_g: u32 = 256;
        var h_x: [dim_g]f32 = undefined;
        var h_t: [dim_g]f32 = undefined;
        var h_w: [dim_g]f32 = undefined;
        for (0..dim_g) |i| {
            h_x[i] = r.floatNorm(f32);
            h_t[i] = r.floatNorm(f32);
            h_w[i] = 0.5 + r.float(f32);
        }
        var dx_g = try dev.allocUpload(std.mem.sliceAsBytes(&h_x));
        defer dx_g.deinit(dev);
        var dt_g = try dev.allocUpload(std.mem.sliceAsBytes(&h_t));
        defer dt_g.deinit(dev);
        var dw_g = try dev.allocUpload(std.mem.sliceAsBytes(&h_w));
        defer dw_g.deinit(dev);
        try dev.postNormAdd(dx_g, dt_g, dw_g, dim_g, 1, 1e-5);
        var h_out: [dim_g]f32 = undefined;
        try dev.download(dx_g, std.mem.sliceAsBytes(&h_out));
        var ss: f64 = 0;
        for (h_t) |v| ss += @as(f64, v) * v;
        const inv: f32 = @floatCast(1.0 / @sqrt(ss / @as(f64, dim_g) + 1e-5));
        for (0..dim_g) |i| try std.testing.expectApproxEqAbs(h_x[i] + h_t[i] * inv * h_w[i], h_out[i], 1e-4);

        try dev.softcapInplace(dx_g, dim_g, 30.0);
        var h_sc: [dim_g]f32 = undefined;
        try dev.download(dx_g, std.mem.sliceAsBytes(&h_sc));
        for (0..dim_g) |i| try std.testing.expectApproxEqAbs(@as(f32, @floatCast(30.0 * std.math.tanh(@as(f64, h_out[i]) / 30.0))), h_sc[i], 1e-4);

        var dq8 = try dev.allocBuffer((dim_g / 32) * 40);
        defer dq8.deinit(dev);
        try dev.siluGeluMulQ8(dt_g, dw_g, dx_g, dq8, dim_g, 1, true);
        var h_ge: [dim_g]f32 = undefined;
        try dev.download(dx_g, std.mem.sliceAsBytes(&h_ge));
        for (0..dim_g) |i| {
            const g = h_t[i];
            const k0: f32 = 1.5957691216057307;
            const k1: f32 = 0.044715;
            const want = (if (g <= -10.0) @as(f32, 0.0) else if (g >= 10.0) g else g / (1.0 + @exp(-k0 * g * (1.0 + k1 * g * g)))) * h_w[i];
            try std.testing.expectApproxEqAbs(want, h_ge[i], 1e-4);
        }

        if (dev.supportsGraphs()) {
            const nh: u32 = 4;
            const nkv: u32 = 2;
            const hd: u32 = 64;
            const slot_max: u32 = 16;
            const kv_b: usize = @as(usize, nkv) * slot_max * hd * 2;
            const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
            var inv_f: [hd / 2]f32 = undefined;
            for (&inv_f, 0..) |*f, i| f.* = @floatCast(std.math.pow(f64, 10000.0, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(hd))));
            var df = try dev.allocUpload(std.mem.sliceAsBytes(&inv_f));
            defer df.deinit(dev);
            var dq = try dev.allocBuffer(nh * hd * 4);
            defer dq.deinit(dev);
            var dk = try dev.allocBuffer(nkv * hd * 4);
            defer dk.deinit(dev);
            var dv = try dev.allocBuffer(nkv * hd * 4);
            defer dv.deinit(dev);
            var dkg = try dev.allocBuffer(kv_b);
            defer dkg.deinit(dev);
            var dvg = try dev.allocBuffer(kv_b);
            defer dvg.deinit(dev);
            var dke = try dev.allocBuffer(kv_b);
            defer dke.deinit(dev);
            var dve = try dev.allocBuffer(kv_b);
            defer dve.deinit(dev);
            var dog = try dev.allocBuffer(nh * hd * 4);
            defer dog.deinit(dev);
            var doe = try dev.allocBuffer(nh * hd * 4);
            defer doe.deinit(dev);
            var dpos = try dev.allocBuffer(4);
            defer dpos.deinit(dev);

            var gexec: device_mod.hipGraphExec_t = null;
            defer dev.graphDestroy(&gexec);
            try dev.graphBeginCapture();
            try dev.ropeInplacePos(dq, df, dpos, hd, nh, hd, 1, true);
            try dev.ropeInplacePos(dk, df, dpos, hd, nkv, hd, 1, true);
            try dev.kvStoreF16Pos(dk, dv, dkg, dvg, 0, dpos, nkv, hd, slot_max, 1, false);
            try dev.attnCausalF16Pos(dq, dkg, dvg, 0, dog, dpos, nh, nkv, hd, slot_max, 1, 0, false, scale, false, 1);
            gexec = try dev.graphEndCapture();

            for (0..4) |pi| {
                var hq1: [nh * hd]f32 = undefined;
                var hk1: [nkv * hd]f32 = undefined;
                var hv1: [nkv * hd]f32 = undefined;
                for (&hq1) |*v| v.* = r.floatNorm(f32);
                for (&hk1) |*v| v.* = r.floatNorm(f32);
                for (&hv1) |*v| v.* = r.floatNorm(f32);
                const pa = [1]u32{@intCast(pi)};
                try dev.upload(dpos, std.mem.sliceAsBytes(&pa));
                try dev.upload(dq, std.mem.sliceAsBytes(&hq1));
                try dev.upload(dk, std.mem.sliceAsBytes(&hk1));
                try dev.upload(dv, std.mem.sliceAsBytes(&hv1));
                try dev.graphLaunch(gexec);
                var og: [nh * hd]f32 = undefined;
                try dev.download(dog, std.mem.sliceAsBytes(&og));

                try dev.upload(dq, std.mem.sliceAsBytes(&hq1));
                try dev.upload(dk, std.mem.sliceAsBytes(&hk1));
                try dev.upload(dv, std.mem.sliceAsBytes(&hv1));
                try dev.ropeInplace(dq, df, hd, nh, hd, @intCast(pi), 1, true);
                try dev.ropeInplace(dk, df, hd, nkv, hd, @intCast(pi), 1, true);
                try dev.kvStoreF16(dk, dv, dke, dve, 0, nkv, hd, slot_max, @intCast(pi), 1, false);
                try dev.attnCausalF16(dq, dke, dve, 0, doe, nh, nkv, hd, slot_max, @intCast(pi), 1, 0, false, scale);
                var oe: [nh * hd]f32 = undefined;
                try dev.download(doe, std.mem.sliceAsBytes(&oe));
                for (og, oe) |gv, ev| try std.testing.expectApproxEqAbs(ev, gv, 1e-4);
            }
        }
    }

    // 4. Full-wave GQA attn_prefill (ntok = 33, non-multiple of 16) across g = 1, 2, 4 + SWA wraparound
    {
        const ntok_p: u32 = 33;
        const hd_p: u32 = 128;
        const swa_p: u32 = 8;
        const slot_max_p: u32 = 24;
        const scale_p: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd_p)));
        const gqa_cases = [_]struct { nh: u32, nkv: u32, is_swa: bool }{
            .{ .nh = 4, .nkv = 4, .is_swa = false }, // g = 1
            .{ .nh = 8, .nkv = 4, .is_swa = false }, // g = 2 (Gemma 3 shape)
            .{ .nh = 8, .nkv = 2, .is_swa = false }, // g = 4
            .{ .nh = 8, .nkv = 4, .is_swa = true }, // g = 2 + SWA ring wrap
        };
        for (gqa_cases) |tc| {
            const q_len = @as(usize, ntok_p) * tc.nh * hd_p;
            const kv_len = @as(usize, ntok_p) * tc.nkv * hd_p;
            const hq = try gpa.alloc(f32, q_len);
            defer gpa.free(hq);
            const hk = try gpa.alloc(f32, kv_len);
            defer gpa.free(hk);
            const hv = try gpa.alloc(f32, kv_len);
            defer gpa.free(hv);
            for (hq) |*v| v.* = r.floatNorm(f32) * 0.25;
            for (hk) |*v| v.* = r.floatNorm(f32) * 0.25;
            for (hv) |*v| v.* = r.floatNorm(f32) * 0.25;
            var dq = try dev.allocUpload(std.mem.sliceAsBytes(hq));
            defer dq.deinit(dev);
            var dk = try dev.allocUpload(std.mem.sliceAsBytes(hk));
            defer dk.deinit(dev);
            var dv = try dev.allocUpload(std.mem.sliceAsBytes(hv));
            defer dv.deinit(dev);
            const sm = if (tc.is_swa) slot_max_p else ntok_p;
            const kv_b: usize = @as(usize, tc.nkv) * sm * hd_p * 2;
            var dkc = try dev.allocBuffer(kv_b);
            defer dkc.deinit(dev);
            var dvc = try dev.allocBuffer(kv_b);
            defer dvc.deinit(dev);
            var datt = try dev.allocBuffer(q_len * 4);
            defer datt.deinit(dev);
            const sw_arg: u32 = if (tc.is_swa) swa_p else 0;
            // For SWA wrap with slot_max=24 and ntok=33, write chunks in order so final tile wraps correctly
            if (tc.is_swa) {
                const p_first: u32 = 17;
                // Write in two chunks (0..17, 17..33) with slot_max=24 >= swa(8)+sub_nt(16)
                // so no token inside any query's SWA window is overwritten while wrapping past 24.
                try dev.kvStoreF16(dk, dv, dkc, dvc, 0, tc.nkv, hd_p, sm, 0, p_first, true);
                const sub_nt: u32 = ntok_p - p_first;
                const kv_off = @as(usize, p_first) * tc.nkv * hd_p;
                var dk_sub = try dev.allocUpload(std.mem.sliceAsBytes(hk[kv_off .. kv_off + @as(usize, sub_nt) * tc.nkv * hd_p]));
                defer dk_sub.deinit(dev);
                var dv_sub = try dev.allocUpload(std.mem.sliceAsBytes(hv[kv_off .. kv_off + @as(usize, sub_nt) * tc.nkv * hd_p]));
                defer dv_sub.deinit(dev);
                try dev.kvStoreF16(dk_sub, dv_sub, dkc, dvc, 0, tc.nkv, hd_p, sm, p_first, sub_nt, true);
                const q_off = @as(usize, p_first) * tc.nh * hd_p;
                var dq_sub = try dev.allocUpload(std.mem.sliceAsBytes(hq[q_off .. q_off + @as(usize, sub_nt) * tc.nh * hd_p]));
                defer dq_sub.deinit(dev);
                var do_sub = try dev.allocBuffer(@as(usize, sub_nt) * tc.nh * hd_p * 4);
                defer do_sub.deinit(dev);
                try dev.attnCausalF16(dq_sub, dkc, dvc, 0, do_sub, tc.nh, tc.nkv, hd_p, sm, p_first, sub_nt, sw_arg, true, scale_p);
                const got = try gpa.alloc(f32, @as(usize, sub_nt) * tc.nh * hd_p);
                defer gpa.free(got);
                try dev.download(do_sub, std.mem.sliceAsBytes(got));
                const gr = tc.nh / tc.nkv;
                for ([_]usize{ 0, 7, 15 }) |ti| {
                    const p_cur: usize = p_first + ti;
                    const lo: usize = if (p_cur + 1 > swa_p) p_cur + 1 - swa_p else 0;
                    for (0..tc.nh) |h| {
                        const kh = h / gr;
                        var sc: [33]f64 = undefined;
                        var mx: f64 = -std.math.inf(f64);
                        for (lo..p_cur + 1) |p| {
                            var dot: f64 = 0;
                            for (0..hd_p) |d| dot += @as(f64, hq[(p_cur * tc.nh + h) * hd_p + d]) * @as(f32, @floatCast(@as(f16, @floatCast(hk[(p * tc.nkv + kh) * hd_p + d]))));
                            sc[p] = dot * scale_p;
                            mx = @max(mx, sc[p]);
                        }
                        var smv: f64 = 0;
                        for (lo..p_cur + 1) |p| {
                            sc[p] = @exp(sc[p] - mx);
                            smv += sc[p];
                        }
                        for (0..hd_p) |d| {
                            var want: f64 = 0;
                            for (lo..p_cur + 1) |p| want += (sc[p] / smv) * @as(f32, @floatCast(@as(f16, @floatCast(hv[(p * tc.nkv + kh) * hd_p + d]))));
                            try std.testing.expectApproxEqAbs(want, got[(ti * tc.nh + h) * hd_p + d], 5e-3);
                        }
                    }
                }
            } else {
                try dev.kvStoreF16(dk, dv, dkc, dvc, 0, tc.nkv, hd_p, sm, 0, ntok_p, false);
                try dev.attnCausalF16(dq, dkc, dvc, 0, datt, tc.nh, tc.nkv, hd_p, sm, 0, ntok_p, 0, false, scale_p);
                const got = try gpa.alloc(f32, q_len);
                defer gpa.free(got);
                try dev.download(datt, std.mem.sliceAsBytes(got));
                const gr = tc.nh / tc.nkv;
                for ([_]usize{ 0, 15, 16, 31, 32 }) |t_chk| {
                    for (0..tc.nh) |h| {
                        const kh = h / gr;
                        var sc: [33]f64 = undefined;
                        var mx: f64 = -std.math.inf(f64);
                        for (0..t_chk + 1) |p| {
                            var dot: f64 = 0;
                            for (0..hd_p) |d| dot += @as(f64, hq[(t_chk * tc.nh + h) * hd_p + d]) * @as(f32, @floatCast(@as(f16, @floatCast(hk[(p * tc.nkv + kh) * hd_p + d]))));
                            sc[p] = dot * scale_p;
                            mx = @max(mx, sc[p]);
                        }
                        var smv: f64 = 0;
                        for (0..t_chk + 1) |p| {
                            sc[p] = @exp(sc[p] - mx);
                            smv += sc[p];
                        }
                        for (0..hd_p) |d| {
                            var want: f64 = 0;
                            for (0..t_chk + 1) |p| want += (sc[p] / smv) * @as(f32, @floatCast(@as(f16, @floatCast(hv[(p * tc.nkv + kh) * hd_p + d]))));
                            try std.testing.expectApproxEqAbs(want, got[(t_chk * tc.nh + h) * hd_p + d], 5e-3);
                        }
                    }
                }
            }
        }
    }

    // 5. Two-stage GPU argmax on Gemma 3 vocab size (262208): random, all-neg, edges, and ties
    {
        const n_am: usize = 262208;
        const hl = try gpa.alloc(f32, n_am);
        defer gpa.free(hl);
        var d_sc = try dev.allocBuffer(2048 + 256);
        defer d_sc.deinit(dev);
        const d_out = RocmWorkspace.subBuf(d_sc, 2048, 4);
        var d_l = try dev.allocBuffer(n_am * 4);
        defer d_l.deinit(dev);

        const cases = [_]u32{ 0, 1, 2, 3, 4 };
        for (cases) |cid| {
            switch (cid) {
                0 => for (hl) |*v| {
                    v.* = r.floatNorm(f32) * 10.0;
                },
                1 => for (hl) |*v| {
                    v.* = -10.0 - r.float(f32) * 100.0;
                },
                2 => {
                    for (hl) |*v| v.* = -1.0;
                    hl[0] = 5.0;
                },
                3 => {
                    for (hl) |*v| v.* = -1.0;
                    hl[n_am - 1] = 5.0;
                },
                4 => {
                    for (hl) |*v| v.* = 0.0;
                    hl[12345] = 7.5;
                    hl[200000] = 7.5;
                    hl[n_am - 1] = 7.5;
                },
                else => unreachable,
            }
            var want: u32 = 0;
            var want_v: f32 = hl[0];
            for (hl[1..], 1..) |v, idx| {
                if (v > want_v) {
                    want_v = v;
                    want = @intCast(idx);
                }
            }
            try dev.upload(d_l, std.mem.sliceAsBytes(hl));
            try dev.argmaxF32(d_l, d_sc, d_out, @intCast(n_am));
            var got: [1]u32 = undefined;
            try dev.download(d_out, std.mem.sliceAsBytes(&got));
            try std.testing.expectEqual(want, got[0]);
        }
    }

    // 6. Wave 2: GQA Split-KV (n_splits=16, g=2 hd=256 & g=4 hd=128, with & without SWA)
    {
        const cases_s = [_]struct { nh: u32, nkv: u32, hd: u32, is_swa: bool }{
            .{ .nh = 8, .nkv = 4, .hd = 256, .is_swa = false },
            .{ .nh = 8, .nkv = 4, .hd = 256, .is_swa = true },
            .{ .nh = 8, .nkv = 2, .hd = 128, .is_swa = false },
        };
        const n_kv_tok: u32 = 200;
        const pos_q: u32 = 199;
        const swa_w: u32 = 128;
        const slot_m: u32 = 160;
        for (cases_s) |sc| {
            const sm = if (sc.is_swa) slot_m else n_kv_tok;
            const scale_s: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(sc.hd)));
            const hq = try gpa.alloc(f32, sc.nh * sc.hd);
            defer gpa.free(hq);
            const hk = try gpa.alloc(f32, @as(usize, n_kv_tok) * sc.nkv * sc.hd);
            defer gpa.free(hk);
            const hv = try gpa.alloc(f32, @as(usize, n_kv_tok) * sc.nkv * sc.hd);
            defer gpa.free(hv);
            for (hq) |*v| v.* = r.floatNorm(f32) * 0.25;
            for (hk) |*v| v.* = r.floatNorm(f32) * 0.25;
            for (hv) |*v| v.* = r.floatNorm(f32) * 0.25;
            var dq = try dev.allocUpload(std.mem.sliceAsBytes(hq));
            defer dq.deinit(dev);
            var dkc = try dev.allocBuffer(@as(usize, sc.nkv) * sm * sc.hd * 2);
            defer dkc.deinit(dev);
            var dvc = try dev.allocBuffer(@as(usize, sc.nkv) * sm * sc.hd * 2);
            defer dvc.deinit(dev);
            if (sc.is_swa) {
                const c1: u32 = 100;
                const c2: u32 = n_kv_tok - c1;
                var dk1 = try dev.allocUpload(std.mem.sliceAsBytes(hk[0 .. @as(usize, c1) * sc.nkv * sc.hd]));
                defer dk1.deinit(dev);
                var dv1 = try dev.allocUpload(std.mem.sliceAsBytes(hv[0 .. @as(usize, c1) * sc.nkv * sc.hd]));
                defer dv1.deinit(dev);
                try dev.kvStoreF16(dk1, dv1, dkc, dvc, 0, sc.nkv, sc.hd, sm, 0, c1, true);
                const off = @as(usize, c1) * sc.nkv * sc.hd;
                var dk2 = try dev.allocUpload(std.mem.sliceAsBytes(hk[off..]));
                defer dk2.deinit(dev);
                var dv2 = try dev.allocUpload(std.mem.sliceAsBytes(hv[off..]));
                defer dv2.deinit(dev);
                try dev.kvStoreF16(dk2, dv2, dkc, dvc, 0, sc.nkv, sc.hd, sm, c1, c2, true);
            } else {
                var dk = try dev.allocUpload(std.mem.sliceAsBytes(hk));
                defer dk.deinit(dev);
                var dv = try dev.allocUpload(std.mem.sliceAsBytes(hv));
                defer dv.deinit(dev);
                try dev.kvStoreF16(dk, dv, dkc, dvc, 0, sc.nkv, sc.hd, sm, 0, n_kv_tok, false);
            }
            var dpos = try dev.allocUpload(std.mem.sliceAsBytes(&[1]u32{pos_q}));
            defer dpos.deinit(dev);
            var dout_s = try dev.allocBuffer(sc.nh * sc.hd * 4);
            defer dout_s.deinit(dev);
            try dev.prepareAttnSplitScratch(sc.nh, sc.hd, 16);
            try dev.attnCausalF16Pos(dq, dkc, dvc, 0, dout_s, dpos, sc.nh, sc.nkv, sc.hd, sm, 1, if (sc.is_swa) swa_w else 0, sc.is_swa, scale_s, true, 16);
            const got = try gpa.alloc(f32, sc.nh * sc.hd);
            defer gpa.free(got);
            try dev.download(dout_s, std.mem.sliceAsBytes(got));

            const gr = sc.nh / sc.nkv;
            const lo: usize = if (sc.is_swa and pos_q + 1 > swa_w) pos_q + 1 - swa_w else 0;
            for (0..sc.nh) |h| {
                const kh = h / gr;
                var scv: [200]f64 = undefined;
                var mx: f64 = -std.math.inf(f64);
                for (lo..n_kv_tok) |p| {
                    var dot: f64 = 0;
                    for (0..sc.hd) |d| dot += @as(f64, hq[h * sc.hd + d]) * @as(f32, @floatCast(@as(f16, @floatCast(hk[(p * sc.nkv + kh) * sc.hd + d]))));
                    scv[p] = dot * scale_s;
                    mx = @max(mx, scv[p]);
                }
                var smv: f64 = 0;
                for (lo..n_kv_tok) |p| {
                    scv[p] = @exp(scv[p] - mx);
                    smv += scv[p];
                }
                for (0..sc.hd) |d| {
                    var want: f64 = 0;
                    for (lo..n_kv_tok) |p| want += (scv[p] / smv) * @as(f32, @floatCast(@as(f16, @floatCast(hv[(p * sc.nkv + kh) * sc.hd + d]))));
                    try std.testing.expectApproxEqAbs(want, got[h * sc.hd + d], 5e-3);
                }
            }
        }
    }

    // 7. Wave 2: Fused qkv_norm_rope_kv_store (neox true/false, q/k/v norms, SWA)
    {
        for ([_]bool{ true, false }) |neox_f| {
            const nh: u32 = 4;
            const nkv: u32 = 2;
            const hd: u32 = 128;
            const sm: u32 = 16;
            const pos_f: u32 = 19;
            const eps_f: f32 = 1e-5;
            const hq = try gpa.alloc(f32, nh * hd);
            defer gpa.free(hq);
            const hk = try gpa.alloc(f32, nkv * hd);
            defer gpa.free(hk);
            const hv = try gpa.alloc(f32, nkv * hd);
            defer gpa.free(hv);
            var hqn: [hd]f32 = undefined;
            var hkn: [hd]f32 = undefined;
            var hf: [hd / 2]f32 = undefined;
            for (hq) |*v| v.* = r.floatNorm(f32);
            for (hk) |*v| v.* = r.floatNorm(f32);
            for (hv) |*v| v.* = r.floatNorm(f32);
            for (&hqn) |*v| v.* = 0.5 + r.float(f32);
            for (&hkn) |*v| v.* = 0.5 + r.float(f32);
            for (&hf, 0..) |*v, i| v.* = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(hd)));

            var dqn = try dev.allocUpload(std.mem.sliceAsBytes(&hqn));
            defer dqn.deinit(dev);
            var dkn = try dev.allocUpload(std.mem.sliceAsBytes(&hkn));
            defer dkn.deinit(dev);
            var df = try dev.allocUpload(std.mem.sliceAsBytes(&hf));
            defer df.deinit(dev);

            // Reference: separate kernels
            var dq_r = try dev.allocUpload(std.mem.sliceAsBytes(hq));
            defer dq_r.deinit(dev);
            var dk_r = try dev.allocUpload(std.mem.sliceAsBytes(hk));
            defer dk_r.deinit(dev);
            var dv_r = try dev.allocUpload(std.mem.sliceAsBytes(hv));
            defer dv_r.deinit(dev);
            var dkc_r = try dev.allocBuffer(@as(usize, nkv) * sm * hd * 2);
            defer dkc_r.deinit(dev);
            var dvc_r = try dev.allocBuffer(@as(usize, nkv) * sm * hd * 2);
            defer dvc_r.deinit(dev);
            try dev.rmsnormHeads(dq_r, dqn, hd, nh, 1, eps_f);
            try dev.rmsnormHeads(dk_r, dkn, hd, nkv, 1, eps_f);
            try dev.rmsnormHeads(dv_r, null, hd, nkv, 1, eps_f);
            try dev.ropeInplace(dq_r, df, hd, nh, hd, pos_f, 1, neox_f);
            try dev.ropeInplace(dk_r, df, hd, nkv, hd, pos_f, 1, neox_f);
            try dev.kvStoreF16(dk_r, dv_r, dkc_r, dvc_r, 0, nkv, hd, sm, pos_f, 1, true);

            // Fused kernel
            var dq_f = try dev.allocUpload(std.mem.sliceAsBytes(hq));
            defer dq_f.deinit(dev);
            var dk_f = try dev.allocUpload(std.mem.sliceAsBytes(hk));
            defer dk_f.deinit(dev);
            var dv_f = try dev.allocUpload(std.mem.sliceAsBytes(hv));
            defer dv_f.deinit(dev);
            var dkc_f = try dev.allocBuffer(@as(usize, nkv) * sm * hd * 2);
            defer dkc_f.deinit(dev);
            var dvc_f = try dev.allocBuffer(@as(usize, nkv) * sm * hd * 2);
            defer dvc_f.deinit(dev);
            try dev.qkvNormRopeKvStore(dq_f, dk_f, dv_f, dqn, dkn, df, dkc_f, dvc_f, 0, nh, nkv, hd, sm, pos_f, 1, eps_f, neox_f, true, true, true);

            const q_ref = try gpa.alloc(f32, nh * hd);
            defer gpa.free(q_ref);
            const q_fus = try gpa.alloc(f32, nh * hd);
            defer gpa.free(q_fus);
            try dev.download(dq_r, std.mem.sliceAsBytes(q_ref));
            try dev.download(dq_f, std.mem.sliceAsBytes(q_fus));
            for (q_ref, q_fus) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);

            const kv_n: usize = @as(usize, nkv) * sm * hd;
            const pr: usize = pos_f % sm;
            const kr_h = try gpa.alloc(f16, kv_n);
            defer gpa.free(kr_h);
            const kf_h = try gpa.alloc(f16, kv_n);
            defer gpa.free(kf_h);
            const vr_h = try gpa.alloc(f16, kv_n);
            defer gpa.free(vr_h);
            const vf_h = try gpa.alloc(f16, kv_n);
            defer gpa.free(vf_h);
            try dev.download(dkc_r, std.mem.sliceAsBytes(kr_h));
            try dev.download(dkc_f, std.mem.sliceAsBytes(kf_h));
            try dev.download(dvc_r, std.mem.sliceAsBytes(vr_h));
            try dev.download(dvc_f, std.mem.sliceAsBytes(vf_h));
            for (0..nkv) |kh| {
                const base = (kh * sm + pr) * hd;
                for (0..hd) |d| {
                    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(kr_h[base + d])), @as(f32, @floatCast(kf_h[base + d])), 2e-3);
                    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(vr_h[base + d])), @as(f32, @floatCast(vf_h[base + d])), 2e-3);
                }
            }
        }
    }

    // 8. Wave 2: Fused post_norm_add_rmsnorm_q8 vs separate post_norm_add + rmsnorm_q8_1
    {
        const dim_p: u32 = 256;
        var h_x: [dim_p]f32 = undefined;
        var h_t: [dim_p]f32 = undefined;
        var h_wp: [dim_p]f32 = undefined;
        var h_wn: [dim_p]f32 = undefined;
        for (0..dim_p) |i| {
            h_x[i] = r.floatNorm(f32);
            h_t[i] = r.floatNorm(f32);
            h_wp[i] = 0.5 + r.float(f32);
            h_wn[i] = 0.5 + r.float(f32);
        }
        var dwp = try dev.allocUpload(std.mem.sliceAsBytes(&h_wp));
        defer dwp.deinit(dev);
        var dwn = try dev.allocUpload(std.mem.sliceAsBytes(&h_wn));
        defer dwn.deinit(dev);
        var dt = try dev.allocUpload(std.mem.sliceAsBytes(&h_t));
        defer dt.deinit(dev);

        var dx_r = try dev.allocUpload(std.mem.sliceAsBytes(&h_x));
        defer dx_r.deinit(dev);
        var dy_r = try dev.allocBuffer(dim_p * 4);
        defer dy_r.deinit(dev);
        var dq_r = try dev.allocBuffer((dim_p / 32) * 40);
        defer dq_r.deinit(dev);
        try dev.postNormAdd(dx_r, dt, dwp, dim_p, 1, 1e-5);
        try dev.rmsnormQ8(dx_r, dwn, dy_r, dq_r, 0, dim_p, 1, 1e-5);

        var dx_f = try dev.allocUpload(std.mem.sliceAsBytes(&h_x));
        defer dx_f.deinit(dev);
        var dy_f = try dev.allocBuffer(dim_p * 4);
        defer dy_f.deinit(dev);
        var dq_f = try dev.allocBuffer((dim_p / 32) * 40);
        defer dq_f.deinit(dev);
        try dev.postNormAddRmsnormQ8(dx_f, dt, dwp, dwn, dy_f, dq_f, dim_p, 1, 1e-5);

        var xr: [dim_p]f32 = undefined;
        var xf: [dim_p]f32 = undefined;
        var yr: [dim_p]f32 = undefined;
        var yf: [dim_p]f32 = undefined;
        try dev.download(dx_r, std.mem.sliceAsBytes(&xr));
        try dev.download(dx_f, std.mem.sliceAsBytes(&xf));
        try dev.download(dy_r, std.mem.sliceAsBytes(&yr));
        try dev.download(dy_f, std.mem.sliceAsBytes(&yf));
        for (xr, xf) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
        for (yr, yf) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
        var qr: [(dim_p / 32) * 40]u8 = undefined;
        var qf: [(dim_p / 32) * 40]u8 = undefined;
        try dev.download(dq_r, &qr);
        try dev.download(dq_f, &qf);
        try std.testing.expectEqualSlices(u8, &qr, &qf);
    }

    // 9. Wave 2: Fused mmvq_gate_up_act_q8_{q4_k,q6_k,q8_0,q4_0} (SwiGLU & GeGLU) vs separate
    {
        const rows_g: u32 = 64;
        const cols_g: u32 = 256;
        var hx_g: [cols_g]f32 = undefined;
        for (&hx_g) |*v| v.* = r.floatNorm(f32);
        var dx_g = try dev.allocUpload(std.mem.sliceAsBytes(&hx_g));
        defer dx_g.deinit(dev);
        var dqx_g = try dev.allocBuffer((cols_g / 32) * 40);
        defer dqx_g.deinit(dev);
        try dev.quantizeQ8_1(dx_g, dqx_g, cols_g, 1);

        var dg_r = try dev.allocBuffer(rows_g * 4);
        defer dg_r.deinit(dev);
        var du_r = try dev.allocBuffer(rows_g * 4);
        defer du_r.deinit(dev);
        var doq_r = try dev.allocBuffer((rows_g / 32) * 40);
        defer doq_r.deinit(dev);
        var dof_f = try dev.allocBuffer(rows_g * 4);
        defer dof_f.deinit(dev);
        var doq_f = try dev.allocBuffer((rows_g / 32) * 40);
        defer doq_f.deinit(dev);

        inline for ([_]GgmlType{ .q4_k, .q6_k, .q8_0, .q4_0 }) |typ| {
            const l = typ.layout().?;
            const rb = cols_g / l.block * l.bytes;
            const wg_b = try gpa.alloc(u8, rows_g * rb);
            defer gpa.free(wg_b);
            const wu_b = try gpa.alloc(u8, rows_g * rb);
            defer gpa.free(wu_b);
            r.bytes(wg_b);
            r.bytes(wu_b);
            const putF16 = struct {
                fn f(dst: []u8, v: f32) void {
                    std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
                }
            }.f;
            for ([_][]u8{ wg_b, wu_b }) |wb| {
                for (0..rows_g * (cols_g / l.block)) |b| {
                    const blk = wb[b * l.bytes ..][0..l.bytes];
                    switch (typ) {
                        .q4_0, .q8_0 => putF16(blk[0..2], 0.01 + r.float(f32) * 0.05),
                        .q4_k => {
                            putF16(blk[0..2], 0.01 + r.float(f32) * 0.05);
                            putF16(blk[2..4], 0.01 + r.float(f32) * 0.05);
                        },
                        .q6_k => putF16(blk[208..210], 0.01 + r.float(f32) * 0.05),
                        else => unreachable,
                    }
                }
            }
            var dwg = try dev.allocUpload(wg_b);
            defer dwg.deinit(dev);
            var dwu = try dev.allocUpload(wu_b);
            defer dwu.deinit(dev);

            inline for ([_]bool{ false, true }) |is_gelu| {
                try dev.matvecQ8(typ, dwg, dx_g, dqx_g, dg_r, rows_g, cols_g, 1, rows_g, false, 1.0);
                try dev.matvecQ8(typ, dwu, dx_g, dqx_g, du_r, rows_g, cols_g, 1, rows_g, false, 1.0);
                try dev.siluGeluMulQ8(dg_r, du_r, dg_r, doq_r, rows_g, 1, is_gelu);
                try dev.mmvqGateUpActQ8(typ, dwg, dwu, dqx_g, dof_f, doq_f, rows_g, cols_g, is_gelu);

                var fr: [rows_g]f32 = undefined;
                var ff: [rows_g]f32 = undefined;
                try dev.download(dg_r, std.mem.sliceAsBytes(&fr));
                try dev.download(dof_f, std.mem.sliceAsBytes(&ff));
                for (fr, ff) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
                var qr: [(rows_g / 32) * 40]u8 = undefined;
                var qf: [(rows_g / 32) * 40]u8 = undefined;
                try dev.download(doq_r, &qr);
                try dev.download(doq_f, &qf);
                try std.testing.expectEqualSlices(u8, &qr, &qf);
            }
        }
    }

    // 10. Wave 2: Wide 128x64 mmq128_{q4_k,q6_k,q8_0,q4_0} (rows=2048, cols=256, ntok=64) vs CPU reference
    {
        const rows_w: u32 = 2048;
        const cols_w: u32 = 256;
        const nt_w: u32 = 64;
        const hx_w = try gpa.alloc(f32, @as(usize, nt_w) * cols_w);
        defer gpa.free(hx_w);
        for (hx_w) |*v| v.* = r.floatNorm(f32);
        var dx_w = try dev.allocUpload(std.mem.sliceAsBytes(hx_w));
        defer dx_w.deinit(dev);
        var dqx_w = try dev.allocBuffer(@as(usize, nt_w) * (cols_w / 32) * 40);
        defer dqx_w.deinit(dev);
        try dev.quantizeQ8_1(dx_w, dqx_w, cols_w, nt_w);
        var dout_w = try dev.allocBuffer(@as(usize, nt_w) * rows_w * 4);
        defer dout_w.deinit(dev);
        const hout_w = try gpa.alloc(f32, @as(usize, nt_w) * rows_w);
        defer gpa.free(hout_w);

        const putF16 = struct {
            fn f(dst: []u8, v: f32) void {
                std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
        }.f;

        inline for ([_]GgmlType{ .q4_k, .q6_k, .q8_0, .q4_0 }) |typ| {
            const l = typ.layout().?;
            const rb = cols_w / l.block * l.bytes;
            const wb = try gpa.alloc(u8, @as(usize, rows_w) * rb);
            defer gpa.free(wb);
            r.bytes(wb);
            for (0..@as(usize, rows_w) * (cols_w / l.block)) |b| {
                const blk = wb[b * l.bytes ..][0..l.bytes];
                switch (typ) {
                    .q4_0, .q8_0 => putF16(blk[0..2], 0.01 + r.float(f32) * 0.05),
                    .q4_k => {
                        putF16(blk[0..2], 0.01 + r.float(f32) * 0.05);
                        putF16(blk[2..4], 0.01 + r.float(f32) * 0.05);
                    },
                    .q6_k => putF16(blk[208..210], 0.01 + r.float(f32) * 0.05),
                    else => unreachable,
                }
            }
            var dw = try dev.allocUpload(wb);
            defer dw.deinit(dev);
            try dev.matvecQ8(typ, dw, dx_w, dqx_w, dout_w, rows_w, cols_w, nt_w, rows_w, false, 0.5);
            try dev.download(dout_w, std.mem.sliceAsBytes(hout_w));

            // Compare directly against verified 64x64 mmq_* on two 128-row slices (tol 1e-3, zero Q8_1 noise)
            const ref_rows: u32 = 128;
            var dout_r = try dev.allocBuffer(@as(usize, nt_w) * ref_rows * 4);
            defer dout_r.deinit(dev);
            const hout_r = try gpa.alloc(f32, @as(usize, nt_w) * ref_rows);
            defer gpa.free(hout_r);
            for ([_]usize{ 0, 1920 }) |r_off| {
                var dw_sub = try dev.allocUpload(wb[r_off * rb ..][0 .. @as(usize, ref_rows) * rb]);
                defer dw_sub.deinit(dev);
                try dev.matvecQ8(typ, dw_sub, dx_w, dqx_w, dout_r, ref_rows, cols_w, nt_w, ref_rows, false, 0.5);
                try dev.download(dout_r, std.mem.sliceAsBytes(hout_r));
                for (0..nt_w) |ti| {
                    for (0..ref_rows) |ri| {
                        try std.testing.expectApproxEqAbs(hout_r[ti * ref_rows + ri], hout_w[ti * rows_w + r_off + ri], 1e-3);
                    }
                }
            }
        }
    }

    // 11. Wave 3 (#7): Two-stage 2-bit coarse-to-fine GPU LM-head pruning (32768 rows, exact top-1 match)
    {
        const rows_lm: u32 = 32768;
        const cols_lm: u32 = 256;
        var hx_lm: [cols_lm]f32 = undefined;
        for (&hx_lm) |*v| v.* = r.floatNorm(f32);
        var dx_lm = try dev.allocUpload(std.mem.sliceAsBytes(&hx_lm));
        defer dx_lm.deinit(dev);
        var dqx_lm = try dev.allocBuffer((cols_lm / 32) * 40);
        defer dqx_lm.deinit(dev);
        try dev.quantizeQ8_1(dx_lm, dqx_lm, cols_lm, 1);

        var d_logits_full = try dev.allocBuffer(@as(usize, rows_lm) * 4);
        defer d_logits_full.deinit(dev);
        var d_am = try dev.allocBuffer(2048 + 256);
        defer d_am.deinit(dev);
        const d_tok = RocmWorkspace.subBuf(d_am, 2048, 4);
        var d_cands = try dev.allocBuffer(4096 * 4);
        defer d_cands.deinit(dev);
        var d_vals = try dev.allocBuffer(4096 * 4);
        defer d_vals.deinit(dev);
        var d_codes = try dev.allocBuffer(@as(usize, rows_lm) * (cols_lm / 32) * 8);
        defer d_codes.deinit(dev);
        var d_scales = try dev.allocBuffer(@as(usize, rows_lm) * 4);
        defer d_scales.deinit(dev);

        const putF16 = struct {
            fn f(dst: []u8, v: f32) void {
                std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
        }.f;

        inline for ([_]GgmlType{ .q6_k, .q4_k, .q8_0 }) |typ| {
            const l = typ.layout().?;
            const rb = cols_lm / l.block * l.bytes;
            const wb = try gpa.alloc(u8, @as(usize, rows_lm) * rb);
            defer gpa.free(wb);
            r.bytes(wb);
            for (0..@as(usize, rows_lm) * (cols_lm / l.block)) |b| {
                const blk = wb[b * l.bytes ..][0..l.bytes];
                switch (typ) {
                    .q8_0 => putF16(blk[0..2], 0.01 + r.float(f32) * 0.03),
                    .q4_k => {
                        putF16(blk[0..2], 0.01 + r.float(f32) * 0.03);
                        putF16(blk[2..4], 0.01 + r.float(f32) * 0.03);
                    },
                    .q6_k => putF16(blk[208..210], 0.01 + r.float(f32) * 0.03),
                    else => unreachable,
                }
            }
            // Plant a strong aligned target row so top-1 is unambiguous (verifies end-to-end 2-bit scoring + fine + indirect argmax)
            const target_r: usize = 21345;
            for (0..(cols_lm / l.block)) |b| {
                const blk = wb[target_r * rb + b * l.bytes ..][0..l.bytes];
                switch (typ) {
                    .q8_0 => {
                        putF16(blk[0..2], 0.25);
                        for (0..32) |e| {
                            const s: i8 = if (hx_lm[b * 32 + e] >= 0) 120 else -120;
                            blk[2 + e] = @bitCast(s);
                        }
                    },
                    .q4_k => {
                        putF16(blk[0..2], 0.5);
                        putF16(blk[2..4], 0.0);
                        @memset(blk[4..16], 0x3F);
                        for (0..4) |ch| {
                            for (0..32) |e| {
                                const lo: u8 = if (hx_lm[ch * 64 + e] >= 0) 15 else 0;
                                const hi: u8 = if (hx_lm[ch * 64 + 32 + e] >= 0) 15 else 0;
                                blk[16 + ch * 32 + e] = lo | (hi << 4);
                            }
                        }
                    },
                    .q6_k => {
                        putF16(blk[208..210], 0.25);
                        @memset(blk[192..208], 64);
                        @memset(blk[128..192], 0);
                        for (0..2) |half| {
                            for (0..4) |m| {
                                const ql_off = half * 64 + (if (m == 1 or m == 3) @as(usize, 32) else 0);
                                const qh_off = 128 + half * 32;
                                for (0..32) |e| {
                                    const pos = hx_lm[half * 128 + m * 32 + e] >= 0;
                                    const q6: u8 = if (pos) 63 else 0;
                                    if (m < 2) {
                                        blk[ql_off + e] = (blk[ql_off + e] & 0xF0) | (q6 & 0x0F);
                                    } else {
                                        blk[ql_off + e] = (blk[ql_off + e] & 0x0F) | ((q6 & 0x0F) << 4);
                                    }
                                    blk[qh_off + e] |= (q6 >> 4) << @as(u3, @intCast(m * 2));
                                }
                            }
                        }
                    },
                    else => unreachable,
                }
            }
            var dw = try dev.allocUpload(wb);
            defer dw.deinit(dev);
            try dev.buildCoarse2Bit(typ, dw, d_codes, d_scales, rows_lm, cols_lm);
            try dev.matvecQ8(typ, dw, dx_lm, dqx_lm, d_logits_full, rows_lm, cols_lm, 1, rows_lm, false, 1.0);
            try dev.argmaxF32(d_logits_full, d_am, d_tok, rows_lm);
            var full_tok: [1]u32 = undefined;
            try dev.download(d_tok, std.mem.sliceAsBytes(&full_tok));

            try dev.lmHeadCoarseTop2(d_codes, d_scales, dqx_lm, d_cands, rows_lm, cols_lm);
            try dev.lmHeadFineCands(typ, dw, dqx_lm, d_cands, d_vals, d_logits_full, 4096, cols_lm, 0.0, false);
            try dev.argmaxF32Indirect(d_vals, d_cands, d_am, d_tok, 4096);
            var pruned_tok: [1]u32 = undefined;
            try dev.download(d_tok, std.mem.sliceAsBytes(&pruned_tok));
            try std.testing.expectEqual(@as(u32, @intCast(target_r)), full_tok[0]);
            try std.testing.expectEqual(full_tok[0], pruned_tok[0]);
        }
    }

    // 12. Wave 3 (#8): Quantized GPU Q8_0 KV cache (g=2 hd=256, with & without SWA wraparound)
    {
        const cases_q8 = [_]struct { nh: u32, nkv: u32, hd: u32, is_swa: bool }{
            .{ .nh = 8, .nkv = 4, .hd = 256, .is_swa = false },
            .{ .nh = 8, .nkv = 4, .hd = 256, .is_swa = true },
        };
        const n_tok_q8: u32 = 160;
        const pos_q8: u32 = 159;
        const swa_q8: u32 = 96;
        const sm_q8: u32 = 128;
        const eps_q8: f32 = 1e-5;
        for (cases_q8) |sc| {
            const sm = if (sc.is_swa) sm_q8 else n_tok_q8;
            const scale_q: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(sc.hd)));
            const hq = try gpa.alloc(f32, @as(usize, n_tok_q8) * sc.nh * sc.hd);
            defer gpa.free(hq);
            const hk = try gpa.alloc(f32, @as(usize, n_tok_q8) * sc.nkv * sc.hd);
            defer gpa.free(hk);
            const hv = try gpa.alloc(f32, @as(usize, n_tok_q8) * sc.nkv * sc.hd);
            defer gpa.free(hv);
            var hqn: [256]f32 = undefined;
            var hkn: [256]f32 = undefined;
            var hf: [128]f32 = undefined;
            for (hq) |*v| v.* = r.floatNorm(f32) * 0.25;
            for (hk) |*v| v.* = r.floatNorm(f32) * 0.25;
            for (hv) |*v| v.* = r.floatNorm(f32) * 0.25;
            for (&hqn) |*v| v.* = 0.5 + r.float(f32);
            for (&hkn) |*v| v.* = 0.5 + r.float(f32);
            for (&hf, 0..) |*v, i| v.* = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(sc.hd)));

            var dqn = try dev.allocUpload(std.mem.sliceAsBytes(&hqn));
            defer dqn.deinit(dev);
            var dkn = try dev.allocUpload(std.mem.sliceAsBytes(&hkn));
            defer dkn.deinit(dev);
            var df = try dev.allocUpload(std.mem.sliceAsBytes(&hf));
            defer df.deinit(dev);

            const kv_f16_b: usize = @as(usize, sc.nkv) * sm * sc.hd * 2;
            const kv_q8_b: usize = @as(usize, sc.nkv) * sm * (sc.hd / 32) * 36;
            var dkc_16 = try dev.allocBuffer(kv_f16_b);
            defer dkc_16.deinit(dev);
            var dvc_16 = try dev.allocBuffer(kv_f16_b);
            defer dvc_16.deinit(dev);
            var dkc_8 = try dev.allocBuffer(kv_q8_b);
            defer dkc_8.deinit(dev);
            var dvc_8 = try dev.allocBuffer(kv_q8_b);
            defer dvc_8.deinit(dev);

            if (sc.is_swa) {
                const c1: u32 = 80;
                const c2: u32 = n_tok_q8 - c1;
                var dq16_1 = try dev.allocUpload(std.mem.sliceAsBytes(hq[0 .. @as(usize, c1) * sc.nh * sc.hd]));
                defer dq16_1.deinit(dev);
                var dq8_1 = try dev.allocUpload(std.mem.sliceAsBytes(hq[0 .. @as(usize, c1) * sc.nh * sc.hd]));
                defer dq8_1.deinit(dev);
                var dk1 = try dev.allocUpload(std.mem.sliceAsBytes(hk[0 .. @as(usize, c1) * sc.nkv * sc.hd]));
                defer dk1.deinit(dev);
                var dv1 = try dev.allocUpload(std.mem.sliceAsBytes(hv[0 .. @as(usize, c1) * sc.nkv * sc.hd]));
                defer dv1.deinit(dev);
                try dev.qkvNormRopeKvStore(dq16_1, dk1, dv1, dqn, dkn, df, dkc_16, dvc_16, 0, sc.nh, sc.nkv, sc.hd, sm, 0, c1, eps_q8, true, true, true, false);
                try dev.qkvNormRopeKvStoreQ8(dq8_1, dk1, dv1, dqn, dkn, df, dkc_8, dvc_8, 0, sc.nh, sc.nkv, sc.hd, sm, 0, c1, eps_q8, true, true, true, false);

                const qoff = @as(usize, c1) * sc.nh * sc.hd;
                const koff = @as(usize, c1) * sc.nkv * sc.hd;
                var dq16_2 = try dev.allocUpload(std.mem.sliceAsBytes(hq[qoff..]));
                defer dq16_2.deinit(dev);
                var dq8_2 = try dev.allocUpload(std.mem.sliceAsBytes(hq[qoff..]));
                defer dq8_2.deinit(dev);
                var dk2 = try dev.allocUpload(std.mem.sliceAsBytes(hk[koff..]));
                defer dk2.deinit(dev);
                var dv2 = try dev.allocUpload(std.mem.sliceAsBytes(hv[koff..]));
                defer dv2.deinit(dev);
                try dev.qkvNormRopeKvStore(dq16_2, dk2, dv2, dqn, dkn, df, dkc_16, dvc_16, 0, sc.nh, sc.nkv, sc.hd, sm, c1, c2, eps_q8, true, true, true, false);
                try dev.qkvNormRopeKvStoreQ8(dq8_2, dk2, dv2, dqn, dkn, df, dkc_8, dvc_8, 0, sc.nh, sc.nkv, sc.hd, sm, c1, c2, eps_q8, true, true, true, false);

                var q_tmp = try gpa.alloc(f32, @as(usize, c2) * sc.nh * sc.hd);
                defer gpa.free(q_tmp);
                try dev.download(dq16_2, std.mem.sliceAsBytes(q_tmp));
                var dql_16 = try dev.allocUpload(std.mem.sliceAsBytes(q_tmp[@as(usize, c2 - 1) * sc.nh * sc.hd ..]));
                defer dql_16.deinit(dev);
                try dev.download(dq8_2, std.mem.sliceAsBytes(q_tmp));
                var dql_8 = try dev.allocUpload(std.mem.sliceAsBytes(q_tmp[@as(usize, c2 - 1) * sc.nh * sc.hd ..]));
                defer dql_8.deinit(dev);

                var dpos = try dev.allocUpload(std.mem.sliceAsBytes(&[1]u32{pos_q8}));
                defer dpos.deinit(dev);
                var do16 = try dev.allocBuffer(sc.nh * sc.hd * 4);
                defer do16.deinit(dev);
                var do8 = try dev.allocBuffer(sc.nh * sc.hd * 4);
                defer do8.deinit(dev);
                try dev.prepareAttnSplitScratch(sc.nh, sc.hd, 16);
                try dev.attnCausalF16Pos(dql_16, dkc_16, dvc_16, 0, do16, dpos, sc.nh, sc.nkv, sc.hd, sm, 1, swa_q8, true, scale_q, true, 16);
                try dev.attnCausalQ8Pos(dql_8, dkc_8, dvc_8, 0, do8, dpos, sc.nh, sc.nkv, sc.hd, sm, 1, swa_q8, true, scale_q, true, 16);
                const g16 = try gpa.alloc(f32, sc.nh * sc.hd);
                defer gpa.free(g16);
                const g8 = try gpa.alloc(f32, sc.nh * sc.hd);
                defer gpa.free(g8);
                try dev.download(do16, std.mem.sliceAsBytes(g16));
                try dev.download(do8, std.mem.sliceAsBytes(g8));
                for (g16, g8) |a, b| try std.testing.expectApproxEqAbs(a, b, 2e-2);
            } else {
                var dq_16 = try dev.allocUpload(std.mem.sliceAsBytes(hq));
                defer dq_16.deinit(dev);
                var dq_8 = try dev.allocUpload(std.mem.sliceAsBytes(hq));
                defer dq_8.deinit(dev);
                var dk = try dev.allocUpload(std.mem.sliceAsBytes(hk));
                defer dk.deinit(dev);
                var dv = try dev.allocUpload(std.mem.sliceAsBytes(hv));
                defer dv.deinit(dev);
                try dev.qkvNormRopeKvStore(dq_16, dk, dv, dqn, dkn, df, dkc_16, dvc_16, 0, sc.nh, sc.nkv, sc.hd, sm, 0, n_tok_q8, eps_q8, true, false, true, false);
                try dev.qkvNormRopeKvStoreQ8(dq_8, dk, dv, dqn, dkn, df, dkc_8, dvc_8, 0, sc.nh, sc.nkv, sc.hd, sm, 0, n_tok_q8, eps_q8, true, false, true, false);
                const q_tmp = try gpa.alloc(f32, @as(usize, n_tok_q8) * sc.nh * sc.hd);
                defer gpa.free(q_tmp);
                try dev.download(dq_16, std.mem.sliceAsBytes(q_tmp));
                var dql_16 = try dev.allocUpload(std.mem.sliceAsBytes(q_tmp[@as(usize, pos_q8) * sc.nh * sc.hd ..]));
                defer dql_16.deinit(dev);
                try dev.download(dq_8, std.mem.sliceAsBytes(q_tmp));
                var dql_8 = try dev.allocUpload(std.mem.sliceAsBytes(q_tmp[@as(usize, pos_q8) * sc.nh * sc.hd ..]));
                defer dql_8.deinit(dev);

                var dpos = try dev.allocUpload(std.mem.sliceAsBytes(&[1]u32{pos_q8}));
                defer dpos.deinit(dev);
                var do16 = try dev.allocBuffer(sc.nh * sc.hd * 4);
                defer do16.deinit(dev);
                var do8 = try dev.allocBuffer(sc.nh * sc.hd * 4);
                defer do8.deinit(dev);
                try dev.prepareAttnSplitScratch(sc.nh, sc.hd, 16);
                try dev.attnCausalF16Pos(dql_16, dkc_16, dvc_16, 0, do16, dpos, sc.nh, sc.nkv, sc.hd, sm, 1, 0, false, scale_q, true, 16);
                try dev.attnCausalQ8Pos(dql_8, dkc_8, dvc_8, 0, do8, dpos, sc.nh, sc.nkv, sc.hd, sm, 1, 0, false, scale_q, true, 16);
                const g16 = try gpa.alloc(f32, sc.nh * sc.hd);
                defer gpa.free(g16);
                const g8 = try gpa.alloc(f32, sc.nh * sc.hd);
                defer gpa.free(g8);
                try dev.download(do16, std.mem.sliceAsBytes(g16));
                try dev.download(do8, std.mem.sliceAsBytes(g8));
                for (g16, g8) |a, b| try std.testing.expectApproxEqAbs(a, b, 2e-2);
            }
        }
    }

    // 13. Wave 3 (#9): Multi-token HIP Graph verify (nt=4, pos=0,4,8) vs eager nt=4
    if (dev.supportsGraphs()) {
        const nh: u32 = 4;
        const nkv: u32 = 2;
        const hd: u32 = 64;
        const nt_s: u32 = 4;
        const sm: u32 = 32;
        const kv_b: usize = @as(usize, nkv) * sm * hd * 2;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        var inv_f: [hd / 2]f32 = undefined;
        for (&inv_f, 0..) |*f, i| f.* = @floatCast(std.math.pow(f64, 10000.0, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(hd))));
        var df = try dev.allocUpload(std.mem.sliceAsBytes(&inv_f));
        defer df.deinit(dev);
        var dq = try dev.allocBuffer(nt_s * nh * hd * 4);
        defer dq.deinit(dev);
        var dk = try dev.allocBuffer(nt_s * nkv * hd * 4);
        defer dk.deinit(dev);
        var dv = try dev.allocBuffer(nt_s * nkv * hd * 4);
        defer dv.deinit(dev);
        var dkg = try dev.allocBuffer(kv_b);
        defer dkg.deinit(dev);
        var dvg = try dev.allocBuffer(kv_b);
        defer dvg.deinit(dev);
        var dke = try dev.allocBuffer(kv_b);
        defer dke.deinit(dev);
        var dve = try dev.allocBuffer(kv_b);
        defer dve.deinit(dev);
        var dog = try dev.allocBuffer(nt_s * nh * hd * 4);
        defer dog.deinit(dev);
        var doe = try dev.allocBuffer(nt_s * nh * hd * 4);
        defer doe.deinit(dev);
        var dpos = try dev.allocBuffer(4);
        defer dpos.deinit(dev);

        var gexec: device_mod.hipGraphExec_t = null;
        defer dev.graphDestroy(&gexec);
        try dev.graphBeginCapture();
        try dev.qkvNormRopeKvStorePos(dq, dk, dv, null, null, df, dkg, dvg, 0, dpos, nh, nkv, hd, sm, nt_s, 1e-5, true, false, true, false);
        try dev.attnCausalF16Pos(dq, dkg, dvg, 0, dog, dpos, nh, nkv, hd, sm, nt_s, 0, false, scale, false, 1);
        gexec = try dev.graphEndCapture();

        for ([_]u32{ 0, 4, 8 }) |p0| {
            const hq = try gpa.alloc(f32, nt_s * nh * hd);
            defer gpa.free(hq);
            const hk = try gpa.alloc(f32, nt_s * nkv * hd);
            defer gpa.free(hk);
            const hv = try gpa.alloc(f32, nt_s * nkv * hd);
            defer gpa.free(hv);
            for (hq) |*v| v.* = r.floatNorm(f32) * 0.25;
            for (hk) |*v| v.* = r.floatNorm(f32) * 0.25;
            for (hv) |*v| v.* = r.floatNorm(f32) * 0.25;
            try dev.upload(dpos, std.mem.sliceAsBytes(&[1]u32{p0}));
            try dev.upload(dq, std.mem.sliceAsBytes(hq));
            try dev.upload(dk, std.mem.sliceAsBytes(hk));
            try dev.upload(dv, std.mem.sliceAsBytes(hv));
            try dev.graphLaunch(gexec);
            const og = try gpa.alloc(f32, nt_s * nh * hd);
            defer gpa.free(og);
            try dev.download(dog, std.mem.sliceAsBytes(og));

            try dev.upload(dq, std.mem.sliceAsBytes(hq));
            try dev.upload(dk, std.mem.sliceAsBytes(hk));
            try dev.upload(dv, std.mem.sliceAsBytes(hv));
            try dev.qkvNormRopeKvStore(dq, dk, dv, null, null, df, dke, dve, 0, nh, nkv, hd, sm, p0, nt_s, 1e-5, true, false, true, false);
            try dev.attnCausalF16(dq, dke, dve, 0, doe, nh, nkv, hd, sm, p0, nt_s, 0, false, scale);
            const oe = try gpa.alloc(f32, nt_s * nh * hd);
            defer gpa.free(oe);
            try dev.download(doe, std.mem.sliceAsBytes(oe));
            for (og, oe) |a, b| try std.testing.expectApproxEqAbs(b, a, 1e-4);
        }
    }
}
