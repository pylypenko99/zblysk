//! AMD ROCm/HIP runtime device wrapper (zero-ROCm-SDK, zero-libc on Windows).
//! Loads `amdhip64_7.dll` / `amdhip64_6.dll` (Windows) or `libamdhip64.so*` (Linux) dynamically
//! and executes the pure-Zig AMDGPU HSACO kernel module embedded at build time (`rocm_kernels.hsaco`).

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const gguf = @import("../../core/gguf.zig");
const GgmlType = gguf.GgmlType;

const hsaco_bytes = @embedFile("rocm_kernels.hsaco");

const is_windows = builtin.os.tag == .windows;

const SharedLib = struct {
    handle: if (is_windows) *anyopaque else std.DynLib,

    const win32 = if (is_windows) struct {
        extern "kernel32" fn LoadLibraryA(lpLibFileName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
        extern "kernel32" fn FreeLibrary(hLibModule: *anyopaque) callconv(.winapi) i32;
        extern "kernel32" fn GetProcAddress(hModule: *anyopaque, lpProcName: [*:0]const u8) callconv(.winapi) ?*const anyopaque;
    } else struct {};

    fn open(name_z: [:0]const u8) !SharedLib {
        if (is_windows) {
            const h = win32.LoadLibraryA(name_z.ptr) orelse return error.LibraryNotFound;
            return .{ .handle = h };
        } else {
            return .{ .handle = try std.DynLib.open(name_z) };
        }
    }

    fn close(self: *SharedLib) void {
        if (is_windows) {
            _ = win32.FreeLibrary(self.handle);
        } else {
            self.handle.close();
        }
    }

    fn lookup(self: *SharedLib, comptime T: type, sym: [:0]const u8) ?T {
        if (is_windows) {
            const p = win32.GetProcAddress(self.handle, sym.ptr) orelse return null;
            return @ptrCast(@alignCast(p));
        } else {
            return self.handle.lookup(T, sym);
        }
    }
};

pub const hipError_t = c_int;
pub const hipStream_t = ?*anyopaque;
pub const hipModule_t = ?*anyopaque;
pub const hipFunction_t = ?*anyopaque;
pub const hipGraph_t = ?*anyopaque;
pub const hipGraphExec_t = ?*anyopaque;

const hipMemcpyHostToDevice: c_int = 1;
const hipMemcpyDeviceToHost: c_int = 2;
const hipMemcpyDeviceToDevice: c_int = 3;

const FnGetDeviceCount = *const fn (*c_int) callconv(.c) hipError_t;
const FnSetDevice = *const fn (c_int) callconv(.c) hipError_t;
const FnDeviceGetName = *const fn ([*]u8, c_int, c_int) callconv(.c) hipError_t;
const FnDeviceGetAttribute = *const fn (*c_int, c_int, c_int) callconv(.c) hipError_t;
const FnGetDeviceProperties = *const fn ([*]u8, c_int) callconv(.c) hipError_t;
const FnMemGetInfo = *const fn (*usize, *usize) callconv(.c) hipError_t;
const FnMalloc = *const fn (*?*anyopaque, usize) callconv(.c) hipError_t;
const FnFree = *const fn (?*anyopaque) callconv(.c) hipError_t;
const FnHostMalloc = *const fn (*?*anyopaque, usize, c_uint) callconv(.c) hipError_t;
const FnHostFree = *const fn (?*anyopaque) callconv(.c) hipError_t;
const FnMemcpy = *const fn (?*anyopaque, ?*const anyopaque, usize, c_int) callconv(.c) hipError_t;
const FnMemcpyAsync = *const fn (?*anyopaque, ?*const anyopaque, usize, c_int, hipStream_t) callconv(.c) hipError_t;
const FnStreamCreate = *const fn (*hipStream_t) callconv(.c) hipError_t;
const FnStreamDestroy = *const fn (hipStream_t) callconv(.c) hipError_t;
const FnStreamSynchronize = *const fn (hipStream_t) callconv(.c) hipError_t;
const FnStreamBeginCapture = *const fn (hipStream_t, c_int) callconv(.c) hipError_t;
const FnStreamEndCapture = *const fn (hipStream_t, *hipGraph_t) callconv(.c) hipError_t;
const FnGraphInstantiate = *const fn (*hipGraphExec_t, hipGraph_t, ?*anyopaque, ?[*]u8, usize) callconv(.c) hipError_t;
const FnGraphLaunch = *const fn (hipGraphExec_t, hipStream_t) callconv(.c) hipError_t;
const FnGraphDestroy = *const fn (hipGraph_t) callconv(.c) hipError_t;
const FnGraphExecDestroy = *const fn (hipGraphExec_t) callconv(.c) hipError_t;
const FnModuleLoadData = *const fn (*hipModule_t, *const anyopaque) callconv(.c) hipError_t;
const FnModuleUnload = *const fn (hipModule_t) callconv(.c) hipError_t;
const FnModuleGetFunction = *const fn (*hipFunction_t, hipModule_t, [*:0]const u8) callconv(.c) hipError_t;
const FnModuleLaunchKernel = *const fn (hipFunction_t, u32, u32, u32, u32, u32, u32, u32, hipStream_t, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) hipError_t;

const Api = struct {
    getDeviceCount: FnGetDeviceCount,
    setDevice: FnSetDevice,
    deviceGetName: ?FnDeviceGetName,
    deviceGetAttribute: ?FnDeviceGetAttribute,
    getDeviceProperties: ?FnGetDeviceProperties,
    memGetInfo: FnMemGetInfo,
    malloc: FnMalloc,
    free: FnFree,
    hostMalloc: ?FnHostMalloc,
    hostFree: ?FnHostFree,
    memcpy: FnMemcpy,
    memcpyAsync: FnMemcpyAsync,
    streamCreate: FnStreamCreate,
    streamDestroy: FnStreamDestroy,
    streamSynchronize: FnStreamSynchronize,
    streamBeginCapture: ?FnStreamBeginCapture,
    streamEndCapture: ?FnStreamEndCapture,
    graphInstantiate: ?FnGraphInstantiate,
    graphLaunch: ?FnGraphLaunch,
    graphDestroy: ?FnGraphDestroy,
    graphExecDestroy: ?FnGraphExecDestroy,
    moduleLoadData: FnModuleLoadData,
    moduleUnload: FnModuleUnload,
    moduleGetFunction: FnModuleGetFunction,
    moduleLaunchKernel: FnModuleLaunchKernel,

    fn load(lib: *SharedLib) !Api {
        return .{
            .getDeviceCount = lib.lookup(FnGetDeviceCount, "hipGetDeviceCount") orelse return error.MissingHipSymbol,
            .setDevice = lib.lookup(FnSetDevice, "hipSetDevice") orelse return error.MissingHipSymbol,
            .deviceGetName = lib.lookup(FnDeviceGetName, "hipDeviceGetName"),
            .deviceGetAttribute = lib.lookup(FnDeviceGetAttribute, "hipDeviceGetAttribute"),
            .getDeviceProperties = lib.lookup(FnGetDeviceProperties, "hipGetDeviceProperties"),
            .memGetInfo = lib.lookup(FnMemGetInfo, "hipMemGetInfo") orelse return error.MissingHipSymbol,
            .malloc = lib.lookup(FnMalloc, "hipMalloc") orelse return error.MissingHipSymbol,
            .free = lib.lookup(FnFree, "hipFree") orelse return error.MissingHipSymbol,
            .hostMalloc = lib.lookup(FnHostMalloc, "hipHostMalloc"),
            .hostFree = lib.lookup(FnHostFree, "hipHostFree"),
            .memcpy = lib.lookup(FnMemcpy, "hipMemcpy") orelse return error.MissingHipSymbol,
            .memcpyAsync = lib.lookup(FnMemcpyAsync, "hipMemcpyAsync") orelse return error.MissingHipSymbol,
            .streamCreate = lib.lookup(FnStreamCreate, "hipStreamCreate") orelse return error.MissingHipSymbol,
            .streamDestroy = lib.lookup(FnStreamDestroy, "hipStreamDestroy") orelse return error.MissingHipSymbol,
            .streamSynchronize = lib.lookup(FnStreamSynchronize, "hipStreamSynchronize") orelse return error.MissingHipSymbol,
            .streamBeginCapture = lib.lookup(FnStreamBeginCapture, "hipStreamBeginCapture"),
            .streamEndCapture = lib.lookup(FnStreamEndCapture, "hipStreamEndCapture"),
            .graphInstantiate = lib.lookup(FnGraphInstantiate, "hipGraphInstantiate"),
            .graphLaunch = lib.lookup(FnGraphLaunch, "hipGraphLaunch"),
            .graphDestroy = lib.lookup(FnGraphDestroy, "hipGraphDestroy"),
            .graphExecDestroy = lib.lookup(FnGraphExecDestroy, "hipGraphExecDestroy"),
            .moduleLoadData = lib.lookup(FnModuleLoadData, "hipModuleLoadData") orelse return error.MissingHipSymbol,
            .moduleUnload = lib.lookup(FnModuleUnload, "hipModuleUnload") orelse return error.MissingHipSymbol,
            .moduleGetFunction = lib.lookup(FnModuleGetFunction, "hipModuleGetFunction") orelse return error.MissingHipSymbol,
            .moduleLaunchKernel = lib.lookup(FnModuleLaunchKernel, "hipModuleLaunchKernel") orelse return error.MissingHipSymbol,
        };
    }
};

pub const GpuBuf = struct {
    ptr: ?*anyopaque = null,
    size: usize = 0,

    pub fn deinit(self: *GpuBuf, dev: *Device) void {
        if (self.ptr) |p| {
            _ = dev.api.free(p);
            self.ptr = null;
            self.size = 0;
        }
    }
};

pub const GpuProps = struct {
    gcn_arch_buf: [64]u8 = @splat(0),
    gcn_arch_len: usize = 0,
    clock_mhz: u32 = 0,
    l2_kb: u32 = 0,
    mp_count: u32 = 0,
    warp_size: u32 = 0,
    cc_major: u32 = 0,
    cc_minor: u32 = 0,
    has_graphs: bool = false,

    pub fn gcnArch(self: *const GpuProps) []const u8 {
        return self.gcn_arch_buf[0..self.gcn_arch_len];
    }
};

pub const VramInfo = struct {
    free: u64,
    total: u64,
};

const Kernels = struct {
    quantize_q8_1: hipFunction_t,
    rmsnorm_q8_1: hipFunction_t,
    rmsnorm_f32: hipFunction_t,
    post_norm_add: hipFunction_t,
    post_norm_add_rmsnorm_q8: hipFunction_t,
    rmsnorm_heads: hipFunction_t,
    add_bias_rows: hipFunction_t,
    silu_gelu_mul_q8_1: hipFunction_t,
    silu_gelu_mul: hipFunction_t,
    softcap_inplace: hipFunction_t,
    argmax_stage1: hipFunction_t,
    argmax_stage2: hipFunction_t,
    rope_inplace: hipFunction_t,
    rope_inplace_pos: hipFunction_t,
    kv_store_f16: hipFunction_t,
    kv_store_f16_pos: hipFunction_t,
    qkv_norm_rope_kv_store: hipFunction_t,
    qkv_norm_rope_kv_store_pos: hipFunction_t,
    attn_causal_f16: hipFunction_t,
    attn_causal_f16_pos: hipFunction_t,
    attn_causal_f16_d512: hipFunction_t,
    attn_causal_f16_d512_pos: hipFunction_t,
    attn_prefill_f16_d64: hipFunction_t,
    attn_prefill_f16_d128: hipFunction_t,
    attn_prefill_f16_d256: hipFunction_t,
    attn_split_f16: hipFunction_t,
    attn_split_f16_pos: hipFunction_t,
    attn_split_f16_g2_d256: hipFunction_t,
    attn_split_f16_g2_d256_pos: hipFunction_t,
    attn_split_f16_g4_d128: hipFunction_t,
    attn_split_f16_g4_d128_pos: hipFunction_t,
    attn_split_join: hipFunction_t,
    mmvq_gate_up_act_q8_q4_k: hipFunction_t,
    mmvq_gate_up_act_q8_q6_k: hipFunction_t,
    mmvq_gate_up_act_q8_q8_0: hipFunction_t,
    mmvq_gate_up_act_q8_q4_0: hipFunction_t,
    mmvq_f32: hipFunction_t,
    mmvq_f16_n1: hipFunction_t,
    mmvq_f16_n4: hipFunction_t,
    mmvq_f16_n8: hipFunction_t,
    mmq_f16: hipFunction_t,
    mmvq_bf16_n1: hipFunction_t,
    mmvq_bf16_n4: hipFunction_t,
    mmvq_bf16_n8: hipFunction_t,
    mmq_bf16: hipFunction_t,
    mmvq_q8_0_n1: hipFunction_t,
    mmvq_q8_0_n4: hipFunction_t,
    mmvq_q8_0_n8: hipFunction_t,
    mmq_q8_0: hipFunction_t,
    mmvq_q4_0_n1: hipFunction_t,
    mmvq_q4_0_n4: hipFunction_t,
    mmvq_q4_0_n8: hipFunction_t,
    mmq_q4_0: hipFunction_t,
    mmvq_q4_1_n1: hipFunction_t,
    mmvq_q4_1_n4: hipFunction_t,
    mmvq_q4_1_n8: hipFunction_t,
    mmq_q4_1: hipFunction_t,
    mmvq_q5_0_n1: hipFunction_t,
    mmvq_q5_0_n4: hipFunction_t,
    mmvq_q5_0_n8: hipFunction_t,
    mmq_q5_0: hipFunction_t,
    mmvq_q5_1_n1: hipFunction_t,
    mmvq_q5_1_n4: hipFunction_t,
    mmvq_q5_1_n8: hipFunction_t,
    mmq_q5_1: hipFunction_t,
    mmvq_iq4_nl_n1: hipFunction_t,
    mmvq_iq4_nl_n4: hipFunction_t,
    mmvq_iq4_nl_n8: hipFunction_t,
    mmq_iq4_nl: hipFunction_t,
    mmvq_q2_k_n1: hipFunction_t,
    mmvq_q2_k_n4: hipFunction_t,
    mmvq_q2_k_n8: hipFunction_t,
    mmq_q2_k: hipFunction_t,
    mmvq_q3_k_n1: hipFunction_t,
    mmvq_q3_k_n4: hipFunction_t,
    mmvq_q3_k_n8: hipFunction_t,
    mmq_q3_k: hipFunction_t,
    mmvq_q4_k_n1: hipFunction_t,
    mmvq_q4_k_n4: hipFunction_t,
    mmvq_q4_k_n8: hipFunction_t,
    mmq_q4_k: hipFunction_t,
    mmvq_q5_k_n1: hipFunction_t,
    mmvq_q5_k_n4: hipFunction_t,
    mmvq_q5_k_n8: hipFunction_t,
    mmq_q5_k: hipFunction_t,
    mmvq_q6_k_n1: hipFunction_t,
    mmvq_q6_k_n4: hipFunction_t,
    mmvq_q6_k_n8: hipFunction_t,
    mmq_q6_k: hipFunction_t,
    mmvq_iq4_xs_n1: hipFunction_t,
    mmvq_iq4_xs_n4: hipFunction_t,
    mmvq_iq4_xs_n8: hipFunction_t,
    mmq_iq4_xs: hipFunction_t,
    mmq128_q4_k: hipFunction_t,
    mmq128_q6_k: hipFunction_t,
    mmq128_q8_0: hipFunction_t,
    mmq128_q4_0: hipFunction_t,
    build_coarse_2bit_q6_k: hipFunction_t,
    build_coarse_2bit_q4_k: hipFunction_t,
    build_coarse_2bit_q8_0: hipFunction_t,
    lm_head_coarse_top2: hipFunction_t,
    lm_head_fine_cands_q6_k: hipFunction_t,
    lm_head_fine_cands_q4_k: hipFunction_t,
    lm_head_fine_cands_q8_0: hipFunction_t,
    fill_neg_inf: hipFunction_t,
    argmax_stage2_indirect: hipFunction_t,
    qkv_norm_rope_kv_store_q8: hipFunction_t,
    qkv_norm_rope_kv_store_q8_pos: hipFunction_t,
    attn_causal_q8: hipFunction_t,
    attn_causal_q8_pos: hipFunction_t,
    attn_split_q8: hipFunction_t,
    attn_split_q8_pos: hipFunction_t,
    attn_split_q8_g2_d256: hipFunction_t,
    attn_split_q8_g2_d256_pos: hipFunction_t,

    fn load(api: *const Api, mod: hipModule_t) !Kernels {
        var k: Kernels = undefined;
        inline for (@typeInfo(Kernels).@"struct".field_names) |name| {
            var fn_ptr: hipFunction_t = null;
            if (api.moduleGetFunction(&fn_ptr, mod, name.ptr) != 0 or fn_ptr == null) return error.HipKernelNotFound;
            @field(k, name) = fn_ptr;
        }
        return k;
    }
};

pub fn supportsQuant(typ: GgmlType) bool {
    return switch (typ) {
        .f32, .f16, .bf16, .q8_0, .q4_0, .q4_1, .q5_0, .q5_1, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => true,
        else => false,
    };
}

pub fn supportsCols(typ: GgmlType, cols: usize) bool {
    return switch (typ) {
        .f32 => true,
        .f16, .bf16 => cols % 2 == 0,
        .q8_0, .q4_0, .q4_1, .q5_0, .q5_1 => cols % 32 == 0,
        .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => cols % 256 == 0,
        else => false,
    };
}

pub fn supportsFusedGateUp(typ: GgmlType, cols: usize, rows: usize) bool {
    if (rows % 32 != 0) return false;
    return switch (typ) {
        .q4_k, .q6_k => cols % 256 == 0,
        .q8_0, .q4_0 => cols % 32 == 0,
        else => false,
    };
}

pub fn supportsCoarseLmHead(typ: GgmlType, cols: usize, rows: usize) bool {
    if (rows < 32768 or cols % 32 != 0) return false;
    return switch (typ) {
        .q6_k, .q4_k => cols % 256 == 0,
        .q8_0 => true,
        else => false,
    };
}

fn openHipLib(custom: ?[:0]const u8) !SharedLib {
    if (custom) |p| return SharedLib.open(p);
    const candidates: []const [:0]const u8 = if (is_windows)
        &.{ "amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll" }
    else
        &.{ "libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "/opt/rocm/lib/libamdhip64.so", "/opt/rocm/lib/libamdhip64.so.6" };
    for (candidates) |c| {
        if (SharedLib.open(c)) |lib| return lib else |_| {}
    }
    return error.HipLibraryNotFound;
}

pub const Device = struct {
    gpa: std.mem.Allocator,
    lib: SharedLib,
    api: Api,
    stream: hipStream_t,
    module: hipModule_t,
    kernels: Kernels,
    q8_buf: GpuBuf = .{},
    attn_split_buf: GpuBuf = .{},
    pinned_d2h: ?[*]u8 = null,
    pinned_d2h_sz: usize = 0,
    pinned_h2d: ?[*]u8 = null,
    pinned_h2d_sz: usize = 0,
    pinned_h2d_pos: usize = 0,
    name_buf: [128]u8 = @splat(0),
    name_len: usize = 0,
    props: GpuProps = .{},

    fn queryProps(api: *const Api, device_id: c_int) GpuProps {
        var p: GpuProps = .{};
        if (api.deviceGetAttribute) |getAttr| {
            var v: c_int = 0;
            if (getAttr(&v, 5, device_id) == 0 and v > 0) p.clock_mhz = @intCast(@divTrunc(v, 1000));
            v = 0;
            if (getAttr(&v, 19, device_id) == 0 and v > 0) p.l2_kb = @intCast(@divTrunc(v, 1024));
            v = 0;
            if (getAttr(&v, 23, device_id) == 0 and v >= 0) p.cc_major = @intCast(v);
            v = 0;
            if (getAttr(&v, 61, device_id) == 0 and v >= 0) p.cc_minor = @intCast(v);
            v = 0;
            if (getAttr(&v, 63, device_id) == 0 and v > 0) p.mp_count = @intCast(v);
            v = 0;
            if (getAttr(&v, 87, device_id) == 0 and v > 0) p.warp_size = @intCast(v);
        }
        if (api.getDeviceProperties) |getProps| {
            var buf: [2048]u8 = @splat(0);
            if (getProps(&buf, device_id) == 0) {
                if (std.mem.indexOf(u8, &buf, "gfx")) |start| {
                    var end = start;
                    while (end < buf.len and buf[end] != 0 and buf[end] != ':' and end - start < p.gcn_arch_buf.len) : (end += 1) {}
                    const n = end - start;
                    @memcpy(p.gcn_arch_buf[0..n], buf[start..end]);
                    p.gcn_arch_len = n;
                }
            }
        }
        if (p.gcn_arch_len == 0 and p.cc_major > 0) {
            if (std.fmt.bufPrint(&p.gcn_arch_buf, "gfx{d}{d}0", .{ p.cc_major, p.cc_minor })) |s| {
                p.gcn_arch_len = s.len;
            } else |_| {}
        }
        p.has_graphs = (api.streamBeginCapture != null and api.streamEndCapture != null and
            api.graphInstantiate != null and api.graphLaunch != null and
            api.graphDestroy != null and api.graphExecDestroy != null);
        return p;
    }

    pub fn init(gpa: std.mem.Allocator, custom_dll: ?[:0]const u8) !*Device {
        var lib = try openHipLib(custom_dll);
        errdefer lib.close();
        const api = try Api.load(&lib);

        var count: c_int = 0;
        if (api.getDeviceCount(&count) != 0 or count <= 0) return error.NoHipDevice;
        if (api.setDevice(0) != 0) return error.HipInitFailed;

        const props = queryProps(&api, 0);

        var stream: hipStream_t = null;
        if (api.streamCreate(&stream) != 0) return error.HipStreamFailed;
        errdefer _ = api.streamDestroy(stream);

        var mod: hipModule_t = null;
        if (api.moduleLoadData(&mod, hsaco_bytes.ptr) != 0 or mod == null) {
            const arch = props.gcnArch();
            if (arch.len > 0 and !std.mem.eql(u8, arch, build_options.amdgpu_arch)) {
                std.debug.print("rocm: GPU is {s} but binary was built for {s}; rebuild with: zig build -Drocm=true -Damdgpu-arch={s}\n", .{ arch, build_options.amdgpu_arch, arch });
            }
            return error.HipModuleLoadFailed;
        }
        errdefer _ = api.moduleUnload(mod);

        const kernels = try Kernels.load(&api, mod);

        const self = try gpa.create(Device);
        self.* = .{
            .gpa = gpa,
            .lib = lib,
            .api = api,
            .stream = stream,
            .module = mod,
            .kernels = kernels,
            .props = props,
        };
        if (api.deviceGetName) |getName| {
            if (getName(&self.name_buf, self.name_buf.len, 0) == 0) {
                self.name_len = std.mem.indexOfScalar(u8, &self.name_buf, 0) orelse self.name_buf.len;
            }
        }
        if (self.name_len == 0) {
            const fb = "AMD ROCm GPU";
            @memcpy(self.name_buf[0..fb.len], fb);
            self.name_len = fb.len;
        }
        if (api.hostMalloc) |hm| {
            var p: ?*anyopaque = null;
            if (hm(&p, 8 << 20, 0) == 0 and p != null) {
                self.pinned_d2h = @ptrCast(p.?);
                self.pinned_d2h_sz = 8 << 20;
            }
            var h: ?*anyopaque = null;
            if (hm(&h, 64 << 20, 0) == 0 and h != null) {
                self.pinned_h2d = @ptrCast(h.?);
                self.pinned_h2d_sz = 64 << 20;
            }
        }
        return self;
    }

    pub fn deinit(self: *Device) void {
        _ = self.api.streamSynchronize(self.stream);
        if (self.api.hostFree) |hf| {
            if (self.pinned_d2h) |p| _ = hf(p);
            if (self.pinned_h2d) |p| _ = hf(p);
        }
        self.q8_buf.deinit(self);
        self.attn_split_buf.deinit(self);
        _ = self.api.moduleUnload(self.module);
        _ = self.api.streamDestroy(self.stream);
        self.lib.close();
        self.gpa.destroy(self);
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn vramInfo(self: *const Device) VramInfo {
        var free_b: usize = 0;
        var total_b: usize = 0;
        if (self.api.memGetInfo(&free_b, &total_b) != 0) return .{ .free = 0, .total = 0 };
        return .{ .free = free_b, .total = total_b };
    }

    pub fn allocBuffer(self: *Device, size: usize) !GpuBuf {
        var ptr: ?*anyopaque = null;
        if (self.api.malloc(&ptr, @max(1, size)) != 0 or ptr == null) return error.OutOfMemory;
        return .{ .ptr = ptr, .size = @max(1, size) };
    }

    pub fn allocUpload(self: *Device, src: []const u8) !GpuBuf {
        var b = try self.allocBuffer(src.len);
        errdefer b.deinit(self);
        try self.upload(b, src);
        return b;
    }

    pub fn upload(self: *Device, dst: GpuBuf, src: []const u8) !void {
        if (src.len == 0) return;
        if (self.pinned_h2d) |hp| {
            if (src.len <= self.pinned_h2d_sz) {
                if (self.pinned_h2d_pos + src.len > self.pinned_h2d_sz) {
                    _ = self.api.streamSynchronize(self.stream);
                    self.pinned_h2d_pos = 0;
                }
                const slot = hp + self.pinned_h2d_pos;
                @memcpy(slot[0..src.len], src);
                self.pinned_h2d_pos = std.mem.alignForward(usize, self.pinned_h2d_pos + src.len, 256);
                if (self.api.memcpyAsync(dst.ptr, slot, src.len, hipMemcpyHostToDevice, self.stream) != 0)
                    return error.HipMemcpyFailed;
                return;
            }
        }
        if (self.api.memcpy(dst.ptr, src.ptr, src.len, hipMemcpyHostToDevice) != 0)
            return error.HipMemcpyFailed;
    }

    pub fn download(self: *Device, src: GpuBuf, dst: []u8) !void {
        if (dst.len == 0) return;
        if (self.pinned_d2h) |hp| {
            if (dst.len <= self.pinned_d2h_sz) {
                if (self.api.memcpyAsync(hp, src.ptr, dst.len, hipMemcpyDeviceToHost, self.stream) != 0)
                    return error.HipMemcpyFailed;
                if (self.api.streamSynchronize(self.stream) != 0) return error.HipSyncFailed;
                self.pinned_h2d_pos = 0;
                @memcpy(dst, hp[0..dst.len]);
                return;
            }
        }
        if (self.api.memcpy(dst.ptr, src.ptr, dst.len, hipMemcpyDeviceToHost) != 0)
            return error.HipMemcpyFailed;
        self.pinned_h2d_pos = 0;
    }

    pub fn sync(self: *Device) !void {
        if (self.api.streamSynchronize(self.stream) != 0) return error.HipSyncFailed;
        self.pinned_h2d_pos = 0;
    }

    pub fn ensureScratch(self: *Device, buf: *GpuBuf, min_bytes: usize) !void {
        if (buf.size >= min_bytes and buf.ptr != null) return;
        buf.deinit(self);
        buf.* = try self.allocBuffer(std.mem.alignForward(usize, @max(min_bytes, 65536), 4096));
    }

    pub fn supportsGraphs(self: *const Device) bool {
        return self.props.has_graphs;
    }

    pub fn graphBeginCapture(self: *Device) !void {
        const begin = self.api.streamBeginCapture orelse return error.HipGraphsUnavailable;
        if (begin(self.stream, 0) != 0) return error.HipGraphCaptureFailed;
    }

    pub fn graphEndCapture(self: *Device) !hipGraphExec_t {
        const end = self.api.streamEndCapture orelse return error.HipGraphsUnavailable;
        const inst = self.api.graphInstantiate orelse return error.HipGraphsUnavailable;
        const destroy_g = self.api.graphDestroy orelse return error.HipGraphsUnavailable;
        var graph: hipGraph_t = null;
        if (end(self.stream, &graph) != 0 or graph == null) return error.HipGraphCaptureFailed;
        defer _ = destroy_g(graph);
        var exec: hipGraphExec_t = null;
        if (inst(&exec, graph, null, null, 0) != 0 or exec == null) return error.HipGraphInstantiateFailed;
        return exec;
    }

    pub fn graphLaunch(self: *Device, exec: hipGraphExec_t) !void {
        const launch = self.api.graphLaunch orelse return error.HipGraphsUnavailable;
        if (launch(exec, self.stream) != 0) return error.HipGraphLaunchFailed;
    }

    pub fn graphDestroy(self: *Device, exec: *hipGraphExec_t) void {
        if (exec.*) |e| {
            if (self.api.graphExecDestroy) |destroy_e| _ = destroy_e(e);
            exec.* = null;
        }
    }

    // -----------------------------------------------------------------------
    // Typed kernel launchers

    pub fn quantizeQ8_1(self: *const Device, x: GpuBuf, out_q8: GpuBuf, cols: u32, ntok: u32) !void {
        var px = x.ptr;
        var po = out_q8.ptr;
        var pcols = cols;
        var params = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&po), @ptrCast(&pcols) };
        if (self.api.moduleLaunchKernel(self.kernels.quantize_q8_1, cols / 32, ntok, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn rmsnormQ8(self: *const Device, src: GpuBuf, w: GpuBuf, dst_f32: GpuBuf, dst_q8: GpuBuf, src_off_f32: u32, dim: u32, ntok: u32, eps: f32) !void {
        var ps = src.ptr;
        var pw = w.ptr;
        var pd = dst_f32.ptr;
        var pq = dst_q8.ptr;
        var poff = src_off_f32;
        var pdim = dim;
        var pe = eps;
        var params = [_]?*anyopaque{ @ptrCast(&ps), @ptrCast(&pw), @ptrCast(&pd), @ptrCast(&pq), @ptrCast(&poff), @ptrCast(&pdim), @ptrCast(&pe) };
        if (self.api.moduleLaunchKernel(self.kernels.rmsnorm_q8_1, ntok, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn rmsnormF32(self: *const Device, src: GpuBuf, w: GpuBuf, dst: GpuBuf, src_off_f32: u32, dim: u32, ntok: u32, eps: f32) !void {
        var ps = src.ptr;
        var pw = w.ptr;
        var pd = dst.ptr;
        var poff = src_off_f32;
        var pdim = dim;
        var pe = eps;
        var params = [_]?*anyopaque{ @ptrCast(&ps), @ptrCast(&pw), @ptrCast(&pd), @ptrCast(&poff), @ptrCast(&pdim), @ptrCast(&pe) };
        if (self.api.moduleLaunchKernel(self.kernels.rmsnorm_f32, ntok, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn postNormAdd(self: *const Device, x: GpuBuf, tmp: GpuBuf, w: GpuBuf, dim: u32, ntok: u32, eps: f32) !void {
        var px = x.ptr;
        var pt = tmp.ptr;
        var pw = w.ptr;
        var pdim = dim;
        var pe = eps;
        var params = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pt), @ptrCast(&pw), @ptrCast(&pdim), @ptrCast(&pe) };
        if (self.api.moduleLaunchKernel(self.kernels.post_norm_add, ntok, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn postNormAddRmsnormQ8(
        self: *const Device,
        x: GpuBuf,
        tmp: GpuBuf,
        w_post: GpuBuf,
        w_next: GpuBuf,
        dst_f32: GpuBuf,
        dst_q8: GpuBuf,
        dim: u32,
        ntok: u32,
        eps: f32,
    ) !void {
        var px = x.ptr;
        var pt = tmp.ptr;
        var pwp = w_post.ptr;
        var pwn = w_next.ptr;
        var pd = dst_f32.ptr;
        var pq = dst_q8.ptr;
        var pdim = dim;
        var pe = eps;
        var params = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pt), @ptrCast(&pwp), @ptrCast(&pwn), @ptrCast(&pd), @ptrCast(&pq), @ptrCast(&pdim), @ptrCast(&pe) };
        if (self.api.moduleLaunchKernel(self.kernels.post_norm_add_rmsnorm_q8, ntok, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn mmvqGateUpActQ8(
        self: *const Device,
        typ: GgmlType,
        w_gate: GpuBuf,
        w_up: GpuBuf,
        x_q8: GpuBuf,
        out_f32: GpuBuf,
        out_q8: GpuBuf,
        rows: u32,
        cols: u32,
        is_gelu: bool,
    ) !void {
        const k = switch (typ) {
            .q4_k => self.kernels.mmvq_gate_up_act_q8_q4_k,
            .q6_k => self.kernels.mmvq_gate_up_act_q8_q6_k,
            .q8_0 => self.kernels.mmvq_gate_up_act_q8_q8_0,
            .q4_0 => self.kernels.mmvq_gate_up_act_q8_q4_0,
            else => return error.UnsupportedGpuType,
        };
        var pwg = w_gate.ptr;
        var pwu = w_up.ptr;
        var pxq = x_q8.ptr;
        var pof = out_f32.ptr;
        var poq = out_q8.ptr;
        var pr = rows;
        var pc = cols;
        var pig: u32 = @intFromBool(is_gelu);
        var params = [_]?*anyopaque{ @ptrCast(&pwg), @ptrCast(&pwu), @ptrCast(&pxq), @ptrCast(&pof), @ptrCast(&poq), @ptrCast(&pr), @ptrCast(&pc), @ptrCast(&pig) };
        if (self.api.moduleLaunchKernel(k, rows / 32, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn rmsnormHeads(self: *const Device, x: GpuBuf, w: ?GpuBuf, head_dim: u32, n_heads: u32, ntok: u32, eps: f32) !void {
        var px = x.ptr;
        var pw = if (w) |wb| wb.ptr else x.ptr;
        var phd = head_dim;
        var pe = eps;
        var phw: u32 = if (w != null) 1 else 0;
        var params = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pw), @ptrCast(&phd), @ptrCast(&pe), @ptrCast(&phw) };
        if (self.api.moduleLaunchKernel(self.kernels.rmsnorm_heads, ntok * n_heads, 1, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn addBiasRows(self: *const Device, x: GpuBuf, bias: GpuBuf, dim: u32, ntok: u32) !void {
        var px = x.ptr;
        var pb = bias.ptr;
        var pdim = dim;
        var params = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&pb), @ptrCast(&pdim) };
        if (self.api.moduleLaunchKernel(self.kernels.add_bias_rows, (dim + 63) / 64, ntok, 1, 64, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn siluGeluMulQ8(self: *const Device, g: GpuBuf, u: GpuBuf, out_f32: GpuBuf, out_q8: GpuBuf, dim: u32, ntok: u32, is_gelu: bool) !void {
        var pg = g.ptr;
        var pu = u.ptr;
        var po = out_f32.ptr;
        var pq = out_q8.ptr;
        var pdim = dim;
        var pig: u32 = @intFromBool(is_gelu);
        var params = [_]?*anyopaque{ @ptrCast(&pg), @ptrCast(&pu), @ptrCast(&po), @ptrCast(&pq), @ptrCast(&pdim), @ptrCast(&pig) };
        if (self.api.moduleLaunchKernel(self.kernels.silu_gelu_mul_q8_1, dim / 32, ntok, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn softcapInplace(self: *const Device, logits: GpuBuf, n: u32, cap: f32) !void {
        var pl = logits.ptr;
        var pn = n;
        var pc = cap;
        var params = [_]?*anyopaque{ @ptrCast(&pl), @ptrCast(&pn), @ptrCast(&pc) };
        if (self.api.moduleLaunchKernel(self.kernels.softcap_inplace, (n + 63) / 64, 1, 1, 64, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn argmaxF32(self: *const Device, logits: GpuBuf, scratch_2048: GpuBuf, out_tok_u32: GpuBuf, n: u32) !void {
        const n_blocks: u32 = @min(@as(u32, 256), @max(@as(u32, 1), (n + 1023) / 1024));
        var pl = logits.ptr;
        var pvals = scratch_2048.ptr;
        var pidxs: ?*anyopaque = @ptrFromInt(@intFromPtr(scratch_2048.ptr.?) + 1024);
        var pn = n;
        var pnb = n_blocks;
        {
            var params = [_]?*anyopaque{ @ptrCast(&pl), @ptrCast(&pvals), @ptrCast(&pidxs), @ptrCast(&pn), @ptrCast(&pnb) };
            if (self.api.moduleLaunchKernel(self.kernels.argmax_stage1, n_blocks, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
                return error.HipLaunchFailed;
        }
        var pout = out_tok_u32.ptr;
        {
            var params = [_]?*anyopaque{ @ptrCast(&pvals), @ptrCast(&pidxs), @ptrCast(&pout), @ptrCast(&pnb) };
            if (self.api.moduleLaunchKernel(self.kernels.argmax_stage2, 1, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
                return error.HipLaunchFailed;
        }
    }

    pub fn argmaxF32Indirect(self: *const Device, vals: GpuBuf, map_cands: GpuBuf, scratch_2048: GpuBuf, out_tok_u32: GpuBuf, n: u32) !void {
        const n_blocks: u32 = @min(@as(u32, 256), @max(@as(u32, 1), (n + 1023) / 1024));
        var pl = vals.ptr;
        var pvals = scratch_2048.ptr;
        var pidxs: ?*anyopaque = @ptrFromInt(@intFromPtr(scratch_2048.ptr.?) + 1024);
        var pn = n;
        var pnb = n_blocks;
        {
            var params = [_]?*anyopaque{ @ptrCast(&pl), @ptrCast(&pvals), @ptrCast(&pidxs), @ptrCast(&pn), @ptrCast(&pnb) };
            if (self.api.moduleLaunchKernel(self.kernels.argmax_stage1, n_blocks, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
                return error.HipLaunchFailed;
        }
        var pmap = map_cands.ptr;
        var pout = out_tok_u32.ptr;
        {
            var params = [_]?*anyopaque{ @ptrCast(&pvals), @ptrCast(&pidxs), @ptrCast(&pmap), @ptrCast(&pout), @ptrCast(&pnb) };
            if (self.api.moduleLaunchKernel(self.kernels.argmax_stage2_indirect, 1, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
                return error.HipLaunchFailed;
        }
    }

    pub fn buildCoarse2Bit(self: *const Device, typ: GgmlType, w: GpuBuf, out_codes: GpuBuf, out_scales: GpuBuf, rows: u32, cols: u32) !void {
        const k = switch (typ) {
            .q6_k => self.kernels.build_coarse_2bit_q6_k,
            .q4_k => self.kernels.build_coarse_2bit_q4_k,
            .q8_0 => self.kernels.build_coarse_2bit_q8_0,
            else => return error.UnsupportedGpuType,
        };
        var pw = w.ptr;
        var pc = out_codes.ptr;
        var ps = out_scales.ptr;
        var pr = rows;
        var pco = cols;
        var params = [_]?*anyopaque{ @ptrCast(&pw), @ptrCast(&pc), @ptrCast(&ps), @ptrCast(&pr), @ptrCast(&pco) };
        if (self.api.moduleLaunchKernel(k, (rows + 7) / 8, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn lmHeadCoarseTop2(self: *const Device, coarse_codes: GpuBuf, coarse_scales: GpuBuf, qx: GpuBuf, out_cands: GpuBuf, rows: u32, cols: u32) !void {
        var pc = coarse_codes.ptr;
        var ps = coarse_scales.ptr;
        var pq = qx.ptr;
        var po = out_cands.ptr;
        var pr = rows;
        var pco = cols;
        var params = [_]?*anyopaque{ @ptrCast(&pc), @ptrCast(&ps), @ptrCast(&pq), @ptrCast(&po), @ptrCast(&pr), @ptrCast(&pco) };
        if (self.api.moduleLaunchKernel(self.kernels.lm_head_coarse_top2, 256, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn lmHeadFineCands(self: *const Device, typ: GgmlType, w: GpuBuf, qx: GpuBuf, cands: GpuBuf, out_vals: GpuBuf, out_logits: GpuBuf, n_cands: u32, cols: u32, softcap: f32, scatter_logits: bool) !void {
        const k = switch (typ) {
            .q6_k => self.kernels.lm_head_fine_cands_q6_k,
            .q4_k => self.kernels.lm_head_fine_cands_q4_k,
            .q8_0 => self.kernels.lm_head_fine_cands_q8_0,
            else => return error.UnsupportedGpuType,
        };
        var pw = w.ptr;
        var pq = qx.ptr;
        var pca = cands.ptr;
        var pv = out_vals.ptr;
        var pl = out_logits.ptr;
        var pnc = n_cands;
        var pco = cols;
        var psc = softcap;
        var psl: u32 = @intFromBool(scatter_logits);
        var params = [_]?*anyopaque{ @ptrCast(&pw), @ptrCast(&pq), @ptrCast(&pca), @ptrCast(&pv), @ptrCast(&pl), @ptrCast(&pnc), @ptrCast(&pco), @ptrCast(&psc), @ptrCast(&psl) };
        if (self.api.moduleLaunchKernel(k, (n_cands + 7) / 8, 1, 1, 32, 8, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn fillNegInf(self: *const Device, dst: GpuBuf, n: u32) !void {
        var pd = dst.ptr;
        var pn = n;
        var params = [_]?*anyopaque{ @ptrCast(&pd), @ptrCast(&pn) };
        if (self.api.moduleLaunchKernel(self.kernels.fill_neg_inf, (n + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn ropeInplace(self: *const Device, v: GpuBuf, inv_freq: GpuBuf, head_dim: u32, n_heads: u32, n_rot: u32, pos0: u32, ntok: u32, neox: bool) !void {
        var pv = v.ptr;
        var pf = inv_freq.ptr;
        var phd = head_dim;
        var pnh = n_heads;
        var pnr = n_rot;
        var p0 = pos0;
        var pnx: u32 = @intFromBool(neox);
        var params = [_]?*anyopaque{ @ptrCast(&pv), @ptrCast(&pf), @ptrCast(&phd), @ptrCast(&pnh), @ptrCast(&pnr), @ptrCast(&p0), @ptrCast(&pnx) };
        if (self.api.moduleLaunchKernel(self.kernels.rope_inplace, n_heads, ntok, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn ropeInplacePos(self: *const Device, v: GpuBuf, inv_freq: GpuBuf, pos_buf: GpuBuf, head_dim: u32, n_heads: u32, n_rot: u32, ntok: u32, neox: bool) !void {
        var pv = v.ptr;
        var pf = inv_freq.ptr;
        var ppos = pos_buf.ptr;
        var phd = head_dim;
        var pnh = n_heads;
        var pnr = n_rot;
        var pnx: u32 = @intFromBool(neox);
        var params = [_]?*anyopaque{ @ptrCast(&pv), @ptrCast(&pf), @ptrCast(&ppos), @ptrCast(&phd), @ptrCast(&pnh), @ptrCast(&pnr), @ptrCast(&pnx) };
        if (self.api.moduleLaunchKernel(self.kernels.rope_inplace_pos, n_heads, ntok, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn kvStoreF16(self: *const Device, k_in: GpuBuf, v_in: GpuBuf, k_cache: GpuBuf, v_cache: GpuBuf, slot_byte_off: usize, n_kv: u32, head_dim: u32, slot_max_pos: u32, pos0: u32, ntok: u32, is_swa: bool) !void {
        var pki = k_in.ptr;
        var pvi = v_in.ptr;
        var pkc: ?*anyopaque = @ptrFromInt(@intFromPtr(k_cache.ptr.?) + slot_byte_off);
        var pvc: ?*anyopaque = @ptrFromInt(@intFromPtr(v_cache.ptr.?) + slot_byte_off);
        var pnkv = n_kv;
        var phd = head_dim;
        var pmc = slot_max_pos;
        var p0 = pos0;
        var psw: u32 = @intFromBool(is_swa);
        var params = [_]?*anyopaque{ @ptrCast(&pki), @ptrCast(&pvi), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&p0), @ptrCast(&psw) };
        if (self.api.moduleLaunchKernel(self.kernels.kv_store_f16, n_kv, ntok, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn kvStoreF16Pos(self: *const Device, k_in: GpuBuf, v_in: GpuBuf, k_cache: GpuBuf, v_cache: GpuBuf, slot_byte_off: usize, pos_buf: GpuBuf, n_kv: u32, head_dim: u32, slot_max_pos: u32, ntok: u32, is_swa: bool) !void {
        var pki = k_in.ptr;
        var pvi = v_in.ptr;
        var pkc: ?*anyopaque = @ptrFromInt(@intFromPtr(k_cache.ptr.?) + slot_byte_off);
        var pvc: ?*anyopaque = @ptrFromInt(@intFromPtr(v_cache.ptr.?) + slot_byte_off);
        var ppos = pos_buf.ptr;
        var pnkv = n_kv;
        var phd = head_dim;
        var pmc = slot_max_pos;
        var psw: u32 = @intFromBool(is_swa);
        var params = [_]?*anyopaque{ @ptrCast(&pki), @ptrCast(&pvi), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&ppos), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&psw) };
        if (self.api.moduleLaunchKernel(self.kernels.kv_store_f16_pos, n_kv, ntok, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn qkvNormRopeKvStore(
        self: *const Device,
        q: GpuBuf,
        k_in: GpuBuf,
        v_in: GpuBuf,
        q_norm: ?GpuBuf,
        k_norm: ?GpuBuf,
        inv_freq: GpuBuf,
        k_cache: GpuBuf,
        v_cache: GpuBuf,
        slot_byte_off: usize,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        slot_max_pos: u32,
        pos0: u32,
        ntok: u32,
        eps: f32,
        neox: bool,
        is_swa: bool,
        has_kv: bool,
        has_v_norm: bool,
    ) !void {
        var pq = q.ptr;
        var pk = k_in.ptr;
        var pv = v_in.ptr;
        var pqn = if (q_norm) |b| b.ptr else q.ptr;
        var pkn = if (k_norm) |b| b.ptr else k_in.ptr;
        var pfr = inv_freq.ptr;
        var pkc: ?*anyopaque = @ptrFromInt(@intFromPtr(k_cache.ptr.?) + slot_byte_off);
        var pvc: ?*anyopaque = @ptrFromInt(@intFromPtr(v_cache.ptr.?) + slot_byte_off);
        var pnh = n_heads;
        var pnkv = n_kv;
        var phd = head_dim;
        var pmc = slot_max_pos;
        var p0 = pos0;
        var pe = eps;
        var pnx: u32 = @intFromBool(neox);
        var psw: u32 = @intFromBool(is_swa);
        var phkv: u32 = @intFromBool(has_kv);
        var phqn: u32 = @intFromBool(q_norm != null);
        var phkn: u32 = @intFromBool(k_norm != null);
        var phvn: u32 = @intFromBool(has_v_norm);
        const gx: u32 = n_heads + (if (has_kv) n_kv else 0);
        var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pk), @ptrCast(&pv), @ptrCast(&pqn), @ptrCast(&pkn), @ptrCast(&pfr), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&p0), @ptrCast(&pe), @ptrCast(&pnx), @ptrCast(&psw), @ptrCast(&phkv), @ptrCast(&phqn), @ptrCast(&phkn), @ptrCast(&phvn) };
        if (self.api.moduleLaunchKernel(self.kernels.qkv_norm_rope_kv_store, gx, ntok, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn qkvNormRopeKvStorePos(
        self: *const Device,
        q: GpuBuf,
        k_in: GpuBuf,
        v_in: GpuBuf,
        q_norm: ?GpuBuf,
        k_norm: ?GpuBuf,
        inv_freq: GpuBuf,
        k_cache: GpuBuf,
        v_cache: GpuBuf,
        slot_byte_off: usize,
        pos_buf: GpuBuf,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        slot_max_pos: u32,
        ntok: u32,
        eps: f32,
        neox: bool,
        is_swa: bool,
        has_kv: bool,
        has_v_norm: bool,
    ) !void {
        var pq = q.ptr;
        var pk = k_in.ptr;
        var pv = v_in.ptr;
        var pqn = if (q_norm) |b| b.ptr else q.ptr;
        var pkn = if (k_norm) |b| b.ptr else k_in.ptr;
        var pfr = inv_freq.ptr;
        var pkc: ?*anyopaque = @ptrFromInt(@intFromPtr(k_cache.ptr.?) + slot_byte_off);
        var pvc: ?*anyopaque = @ptrFromInt(@intFromPtr(v_cache.ptr.?) + slot_byte_off);
        var ppos = pos_buf.ptr;
        var pnh = n_heads;
        var pnkv = n_kv;
        var phd = head_dim;
        var pmc = slot_max_pos;
        var pe = eps;
        var pnx: u32 = @intFromBool(neox);
        var psw: u32 = @intFromBool(is_swa);
        var phkv: u32 = @intFromBool(has_kv);
        var phqn: u32 = @intFromBool(q_norm != null);
        var phkn: u32 = @intFromBool(k_norm != null);
        var phvn: u32 = @intFromBool(has_v_norm);
        const gx: u32 = n_heads + (if (has_kv) n_kv else 0);
        var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pk), @ptrCast(&pv), @ptrCast(&pqn), @ptrCast(&pkn), @ptrCast(&pfr), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&ppos), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&pe), @ptrCast(&pnx), @ptrCast(&psw), @ptrCast(&phkv), @ptrCast(&phqn), @ptrCast(&phkn), @ptrCast(&phvn) };
        if (self.api.moduleLaunchKernel(self.kernels.qkv_norm_rope_kv_store_pos, gx, ntok, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn qkvNormRopeKvStoreQ8(
        self: *const Device,
        q: GpuBuf,
        k_in: GpuBuf,
        v_in: GpuBuf,
        q_norm: ?GpuBuf,
        k_norm: ?GpuBuf,
        inv_freq: GpuBuf,
        k_cache: GpuBuf,
        v_cache: GpuBuf,
        slot_byte_off: usize,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        slot_max_pos: u32,
        pos0: u32,
        ntok: u32,
        eps: f32,
        neox: bool,
        is_swa: bool,
        has_kv: bool,
        has_v_norm: bool,
    ) !void {
        var pq = q.ptr;
        var pk = k_in.ptr;
        var pv = v_in.ptr;
        var pqn = if (q_norm) |b| b.ptr else q.ptr;
        var pkn = if (k_norm) |b| b.ptr else k_in.ptr;
        var pfr = inv_freq.ptr;
        var pkc: ?*anyopaque = @ptrFromInt(@intFromPtr(k_cache.ptr.?) + slot_byte_off);
        var pvc: ?*anyopaque = @ptrFromInt(@intFromPtr(v_cache.ptr.?) + slot_byte_off);
        var pnh = n_heads;
        var pnkv = n_kv;
        var phd = head_dim;
        var pmc = slot_max_pos;
        var p0 = pos0;
        var pe = eps;
        var pnx: u32 = @intFromBool(neox);
        var psw: u32 = @intFromBool(is_swa);
        var phkv: u32 = @intFromBool(has_kv);
        var phqn: u32 = @intFromBool(q_norm != null);
        var phkn: u32 = @intFromBool(k_norm != null);
        var phvn: u32 = @intFromBool(has_v_norm);
        const gx: u32 = n_heads + (if (has_kv) n_kv else 0);
        var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pk), @ptrCast(&pv), @ptrCast(&pqn), @ptrCast(&pkn), @ptrCast(&pfr), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&p0), @ptrCast(&pe), @ptrCast(&pnx), @ptrCast(&psw), @ptrCast(&phkv), @ptrCast(&phqn), @ptrCast(&phkn), @ptrCast(&phvn) };
        if (self.api.moduleLaunchKernel(self.kernels.qkv_norm_rope_kv_store_q8, gx, ntok, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn qkvNormRopeKvStoreQ8Pos(
        self: *const Device,
        q: GpuBuf,
        k_in: GpuBuf,
        v_in: GpuBuf,
        q_norm: ?GpuBuf,
        k_norm: ?GpuBuf,
        inv_freq: GpuBuf,
        k_cache: GpuBuf,
        v_cache: GpuBuf,
        slot_byte_off: usize,
        pos_buf: GpuBuf,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        slot_max_pos: u32,
        ntok: u32,
        eps: f32,
        neox: bool,
        is_swa: bool,
        has_kv: bool,
        has_v_norm: bool,
    ) !void {
        var pq = q.ptr;
        var pk = k_in.ptr;
        var pv = v_in.ptr;
        var pqn = if (q_norm) |b| b.ptr else q.ptr;
        var pkn = if (k_norm) |b| b.ptr else k_in.ptr;
        var pfr = inv_freq.ptr;
        var pkc: ?*anyopaque = @ptrFromInt(@intFromPtr(k_cache.ptr.?) + slot_byte_off);
        var pvc: ?*anyopaque = @ptrFromInt(@intFromPtr(v_cache.ptr.?) + slot_byte_off);
        var ppos = pos_buf.ptr;
        var pnh = n_heads;
        var pnkv = n_kv;
        var phd = head_dim;
        var pmc = slot_max_pos;
        var pe = eps;
        var pnx: u32 = @intFromBool(neox);
        var psw: u32 = @intFromBool(is_swa);
        var phkv: u32 = @intFromBool(has_kv);
        var phqn: u32 = @intFromBool(q_norm != null);
        var phkn: u32 = @intFromBool(k_norm != null);
        var phvn: u32 = @intFromBool(has_v_norm);
        const gx: u32 = n_heads + (if (has_kv) n_kv else 0);
        var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pk), @ptrCast(&pv), @ptrCast(&pqn), @ptrCast(&pkn), @ptrCast(&pfr), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&ppos), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&pe), @ptrCast(&pnx), @ptrCast(&psw), @ptrCast(&phkv), @ptrCast(&phqn), @ptrCast(&phkn), @ptrCast(&phvn) };
        if (self.api.moduleLaunchKernel(self.kernels.qkv_norm_rope_kv_store_q8_pos, gx, ntok, 1, 32, 1, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn prepareAttnSplitScratch(self: *Device, n_heads: u32, head_dim: u32, n_splits: u32) !void {
        const n_slots = @as(usize, n_splits) * @as(usize, n_heads);
        const po_bytes = n_slots * @as(usize, head_dim) * 4;
        const ml_off = std.mem.alignForward(usize, po_bytes, 64);
        try self.ensureScratch(&self.attn_split_buf, ml_off + n_slots * 2 * 4);
    }

    pub fn attnCausalF16(
        self: *Device,
        q: GpuBuf,
        k_cache: GpuBuf,
        v_cache: GpuBuf,
        slot_byte_off: usize,
        out: GpuBuf,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        slot_max_pos: u32,
        pos0: u32,
        ntok: u32,
        swa_window: u32,
        is_swa: bool,
        scale: f32,
    ) !void {
        var pq = q.ptr;
        var pkc: ?*anyopaque = @ptrFromInt(@intFromPtr(k_cache.ptr.?) + slot_byte_off);
        var pvc: ?*anyopaque = @ptrFromInt(@intFromPtr(v_cache.ptr.?) + slot_byte_off);
        var po = out.ptr;
        var pnh = n_heads;
        var pnkv = n_kv;
        var phd = head_dim;
        var pmc = slot_max_pos;
        var p0 = pos0;
        var pnt = ntok;
        var pwin = swa_window;
        var psw: u32 = @intFromBool(is_swa);
        var psc = scale;

        const prefill_k: ?hipFunction_t = if (ntok >= 8 and n_kv > 0 and n_heads % n_kv == 0) switch (head_dim) {
            64 => self.kernels.attn_prefill_f16_d64,
            128 => self.kernels.attn_prefill_f16_d128,
            256 => self.kernels.attn_prefill_f16_d256,
            else => null,
        } else null;
        if (prefill_k) |pk| {
            const g: u32 = n_heads / n_kv;
            const g_w: u32 = @min(g, 8);
            const t_waves: u32 = 8 / g_w;
            const t_block: u32 = t_waves * 4;
            const grid_y: u32 = (ntok + t_block - 1) / t_block;
            const grid_z: u32 = (g + g_w - 1) / g_w;
            var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&po), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&pmc), @ptrCast(&p0), @ptrCast(&pnt), @ptrCast(&pwin), @ptrCast(&psw), @ptrCast(&psc) };
            if (self.api.moduleLaunchKernel(pk, n_kv, grid_y, grid_z, 32, 8, 1, 0, self.stream, &params, null) != 0)
                return error.HipLaunchFailed;
            return;
        }

        const max_np = pos0 + ntok;
        const eff_len = if (swa_window > 0 and max_np > swa_window) swa_window else max_np;
        if (ntok <= 8 and head_dim <= 256 and eff_len >= 128) {
            const n_splits: u32 = @min(@as(u32, 8), @max(@as(u32, 2), eff_len / 64));
            const n_slots = @as(usize, n_splits) * @as(usize, ntok) * @as(usize, n_heads);
            const po_bytes = n_slots * @as(usize, head_dim) * 4;
            const ml_off = std.mem.alignForward(usize, po_bytes, 64);
            try self.ensureScratch(&self.attn_split_buf, ml_off + n_slots * 2 * 4);
            var p_part_o = self.attn_split_buf.ptr;
            var p_part_ml: ?*anyopaque = @ptrFromInt(@intFromPtr(self.attn_split_buf.ptr.?) + ml_off);
            var pns = n_splits;
            {
                var split_k = self.kernels.attn_split_f16;
                var gx: u32 = n_heads;
                if (n_kv > 0 and n_heads % n_kv == 0) {
                    const g = n_heads / n_kv;
                    if (g >= 4 and head_dim <= 128) {
                        split_k = self.kernels.attn_split_f16_g4_d128;
                        gx = n_kv * ((g + 3) / 4);
                    } else if (g >= 2 and head_dim <= 256) {
                        split_k = self.kernels.attn_split_f16_g2_d256;
                        gx = n_kv * ((g + 1) / 2);
                    }
                }
                var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&p_part_o), @ptrCast(&p_part_ml), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&p0), @ptrCast(&pnt), @ptrCast(&pwin), @ptrCast(&psw), @ptrCast(&pns), @ptrCast(&psc) };
                if (self.api.moduleLaunchKernel(split_k, gx, ntok, n_splits, 32, 4, 1, 0, self.stream, &params, null) != 0)
                    return error.HipLaunchFailed;
            }
            {
                var params = [_]?*anyopaque{ @ptrCast(&p_part_o), @ptrCast(&p_part_ml), @ptrCast(&po), @ptrCast(&pnh), @ptrCast(&phd), @ptrCast(&pnt), @ptrCast(&pns) };
                if (self.api.moduleLaunchKernel(self.kernels.attn_split_join, n_heads, ntok, 1, 256, 1, 1, 0, self.stream, &params, null) != 0)
                    return error.HipLaunchFailed;
            }
            return;
        }

        const k_fn = if (head_dim > 256) self.kernels.attn_causal_f16_d512 else self.kernels.attn_causal_f16;
        var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&po), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&p0), @ptrCast(&pwin), @ptrCast(&psw), @ptrCast(&psc) };
        if (self.api.moduleLaunchKernel(k_fn, n_heads, ntok, 1, 32, 4, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn attnCausalF16Pos(
        self: *Device,
        q: GpuBuf,
        k_cache: GpuBuf,
        v_cache: GpuBuf,
        slot_byte_off: usize,
        out: GpuBuf,
        pos_buf: GpuBuf,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        slot_max_pos: u32,
        ntok: u32,
        swa_window: u32,
        is_swa: bool,
        scale: f32,
        use_split_kv: bool,
        n_splits: u32,
    ) !void {
        var pq = q.ptr;
        var pkc: ?*anyopaque = @ptrFromInt(@intFromPtr(k_cache.ptr.?) + slot_byte_off);
        var pvc: ?*anyopaque = @ptrFromInt(@intFromPtr(v_cache.ptr.?) + slot_byte_off);
        var po = out.ptr;
        var ppos = pos_buf.ptr;
        var pnh = n_heads;
        var pnkv = n_kv;
        var phd = head_dim;
        var pmc = slot_max_pos;
        var pwin = swa_window;
        var psw: u32 = @intFromBool(is_swa);
        var psc = scale;

        if (use_split_kv and ntok == 1 and head_dim <= 256) {
            const n_slots = @as(usize, n_splits) * @as(usize, n_heads);
            const po_bytes = n_slots * @as(usize, head_dim) * 4;
            const ml_off = std.mem.alignForward(usize, po_bytes, 64);
            std.debug.assert(self.attn_split_buf.size >= ml_off + n_slots * 2 * 4);
            var p_part_o = self.attn_split_buf.ptr;
            var p_part_ml: ?*anyopaque = @ptrFromInt(@intFromPtr(self.attn_split_buf.ptr.?) + ml_off);
            var pns = n_splits;
            var pnt: u32 = 1;
            {
                var split_k = self.kernels.attn_split_f16_pos;
                var gx: u32 = n_heads;
                if (n_kv > 0 and n_heads % n_kv == 0) {
                    const g = n_heads / n_kv;
                    if (g >= 4 and head_dim <= 128) {
                        split_k = self.kernels.attn_split_f16_g4_d128_pos;
                        gx = n_kv * ((g + 3) / 4);
                    } else if (g >= 2 and head_dim <= 256) {
                        split_k = self.kernels.attn_split_f16_g2_d256_pos;
                        gx = n_kv * ((g + 1) / 2);
                    }
                }
                var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&p_part_o), @ptrCast(&p_part_ml), @ptrCast(&ppos), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&pwin), @ptrCast(&psw), @ptrCast(&pns), @ptrCast(&psc) };
                if (self.api.moduleLaunchKernel(split_k, gx, 1, n_splits, 32, 4, 1, 0, self.stream, &params, null) != 0)
                    return error.HipLaunchFailed;
            }
            {
                var params = [_]?*anyopaque{ @ptrCast(&p_part_o), @ptrCast(&p_part_ml), @ptrCast(&po), @ptrCast(&pnh), @ptrCast(&phd), @ptrCast(&pnt), @ptrCast(&pns) };
                if (self.api.moduleLaunchKernel(self.kernels.attn_split_join, n_heads, 1, 1, 256, 1, 1, 0, self.stream, &params, null) != 0)
                    return error.HipLaunchFailed;
            }
            return;
        }

        const k_fn = if (head_dim > 256) self.kernels.attn_causal_f16_d512_pos else self.kernels.attn_causal_f16_pos;
        var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&po), @ptrCast(&ppos), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&pwin), @ptrCast(&psw), @ptrCast(&psc) };
        if (self.api.moduleLaunchKernel(k_fn, n_heads, ntok, 1, 32, 4, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn attnCausalQ8(
        self: *Device,
        q: GpuBuf,
        k_cache: GpuBuf,
        v_cache: GpuBuf,
        slot_byte_off: usize,
        out: GpuBuf,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        slot_max_pos: u32,
        pos0: u32,
        ntok: u32,
        swa_window: u32,
        is_swa: bool,
        scale: f32,
    ) !void {
        var pq = q.ptr;
        var pkc: ?*anyopaque = @ptrFromInt(@intFromPtr(k_cache.ptr.?) + slot_byte_off);
        var pvc: ?*anyopaque = @ptrFromInt(@intFromPtr(v_cache.ptr.?) + slot_byte_off);
        var po = out.ptr;
        var pnh = n_heads;
        var pnkv = n_kv;
        var phd = head_dim;
        var pmc = slot_max_pos;
        var p0 = pos0;
        var pnt = ntok;
        var pwin = swa_window;
        var psw: u32 = @intFromBool(is_swa);
        var psc = scale;

        const max_np = pos0 + ntok;
        const eff_len = if (swa_window > 0 and max_np > swa_window) swa_window else max_np;
        if (ntok <= 4 and eff_len >= 128) {
            const n_splits: u32 = @min(@as(u32, 8), @max(@as(u32, 2), eff_len / 64));
            const n_slots = @as(usize, n_splits) * @as(usize, ntok) * @as(usize, n_heads);
            const po_bytes = n_slots * @as(usize, head_dim) * 4;
            const ml_off = std.mem.alignForward(usize, po_bytes, 64);
            try self.ensureScratch(&self.attn_split_buf, ml_off + n_slots * 2 * 4);
            var p_part_o = self.attn_split_buf.ptr;
            var p_part_ml: ?*anyopaque = @ptrFromInt(@intFromPtr(self.attn_split_buf.ptr.?) + ml_off);
            var pns = n_splits;
            {
                var split_k = self.kernels.attn_split_q8;
                var gx: u32 = n_heads;
                if (n_kv > 0 and n_heads % n_kv == 0 and (n_heads / n_kv) >= 2 and head_dim <= 256) {
                    split_k = self.kernels.attn_split_q8_g2_d256;
                    gx = n_kv * (((n_heads / n_kv) + 1) / 2);
                }
                var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&p_part_o), @ptrCast(&p_part_ml), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&p0), @ptrCast(&pnt), @ptrCast(&pwin), @ptrCast(&psw), @ptrCast(&pns), @ptrCast(&psc) };
                if (self.api.moduleLaunchKernel(split_k, gx, ntok, n_splits, 32, 4, 1, 0, self.stream, &params, null) != 0)
                    return error.HipLaunchFailed;
            }
            {
                var params = [_]?*anyopaque{ @ptrCast(&p_part_o), @ptrCast(&p_part_ml), @ptrCast(&po), @ptrCast(&pnh), @ptrCast(&phd), @ptrCast(&pnt), @ptrCast(&pns) };
                if (self.api.moduleLaunchKernel(self.kernels.attn_split_join, n_heads, ntok, 1, 256, 1, 1, 0, self.stream, &params, null) != 0)
                    return error.HipLaunchFailed;
            }
            return;
        }
        var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&po), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&p0), @ptrCast(&pwin), @ptrCast(&psw), @ptrCast(&psc) };
        if (self.api.moduleLaunchKernel(self.kernels.attn_causal_q8, n_heads, ntok, 1, 32, 4, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    pub fn attnCausalQ8Pos(
        self: *Device,
        q: GpuBuf,
        k_cache: GpuBuf,
        v_cache: GpuBuf,
        slot_byte_off: usize,
        out: GpuBuf,
        pos_buf: GpuBuf,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        slot_max_pos: u32,
        ntok: u32,
        swa_window: u32,
        is_swa: bool,
        scale: f32,
        use_split_kv: bool,
        n_splits: u32,
    ) !void {
        var pq = q.ptr;
        var pkc: ?*anyopaque = @ptrFromInt(@intFromPtr(k_cache.ptr.?) + slot_byte_off);
        var pvc: ?*anyopaque = @ptrFromInt(@intFromPtr(v_cache.ptr.?) + slot_byte_off);
        var po = out.ptr;
        var ppos = pos_buf.ptr;
        var pnh = n_heads;
        var pnkv = n_kv;
        var phd = head_dim;
        var pmc = slot_max_pos;
        var pwin = swa_window;
        var psw: u32 = @intFromBool(is_swa);
        var psc = scale;

        if (use_split_kv and ntok == 1) {
            const n_slots = @as(usize, n_splits) * @as(usize, n_heads);
            const po_bytes = n_slots * @as(usize, head_dim) * 4;
            const ml_off = std.mem.alignForward(usize, po_bytes, 64);
            std.debug.assert(self.attn_split_buf.size >= ml_off + n_slots * 2 * 4);
            var p_part_o = self.attn_split_buf.ptr;
            var p_part_ml: ?*anyopaque = @ptrFromInt(@intFromPtr(self.attn_split_buf.ptr.?) + ml_off);
            var pns = n_splits;
            var pnt: u32 = 1;
            {
                var split_k = self.kernels.attn_split_q8_pos;
                var gx: u32 = n_heads;
                if (n_kv > 0 and n_heads % n_kv == 0 and (n_heads / n_kv) >= 2 and head_dim <= 256) {
                    split_k = self.kernels.attn_split_q8_g2_d256_pos;
                    gx = n_kv * (((n_heads / n_kv) + 1) / 2);
                }
                var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&p_part_o), @ptrCast(&p_part_ml), @ptrCast(&ppos), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&pwin), @ptrCast(&psw), @ptrCast(&pns), @ptrCast(&psc) };
                if (self.api.moduleLaunchKernel(split_k, gx, 1, n_splits, 32, 4, 1, 0, self.stream, &params, null) != 0)
                    return error.HipLaunchFailed;
            }
            {
                var params = [_]?*anyopaque{ @ptrCast(&p_part_o), @ptrCast(&p_part_ml), @ptrCast(&po), @ptrCast(&pnh), @ptrCast(&phd), @ptrCast(&pnt), @ptrCast(&pns) };
                if (self.api.moduleLaunchKernel(self.kernels.attn_split_join, n_heads, 1, 1, 256, 1, 1, 0, self.stream, &params, null) != 0)
                    return error.HipLaunchFailed;
            }
            return;
        }
        var params = [_]?*anyopaque{ @ptrCast(&pq), @ptrCast(&pkc), @ptrCast(&pvc), @ptrCast(&po), @ptrCast(&ppos), @ptrCast(&pnh), @ptrCast(&pnkv), @ptrCast(&phd), @ptrCast(&pmc), @ptrCast(&pwin), @ptrCast(&psw), @ptrCast(&psc) };
        if (self.api.moduleLaunchKernel(self.kernels.attn_causal_q8_pos, n_heads, ntok, 1, 32, 4, 1, 0, self.stream, &params, null) != 0)
            return error.HipLaunchFailed;
    }

    inline fn useMmq128(typ: GgmlType, rows: u32, cols: u32, ntok: u32) bool {
        return ntok >= 64 and rows >= 2048 and cols % 64 == 0 and (typ == .q4_k or typ == .q8_0 or typ == .q4_0);
    }

    fn pickDp4aKernel(self: *const Device, typ: GgmlType, rows: u32, cols: u32, ntok: u32) ?hipFunction_t {
        if (!supportsCols(typ, cols)) return null;
        if (useMmq128(typ, rows, cols, ntok)) {
            return switch (typ) {
                .q4_k => self.kernels.mmq128_q4_k,
                .q6_k => self.kernels.mmq128_q6_k,
                .q8_0 => self.kernels.mmq128_q8_0,
                .q4_0 => self.kernels.mmq128_q4_0,
                else => unreachable,
            };
        }
        const use_mmq = (ntok >= 12 and cols % 64 == 0);
        return switch (typ) {
            .q8_0 => if (use_mmq) self.kernels.mmq_q8_0 else if (ntok == 1) self.kernels.mmvq_q8_0_n1 else if (ntok <= 4) self.kernels.mmvq_q8_0_n4 else self.kernels.mmvq_q8_0_n8,
            .q4_0 => if (use_mmq) self.kernels.mmq_q4_0 else if (ntok == 1) self.kernels.mmvq_q4_0_n1 else if (ntok <= 4) self.kernels.mmvq_q4_0_n4 else self.kernels.mmvq_q4_0_n8,
            .q4_1 => if (use_mmq) self.kernels.mmq_q4_1 else if (ntok == 1) self.kernels.mmvq_q4_1_n1 else if (ntok <= 4) self.kernels.mmvq_q4_1_n4 else self.kernels.mmvq_q4_1_n8,
            .q5_0 => if (use_mmq) self.kernels.mmq_q5_0 else if (ntok == 1) self.kernels.mmvq_q5_0_n1 else if (ntok <= 4) self.kernels.mmvq_q5_0_n4 else self.kernels.mmvq_q5_0_n8,
            .q5_1 => if (use_mmq) self.kernels.mmq_q5_1 else if (ntok == 1) self.kernels.mmvq_q5_1_n1 else if (ntok <= 4) self.kernels.mmvq_q5_1_n4 else self.kernels.mmvq_q5_1_n8,
            .q2_k => if (use_mmq) self.kernels.mmq_q2_k else if (ntok == 1) self.kernels.mmvq_q2_k_n1 else if (ntok <= 4) self.kernels.mmvq_q2_k_n4 else self.kernels.mmvq_q2_k_n8,
            .q3_k => if (use_mmq) self.kernels.mmq_q3_k else if (ntok == 1) self.kernels.mmvq_q3_k_n1 else if (ntok <= 4) self.kernels.mmvq_q3_k_n4 else self.kernels.mmvq_q3_k_n8,
            .q4_k => if (use_mmq) self.kernels.mmq_q4_k else if (ntok == 1) self.kernels.mmvq_q4_k_n1 else if (ntok <= 4) self.kernels.mmvq_q4_k_n4 else self.kernels.mmvq_q4_k_n8,
            .q5_k => if (use_mmq) self.kernels.mmq_q5_k else if (ntok == 1) self.kernels.mmvq_q5_k_n1 else if (ntok <= 4) self.kernels.mmvq_q5_k_n4 else self.kernels.mmvq_q5_k_n8,
            .q6_k => if (use_mmq) self.kernels.mmq_q6_k else if (ntok == 1) self.kernels.mmvq_q6_k_n1 else if (ntok <= 4) self.kernels.mmvq_q6_k_n4 else self.kernels.mmvq_q6_k_n8,
            else => null,
        };
    }

    fn pickFloatKernel(self: *const Device, typ: GgmlType, cols: u32, ntok: u32) ?hipFunction_t {
        if (typ == .f32) return self.kernels.mmvq_f32;
        if (cols % 2 != 0) return null;
        const use_mmq = (ntok >= 12 and cols % 64 == 0);
        return switch (typ) {
            .f16 => if (use_mmq) self.kernels.mmq_f16 else if (ntok == 1) self.kernels.mmvq_f16_n1 else if (ntok <= 4) self.kernels.mmvq_f16_n4 else self.kernels.mmvq_f16_n8,
            .bf16 => if (use_mmq) self.kernels.mmq_bf16 else if (ntok == 1) self.kernels.mmvq_bf16_n1 else if (ntok <= 4) self.kernels.mmvq_bf16_n4 else self.kernels.mmvq_bf16_n8,
            else => null,
        };
    }

    fn launchGrid(self: *const Device, k: hipFunction_t, params: *[9]?*anyopaque, typ: GgmlType, rows: u32, cols: u32, ntok: u32) !void {
        if (typ == .f32) {
            if (self.api.moduleLaunchKernel(k, (rows + 7) / 8, (ntok + 7) / 8, 1, 32, 8, 1, 0, self.stream, params, null) != 0)
                return error.HipLaunchFailed;
        } else if (useMmq128(typ, rows, cols, ntok)) {
            if (self.api.moduleLaunchKernel(k, (rows + 127) / 128, (ntok + 63) / 64, 1, 16, 16, 1, 0, self.stream, params, null) != 0)
                return error.HipLaunchFailed;
        } else if (ntok >= 12 and cols % 64 == 0) {
            if (self.api.moduleLaunchKernel(k, (rows + 63) / 64, (ntok + 63) / 64, 1, 16, 16, 1, 0, self.stream, params, null) != 0)
                return error.HipLaunchFailed;
        } else if (ntok <= 4) {
            if (self.api.moduleLaunchKernel(k, (rows + 7) / 8, 1, 1, 32, 8, 1, 0, self.stream, params, null) != 0)
                return error.HipLaunchFailed;
        } else {
            if (self.api.moduleLaunchKernel(k, (rows + 7) / 8, (ntok + 7) / 8, 1, 32, 8, 1, 0, self.stream, params, null) != 0)
                return error.HipLaunchFailed;
        }
    }

    pub fn matvecQ8(
        self: *Device,
        typ: GgmlType,
        w: GpuBuf,
        x_f32: GpuBuf,
        x_q8: GpuBuf,
        out: GpuBuf,
        rows: u32,
        cols: u32,
        ntok: u32,
        out_stride: u32,
        accumulate: bool,
        scale: f32,
    ) !void {
        if (self.pickFloatKernel(typ, cols, ntok)) |k| {
            var pw = w.ptr;
            var px = x_f32.ptr;
            var po = out.ptr;
            var p_rows = rows;
            var p_cols = cols;
            var p_ntok = ntok;
            var p_stride = out_stride;
            var p_acc: u32 = @intFromBool(accumulate);
            var p_scale = scale;
            var params = [_]?*anyopaque{ @ptrCast(&pw), @ptrCast(&px), @ptrCast(&po), @ptrCast(&p_rows), @ptrCast(&p_cols), @ptrCast(&p_ntok), @ptrCast(&p_stride), @ptrCast(&p_acc), @ptrCast(&p_scale) };
            try self.launchGrid(k, &params, typ, rows, cols, ntok);
            return;
        }
        const k = self.pickDp4aKernel(typ, rows, cols, ntok) orelse return error.UnsupportedGpuType;
        var pw = w.ptr;
        var pqx = x_q8.ptr;
        var po = out.ptr;
        var p_rows = rows;
        var p_cols = cols;
        var p_ntok = ntok;
        var p_stride = out_stride;
        var p_acc: u32 = @intFromBool(accumulate);
        var p_scale = scale;
        var params = [_]?*anyopaque{ @ptrCast(&pw), @ptrCast(&pqx), @ptrCast(&po), @ptrCast(&p_rows), @ptrCast(&p_cols), @ptrCast(&p_ntok), @ptrCast(&p_stride), @ptrCast(&p_acc), @ptrCast(&p_scale) };
        try self.launchGrid(k, &params, typ, rows, cols, ntok);
    }

    pub fn matvec(
        self: *Device,
        typ: GgmlType,
        w: GpuBuf,
        x_f32: GpuBuf,
        out: GpuBuf,
        rows: u32,
        cols: u32,
        ntok: u32,
        out_stride: u32,
        accumulate: bool,
        scale: f32,
    ) !void {
        if (self.pickFloatKernel(typ, cols, ntok) != null) {
            return self.matvecQ8(typ, w, x_f32, x_f32, out, rows, cols, ntok, out_stride, accumulate, scale);
        }
        if (self.pickDp4aKernel(typ, rows, cols, ntok) == null) return error.UnsupportedGpuType;
        const need_q8 = @as(usize, ntok) * @as(usize, cols / 32) * 40;
        try self.ensureScratch(&self.q8_buf, need_q8);
        try self.quantizeQ8_1(x_f32, self.q8_buf, cols, ntok);
        return self.matvecQ8(typ, w, x_f32, self.q8_buf, out, rows, cols, ntok, out_stride, accumulate, scale);
    }
};
