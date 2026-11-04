/*
 * dxo-inferd: native inference server for DxO PhotoLab running under Wine.
 *
 * PhotoLab runs its neural networks (DeepPRIME, ...) through WinML -> ONNX Runtime -> DirectML
 * -> D3D12, which under Wine means vkd3d-proton and DirectML's generic compute shaders: no
 * tensor cores, no XMX, no NPU. src/winml-bridge replaces WinML inside the prefix and forwards
 * each model load / evaluation to this process, which runs the ONNX model natively:
 *
 *   cuda      ONNX Runtime + CUDA execution provider (NVIDIA)
 *   gpu|npu   OpenVINO on the Intel GPU (XMX) or the Intel NPU
 *   ov-cpu    OpenVINO on the CPU
 *   cpu       ONNX Runtime CPU execution provider
 *
 *   dxo-inferd serve --socket PATH [--backend B]
 *   dxo-inferd bench --model FILE.onnx [--backend B] [--iters N] [--dim name=value]...
 *   dxo-inferd list
 *
 * Protocol: protocol.h.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#include <dlfcn.h>

#include <onnxruntime_c_api.h>
#if __has_include(<openvino/c/openvino.h>)
#define HAVE_OPENVINO 1
#include <openvino/c/openvino.h>
#endif

#include "protocol.h"

#define ERRLEN 1024

/* ------------------------------------------------------------------ logging */
static int g_verbose;

static void logmsg(const char *fmt, ...)
{
    struct timespec ts;
    struct tm tm;
    char buf[2048];
    va_list ap;
    clock_gettime(CLOCK_REALTIME, &ts);
    localtime_r(&ts.tv_sec, &tm);
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "%02d:%02d:%02d.%03ld dxo-inferd: %s\n", tm.tm_hour, tm.tm_min, tm.tm_sec,
            ts.tv_nsec / 1000000, buf);
}
#define VLOG(...) do { if (g_verbose) logmsg(__VA_ARGS__); } while (0)

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void *xcalloc(size_t n, size_t s)
{
    void *p = calloc(n ? n : 1, s ? s : 1);
    if (!p) { logmsg("out of memory"); abort(); }
    return p;
}

static char *xstrndup(const char *s, size_t n)
{
    char *r = xcalloc(n + 1, 1);
    memcpy(r, s, n);
    return r;
}

/* ------------------------------------------------------------------ ONNX metadata */
struct iodesc {
    char *name;
    uint32_t elem_type;
    uint32_t rank;
    int64_t dims[DXOI_MAX_RANK];     /* -1 = free dimension */
    char *dim_params[DXOI_MAX_RANK]; /* symbolic name of a free dimension, or NULL */
};

struct model_meta {
    char *producer, *domain, *graph_name, *doc;
    int64_t version;
    uint32_t n_in, n_out;
    struct iodesc *in, *out;
};

struct pb { const uint8_t *p, *end; };

static int pb_varint(struct pb *b, uint64_t *v)
{
    uint64_t r = 0;
    for (int s = 0; b->p < b->end && s < 64; s += 7) {
        uint8_t c = *b->p++;
        r |= (uint64_t)(c & 0x7f) << s;
        if (!(c & 0x80)) { *v = r; return 1; }
    }
    return 0;
}

/* Next field of a protobuf message: 1 = got one, 0 = end, -1 = malformed. */
static int pb_next(struct pb *b, uint32_t *field, uint32_t *wt, struct pb *sub, uint64_t *val)
{
    uint64_t key, len;
    if (b->p >= b->end) return 0;
    if (!pb_varint(b, &key)) return -1;
    *field = (uint32_t)(key >> 3);
    *wt = key & 7;
    switch (*wt) {
    case 0: return pb_varint(b, val) ? 1 : -1;
    case 1: if (b->end - b->p < 8) return -1; memcpy(val, b->p, 8); b->p += 8; return 1;
    case 5: { uint32_t x; if (b->end - b->p < 4) return -1; memcpy(&x, b->p, 4); *val = x; b->p += 4; return 1; }
    case 2:
        if (!pb_varint(b, &len) || len > (uint64_t)(b->end - b->p)) return -1;
        sub->p = b->p; sub->end = b->p + len; b->p += len; *val = len;
        return 1;
    default: return -1;
    }
}

static char *pb_str(const struct pb *s) { return xstrndup((const char *)s->p, s->end - s->p); }

static int parse_valueinfo(struct pb m, struct iodesc *d)
{
    uint32_t f, wt; uint64_t v; struct pb sub, t, tt, sh, dim;
    int r;
    memset(d, 0, sizeof(*d));
    while ((r = pb_next(&m, &f, &wt, &sub, &v)) > 0) {
        if (f == 1 && wt == 2) d->name = pb_str(&sub);
        else if (f == 2 && wt == 2) {                       /* TypeProto */
            t = sub;
            while ((r = pb_next(&t, &f, &wt, &tt, &v)) > 0) {
                if (f != 1 || wt != 2) continue;               /* tensor_type */
                while ((r = pb_next(&tt, &f, &wt, &sh, &v)) > 0) {
                    if (f == 1 && wt == 0) d->elem_type = (uint32_t)v;
                    else if (f == 2 && wt == 2) {               /* TensorShapeProto */
                        while ((r = pb_next(&sh, &f, &wt, &dim, &v)) > 0) {
                            if (f != 1 || wt != 2) continue;
                            if (d->rank >= DXOI_MAX_RANK) return -1;
                            int64_t value = -1; char *param = NULL;
                            struct pb ds;
                            while ((r = pb_next(&dim, &f, &wt, &ds, &v)) > 0) {
                                if (f == 1 && wt == 0) value = (int64_t)v;
                                else if (f == 2 && wt == 2) { free(param); param = pb_str(&ds); }
                            }
                            if (value == 0 && param) value = -1;
                            d->dims[d->rank] = value;
                            d->dim_params[d->rank] = param;
                            d->rank++;
                        }
                    }
                }
            }
        }
    }
    return r < 0 || !d->name ? -1 : 0;
}

static void free_meta(struct model_meta *m)
{
    struct iodesc *lists[2] = { m->in, m->out };
    uint32_t counts[2] = { m->n_in, m->n_out };
    for (int l = 0; l < 2; l++) {
        for (uint32_t i = 0; i < counts[l]; i++) {
            free(lists[l][i].name);
            for (uint32_t k = 0; k < lists[l][i].rank; k++) free(lists[l][i].dim_params[k]);
        }
        free(lists[l]);
    }
    free(m->producer); free(m->domain); free(m->graph_name); free(m->doc);
    memset(m, 0, sizeof(*m));
}

/* Graph inputs/outputs of an ONNX ModelProto; graph inputs that are initializers are not inputs. */
static int parse_model(const void *data, size_t len, struct model_meta *m, char *err)
{
    struct pb b = { data, (const uint8_t *)data + len }, sub, g, init, is;
    uint32_t f, wt; uint64_t v;
    int r;
    char **inits = NULL; size_t n_inits = 0, cap_inits = 0;
    struct pb ins[4096], outs[1024]; size_t n_ins = 0, n_outs = 0;

    memset(m, 0, sizeof(*m));
    while ((r = pb_next(&b, &f, &wt, &sub, &v)) > 0) {
        if (wt == 2 && f == 2) m->producer = pb_str(&sub);
        else if (wt == 2 && f == 4) m->domain = pb_str(&sub);
        else if (wt == 0 && f == 5) m->version = (int64_t)v;
        else if (wt == 2 && f == 6) m->doc = pb_str(&sub);
        else if (wt == 2 && f == 7) {
            g = sub;
            while ((r = pb_next(&g, &f, &wt, &sub, &v)) > 0) {
                if (wt != 2) continue;
                if (f == 2) { free(m->graph_name); m->graph_name = pb_str(&sub); }
                else if (f == 5) {                       /* initializer: TensorProto.name = 8 */
                    init = sub;
                    while ((r = pb_next(&init, &f, &wt, &is, &v)) > 0)
                        if (f == 8 && wt == 2) {
                            if (n_inits == cap_inits) {
                                cap_inits = cap_inits ? cap_inits * 2 : 256;
                                inits = realloc(inits, cap_inits * sizeof(*inits));
                            }
                            inits[n_inits++] = pb_str(&is);
                        }
                } else if (f == 11 && n_ins < 4096) ins[n_ins++] = sub;
                else if (f == 12 && n_outs < 1024) outs[n_outs++] = sub;
            }
        }
    }
    if (r < 0) { snprintf(err, ERRLEN, "malformed ONNX model (protobuf parse error)"); goto fail; }

    m->in = xcalloc(n_ins, sizeof(*m->in));
    m->out = xcalloc(n_outs, sizeof(*m->out));
    for (size_t i = 0; i < n_ins; i++) {
        struct iodesc d;
        if (parse_valueinfo(ins[i], &d) < 0) { snprintf(err, ERRLEN, "malformed graph input"); goto fail; }
        int is_init = 0;
        for (size_t k = 0; k < n_inits && !is_init; k++) is_init = !strcmp(inits[k], d.name);
        if (is_init) {
            free(d.name);
            for (uint32_t k = 0; k < d.rank; k++) free(d.dim_params[k]);
            continue;
        }
        m->in[m->n_in++] = d;
    }
    for (size_t i = 0; i < n_outs; i++)
        if (parse_valueinfo(outs[i], &m->out[m->n_out++]) < 0) {
            snprintf(err, ERRLEN, "malformed graph output"); goto fail;
        }
    for (size_t k = 0; k < n_inits; k++) free(inits[k]);
    free(inits);
    if (!m->producer) m->producer = xstrndup("", 0);
    if (!m->domain) m->domain = xstrndup("", 0);
    if (!m->graph_name) m->graph_name = xstrndup("", 0);
    if (!m->doc) m->doc = xstrndup("", 0);
    return 0;
fail:
    for (size_t k = 0; k < n_inits; k++) free(inits[k]);
    free(inits);
    free_meta(m);
    return -1;
}

/* ------------------------------------------------------------------ objects */
struct tensor {
    char *name;
    uint32_t elem_type, rank;
    int64_t dims[DXOI_MAX_RANK];
    void *data;
    size_t nbytes;
    void (*release)(void *handle);  /* frees data when set */
    void *handle;
};

static void tensor_clear(struct tensor *t)
{
    if (t->release) t->release(t->handle);
    else if (t->handle) free(t->handle);
    free(t->name);
    memset(t, 0, sizeof(*t));
}

struct model {
    uint32_t id;
    uint64_t owner;
    int refs;               /* sessions keep the model (bytes are needed for OpenVINO reshapes) */
    void *bytes;
    size_t len;
    struct model_meta meta;
    struct model *next;
};

struct override { char *name; int64_t value; };

struct backend;
struct session {
    uint32_t id;
    uint64_t owner;
    struct backend *be;
    struct model *model;
    struct override *ovr;
    uint32_t n_ovr;
    void *impl;
    struct session *next;
};

struct backend {
    const char *name;
    char device[256];
    int (*init)(struct backend *be, char *err);
    int (*create)(struct backend *be, struct session *s, char *err);
    int (*run)(struct backend *be, struct session *s, uint32_t n_in, struct tensor *in,
               uint32_t n_out, struct tensor *out, char *err);
    void (*destroy)(struct backend *be, struct session *s);
    const char *ov_device;  /* OpenVINO device name */
};

/* ------------------------------------------------------------------ ONNX Runtime backend */
static const OrtApi *ort;
static OrtEnv *ort_env;
static OrtMemoryInfo *ort_cpu_mem;

#define ORT_CHECK(expr) do { OrtStatus *st_ = (expr); if (st_) { \
    snprintf(err, ERRLEN, "%s: %s", #expr, ort->GetErrorMessage(st_)); ort->ReleaseStatus(st_); goto fail; } } while (0)

static void cuda_device_name(char *out, size_t len)
{
    typedef int (*cuInit_t)(unsigned);
    typedef int (*cuDeviceGet_t)(int *, int);
    typedef int (*cuDeviceGetName_t)(char *, int, int);
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    int dev;
    snprintf(out, len, "CUDA device 0");
    if (!lib) return;
    cuInit_t init = (cuInit_t)dlsym(lib, "cuInit");
    cuDeviceGet_t get = (cuDeviceGet_t)dlsym(lib, "cuDeviceGet");
    cuDeviceGetName_t name = (cuDeviceGetName_t)dlsym(lib, "cuDeviceGetName");
    if (init && get && name && !init(0) && !get(&dev, 0)) name(out, (int)len, dev);
    dlclose(lib);
}

static int ort_init_common(char *err)
{
    if (ort) return 0;
    const OrtApiBase *base = OrtGetApiBase();
    ort = base->GetApi(ORT_API_VERSION);
    if (!ort) { snprintf(err, ERRLEN, "ONNX Runtime %s does not provide API %d", base->GetVersionString(), ORT_API_VERSION); return -1; }
    ORT_CHECK(ort->CreateEnv(g_verbose > 2 ? ORT_LOGGING_LEVEL_VERBOSE : g_verbose > 1 ? ORT_LOGGING_LEVEL_INFO : ORT_LOGGING_LEVEL_WARNING,
                             "dxo-inferd", &ort_env));
    ORT_CHECK(ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &ort_cpu_mem));
    return 0;
fail:
    ort = NULL;
    return -1;
}

static int ort_has_provider(const char *name)
{
    char **list; int n, found = 0;
    if (ort->GetAvailableProviders(&list, &n)) return 0;
    for (int i = 0; i < n; i++) found |= !strcmp(list[i], name);
    OrtStatus *st = ort->ReleaseAvailableProviders(list, n);
    if (st) ort->ReleaseStatus(st);
    return found;
}

static int ort_cuda_init(struct backend *be, char *err)
{
    if (ort_init_common(err)) return -1;
    if (!ort_has_provider("CUDAExecutionProvider")) {
        snprintf(err, ERRLEN, "ONNX Runtime %s was built without CUDA (install onnxruntime-cuda)", OrtGetApiBase()->GetVersionString());
        return -1;
    }
    if (access("/proc/driver/nvidia/gpus", F_OK)) { snprintf(err, ERRLEN, "no NVIDIA kernel driver"); return -1; }
    /* Arch's libonnxruntime_providers_cuda.so (1.29.0-3) calls cuDNN but lacks a DT_NEEDED entry
     * for it ("undefined symbol: cudnnGetConvolutionBackwardDataAlgorithm_v7"): make cuDNN's
     * symbols global before ONNX Runtime opens the provider. Harmless where it is linked properly. */
    if (!dlopen("libcudnn.so.9", RTLD_NOW | RTLD_GLOBAL))
        logmsg("note: cannot preload libcudnn.so.9 (%s)", dlerror());
    cuda_device_name(be->device, sizeof(be->device));
    return 0;
}

static int ort_cpu_init(struct backend *be, char *err)
{
    if (ort_init_common(err)) return -1;
    snprintf(be->device, sizeof(be->device), "CPU (%ld threads)", sysconf(_SC_NPROCESSORS_ONLN));
    return 0;
}

static void *onnx_fix_convtranspose(const void *bytes, size_t len, size_t *out_len);

static int ort_create(struct backend *be, struct session *s, char *err)
{
    OrtSessionOptions *so = NULL;
    OrtCUDAProviderOptionsV2 *cuda = NULL;
    OrtSession *sess = NULL;
    ORT_CHECK(ort->CreateSessionOptions(&so));
    ORT_CHECK(ort->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
    /* DXO_INFERD_ORT_PROFILE=<path prefix>: ONNX Runtime writes per-node timings (JSON) there. */
    if (getenv("DXO_INFERD_ORT_PROFILE") && *getenv("DXO_INFERD_ORT_PROFILE"))
        ORT_CHECK(ort->EnableProfiling(so, getenv("DXO_INFERD_ORT_PROFILE")));
    for (uint32_t i = 0; i < s->n_ovr; i++)
        ORT_CHECK(ort->AddFreeDimensionOverrideByName(so, s->ovr[i].name, s->ovr[i].value));
    if (!strcmp(be->name, "cuda")) {
        /* DXO_INFERD_CUDA_OPTIONS="key=value,key=value" overrides ONNX Runtime CUDA EP options. */
        const char *keys[16], *vals[16];
        char *opt = getenv("DXO_INFERD_CUDA_OPTIONS") ? strdup(getenv("DXO_INFERD_CUDA_OPTIONS")) : NULL;
        int n = 0;
        keys[n] = "device_id"; vals[n++] = "0";
        keys[n] = "cudnn_conv_algo_search"; vals[n++] = "EXHAUSTIVE";
        keys[n] = "cudnn_conv_use_max_workspace"; vals[n++] = "1";
        keys[n] = "do_copy_in_default_stream"; vals[n++] = "1";
        /* NHWC convolutions use the tensor cores without per-layer transposes: 1024^2 8-layer
         * conv net on an RTX 5060 Laptop: fp32 134 -> 120 ms, fp16 74 -> 52 ms. */
        keys[n] = "prefer_nhwc"; vals[n++] = "1";
        /* The GPU is shared with PhotoLab's D3D12 engine: grow the arena only as needed. */
        keys[n] = "arena_extend_strategy"; vals[n++] = "kSameAsRequested";
        for (char *tok = opt ? strtok(opt, ",") : NULL; tok && n < 16; tok = strtok(NULL, ",")) {
            char *eq = strchr(tok, '=');
            if (!eq) continue;
            *eq = 0; keys[n] = tok; vals[n++] = eq + 1;
        }
        OrtStatus *st;
        ORT_CHECK(ort->CreateCUDAProviderOptions(&cuda));
        st = ort->UpdateCUDAProviderOptions(cuda, keys, vals, n);
        free(opt);
        if (st) { snprintf(err, ERRLEN, "CUDA options: %s", ort->GetErrorMessage(st)); ort->ReleaseStatus(st); goto fail; }
        ORT_CHECK(ort->SessionOptionsAppendExecutionProvider_CUDA_V2(so, cuda));
    }
    {
        /* CUDA: rewrite auto_pad=SAME ConvTranspose nodes, which the CUDA EP leaves to the CPU. */
        size_t fixed_len = 0;
        void *fixed = !strcmp(be->name, "cuda") ? onnx_fix_convtranspose(s->model->bytes, s->model->len, &fixed_len) : NULL;
        OrtStatus *st = ort->CreateSessionFromArray(ort_env, fixed ? fixed : s->model->bytes, fixed ? fixed_len : s->model->len,
                                                    so, &sess);
        free(fixed);
        if (st) { snprintf(err, ERRLEN, "CreateSessionFromArray: %s", ort->GetErrorMessage(st)); ort->ReleaseStatus(st); goto fail; }
    }
    s->impl = sess;
    if (cuda) ort->ReleaseCUDAProviderOptions(cuda);
    ort->ReleaseSessionOptions(so);
    return 0;
fail:
    if (cuda) ort->ReleaseCUDAProviderOptions(cuda);
    if (so) ort->ReleaseSessionOptions(so);
    return -1;
}

static void ort_release_value(void *v) { ort->ReleaseValue(v); }

static int ort_run(struct backend *be, struct session *s, uint32_t n_in, struct tensor *in,
                   uint32_t n_out, struct tensor *out, char *err)
{
    OrtValue **iv = xcalloc(n_in, sizeof(*iv)), **ov = xcalloc(n_out, sizeof(*ov));
    const char **in_names = xcalloc(n_in, sizeof(*in_names)), **out_names = xcalloc(n_out, sizeof(*out_names));
    OrtTensorTypeAndShapeInfo *info = NULL;
    int ret = -1;
    (void)be;
    for (uint32_t i = 0; i < n_in; i++) {
        in_names[i] = in[i].name;
        ORT_CHECK(ort->CreateTensorWithDataAsOrtValue(ort_cpu_mem, in[i].data, in[i].nbytes, in[i].dims,
                                                      in[i].rank, in[i].elem_type, &iv[i]));
    }
    for (uint32_t i = 0; i < n_out; i++) out_names[i] = out[i].name;
    ORT_CHECK(ort->Run(s->impl, NULL, in_names, (const OrtValue *const *)iv, n_in, out_names, n_out, ov));
    for (uint32_t i = 0; i < n_out; i++) {
        size_t rank, count;
        ONNXTensorElementDataType type;
        ORT_CHECK(ort->GetTensorTypeAndShape(ov[i], &info));
        ORT_CHECK(ort->GetDimensionsCount(info, &rank));
        if (rank > DXOI_MAX_RANK) { snprintf(err, ERRLEN, "output rank %zu too large", rank); goto fail; }
        ORT_CHECK(ort->GetDimensions(info, out[i].dims, rank));
        ORT_CHECK(ort->GetTensorElementType(info, &type));
        ORT_CHECK(ort->GetTensorShapeElementCount(info, &count));
        ort->ReleaseTensorTypeAndShapeInfo(info); info = NULL;
        out[i].rank = (uint32_t)rank;
        out[i].elem_type = type;
        out[i].nbytes = count * dxoi_elem_size(type);
        ORT_CHECK(ort->GetTensorMutableData(ov[i], &out[i].data));
        out[i].release = ort_release_value;
        out[i].handle = ov[i];
        ov[i] = NULL;
    }
    ret = 0;
fail:
    if (info) ort->ReleaseTensorTypeAndShapeInfo(info);
    for (uint32_t i = 0; i < n_in; i++) if (iv[i]) ort->ReleaseValue(iv[i]);
    for (uint32_t i = 0; i < n_out; i++) if (ov[i]) ort->ReleaseValue(ov[i]);
    free(iv); free(ov); free(in_names); free(out_names);
    return ret;
}

static void ort_destroy(struct backend *be, struct session *s)
{
    (void)be;
    if (s->impl && getenv("DXO_INFERD_ORT_PROFILE") && *getenv("DXO_INFERD_ORT_PROFILE")) {
        OrtAllocator *alloc;
        char *file = NULL;
        if (!ort->GetAllocatorWithDefaultOptions(&alloc) && !ort->SessionEndProfiling(s->impl, alloc, &file) && file) {
            logmsg("ONNX Runtime profile written to %s", file);
            alloc->Free(alloc, file);
        }
    }
    if (s->impl) ort->ReleaseSession(s->impl);
    s->impl = NULL;
}

/* ------------------------------------------------------------------ OpenVINO backend */
#ifdef HAVE_OPENVINO
static ov_core_t *ov_core;

struct ov_compiled_entry {
    int64_t key[DXOI_MAX_RANK * 4];  /* concatenated input dims of this compilation */
    uint32_t key_len;
    ov_compiled_model_t *compiled;
    ov_infer_request_t *req;
    struct ov_compiled_entry *next;
};

struct ov_session {
    pthread_mutex_t lock;          /* an infer request is not thread-safe */
    struct ov_compiled_entry *entries;
    int static_shapes;             /* NPU: compile per concrete input shape */
};

#define OV_CHECK(expr) do { ov_status_e st_ = (expr); if (st_ != OK) { \
    snprintf(err, ERRLEN, "%s: %s (%s)", #expr, ov_get_error_info(st_), ov_get_last_err_msg()); goto fail; } } while (0)

static int ov_elem_to_onnx(ov_element_type_e t)
{
    switch (t) {
    case F32: return DXOI_FLOAT; case F16: return DXOI_FLOAT16; case F64: return DXOI_DOUBLE;
    case U8: return DXOI_UINT8; case I8: return DXOI_INT8; case U16: return DXOI_UINT16;
    case I16: return DXOI_INT16; case I32: return DXOI_INT32; case I64: return DXOI_INT64;
    case U32: return DXOI_UINT32; case U64: return DXOI_UINT64; case BOOLEAN: return DXOI_BOOL;
    default: return 0;
    }
}

static int onnx_to_ov_elem(uint32_t t, ov_element_type_e *o)
{
    switch (t) {
    case DXOI_FLOAT: *o = F32; return 0; case DXOI_FLOAT16: *o = F16; return 0; case DXOI_DOUBLE: *o = F64; return 0;
    case DXOI_UINT8: *o = U8; return 0; case DXOI_INT8: *o = I8; return 0; case DXOI_UINT16: *o = U16; return 0;
    case DXOI_INT16: *o = I16; return 0; case DXOI_INT32: *o = I32; return 0; case DXOI_INT64: *o = I64; return 0;
    case DXOI_UINT32: *o = U32; return 0; case DXOI_UINT64: *o = U64; return 0; case DXOI_BOOL: *o = BOOLEAN; return 0;
    default: return -1;
    }
}

static int ov_init(struct backend *be, char *err)
{
    char *name = NULL;
    ov_available_devices_t devs = {0};
    int found = 0;
    if (!ov_core) OV_CHECK(ov_core_create(&ov_core));
    OV_CHECK(ov_core_get_available_devices(ov_core, &devs));
    for (size_t i = 0; i < devs.size; i++) found |= !strncmp(devs.devices[i], be->ov_device, strlen(be->ov_device));
    ov_available_devices_free(&devs);
    if (!found) { snprintf(err, ERRLEN, "OpenVINO device %s not available (plugin or driver missing)", be->ov_device); return -1; }
    if (ov_core_get_property(ov_core, be->ov_device, "FULL_DEVICE_NAME", &name) == OK && name) {
        snprintf(be->device, sizeof(be->device), "%s", name);
        ov_free(name);
    } else snprintf(be->device, sizeof(be->device), "%s", be->ov_device);
    /* Compiled-model cache: NPU compilation in particular takes seconds per network/shape. */
    const char *cache = getenv("DXO_INFERD_CACHE");
    if (cache && *cache) {
        mkdir(cache, 0700);
        ov_core_set_property(ov_core, be->ov_device, "CACHE_DIR", cache);
    }
    return 0;
fail:
    return -1;
}

static int ov_create(struct backend *be, struct session *s, char *err)
{
    struct ov_session *o = xcalloc(1, sizeof(*o));
    pthread_mutex_init(&o->lock, NULL);
    o->static_shapes = !strcmp(be->ov_device, "NPU");
    s->impl = o;
    (void)err;
    return 0;
}

static ov_compiled_model_t *ov_compile_for(struct backend *be, struct session *s, uint32_t n_in,
                                           struct tensor *in, char *err)
{
    ov_model_t *model = NULL;
    ov_compiled_model_t *compiled = NULL;
    ov_partial_shape_t *ps = NULL;
    const char **names = NULL;
    uint32_t n_ps = 0;
    struct ov_session *o = s->impl;
    double t0 = now_ms();

    OV_CHECK(ov_core_read_model_from_memory_buffer(ov_core, s->model->bytes, s->model->len, NULL, &model));
    /* Fix free dimensions: session overrides first, then (NPU) the actual input shapes. */
    names = xcalloc(n_in, sizeof(*names));
    ps = xcalloc(n_in, sizeof(*ps));
    for (uint32_t i = 0; i < n_in; i++) {
        const struct iodesc *d = NULL;
        int64_t dims[DXOI_MAX_RANK];
        int needs = 0;
        for (uint32_t k = 0; k < s->model->meta.n_in; k++)
            if (!strcmp(s->model->meta.in[k].name, in[i].name)) d = &s->model->meta.in[k];
        if (!d || d->rank != in[i].rank) continue;
        for (uint32_t k = 0; k < d->rank; k++) {
            dims[k] = d->dims[k];
            if (dims[k] < 0)
                for (uint32_t j = 0; j < s->n_ovr; j++)
                    if (d->dim_params[k] && !strcmp(d->dim_params[k], s->ovr[j].name)) dims[k] = s->ovr[j].value;
            if (dims[k] < 0 && o->static_shapes) dims[k] = in[i].dims[k];
            needs |= dims[k] != d->dims[k];
        }
        if (!needs) continue;
        ov_dimension_t ovd[DXOI_MAX_RANK];
        ov_rank_t rank = { d->rank, d->rank };
        for (uint32_t k = 0; k < d->rank; k++) { ovd[k].min = dims[k] < 0 ? 0 : dims[k]; ovd[k].max = dims[k] < 0 ? -1 : dims[k]; }
        OV_CHECK(ov_partial_shape_create_dynamic(rank, ovd, &ps[n_ps]));
        names[n_ps++] = d->name;
    }
    if (n_ps) OV_CHECK(ov_model_reshape(model, names, ps, n_ps));
    if (!strcmp(be->ov_device, "CPU"))
        OV_CHECK(ov_core_compile_model(ov_core, model, be->ov_device, 2, &compiled, "PERFORMANCE_HINT", "LATENCY"));
    else
        OV_CHECK(ov_core_compile_model(ov_core, model, be->ov_device, 2, &compiled, "PERFORMANCE_HINT", "LATENCY"));
    logmsg("compiled model %u for %s in %.0f ms", s->model->id, be->ov_device, now_ms() - t0);
fail:
    for (uint32_t i = 0; i < n_ps; i++) ov_partial_shape_free(&ps[i]);
    free(ps); free(names);
    if (model) ov_model_free(model);
    return compiled;
}

static int ov_run(struct backend *be, struct session *s, uint32_t n_in, struct tensor *in,
                  uint32_t n_out, struct tensor *out, char *err)
{
    struct ov_session *o = s->impl;
    struct ov_compiled_entry *e;
    ov_tensor_t **ovt = xcalloc(n_in, sizeof(*ovt));
    int ret = -1;
    int64_t key[DXOI_MAX_RANK * 4];
    uint32_t key_len = 0;

    pthread_mutex_lock(&o->lock);
    if (o->static_shapes)
        for (uint32_t i = 0; i < n_in; i++)
            for (uint32_t k = 0; k < in[i].rank && key_len < DXOI_MAX_RANK * 4; k++) key[key_len++] = in[i].dims[k];
    for (e = o->entries; e; e = e->next)
        if (e->key_len == key_len && !memcmp(e->key, key, key_len * sizeof(*key))) break;
    if (!e) {
        e = xcalloc(1, sizeof(*e));
        memcpy(e->key, key, key_len * sizeof(*key));
        e->key_len = key_len;
        if (!(e->compiled = ov_compile_for(be, s, n_in, in, err))) { free(e); e = NULL; goto fail; }
        OV_CHECK(ov_compiled_model_create_infer_request(e->compiled, &e->req));
        e->next = o->entries;
        o->entries = e;
    }
    for (uint32_t i = 0; i < n_in; i++) {
        ov_shape_t shape;
        ov_element_type_e et;
        if (onnx_to_ov_elem(in[i].elem_type, &et)) { snprintf(err, ERRLEN, "unsupported input type %u", in[i].elem_type); goto fail; }
        OV_CHECK(ov_shape_create(in[i].rank, in[i].dims, &shape));
        ov_status_e st = ov_tensor_create_from_host_ptr(et, shape, in[i].data, &ovt[i]);
        ov_shape_free(&shape);
        OV_CHECK(st);
        OV_CHECK(ov_infer_request_set_tensor(e->req, in[i].name, ovt[i]));
    }
    OV_CHECK(ov_infer_request_infer(e->req));
    for (uint32_t i = 0; i < n_out; i++) {
        ov_tensor_t *t = NULL;
        ov_shape_t shape;
        ov_element_type_e et;
        void *data;
        size_t size;
        OV_CHECK(ov_infer_request_get_tensor(e->req, out[i].name, &t));
        ov_status_e st = ov_tensor_get_shape(t, &shape);
        if (st == OK) st = ov_tensor_get_element_type(t, &et);
        if (st == OK) st = ov_tensor_data(t, &data);
        if (st == OK) st = ov_tensor_get_byte_size(t, &size);
        if (st != OK) { ov_tensor_free(t); OV_CHECK(st); }
        out[i].rank = (uint32_t)shape.rank;
        for (int64_t k = 0; k < shape.rank && k < DXOI_MAX_RANK; k++) out[i].dims[k] = shape.dims[k];
        ov_shape_free(&shape);
        out[i].elem_type = ov_elem_to_onnx(et);
        /* Copy out: the request's output buffer is reused by the next inference. */
        out[i].handle = malloc(size ? size : 1);
        memcpy(out[i].handle, data, size);
        out[i].data = out[i].handle;
        out[i].nbytes = size;
        ov_tensor_free(t);
    }
    ret = 0;
fail:
    pthread_mutex_unlock(&o->lock);
    for (uint32_t i = 0; i < n_in; i++) if (ovt[i]) ov_tensor_free(ovt[i]);
    free(ovt);
    return ret;
}

static void ov_destroy(struct backend *be, struct session *s)
{
    struct ov_session *o = s->impl;
    (void)be;
    if (!o) return;
    while (o->entries) {
        struct ov_compiled_entry *e = o->entries;
        o->entries = e->next;
        if (e->req) ov_infer_request_free(e->req);
        if (e->compiled) ov_compiled_model_free(e->compiled);
        free(e);
    }
    pthread_mutex_destroy(&o->lock);
    free(o);
    s->impl = NULL;
}
#endif

static struct backend backends[] = {
    { .name = "cuda", .init = ort_cuda_init, .create = ort_create, .run = ort_run, .destroy = ort_destroy },
#ifdef HAVE_OPENVINO
    { .name = "gpu", .init = ov_init, .create = ov_create, .run = ov_run, .destroy = ov_destroy, .ov_device = "GPU" },
    { .name = "npu", .init = ov_init, .create = ov_create, .run = ov_run, .destroy = ov_destroy, .ov_device = "NPU" },
    { .name = "ov-cpu", .init = ov_init, .create = ov_create, .run = ov_run, .destroy = ov_destroy, .ov_device = "CPU" },
#endif
    { .name = "cpu", .init = ort_cpu_init, .create = ort_create, .run = ort_run, .destroy = ort_destroy },
};
#define N_BACKENDS (sizeof(backends) / sizeof(backends[0]))

static int self_test(struct backend *be, char *err);

/* `names`: a backend or a comma-separated preference list ("auto" = gpu,cuda,npu,ov-cpu,cpu).
 * With `test`, a backend must also pass the self-test to be chosen. */
static struct backend *find_backend(const char *names, int test, char *err)
{
    char list[256], *save = NULL;
    snprintf(list, sizeof(list), "%s", strcmp(names, "auto") ? names : "gpu,cuda,npu,ov-cpu,cpu");
    for (char *name = strtok_r(list, ",", &save); name; name = strtok_r(NULL, ",", &save)) {
        struct backend *be = NULL;
        for (size_t i = 0; i < N_BACKENDS && !be; i++) if (!strcmp(name, backends[i].name)) be = &backends[i];
        if (!be) { snprintf(err, ERRLEN, "unknown backend '%s'", name); logmsg("%s", err); continue; }
        if (be->init(be, err)) { logmsg("backend %s unavailable: %s", name, err); continue; }
        if (test && self_test(be, err)) continue;
        return be;
    }
    return NULL;
}

/* ------------------------------------------------------------------ object registry */
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static struct model *g_models;
static struct session *g_sessions;
static uint32_t g_next_id = 1;
static struct backend *g_backend;
static struct backend *g_cpu_backend;  /* sessions created with DXOI_SESSION_CPU */

struct client { uint64_t token; int conns; struct client *next; };
static struct client *g_clients;

static void model_unref_locked(struct model *m)
{
    if (--m->refs > 0) return;
    for (struct model **pp = &g_models; *pp; pp = &(*pp)->next)
        if (*pp == m) { *pp = m->next; break; }
    free(m->bytes);
    free_meta(&m->meta);
    free(m);
}

static void session_free(struct session *s)
{
    s->be->destroy(s->be, s);
    for (uint32_t i = 0; i < s->n_ovr; i++) free(s->ovr[i].name);
    free(s->ovr);
    pthread_mutex_lock(&g_lock);
    model_unref_locked(s->model);
    pthread_mutex_unlock(&g_lock);
    free(s);
}

/* Last connection of a client (one PhotoLab process) closed: drop everything it created. */
static void client_disconnect(uint64_t token)
{
    struct session *dead = NULL;
    int nm = 0, ns = 0;
    pthread_mutex_lock(&g_lock);
    for (struct client **pp = &g_clients; *pp; pp = &(*pp)->next) {
        struct client *c = *pp;
        if (c->token != token) continue;
        if (--c->conns > 0) { pthread_mutex_unlock(&g_lock); return; }
        *pp = c->next;
        free(c);
        break;
    }
    for (struct session **pp = &g_sessions; *pp;) {
        struct session *s = *pp;
        if (s->owner == token) { *pp = s->next; s->next = dead; dead = s; ns++; }
        else pp = &s->next;
    }
    for (struct model *m = g_models, *next; m; m = next) {
        next = m->next;
        if (m->owner == token && m->refs > 0 && m->id) { m->id = 0; nm++; model_unref_locked(m); }
    }
    pthread_mutex_unlock(&g_lock);
    while (dead) { struct session *n = dead->next; session_free(dead); dead = n; }
    if (nm || ns) logmsg("client %016llx gone: released %d models, %d sessions", (unsigned long long)token, nm, ns);
}

/* ------------------------------------------------------------------ connection I/O */
struct conn { int fd; uint64_t token; };

static int read_all(int fd, void *buf, size_t n)
{
    char *p = buf;
    while (n) {
        ssize_t r = read(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        p += r; n -= r;
    }
    return 0;
}

static int write_all(int fd, const void *buf, size_t n)
{
    const char *p = buf;
    while (n) {
        ssize_t r = send(fd, p, n, MSG_NOSIGNAL);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        p += r; n -= r;
    }
    return 0;
}

/* Request payload reader over an in-memory buffer (tensor data is read in place). */
struct rd { const uint8_t *p, *end; int bad; };
static const void *rd_bytes(struct rd *r, size_t n)
{
    if (r->bad || (size_t)(r->end - r->p) < n) { r->bad = 1; return NULL; }
    const void *p = r->p; r->p += n; return p;
}
static uint32_t rd_u32(struct rd *r) { uint32_t v = 0; const void *p = rd_bytes(r, 4); if (p) memcpy(&v, p, 4); return v; }
static uint64_t rd_u64(struct rd *r) { uint64_t v = 0; const void *p = rd_bytes(r, 8); if (p) memcpy(&v, p, 8); return v; }
static char *rd_str(struct rd *r)
{
    uint32_t n = rd_u32(r);
    const char *p = rd_bytes(r, n);
    return p ? xstrndup(p, n) : NULL;
}

/* Response builder. */
struct wr { uint8_t *buf; size_t len, cap; };
static void *wr_reserve(struct wr *w, size_t n)
{
    if (w->len + n > w->cap) {
        w->cap = (w->len + n) * 2 + 256;
        w->buf = realloc(w->buf, w->cap);
        if (!w->buf) abort();
    }
    void *p = w->buf + w->len; w->len += n; return p;
}
static void wr_u32(struct wr *w, uint32_t v) { memcpy(wr_reserve(w, 4), &v, 4); }
static void wr_u64(struct wr *w, uint64_t v) { memcpy(wr_reserve(w, 8), &v, 8); }
static void wr_str(struct wr *w, const char *s)
{
    uint32_t n = s ? (uint32_t)strlen(s) : 0;
    wr_u32(w, n);
    if (n) memcpy(wr_reserve(w, n), s, n);
}
static void wr_iodesc(struct wr *w, const struct iodesc *d)
{
    wr_str(w, d->name);
    wr_u32(w, d->elem_type);
    wr_u32(w, d->rank);
    for (uint32_t k = 0; k < d->rank; k++) wr_u64(w, (uint64_t)d->dims[k]);
}

static int send_response(int fd, uint32_t status, const void *payload, size_t len)
{
    uint8_t hdr[12];
    uint64_t l = len;
    memcpy(hdr, &status, 4);
    memcpy(hdr + 4, &l, 8);
    if (write_all(fd, hdr, sizeof(hdr))) return -1;
    return len ? write_all(fd, payload, len) : 0;
}
static int send_error(int fd, const char *msg)
{
    logmsg("error: %s", msg);
    return send_response(fd, 1, msg, strlen(msg));
}

static struct session *find_session(uint32_t id)
{
    struct session *s;
    pthread_mutex_lock(&g_lock);
    for (s = g_sessions; s && s->id != id; s = s->next) ;
    pthread_mutex_unlock(&g_lock);
    return s;
}

static int handle_run(struct conn *c, struct rd *r)
{
    char err[ERRLEN] = "";
    uint32_t sid = rd_u32(r), n_in = rd_u32(r), n_out = 0;
    struct tensor *in = NULL, *out = NULL;
    struct session *s = find_session(sid);
    int ret;
    double t0 = now_ms();

    if (!s) return send_error(c->fd, "RUN: unknown session");
    if (n_in > 256) return send_error(c->fd, "RUN: too many inputs");
    in = xcalloc(n_in, sizeof(*in));
    for (uint32_t i = 0; i < n_in && !r->bad; i++) {
        in[i].name = rd_str(r);
        in[i].elem_type = rd_u32(r);
        in[i].rank = rd_u32(r);
        if (in[i].rank > DXOI_MAX_RANK) { r->bad = 1; break; }
        for (uint32_t k = 0; k < in[i].rank; k++) in[i].dims[k] = (int64_t)rd_u64(r);
        in[i].nbytes = rd_u64(r);
        in[i].data = (void *)rd_bytes(r, in[i].nbytes);
        if (!r->bad) {
            uint64_t expect = dxoi_elem_size(in[i].elem_type);
            for (uint32_t k = 0; k < in[i].rank; k++) expect *= (uint64_t)in[i].dims[k];
            if (!in[i].name || expect != in[i].nbytes) r->bad = 1;
        }
    }
    if (!r->bad) n_out = rd_u32(r);
    if (n_out > 256) r->bad = 1;
    if (!r->bad) {
        out = xcalloc(n_out, sizeof(*out));
        for (uint32_t i = 0; i < n_out && !r->bad; i++) if (!(out[i].name = rd_str(r))) r->bad = 1;
    }
    if (r->bad) {
        ret = send_error(c->fd, "RUN: malformed request");
    } else if (s->be->run(s->be, s, n_in, in, n_out, out, err)) {
        ret = send_error(c->fd, err);
    } else {
        double t1 = now_ms();
        uint64_t total = 4;
        struct wr w = {0};
        for (uint32_t i = 0; i < n_out; i++)
            total += 4 + strlen(out[i].name) + 4 + 4 + 8ull * out[i].rank + 8 + out[i].nbytes;
        uint8_t hdr[12];
        uint32_t st = 0;
        memcpy(hdr, &st, 4); memcpy(hdr + 4, &total, 8);
        ret = write_all(c->fd, hdr, sizeof(hdr));
        wr_u32(&w, n_out);
        for (uint32_t i = 0; i < n_out && !ret; i++) {
            wr_str(&w, out[i].name);
            wr_u32(&w, out[i].elem_type);
            wr_u32(&w, out[i].rank);
            for (uint32_t k = 0; k < out[i].rank; k++) wr_u64(&w, (uint64_t)out[i].dims[k]);
            wr_u64(&w, out[i].nbytes);
            ret = write_all(c->fd, w.buf, w.len);
            w.len = 0;
            if (!ret && out[i].nbytes) ret = write_all(c->fd, out[i].data, out[i].nbytes);
        }
        free(w.buf);
        if (g_verbose) {
            char shape[128] = ""; size_t o = 0;
            for (uint32_t k = 0; n_in && k < in[0].rank && o < sizeof(shape) - 24; k++)
                o += snprintf(shape + o, sizeof(shape) - o, k ? "x%lld" : "%lld", (long long)in[0].dims[k]);
            logmsg("run session %u (%s) %s: inference %.1f ms, total %.1f ms", sid, s->model->meta.graph_name,
                   shape, t1 - t0, now_ms() - t0);
        }
    }
    for (uint32_t i = 0; i < n_in; i++) free(in[i].name);
    for (uint32_t i = 0; out && i < n_out; i++) tensor_clear(&out[i]);
    free(in); free(out);
    return ret;
}

static int handle_load_model(struct conn *c, struct rd *r)
{
    char err[ERRLEN] = "";
    uint64_t len = rd_u64(r);
    const void *bytes = rd_bytes(r, len);
    struct model *m;
    struct wr w = {0};
    int ret;
    if (!bytes) return send_error(c->fd, "LOAD_MODEL: malformed request");
    m = xcalloc(1, sizeof(*m));
    if (parse_model(bytes, len, &m->meta, err)) { free(m); return send_error(c->fd, err); }
    m->bytes = malloc(len);
    if (!m->bytes) { free_meta(&m->meta); free(m); return send_error(c->fd, "LOAD_MODEL: out of memory"); }
    memcpy(m->bytes, bytes, len);
    m->len = len;
    m->owner = c->token;
    m->refs = 1;
    pthread_mutex_lock(&g_lock);
    m->id = g_next_id++;
    m->next = g_models;
    g_models = m;
    pthread_mutex_unlock(&g_lock);

    wr_u32(&w, m->id);
    wr_str(&w, m->meta.producer); wr_str(&w, m->meta.domain);
    wr_str(&w, m->meta.graph_name); wr_str(&w, m->meta.doc);
    wr_u64(&w, (uint64_t)m->meta.version);
    wr_u32(&w, m->meta.n_in);
    for (uint32_t i = 0; i < m->meta.n_in; i++) wr_iodesc(&w, &m->meta.in[i]);
    wr_u32(&w, m->meta.n_out);
    for (uint32_t i = 0; i < m->meta.n_out; i++) wr_iodesc(&w, &m->meta.out[i]);
    if (g_verbose) {
        uint64_t h = 1469598103934665603ull;  /* FNV-1a: tells identical models apart in logs */
        for (size_t k = 0; k < len; k++) h = (h ^ ((const uint8_t *)bytes)[k]) * 1099511628211ull;
        logmsg("model %u: '%s' (%s), %zu bytes (fnv %016llx), %u inputs, %u outputs", m->id, m->meta.graph_name,
               m->meta.producer, len, (unsigned long long)h, m->meta.n_in, m->meta.n_out);
        for (int l = 0; l < 2; l++)
            for (uint32_t i = 0; i < (l ? m->meta.n_out : m->meta.n_in); i++) {
                const struct iodesc *d = l ? &m->meta.out[i] : &m->meta.in[i];
                char shape[160] = ""; size_t o = 0;
                for (uint32_t k = 0; k < d->rank && o < sizeof(shape) - 40; k++)
                    o += d->dims[k] >= 0 ? snprintf(shape + o, sizeof(shape) - o, " %lld", (long long)d->dims[k])
                                         : snprintf(shape + o, sizeof(shape) - o, " %s", d->dim_params[k] ? d->dim_params[k] : "?");
                logmsg("  %s %s type %u [%s ]", l ? "out" : "in ", d->name, d->elem_type, shape);
            }
    }
    ret = send_response(c->fd, 0, w.buf, w.len);
    free(w.buf);
    return ret;
}

static int handle_create_session(struct conn *c, struct rd *r)
{
    char err[ERRLEN] = "";
    uint32_t mid = rd_u32(r), flags = rd_u32(r), n = rd_u32(r);
    struct model *m;
    struct session *s;
    double t0 = now_ms();
    if (n > 64) return send_error(c->fd, "CREATE_SESSION: too many overrides");
    s = xcalloc(1, sizeof(*s));
    s->ovr = xcalloc(n, sizeof(*s->ovr));
    for (uint32_t i = 0; i < n && !r->bad; i++) {
        s->ovr[i].name = rd_str(r);
        s->ovr[i].value = (int64_t)rd_u64(r);
        s->n_ovr = i + 1;
    }
    pthread_mutex_lock(&g_lock);
    for (m = g_models; m && m->id != mid; m = m->next) ;
    if (m) m->refs++;
    pthread_mutex_unlock(&g_lock);
    if (r->bad || !m) {
        for (uint32_t i = 0; i < s->n_ovr; i++) free(s->ovr[i].name);
        free(s->ovr); free(s);
        if (m) { pthread_mutex_lock(&g_lock); model_unref_locked(m); pthread_mutex_unlock(&g_lock); }
        return send_error(c->fd, r->bad ? "CREATE_SESSION: malformed request" : "CREATE_SESSION: unknown model");
    }
    s->model = m;
    s->owner = c->token;
    s->be = g_backend;
    if (flags & DXOI_SESSION_CPU) {
        pthread_mutex_lock(&g_lock);
        if (!g_cpu_backend) {
            for (size_t i = 0; i < N_BACKENDS; i++)
                if (!strcmp(backends[i].name, "cpu") && !backends[i].init(&backends[i], err)) g_cpu_backend = &backends[i];
        }
        pthread_mutex_unlock(&g_lock);
        if (g_cpu_backend) s->be = g_cpu_backend;
    }
    if (s->be->create(s->be, s, err)) {
        session_free(s);
        return send_error(c->fd, err);
    }
    pthread_mutex_lock(&g_lock);
    s->id = g_next_id++;
    s->next = g_sessions;
    g_sessions = s;
    pthread_mutex_unlock(&g_lock);
    VLOG("session %u for model %u ('%s') on %s created in %.0f ms", s->id, m->id, m->meta.graph_name, s->be->name,
         now_ms() - t0);
    uint32_t id = s->id;
    return send_response(c->fd, 0, &id, 4);
}

static int handle_free(struct conn *c, struct rd *r, int is_session)
{
    uint32_t id = rd_u32(r);
    if (is_session) {
        struct session *s = NULL;
        pthread_mutex_lock(&g_lock);
        for (struct session **pp = &g_sessions; *pp; pp = &(*pp)->next)
            if ((*pp)->id == id) { s = *pp; *pp = s->next; break; }
        pthread_mutex_unlock(&g_lock);
        if (s) session_free(s);
    } else {
        pthread_mutex_lock(&g_lock);
        for (struct model *m = g_models; m; m = m->next)
            if (m->id == id) { m->id = 0; model_unref_locked(m); break; }
        pthread_mutex_unlock(&g_lock);
    }
    VLOG("freed %s %u", is_session ? "session" : "model", id);
    return send_response(c->fd, 0, NULL, 0);
}

static void *conn_thread(void *arg)
{
    struct conn *c = arg;
    uint8_t hdr[16];
    int hello = 0;
    while (!read_all(c->fd, hdr, sizeof(hdr))) {
        uint32_t magic, op;
        uint64_t len;
        memcpy(&magic, hdr, 4); memcpy(&op, hdr + 4, 4); memcpy(&len, hdr + 8, 8);
        if (magic != DXOI_MAGIC || len > (16ull << 30)) { logmsg("bad request header, closing connection"); break; }
        uint8_t *payload = malloc(len ? len : 1);
        if (!payload) { logmsg("cannot allocate %llu bytes", (unsigned long long)len); break; }
        if (read_all(c->fd, payload, len)) { free(payload); break; }
        struct rd r = { payload, payload + len, 0 };
        int ret;
        if (op == DXOI_HELLO) {
            uint32_t ver = rd_u32(&r);
            c->token = rd_u64(&r);
            uint32_t pid = rd_u32(&r);
            if (ver != DXOI_VERSION) { send_error(c->fd, "protocol version mismatch"); free(payload); break; }
            if (!hello) {
                struct client *cl;
                pthread_mutex_lock(&g_lock);
                for (cl = g_clients; cl && cl->token != c->token; cl = cl->next) ;
                if (!cl) {
                    cl = xcalloc(1, sizeof(*cl)); cl->token = c->token; cl->next = g_clients; g_clients = cl;
                    logmsg("client %016llx connected (Windows pid %u)", (unsigned long long)c->token, pid);
                }
                cl->conns++;
                pthread_mutex_unlock(&g_lock);
                hello = 1;
            }
            struct wr w = {0};
            wr_str(&w, g_backend->name);
            wr_str(&w, g_backend->device);
            ret = send_response(c->fd, 0, w.buf, w.len);
            free(w.buf);
        } else if (!hello) {
            ret = send_error(c->fd, "HELLO expected");
        } else switch (op) {
            case DXOI_LOAD_MODEL: ret = handle_load_model(c, &r); break;
            case DXOI_CREATE_SESSION: ret = handle_create_session(c, &r); break;
            case DXOI_RUN: ret = handle_run(c, &r); break;
            case DXOI_FREE_MODEL: ret = handle_free(c, &r, 0); break;
            case DXOI_FREE_SESSION: ret = handle_free(c, &r, 1); break;
            default: ret = send_error(c->fd, "unknown op");
        }
        free(payload);
        if (ret) break;
    }
    close(c->fd);
    if (hello) client_disconnect(c->token);
    free(c);
    return NULL;
}

/* protobuf writers (ONNX rewrite, self-test model) */
static void pb_varint_w(struct wr *w, uint64_t v) { do { uint8_t b = (v & 0x7f) | (v > 0x7f ? 0x80 : 0); memcpy(wr_reserve(w, 1), &b, 1); v >>= 7; } while (v); }
static void pb_key(struct wr *w, unsigned field, unsigned wt) { pb_varint_w(w, (uint64_t)field << 3 | wt); }
static void pb_bytes_w(struct wr *w, unsigned field, const void *p, size_t n) { pb_key(w, field, 2); pb_varint_w(w, n); if (n) memcpy(wr_reserve(w, n), p, n); }
static void pb_strf(struct wr *w, unsigned field, const char *s) { pb_bytes_w(w, field, s, strlen(s)); }

/* ------------------------------------------------------------------ ONNX rewrite for CUDA
 * ConvTranspose with auto_pad=SAME_UPPER/SAME_LOWER (what tf2onnx emits for TensorFlow's
 * conv2d_transpose, e.g. in DeepPRIME) is never placed on the CUDA EP ("may lead to asymmetric
 * padding"), so every such layer ran on the CPU with fp16<->fp32 casts around it. The padding
 * SAME implies only depends on kernel, stride, dilation and output_padding:
 *   total = (k - 1) * d + 1 + output_padding - stride        (output size = input * stride)
 * Even totals become explicit symmetric pads. Odd totals become symmetric pads of total/2 and a
 * Slice that drops the one extra element at the end (SAME_UPPER) or the start (SAME_LOWER). */
struct pbf { uint32_t field, wt; const uint8_t *start, *end; struct pb sub; uint64_t val; };
static int pb_next_f(struct pb *b, struct pbf *f)
{
    f->start = b->p;
    int r = pb_next(b, &f->field, &f->wt, &f->sub, &f->val);
    f->end = b->p;
    return r;
}
static void wr_raw(struct wr *w, const struct pbf *f) { memcpy(wr_reserve(w, f->end - f->start), f->start, f->end - f->start); }
/* repeated int64: one varint (wt 0) or a packed run (wt 2) */
static void pb_ints(const struct pbf *f, int64_t *out, int *n, int max)
{
    if (f->wt == 0) { if (*n < max) out[(*n)++] = (int64_t)f->val; return; }
    struct pb p = f->sub;
    uint64_t v;
    while (p.p < p.end && pb_varint(&p, &v)) if (*n < max) out[(*n)++] = (int64_t)v;
}
static int pb_streq(const struct pb *s, const char *str) { size_t n = strlen(str); return (size_t)(s->end - s->p) == n && !memcmp(s->p, str, n); }

struct ctinfo {
    int autopad;                 /* 1 SAME_UPPER, 2 SAME_LOWER */
    int has_output_shape, has_pads, has_kernel_shape;
    int64_t k[DXOI_MAX_RANK], st[DXOI_MAX_RANK], dil[DXOI_MAX_RANK], op[DXOI_MAX_RANK];
    int nk, nst, ndil, nop;
    struct pb weight;            /* name of input 1 */
};

static void *onnx_fix_convtranspose(const void *bytes, size_t len, size_t *out_len)
{
    struct pb b = { bytes, (const uint8_t *)bytes + len }, g;
    struct pbf f, nf, af;
    struct wr model = {0}, graph = {0}, extra = {0};
    int64_t opset = 0;
    int have_graph = 0, changed = 0, sliced = 0, r;
    struct { struct pb name; int64_t dims[DXOI_MAX_RANK]; int n; } inits[512];
    int n_inits = 0;

    /* pass 1: default-domain opset, the graph, initializer shapes */
    while ((r = pb_next_f(&b, &f)) > 0) {
        if (f.field == 8 && f.wt == 2) {
            struct pb o = f.sub; struct pbf of; int dflt = 1; int64_t ver = 0;
            while (pb_next_f(&o, &of) > 0) {
                if (of.field == 1 && of.wt == 2 && of.sub.end > of.sub.p) dflt = 0;
                if (of.field == 2 && of.wt == 0) ver = (int64_t)of.val;
            }
            if (dflt) opset = ver;
        } else if (f.field == 7 && f.wt == 2) { g = f.sub; have_graph = 1; }
    }
    if (r < 0 || !have_graph) return NULL;
    struct pb gp = g;
    while (pb_next_f(&gp, &f) > 0) {
        if (f.field != 5 || f.wt != 2 || n_inits >= 512) continue;
        struct pb t = f.sub; struct pbf tf;
        inits[n_inits].n = 0;
        inits[n_inits].name = (struct pb){0};
        while (pb_next_f(&t, &tf) > 0) {
            if (tf.field == 1) pb_ints(&tf, inits[n_inits].dims, &inits[n_inits].n, DXOI_MAX_RANK);
            else if (tf.field == 8 && tf.wt == 2) inits[n_inits].name = tf.sub;
        }
        if (inits[n_inits].name.p) n_inits++;
    }

    /* pass 2: copy the graph, rewriting qualifying ConvTranspose nodes */
    gp = g;
    while (pb_next_f(&gp, &f) > 0) {
        if (f.field != 1 || f.wt != 2) { wr_raw(&graph, &f); continue; }
        struct pb n = f.sub;
        struct ctinfo ci = {0};
        int is_ct = 0, n_in = 0;
        struct pb out0 = {0};
        while (pb_next_f(&n, &nf) > 0) {
            if (nf.field == 4 && nf.wt == 2) is_ct = pb_streq(&nf.sub, "ConvTranspose");
            else if (nf.field == 7 && nf.wt == 2 && nf.sub.end > nf.sub.p) is_ct = -1;  /* non-default domain */
            else if (nf.field == 1 && nf.wt == 2) { if (n_in++ == 1) ci.weight = nf.sub; }
            else if (nf.field == 2 && nf.wt == 2 && !out0.p) out0 = nf.sub;
            else if (nf.field == 5 && nf.wt == 2) {
                struct pb a = nf.sub, name = {0}, sval = {0};
                struct pbf ints[16]; int ni = 0;
                while (pb_next_f(&a, &af) > 0) {
                    if (af.field == 1 && af.wt == 2) name = af.sub;
                    else if (af.field == 4 && af.wt == 2) sval = af.sub;
                    else if (af.field == 8 && ni < 16) ints[ni++] = af;
                }
                if (!name.p) continue;
                if (pb_streq(&name, "auto_pad")) ci.autopad = pb_streq(&sval, "SAME_UPPER") ? 1 : pb_streq(&sval, "SAME_LOWER") ? 2 : 0;
                else if (pb_streq(&name, "output_shape")) ci.has_output_shape = 1;
                else if (pb_streq(&name, "pads")) ci.has_pads = 1;
                for (int i = 0; i < ni; i++) {
                    if (pb_streq(&name, "kernel_shape")) { pb_ints(&ints[i], ci.k, &ci.nk, DXOI_MAX_RANK); ci.has_kernel_shape = 1; }
                    else if (pb_streq(&name, "strides")) pb_ints(&ints[i], ci.st, &ci.nst, DXOI_MAX_RANK);
                    else if (pb_streq(&name, "dilations")) pb_ints(&ints[i], ci.dil, &ci.ndil, DXOI_MAX_RANK);
                    else if (pb_streq(&name, "output_padding")) pb_ints(&ints[i], ci.op, &ci.nop, DXOI_MAX_RANK);
                }
            }
        }
        if (is_ct != 1 || !ci.autopad || ci.has_output_shape || !out0.p) { wr_raw(&graph, &f); continue; }
        if (!ci.has_kernel_shape)  /* spatial dims of the weight initializer [C_in, C_out/g, k...] */
            for (int i = 0; i < n_inits; i++)
                if (ci.weight.p && inits[i].n > 2 && inits[i].name.end - inits[i].name.p == ci.weight.end - ci.weight.p
                    && !memcmp(inits[i].name.p, ci.weight.p, ci.weight.end - ci.weight.p)) {
                    ci.nk = inits[i].n - 2;
                    memcpy(ci.k, inits[i].dims + 2, ci.nk * sizeof(int64_t));
                }
        int rank = ci.nk, odd = 0, ok = rank > 0;
        int64_t pads[DXOI_MAX_RANK];
        for (int i = 0; i < rank && ok; i++) {
            int64_t st = i < ci.nst ? ci.st[i] : 1, d = i < ci.ndil ? ci.dil[i] : 1, op = i < ci.nop ? ci.op[i] : 0;
            int64_t total = (ci.k[i] - 1) * d + 1 + op - st;
            if (total < 0) ok = 0;
            pads[i] = total / 2;
            odd |= (int)(total & 1);
        }
        if (!ok || (odd && opset < 10)) { wr_raw(&graph, &f); continue; }
        /* re-emit the node without auto_pad, with explicit pads (and a new output name if sliced) */
        struct wr node = {0};
        char full[256];
        snprintf(full, sizeof(full), "%.*s__dxo_full", (int)(out0.end - out0.p), (const char *)out0.p);
        n = f.sub;
        int out_done = 0;
        while (pb_next_f(&n, &nf) > 0) {
            if (nf.field == 5 && nf.wt == 2) {
                struct pb a = nf.sub, name = {0};
                while (pb_next_f(&a, &af) > 0) if (af.field == 1 && af.wt == 2) name = af.sub;
                if (name.p && (pb_streq(&name, "auto_pad") || pb_streq(&name, "pads"))) continue;
            }
            if (odd && nf.field == 2 && nf.wt == 2 && !out_done) { pb_strf(&node, 2, full); out_done = 1; continue; }
            wr_raw(&node, &nf);
        }
        {
            struct wr attr = {0};
            pb_strf(&attr, 1, "pads");
            for (int h = 0; h < 2; h++) for (int i = 0; i < rank; i++) { pb_key(&attr, 8, 0); pb_varint_w(&attr, (uint64_t)pads[i]); }
            pb_key(&attr, 20, 0); pb_varint_w(&attr, 7 /* INTS */);
            pb_bytes_w(&node, 5, attr.buf, attr.len);
            free(attr.buf);
        }
        pb_bytes_w(&graph, 1, node.buf, node.len);
        free(node.buf);
        if (odd) {
            /* Slice(full, starts, ends, axes) -> original output name */
            char nm[3][64];
            int64_t starts[DXOI_MAX_RANK], ends[DXOI_MAX_RANK], axes[DXOI_MAX_RANK];
            for (int i = 0; i < rank; i++) {
                int64_t st = i < ci.nst ? ci.st[i] : 1, d = i < ci.ndil ? ci.dil[i] : 1, op = i < ci.nop ? ci.op[i] : 0;
                int o = (int)(((ci.k[i] - 1) * d + 1 + op - st) & 1);
                axes[i] = 2 + i;
                starts[i] = o && ci.autopad == 2 ? 1 : 0;
                ends[i] = o && ci.autopad == 1 ? -1 : INT64_MAX;
            }
            const int64_t *vals[3] = { starts, ends, axes };
            struct wr sl = {0};
            for (int t = 0; t < 3; t++) {
                struct wr tp = {0};
                snprintf(nm[t], sizeof(nm[t]), "__dxo_slice%d_%s", sliced, t == 0 ? "starts" : t == 1 ? "ends" : "axes");
                pb_key(&tp, 1, 0); pb_varint_w(&tp, (uint64_t)rank);     /* dims */
                pb_key(&tp, 2, 0); pb_varint_w(&tp, 7);                  /* INT64 */
                pb_strf(&tp, 8, nm[t]);
                pb_bytes_w(&tp, 9, vals[t], rank * sizeof(int64_t));      /* raw_data, little-endian */
                pb_bytes_w(&extra, 5, tp.buf, tp.len);
                free(tp.buf);
            }
            pb_strf(&sl, 1, full);
            for (int t = 0; t < 3; t++) pb_strf(&sl, 1, nm[t]);
            pb_bytes_w(&sl, 2, out0.p, out0.end - out0.p);
            { char sn[64]; snprintf(sn, sizeof(sn), "__dxo_slice%d", sliced); pb_strf(&sl, 3, sn); }
            pb_strf(&sl, 4, "Slice");
            pb_bytes_w(&graph, 1, sl.buf, sl.len);
            free(sl.buf);
            sliced++;
        }
        changed++;
    }
    if (!changed) { free(graph.buf); free(extra.buf); return NULL; }
    if (extra.len) memcpy(wr_reserve(&graph, extra.len), extra.buf, extra.len);
    free(extra.buf);
    b = (struct pb){ bytes, (const uint8_t *)bytes + len };
    while (pb_next_f(&b, &f) > 0) {
        if (f.field == 7 && f.wt == 2) pb_bytes_w(&model, 7, graph.buf, graph.len);
        else wr_raw(&model, &f);
    }
    free(graph.buf);
    logmsg("CUDA: rewrote %d ConvTranspose node(s) with auto_pad=SAME to explicit padding (%d with a Slice)", changed, sliced);
    *out_len = model.len;
    return model.buf;
}

/* A one-node network (y = Relu(x), x: float[1,4,8,8]) run once on the backend before the socket
 * opens: a backend that cannot actually execute (missing cuDNN, broken driver, ...) makes the
 * server exit, and the launcher falls back to DirectML. */
static void pb_valueinfo(struct wr *w, unsigned field, const char *name)
{
    struct wr shape = {0}, tt = {0}, type = {0}, vi = {0};
    int64_t dims[4] = { 1, 4, 8, 8 };
    for (int i = 0; i < 4; i++) { struct wr d = {0}; pb_key(&d, 1, 0); pb_varint_w(&d, dims[i]); pb_bytes_w(&shape, 1, d.buf, d.len); free(d.buf); }
    pb_key(&tt, 1, 0); pb_varint_w(&tt, DXOI_FLOAT); pb_bytes_w(&tt, 2, shape.buf, shape.len);
    pb_bytes_w(&type, 1, tt.buf, tt.len);
    pb_strf(&vi, 1, name); pb_bytes_w(&vi, 2, type.buf, type.len);
    pb_bytes_w(w, field, vi.buf, vi.len);
    free(shape.buf); free(tt.buf); free(type.buf); free(vi.buf);
}
static int self_test(struct backend *be, char *err)
{
    struct wr node = {0}, graph = {0}, opset = {0}, model = {0};
    struct model m = { .id = 1, .refs = 1 };
    struct session s = { .id = 1, .model = &m, .be = be };
    struct tensor in = { .name = "x", .elem_type = DXOI_FLOAT, .rank = 4, .dims = { 1, 4, 8, 8 } }, out = {0};
    float x[256], *y;
    int ret = -1;
    double t0 = now_ms();
    pb_strf(&node, 1, "x"); pb_strf(&node, 2, "y"); pb_strf(&node, 4, "Relu");
    pb_bytes_w(&graph, 1, node.buf, node.len); pb_strf(&graph, 2, "selftest");
    pb_valueinfo(&graph, 11, "x"); pb_valueinfo(&graph, 12, "y");
    pb_key(&opset, 2, 0); pb_varint_w(&opset, 17);
    pb_key(&model, 1, 0); pb_varint_w(&model, 8);
    pb_bytes_w(&model, 8, opset.buf, opset.len);
    pb_bytes_w(&model, 7, graph.buf, graph.len);
    m.bytes = model.buf; m.len = model.len;
    for (int i = 0; i < 256; i++) x[i] = (float)(i - 128);
    in.data = x; in.nbytes = sizeof(x);
    out.name = xstrndup("y", 1);
    if (parse_model(m.bytes, m.len, &m.meta, err)) goto done;
    if (be->create(be, &s, err)) goto done;
    if (be->run(be, &s, 1, &in, 1, &out, err)) { be->destroy(be, &s); goto done; }
    y = out.data;
    if (out.nbytes != sizeof(x) || y[0] != 0.0f || y[255] != 127.0f) { snprintf(err, ERRLEN, "self-test produced wrong results"); }
    else { ret = 0; logmsg("self-test on %s passed in %.0f ms", be->name, now_ms() - t0); }
    tensor_clear(&out);
    be->destroy(be, &s);
done:
    free_meta(&m.meta);
    free(node.buf); free(graph.buf); free(opset.buf); free(model.buf);
    if (ret) logmsg("self-test on %s failed: %s", be->name, err);
    return ret;
}

static int serve(const char *path)
{
    struct sockaddr_un a = { .sun_family = AF_UNIX };
    int fd;
    if (strlen(path) >= sizeof(a.sun_path)) { logmsg("socket path too long: %s", path); return 1; }
    strcpy(a.sun_path, path);
    fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (!connect(fd, (struct sockaddr *)&a, sizeof(a))) { logmsg("another dxo-inferd is serving %s", path); return 1; }
    close(fd);
    unlink(path);
    fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    mode_t old = umask(077);
    if (bind(fd, (struct sockaddr *)&a, sizeof(a)) || listen(fd, 16)) {
        logmsg("cannot listen on %s: %s", path, strerror(errno));
        umask(old);
        return 1;
    }
    umask(old);
    logmsg("serving on %s with backend %s (%s)", path, g_backend->name, g_backend->device);
    for (;;) {
        int cfd = accept4(fd, NULL, NULL, SOCK_CLOEXEC);
        if (cfd < 0) { if (errno == EINTR) continue; logmsg("accept: %s", strerror(errno)); return 1; }
        struct conn *c = xcalloc(1, sizeof(*c));
        c->fd = cfd;
        pthread_t th;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &at, conn_thread, c)) { close(cfd); free(c); }
        pthread_attr_destroy(&at);
    }
}

/* ------------------------------------------------------------------ bench / list */
static void *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    void *buf = NULL;
    long n;
    if (!f) return NULL;
    if (!fseek(f, 0, SEEK_END) && (n = ftell(f)) > 0 && !fseek(f, 0, SEEK_SET)) {
        buf = malloc(n);
        if (buf && fread(buf, 1, n, f) != (size_t)n) { free(buf); buf = NULL; }
        *len = n;
    }
    fclose(f);
    return buf;
}

static uint16_t f32_to_f16(float f)
{
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000, exp = (x >> 23) & 0xff, man = x & 0x7fffff;
    if (exp < 113) return (uint16_t)sign;            /* small -> signed zero (inputs are in [0,1)) */
    if (exp > 142) return (uint16_t)(sign | 0x7c00);
    return (uint16_t)(sign | ((exp - 112) << 10) | (man >> 13));
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, x;
    if (!exp) { if (!man) x = sign; else { exp = 1; while (!(man & 0x400)) { man <<= 1; exp--; } x = sign | ((exp + 112) << 23) | ((man & 0x3ff) << 13); } }
    else if (exp == 31) x = sign | 0x7f800000 | (man << 13);
    else x = sign | ((exp + 112) << 23) | (man << 13);
    float f; memcpy(&f, &x, 4); return f;
}
static double elem_get(const struct tensor *t, size_t i)
{
    switch (t->elem_type) {
    case DXOI_FLOAT: return ((const float *)t->data)[i];
    case DXOI_FLOAT16: return f16_to_f32(((const uint16_t *)t->data)[i]);
    case DXOI_DOUBLE: return ((const double *)t->data)[i];
    default: return 0;
    }
}

/* bench: time the backend. check (compare != 0): also run the model on the CPU backend (original
 * graph, fp32 kernels) and report the largest difference per output. */
static int bench(const char *model_path, int iters, char **dims, int n_dims, int compare)
{
    char err[ERRLEN] = "";
    struct model m = { .id = 1, .refs = 1 };
    struct session s = { .id = 1, .model = &m, .be = g_backend };
    struct tensor *in, *out;
    double t0;

    if (!(m.bytes = read_file(model_path, &m.len))) { logmsg("cannot read %s", model_path); return 1; }
    if (parse_model(m.bytes, m.len, &m.meta, err)) { logmsg("%s", err); return 1; }
    s.ovr = xcalloc(n_dims, sizeof(*s.ovr));
    for (int i = 0; i < n_dims; i++) {
        char *eq = strchr(dims[i], '=');
        if (!eq) { logmsg("--dim expects name=value"); return 1; }
        s.ovr[s.n_ovr].name = xstrndup(dims[i], eq - dims[i]);
        s.ovr[s.n_ovr++].value = atoll(eq + 1);
    }
    in = xcalloc(m.meta.n_in, sizeof(*in));
    out = xcalloc(m.meta.n_out, sizeof(*out));
    for (uint32_t i = 0; i < m.meta.n_in; i++) {
        const struct iodesc *d = &m.meta.in[i];
        uint64_t count = 1;
        in[i].name = xstrndup(d->name, strlen(d->name));
        in[i].elem_type = d->elem_type;
        in[i].rank = d->rank;
        for (uint32_t k = 0; k < d->rank; k++) {
            int64_t v = d->dims[k];
            for (uint32_t j = 0; v < 0 && j < s.n_ovr; j++)
                if (d->dim_params[k] && !strcmp(d->dim_params[k], s.ovr[j].name)) v = s.ovr[j].value;
            if (v < 0) { logmsg("input %s dim %u is free (%s): pass --dim %s=N", d->name, k,
                                d->dim_params[k] ? d->dim_params[k] : "?", d->dim_params[k] ? d->dim_params[k] : "name"); return 1; }
            in[i].dims[k] = v;
            count *= (uint64_t)v;
        }
        in[i].nbytes = count * dxoi_elem_size(d->elem_type);
        in[i].data = in[i].handle = malloc(in[i].nbytes ? in[i].nbytes : 1);
        unsigned seed = 1234;
        for (uint64_t e = 0; e < count; e++) {
            seed = seed * 1103515245u + 12345u;
            float v = (seed >> 8) / 16777216.0f;
            if (d->elem_type == DXOI_FLOAT) ((float *)in[i].data)[e] = v;
            else if (d->elem_type == DXOI_FLOAT16) ((uint16_t *)in[i].data)[e] = f32_to_f16(v);
            else ((uint8_t *)in[i].data)[e * dxoi_elem_size(d->elem_type)] = (uint8_t)(v * 255);
        }
    }
    printf("backend %s: %s\nmodel %s: %u inputs, %u outputs\n", g_backend->name, g_backend->device,
           model_path, m.meta.n_in, m.meta.n_out);
    t0 = now_ms();
    if (g_backend->create(g_backend, &s, err)) { logmsg("create session: %s", err); return 1; }
    printf("session create: %.0f ms\n", now_ms() - t0);
    double *times = xcalloc(iters + 1, sizeof(double));
    for (int it = -1; it < iters; it++) {
        for (uint32_t o = 0; o < m.meta.n_out; o++) {
            tensor_clear(&out[o]);
            out[o].name = xstrndup(m.meta.out[o].name, strlen(m.meta.out[o].name));
        }
        t0 = now_ms();
        if (g_backend->run(g_backend, &s, m.meta.n_in, in, m.meta.n_out, out, err)) { logmsg("run: %s", err); return 1; }
        double dt = now_ms() - t0;
        if (it < 0) printf("first run (warm-up): %.1f ms\n", dt);
        else times[it] = dt;
    }
    if (compare) {
        struct backend *cpu = NULL;
        struct session cs = { .id = 2, .model = &m };
        struct tensor *ref = xcalloc(m.meta.n_out, sizeof(*ref));
        int bad = 0;
        for (size_t i = 0; i < N_BACKENDS; i++) if (!strcmp(backends[i].name, "cpu")) cpu = &backends[i];
        if (!cpu || cpu->init(cpu, err)) { logmsg("cpu backend: %s", err); return 1; }
        cs.be = cpu;
        if (cpu->create(cpu, &cs, err)) { logmsg("cpu session: %s", err); return 1; }
        for (uint32_t o = 0; o < m.meta.n_out; o++) ref[o].name = xstrndup(m.meta.out[o].name, strlen(m.meta.out[o].name));
        if (cpu->run(cpu, &cs, m.meta.n_in, in, m.meta.n_out, ref, err)) { logmsg("cpu run: %s", err); return 1; }
        for (uint32_t o = 0; o < m.meta.n_out; o++) {
            size_t n = out[o].nbytes / (dxoi_elem_size(out[o].elem_type) ? dxoi_elem_size(out[o].elem_type) : 1);
            double maxd = 0, maxv = 0;
            if (ref[o].nbytes != out[o].nbytes || ref[o].elem_type != out[o].elem_type) {
                printf("check %s: shape/type differs from the CPU reference\n", out[o].name); bad = 1; continue;
            }
            for (size_t i = 0; i < n; i++) {
                double a = elem_get(&out[o], i), r = elem_get(&ref[o], i), d = a > r ? a - r : r - a;
                if (d > maxd || d != d) maxd = d;
                if ((r > 0 ? r : -r) > maxv) maxv = r > 0 ? r : -r;
            }
            printf("check %s vs cpu: max |diff| %.3g, max |value| %.3g, relative %.3g\n", out[o].name, maxd, maxv,
                   maxv ? maxd / maxv : maxd);
            if (!(maxd <= (maxv ? maxv : 1) * 2e-2)) bad = 1;
        }
        printf("CHECK: %s\n", bad ? "FAIL" : "PASS");
        fflush(stdout);
        _exit(bad);
    }
    qsort(times, iters, sizeof(double), cmp_double);
    double sum = 0;
    for (int i = 0; i < iters; i++) sum += times[i];
    printf("%d runs: median %.1f ms, mean %.1f ms, min %.1f ms, max %.1f ms\n", iters, times[iters / 2],
           sum / iters, times[0], times[iters - 1]);
    for (uint32_t o = 0; o < m.meta.n_out; o++) {
        printf("output %s: type %u shape", out[o].name, out[o].elem_type);
        for (uint32_t k = 0; k < out[o].rank; k++) printf(" %lld", (long long)out[o].dims[k]);
        printf(" (%zu bytes)\n", out[o].nbytes);
    }
    fflush(stdout);
    /* Process exit frees everything; CUDA teardown at exit is slow and noisy. */
    _exit(0);
}

static int list_backends(void)
{
    for (size_t i = 0; i < N_BACKENDS; i++) {
        char err[ERRLEN] = "";
        if (!backends[i].init(&backends[i], err)) printf("%-7s available: %s\n", backends[i].name, backends[i].device);
        else printf("%-7s unavailable: %s\n", backends[i].name, err);
    }
#ifndef HAVE_OPENVINO
    printf("gpu/npu not built: OpenVINO headers were missing at build time\n");
#endif
    return 0;
}

static void usage(void)
{
    fprintf(stderr,
            "usage: dxo-inferd serve --socket PATH [--backend B[,B...]] [-v]   (B: auto|cuda|gpu|npu|ov-cpu|cpu)\n"
            "       dxo-inferd bench --model FILE.onnx [--backend B] [--iters N] [--dim name=value]...\n"
            "       dxo-inferd check --model FILE.onnx --backend B [--dim name=value]...   (compare with cpu)\n"
            "       dxo-inferd list\n");
    exit(2);
}

int main(int argc, char **argv)
{
    const char *cmd = argc > 1 ? argv[1] : "", *sock = NULL, *backend = "auto", *model = NULL;
    char *dims[32];
    int n_dims = 0, iters = 20;
    char err[ERRLEN] = "";

    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--socket") && i + 1 < argc) sock = argv[++i];
        else if (!strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dim") && i + 1 < argc && n_dims < 32) dims[n_dims++] = argv[++i];
        else if (!strcmp(argv[i], "-v")) g_verbose++;
        else usage();
    }
    if (getenv("DXO_INFERD_VERBOSE")) g_verbose += atoi(getenv("DXO_INFERD_VERBOSE"));
    signal(SIGPIPE, SIG_IGN);
    if (!strcmp(cmd, "list")) return list_backends();
    if (!strcmp(cmd, "check")) {
        if (!model || !(g_backend = find_backend(backend, 0, err))) { if (model) logmsg("no usable backend: %s", err); else usage(); return 3; }
        return bench(model, 3, dims, n_dims, 1);
    }
    if (strcmp(cmd, "serve") && strcmp(cmd, "bench")) usage();
    if (!strcmp(cmd, "serve")) {
        if (!sock) usage();
        prctl(PR_SET_PDEATHSIG, SIGTERM);  /* started by bin/photolab: exit with it, even when it is killed */
    }
    if (!(g_backend = find_backend(backend, !strcmp(cmd, "serve"), err))) { logmsg("no usable backend: %s", err); return 3; }
    if (!strcmp(cmd, "bench")) {
        if (!model || iters < 1) usage();
        return bench(model, iters, dims, n_dims, 0);
    }
    if (!sock) usage();
    return serve(sock);
}
