/*
 * Microsoft.AI.MachineLearning.dll replacement ("WinML bridge") for DxO PhotoLab under Wine.
 *
 * PhotoLab's LibInferenceWinML.dll runs every neural network (DeepPRIME, ...) through WinML,
 * which under Wine ends up in DirectML's generic HLSL shaders on vkd3d-proton. This DLL
 * implements the WinML API surface PhotoLab uses and forwards model loading and evaluation to
 * dxo-inferd, a native Linux process that runs the ONNX model with CUDA (NVIDIA) or OpenVINO
 * (Intel GPU / NPU). Tensors live in CPU memory on both sides of the socket, which is what
 * PhotoLab uses (ITensorNative::GetBuffer / IMemoryBufferByteAccess, never D3D12 resources).
 *
 * If $DXO_INFERD_SOCKET is unset or the server does not answer, every activation request is
 * passed to the original WinML (Microsoft.AI.MachineLearning.orig.dll next to this file), so
 * PhotoLab behaves exactly as before.
 */
#include "rt.h"
#include "winml_iids.h"
#include "client.h"

static HMODULE g_module;
static CRITICAL_SECTION g_cs;

/* Private IIDs: recognise our own objects when PhotoLab passes them back in. */
static const GUID IID_DxoTensor = {0x6d1e3c8a,0x2f4b,0x4c71,{0x9a,0x0e,0x51,0x7b,0x3d,0x88,0xc2,0x01}};
static const GUID IID_DxoBinding = {0x6d1e3c8a,0x2f4b,0x4c71,{0x9a,0x0e,0x51,0x7b,0x3d,0x88,0xc2,0x02}};
static const GUID IID_DxoModel = {0x6d1e3c8a,0x2f4b,0x4c71,{0x9a,0x0e,0x51,0x7b,0x3d,0x88,0xc2,0x03}};
static const GUID IID_DxoDevice = {0x6d1e3c8a,0x2f4b,0x4c71,{0x9a,0x0e,0x51,0x7b,0x3d,0x88,0xc2,0x04}};
static const GUID IID_DxoOptions = {0x6d1e3c8a,0x2f4b,0x4c71,{0x9a,0x0e,0x51,0x7b,0x3d,0x88,0xc2,0x05}};

#define NOTIMPL(what) do { logmsg("not implemented: %s", what); return E_NOTIMPL; } while (0)
#define CHECK_PTR(p) do { if (!(p)) return E_POINTER; } while (0)

enum { FEATURE_TENSOR = 0 };
enum { DEV_DEFAULT = 0, DEV_CPU = 1, DEV_DIRECTX = 2, DEV_DIRECTX_HIGHPERF = 3, DEV_DIRECTX_MINPOWER = 4 };
enum { ASYNC_STARTED = 0, ASYNC_COMPLETED = 1, ASYNC_ERROR = 3 };

/* ================================================================== tensor kinds */
struct kindinfo {
    int kind;
    const WCHAR *cls;
    const GUID *iface, *statics, *statics2;
    unsigned esize;      /* bytes per element in the tensor */
    unsigned arr_esize;  /* bytes per element of CreateFromArray input (float for Float16) */
};
static const struct kindinfo kinds[] = {
    { DXOI_FLOAT, L"Microsoft.AI.MachineLearning.TensorFloat", &IID_ITensorFloat, &IID_ITensorFloatStatics, &IID_ITensorFloatStatics2, 4, 4 },
    { DXOI_UINT8, L"Microsoft.AI.MachineLearning.TensorUInt8Bit", &IID_ITensorUInt8Bit, &IID_ITensorUInt8BitStatics, &IID_ITensorUInt8BitStatics2, 1, 1 },
    { DXOI_INT8, L"Microsoft.AI.MachineLearning.TensorInt8Bit", &IID_ITensorInt8Bit, &IID_ITensorInt8BitStatics, &IID_ITensorInt8BitStatics2, 1, 1 },
    { DXOI_UINT16, L"Microsoft.AI.MachineLearning.TensorUInt16Bit", &IID_ITensorUInt16Bit, &IID_ITensorUInt16BitStatics, &IID_ITensorUInt16BitStatics2, 2, 2 },
    { DXOI_INT16, L"Microsoft.AI.MachineLearning.TensorInt16Bit", &IID_ITensorInt16Bit, &IID_ITensorInt16BitStatics, &IID_ITensorInt16BitStatics2, 2, 2 },
    { DXOI_INT32, L"Microsoft.AI.MachineLearning.TensorInt32Bit", &IID_ITensorInt32Bit, &IID_ITensorInt32BitStatics, &IID_ITensorInt32BitStatics2, 4, 4 },
    { DXOI_INT64, L"Microsoft.AI.MachineLearning.TensorInt64Bit", &IID_ITensorInt64Bit, &IID_ITensorInt64BitStatics, &IID_ITensorInt64BitStatics2, 8, 8 },
    { DXOI_BOOL, L"Microsoft.AI.MachineLearning.TensorBoolean", &IID_ITensorBoolean, &IID_ITensorBooleanStatics, &IID_ITensorBooleanStatics2, 1, 1 },
    { DXOI_FLOAT16, L"Microsoft.AI.MachineLearning.TensorFloat16Bit", &IID_ITensorFloat16Bit, &IID_ITensorFloat16BitStatics, &IID_ITensorFloat16BitStatics2, 2, 4 },
    { DXOI_DOUBLE, L"Microsoft.AI.MachineLearning.TensorDouble", &IID_ITensorDouble, &IID_ITensorDoubleStatics, &IID_ITensorDoubleStatics2, 8, 8 },
    { DXOI_UINT32, L"Microsoft.AI.MachineLearning.TensorUInt32Bit", &IID_ITensorUInt32Bit, &IID_ITensorUInt32BitStatics, &IID_ITensorUInt32BitStatics2, 4, 4 },
    { DXOI_UINT64, L"Microsoft.AI.MachineLearning.TensorUInt64Bit", &IID_ITensorUInt64Bit, &IID_ITensorUInt64BitStatics, &IID_ITensorUInt64BitStatics2, 8, 8 },
};
#define N_KINDS (sizeof(kinds) / sizeof(kinds[0]))

static const struct kindinfo *kind_find(int kind)
{
    for (unsigned i = 0; i < N_KINDS; i++) if (kinds[i].kind == kind) return &kinds[i];
    return NULL;
}

static UINT16 f32_to_f16(float f)
{
    UINT32 x, sign, exp, man;
    memcpy(&x, &f, 4);
    sign = (x >> 16) & 0x8000;
    exp = (x >> 23) & 0xff;
    man = x & 0x7fffff;
    if (exp == 0xff) return (UINT16)(sign | 0x7c00 | (man ? 0x200 : 0));
    int e = (int)exp - 127 + 15;
    if (e >= 0x1f) return (UINT16)(sign | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (UINT16)sign;
        man |= 0x800000;
        UINT32 shift = (UINT32)(14 - e);
        UINT32 half = man >> shift, rem = man & ((1u << shift) - 1), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1))) half++;
        return (UINT16)(sign | half);
    }
    UINT32 half = sign | ((UINT32)e << 10) | (man >> 13), rem = man & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (half & 1))) half++;
    return (UINT16)half;
}

/* ================================================================== IVectorView<int64> */
struct i64vec { struct base b; void **v_view, **v_iterable; UINT32 n; INT64 v[DXOI_MAX_RANK]; };
struct i64iter { struct base b; void **v_it; struct i64vec *vec; UINT32 pos; };
THUNKS(i64vec, v_view) THUNKS(i64vec, v_iterable) THUNKS(i64iter, v_it)

static void i64vec_dtor(struct base *b) { mem_free(b); }
static void i64iter_dtor(struct base *b) { struct i64iter *it = (void *)b; obj_release(&it->vec->b); mem_free(it); }

static HRESULT WINAPI i64vec_GetAt(void *p, UINT32 i, INT64 *out)
{ struct i64vec *v = SELF(i64vec, v_view, p); CHECK_PTR(out); if (i >= v->n) return E_BOUNDS; *out = v->v[i]; return S_OK; }
static HRESULT WINAPI i64vec_get_Size(void *p, UINT32 *out)
{ CHECK_PTR(out); *out = SELF(i64vec, v_view, p)->n; return S_OK; }
static HRESULT WINAPI i64vec_IndexOf(void *p, INT64 x, UINT32 *idx, boolean *found)
{
    struct i64vec *v = SELF(i64vec, v_view, p);
    CHECK_PTR(idx); CHECK_PTR(found);
    for (UINT32 i = 0; i < v->n; i++) if (v->v[i] == x) { *idx = i; *found = 1; return S_OK; }
    *idx = 0; *found = 0; return S_OK;
}
static HRESULT WINAPI i64vec_GetMany(void *p, UINT32 start, UINT32 cap, INT64 *items, UINT32 *actual)
{
    struct i64vec *v = SELF(i64vec, v_view, p);
    CHECK_PTR(actual);
    *actual = 0;
    if (start > v->n) return E_BOUNDS;
    for (UINT32 i = start; i < v->n && *actual < cap; i++) items[(*actual)++] = v->v[i];
    return S_OK;
}
static const struct qi_entry i64iter_qi[] = { { &IID_IIterator_i64, OFF(i64iter, v_it) }, { 0 } };
static HRESULT WINAPI i64iter_get_Current(void *p, INT64 *out)
{ struct i64iter *it = SELF(i64iter, v_it, p); CHECK_PTR(out); if (it->pos >= it->vec->n) return E_BOUNDS; *out = it->vec->v[it->pos]; return S_OK; }
static HRESULT WINAPI i64iter_get_HasCurrent(void *p, boolean *out)
{ struct i64iter *it = SELF(i64iter, v_it, p); CHECK_PTR(out); *out = it->pos < it->vec->n; return S_OK; }
static HRESULT WINAPI i64iter_MoveNext(void *p, boolean *out)
{ struct i64iter *it = SELF(i64iter, v_it, p); CHECK_PTR(out); if (it->pos < it->vec->n) it->pos++; *out = it->pos < it->vec->n; return S_OK; }
static HRESULT WINAPI i64iter_GetMany(void *p, UINT32 cap, INT64 *items, UINT32 *actual)
{
    struct i64iter *it = SELF(i64iter, v_it, p);
    CHECK_PTR(actual);
    *actual = 0;
    while (it->pos < it->vec->n && *actual < cap) items[(*actual)++] = it->vec->v[it->pos++];
    return S_OK;
}
static void *i64iter_vtbl[] = { INSP(i64iter, v_it), i64iter_get_Current, i64iter_get_HasCurrent, i64iter_MoveNext, i64iter_GetMany };
static HRESULT WINAPI i64vec_First(void *p, void **out)
{
    struct i64vec *v = SELF(i64vec, v_iterable, p);
    struct i64iter *it;
    CHECK_PTR(out);
    if (!(it = mem_alloc(sizeof(*it)))) return E_OUTOFMEMORY;
    it->b = (struct base){ 1, i64iter_qi, L"Windows.Foundation.Collections.IIterator`1<Int64>", i64iter_dtor, NULL };
    it->v_it = i64iter_vtbl;
    it->vec = v;
    obj_addref(&v->b);
    *out = IFACE(it, v_it);
    return S_OK;
}
static void *i64vec_view_vtbl[] = { INSP(i64vec, v_view), i64vec_GetAt, i64vec_get_Size, i64vec_IndexOf, i64vec_GetMany };
static void *i64vec_iterable_vtbl[] = { INSP(i64vec, v_iterable), i64vec_First };
static const struct qi_entry i64vec_qi[] = {
    { &IID_IVectorView_i64, OFF(i64vec, v_view) }, { &IID_IIterable_i64, OFF(i64vec, v_iterable) }, { 0 } };

static HRESULT i64vec_create(const INT64 *v, UINT32 n, void **out)
{
    struct i64vec *vec;
    CHECK_PTR(out);
    if (!(vec = mem_alloc(sizeof(*vec)))) return E_OUTOFMEMORY;
    vec->b = (struct base){ 1, i64vec_qi, L"Windows.Foundation.Collections.IVectorView`1<Int64>", i64vec_dtor, NULL };
    vec->v_view = i64vec_view_vtbl;
    vec->v_iterable = i64vec_iterable_vtbl;
    vec->n = n > DXOI_MAX_RANK ? DXOI_MAX_RANK : n;
    for (UINT32 i = 0; i < vec->n; i++) vec->v[i] = v[i];
    *out = IFACE(vec, v_view);
    return S_OK;
}

/* Read a caller-provided IIterable<int64> (a tensor shape). */
static HRESULT read_shape_iterable(void *iterable, INT64 *dims, UINT32 *rank)
{
    typedef HRESULT (WINAPI *first_fn)(void *, void **);
    typedef HRESULT (WINAPI *bool_fn)(void *, boolean *);
    typedef HRESULT (WINAPI *cur_fn)(void *, INT64 *);
    void *it = NULL, *able = NULL;
    boolean has = 0;
    HRESULT hr;
    *rank = 0;
    if (!iterable) return E_INVALIDARG;
    if (FAILED(hr = com_qi(iterable, &IID_IIterable_i64, &able))) return hr;
    hr = VCALL(able, 6, first_fn)(able, &it);
    com_release(able);
    if (FAILED(hr)) return hr;
    for (hr = VCALL(it, 7, bool_fn)(it, &has); SUCCEEDED_HR(hr) && has; hr = VCALL(it, 8, bool_fn)(it, &has)) {
        if (*rank >= DXOI_MAX_RANK) { hr = E_INVALIDARG; break; }
        if (FAILED(hr = VCALL(it, 6, cur_fn)(it, &dims[*rank]))) break;
        (*rank)++;
    }
    com_release(it);
    return hr;
}

/* ================================================================== tensors */
struct tensor {
    struct base b;
    void **v_typed, **v_tensor, **v_fv, **v_mb, **v_close, **v_native;
    const struct kindinfo *ki;
    UINT32 rank;
    INT64 shape[DXOI_MAX_RANK];
    BYTE *data;
    UINT64 nbytes;
    int virt;        /* data from VirtualAlloc */
    void *ext;       /* IBuffer whose memory backs the tensor (CreateFromBuffer) */
    int unshaped;    /* Create() without a shape: an output placeholder */
};
THUNKS(tensor, v_typed) THUNKS(tensor, v_tensor) THUNKS(tensor, v_fv) THUNKS(tensor, v_mb) THUNKS(tensor, v_close) THUNKS(tensor, v_native)

static void tensor_free_data(struct tensor *t)
{
    if (t->ext) { com_release(t->ext); t->ext = NULL; }
    else if (t->virt) VirtualFree(t->data, 0, MEM_RELEASE);
    else mem_free(t->data);
    t->data = NULL;
    t->nbytes = 0;
    t->virt = 0;
}

static void tensor_dtor(struct base *b)
{
    struct tensor *t = (void *)b;
    tensor_free_data(t);
    mem_free(t);
}

static HRESULT tensor_alloc_data(struct tensor *t, UINT64 nbytes)
{
    tensor_free_data(t);
    if (nbytes >= (1u << 20)) {
        if (!(t->data = VirtualAlloc(NULL, nbytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE))) return E_OUTOFMEMORY;
        t->virt = 1;
    } else if (!(t->data = mem_alloc(nbytes))) return E_OUTOFMEMORY;
    t->nbytes = nbytes;
    return S_OK;
}

static HRESULT tensor_qi_extra(struct base *b, const GUID *iid, void **out)
{
    struct tensor *t = (void *)b;
    if (guid_eq(iid, t->ki->iface)) { *out = IFACE(t, v_typed); obj_addref(b); return S_OK; }
    if (guid_eq(iid, &IID_DxoTensor)) { *out = t; obj_addref(b); return S_OK; }
    return E_NOINTERFACE;
}

/* IVectorView<float> over a float / float16 tensor (PhotoLab reads DeepPRIME outputs this
 * way). It references the tensor's memory; float16 elements are widened on access. */
static float f16_to_f32(UINT16 h)
{
    UINT32 sign = (UINT32)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, x;
    if (!exp) {
        if (!man) x = sign;
        else {
            exp = 1;
            while (!(man & 0x400)) { man <<= 1; exp--; }
            x = sign | ((exp + 112) << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31) x = sign | 0x7f800000 | (man << 13);
    else x = sign | ((exp + 112) << 23) | (man << 13);
    float f;
    memcpy(&f, &x, 4);
    return f;
}

struct f32vec { struct base b; void **v_view, **v_iterable; struct tensor *t; };
struct f32iter { struct base b; void **v_it; struct f32vec *vec; UINT32 pos; };
THUNKS(f32vec, v_view) THUNKS(f32vec, v_iterable) THUNKS(f32iter, v_it)
static void f32vec_dtor(struct base *b) { struct f32vec *v = (void *)b; obj_release(&v->t->b); mem_free(v); }
static void f32iter_dtor(struct base *b) { struct f32iter *it = (void *)b; obj_release(&it->vec->b); mem_free(it); }
static UINT32 f32vec_size(struct tensor *t) { return t->data ? (UINT32)(t->nbytes / t->ki->esize) : 0; }
static float f32vec_get(struct tensor *t, UINT32 i)
{
    return t->ki->kind == DXOI_FLOAT16 ? f16_to_f32(((const UINT16 *)t->data)[i]) : ((const float *)t->data)[i];
}
static void f32vec_copy(struct tensor *t, UINT32 start, UINT32 n, float *dst)
{
    if (t->ki->kind == DXOI_FLOAT16) for (UINT32 i = 0; i < n; i++) dst[i] = f16_to_f32(((const UINT16 *)t->data)[start + i]);
    else memcpy(dst, (const float *)t->data + start, (SIZE_T)n * 4);
}
static HRESULT WINAPI f32vec_GetAt(void *p, UINT32 i, float *out)
{
    struct tensor *t = SELF(f32vec, v_view, p)->t;
    CHECK_PTR(out);
    if (i >= f32vec_size(t)) return E_BOUNDS;
    *out = f32vec_get(t, i);
    return S_OK;
}
static HRESULT WINAPI f32vec_get_Size(void *p, UINT32 *out) { CHECK_PTR(out); *out = f32vec_size(SELF(f32vec, v_view, p)->t); return S_OK; }
static HRESULT WINAPI f32vec_IndexOf(void *p, float x, UINT32 *idx, boolean *found)
{
    struct tensor *t = SELF(f32vec, v_view, p)->t;
    UINT32 n = f32vec_size(t);
    CHECK_PTR(idx); CHECK_PTR(found);
    for (UINT32 i = 0; i < n; i++) if (f32vec_get(t, i) == x) { *idx = i; *found = 1; return S_OK; }
    *idx = 0; *found = 0;
    return S_OK;
}
static HRESULT WINAPI f32vec_GetMany(void *p, UINT32 start, UINT32 cap, float *items, UINT32 *actual)
{
    struct tensor *t = SELF(f32vec, v_view, p)->t;
    UINT32 n = f32vec_size(t);
    CHECK_PTR(actual);
    *actual = 0;
    if (start > n) return E_BOUNDS;
    *actual = n - start < cap ? n - start : cap;
    if (*actual) f32vec_copy(t, start, *actual, items);
    return S_OK;
}
static HRESULT WINAPI f32iter_get_Current(void *p, float *out)
{
    struct f32iter *it = SELF(f32iter, v_it, p);
    CHECK_PTR(out);
    if (it->pos >= f32vec_size(it->vec->t)) return E_BOUNDS;
    *out = f32vec_get(it->vec->t, it->pos);
    return S_OK;
}
static HRESULT WINAPI f32iter_get_HasCurrent(void *p, boolean *out)
{ struct f32iter *it = SELF(f32iter, v_it, p); CHECK_PTR(out); *out = it->pos < f32vec_size(it->vec->t); return S_OK; }
static HRESULT WINAPI f32iter_MoveNext(void *p, boolean *out)
{
    struct f32iter *it = SELF(f32iter, v_it, p);
    UINT32 n = f32vec_size(it->vec->t);
    CHECK_PTR(out);
    if (it->pos < n) it->pos++;
    *out = it->pos < n;
    return S_OK;
}
static HRESULT WINAPI f32iter_GetMany(void *p, UINT32 cap, float *items, UINT32 *actual)
{
    struct f32iter *it = SELF(f32iter, v_it, p);
    UINT32 n = f32vec_size(it->vec->t);
    CHECK_PTR(actual);
    *actual = n - it->pos < cap ? n - it->pos : cap;
    if (*actual) f32vec_copy(it->vec->t, it->pos, *actual, items);
    it->pos += *actual;
    return S_OK;
}
static void *f32iter_vtbl[] = { INSP(f32iter, v_it), f32iter_get_Current, f32iter_get_HasCurrent, f32iter_MoveNext, f32iter_GetMany };
static const struct qi_entry f32iter_qi[] = { { &IID_IIterator_f32, OFF(f32iter, v_it) }, { 0 } };
static HRESULT WINAPI f32vec_First(void *p, void **out)
{
    struct f32vec *v = SELF(f32vec, v_iterable, p);
    struct f32iter *it;
    CHECK_PTR(out);
    if (!(it = mem_alloc(sizeof(*it)))) return E_OUTOFMEMORY;
    it->b = (struct base){ 1, f32iter_qi, L"Windows.Foundation.Collections.IIterator`1<Single>", f32iter_dtor, NULL };
    it->v_it = f32iter_vtbl;
    it->vec = v;
    obj_addref(&v->b);
    *out = IFACE(it, v_it);
    return S_OK;
}
static void *f32vec_view_vtbl[] = { INSP(f32vec, v_view), f32vec_GetAt, f32vec_get_Size, f32vec_IndexOf, f32vec_GetMany };
static void *f32vec_iterable_vtbl[] = { INSP(f32vec, v_iterable), f32vec_First };
static const struct qi_entry f32vec_qi[] = {
    { &IID_IVectorView_f32, OFF(f32vec, v_view) }, { &IID_IIterable_f32, OFF(f32vec, v_iterable) }, { 0 } };

static HRESULT WINAPI tensor_GetAsVectorView(void *p, void **out)
{
    struct tensor *t = SELF(tensor, v_typed, p);
    struct f32vec *v;
    CHECK_PTR(out);
    if (t->ki->kind != DXOI_FLOAT && t->ki->kind != DXOI_FLOAT16) NOTIMPL("GetAsVectorView for non-float tensors");
    if (!(v = mem_alloc(sizeof(*v)))) return E_OUTOFMEMORY;
    v->b = (struct base){ 1, f32vec_qi, L"Windows.Foundation.Collections.IVectorView`1<Single>", f32vec_dtor, NULL };
    v->v_view = f32vec_view_vtbl;
    v->v_iterable = f32vec_iterable_vtbl;
    v->t = t;
    obj_addref(&t->b);
    *out = IFACE(v, v_view);
    return S_OK;
}
static HRESULT WINAPI tensor_get_TensorKind(void *p, int *out) { CHECK_PTR(out); *out = SELF(tensor, v_tensor, p)->ki->kind; return S_OK; }
static HRESULT WINAPI tensor_get_Shape(void *p, void **out) { struct tensor *t = SELF(tensor, v_tensor, p); return i64vec_create(t->shape, t->rank, out); }
static HRESULT WINAPI tensor_get_Kind(void *p, int *out) { (void)p; CHECK_PTR(out); *out = FEATURE_TENSOR; return S_OK; }
static HRESULT WINAPI tensor_Close(void *p) { tensor_free_data(SELF(tensor, v_close, p)); return S_OK; }
static HRESULT WINAPI tensor_GetBuffer(void *p, BYTE **value, UINT32 *capacity)
{
    struct tensor *t = SELF(tensor, v_native, p);
    CHECK_PTR(value); CHECK_PTR(capacity);
    if (!t->data && !t->unshaped && t->nbytes) return RO_E_CLOSED;
    *value = t->data;
    *capacity = (UINT32)t->nbytes;
    return S_OK;
}
static HRESULT WINAPI tensor_GetD3D12Resource(void *p, void **out) { (void)p; (void)out; NOTIMPL("ITensorNative::GetD3D12Resource"); }

/* IMemoryBuffer -> IMemoryBufferReference */
struct mbref { struct base b; void **v_ref, **v_bytes, **v_close; struct tensor *t; };
THUNKS(mbref, v_ref) THUNKS(mbref, v_bytes) THUNKS(mbref, v_close)
static void mbref_dtor(struct base *b) { struct mbref *r = (void *)b; obj_release(&r->t->b); mem_free(r); }
static HRESULT WINAPI mbref_get_Capacity(void *p, UINT32 *out) { CHECK_PTR(out); *out = (UINT32)SELF(mbref, v_ref, p)->t->nbytes; return S_OK; }
static HRESULT WINAPI mbref_add_Closed(void *p, void *handler, INT64 *token) { (void)p; (void)handler; CHECK_PTR(token); *token = 1; return S_OK; }
static HRESULT WINAPI mbref_remove_Closed(void *p, INT64 token) { (void)p; (void)token; return S_OK; }
static HRESULT WINAPI mbref_GetBuffer(void *p, BYTE **value, UINT32 *capacity)
{
    struct tensor *t = SELF(mbref, v_bytes, p)->t;
    CHECK_PTR(value); CHECK_PTR(capacity);
    *value = t->data;
    *capacity = (UINT32)t->nbytes;
    return S_OK;
}
static HRESULT WINAPI mbref_Close(void *p) { (void)p; return S_OK; }
static void *mbref_ref_vtbl[] = { INSP(mbref, v_ref), mbref_get_Capacity, mbref_add_Closed, mbref_remove_Closed };
static void *mbref_bytes_vtbl[] = { UNK(mbref, v_bytes), mbref_GetBuffer };
static void *mbref_close_vtbl[] = { INSP(mbref, v_close), mbref_Close };
static const struct qi_entry mbref_qi[] = {
    { &IID_IMemoryBufferReference, OFF(mbref, v_ref) }, { &IID_IMemoryBufferByteAccess, OFF(mbref, v_bytes) },
    { &IID_IClosable, OFF(mbref, v_close) }, { 0 } };
static HRESULT WINAPI tensor_CreateReference(void *p, void **out)
{
    struct tensor *t = SELF(tensor, v_mb, p);
    struct mbref *r;
    CHECK_PTR(out);
    if (!(r = mem_alloc(sizeof(*r)))) return E_OUTOFMEMORY;
    r->b = (struct base){ 1, mbref_qi, L"Windows.Foundation.IMemoryBufferReference", mbref_dtor, NULL };
    r->v_ref = mbref_ref_vtbl; r->v_bytes = mbref_bytes_vtbl; r->v_close = mbref_close_vtbl;
    r->t = t;
    obj_addref(&t->b);
    *out = IFACE(r, v_ref);
    return S_OK;
}

static void *tensor_typed_vtbl[] = { INSP(tensor, v_typed), tensor_GetAsVectorView };
static void *tensor_tensor_vtbl[] = { INSP(tensor, v_tensor), tensor_get_TensorKind, tensor_get_Shape };
static void *tensor_fv_vtbl[] = { INSP(tensor, v_fv), tensor_get_Kind };
static void *tensor_mb_vtbl[] = { INSP(tensor, v_mb), tensor_CreateReference };
static void *tensor_close_vtbl[] = { INSP(tensor, v_close), tensor_Close };
static void *tensor_native_vtbl[] = { UNK(tensor, v_native), tensor_GetBuffer, tensor_GetD3D12Resource };
static const struct qi_entry tensor_qi[] = {
    { &IID_ITensor, OFF(tensor, v_tensor) }, { &IID_ILearningModelFeatureValue, OFF(tensor, v_fv) },
    { &IID_IMemoryBuffer, OFF(tensor, v_mb) }, { &IID_IClosable, OFF(tensor, v_close) },
    { &IID_ITensorNative, OFF(tensor, v_native) }, { 0 } };
/* entry 0 must be the default interface (the typed one), so it is answered by qi_extra and
 * IUnknown/IInspectable map to v_tensor: both are valid identities of the same object. */

static HRESULT tensor_new(const struct kindinfo *ki, UINT32 rank, const INT64 *shape, int alloc, struct tensor **out)
{
    struct tensor *t;
    UINT64 n = ki->esize;
    *out = NULL;
    if (rank > DXOI_MAX_RANK) return E_INVALIDARG;
    for (UINT32 i = 0; i < rank; i++) {
        if (shape[i] < 0) return E_INVALIDARG;
        n *= (UINT64)shape[i];
    }
    if (!(t = mem_alloc(sizeof(*t)))) return E_OUTOFMEMORY;
    t->b = (struct base){ 1, tensor_qi, ki->cls, tensor_dtor, tensor_qi_extra };
    t->v_typed = tensor_typed_vtbl; t->v_tensor = tensor_tensor_vtbl; t->v_fv = tensor_fv_vtbl;
    t->v_mb = tensor_mb_vtbl; t->v_close = tensor_close_vtbl; t->v_native = tensor_native_vtbl;
    t->ki = ki;
    t->rank = rank;
    for (UINT32 i = 0; i < rank; i++) t->shape[i] = shape[i];
    if (alloc) {
        HRESULT hr = tensor_alloc_data(t, n);
        if (FAILED(hr)) { mem_free(t); return hr; }
    }
    *out = t;
    return S_OK;
}

static HRESULT tensor_fill(struct tensor *t, UINT32 count, const void *data)
{
    UINT64 elems = t->nbytes / t->ki->esize;
    if (count != elems) return E_INVALIDARG;
    if (t->ki->kind == DXOI_FLOAT16) {
        const float *f = data;
        UINT16 *h = (UINT16 *)t->data;
        for (UINT64 i = 0; i < elems; i++) h[i] = f32_to_f16(f[i]);
    } else memcpy(t->data, data, t->nbytes);
    return S_OK;
}

/* ================================================================== factories */
struct factory { struct base b; void **v_af, **v_s1, **v_s2, **v_s3; const struct kindinfo *ki; const struct qi_entry *qi_kind; };
THUNKS(factory, v_af) THUNKS(factory, v_s1) THUNKS(factory, v_s2) THUNKS(factory, v_s3)

static HRESULT WINAPI factory_ActivateInstance(void *p, void **out) { (void)p; (void)out; NOTIMPL("ActivateInstance"); }
static void *factory_af_vtbl[] = { INSP(factory, v_af), factory_ActivateInstance };

/* ---- tensor statics (one factory per kind) */
static HRESULT tensor_factory_qi(struct base *b, const GUID *iid, void **out)
{
    struct factory *f = (void *)b;
    if (guid_eq(iid, f->ki->statics)) { *out = IFACE(f, v_s1); return S_OK; }
    if (guid_eq(iid, f->ki->statics2)) { *out = IFACE(f, v_s2); return S_OK; }
    return E_NOINTERFACE;
}
static HRESULT ret_tensor(struct tensor *t, void **out) { *out = IFACE(t, v_typed); return S_OK; }

static HRESULT WINAPI ts_Create(void *p, void **out)
{
    struct factory *f = SELF(factory, v_s1, p);
    struct tensor *t;
    HRESULT hr;
    CHECK_PTR(out);
    if (FAILED(hr = tensor_new(f->ki, 0, NULL, 0, &t))) return hr;
    t->unshaped = 1;
    return ret_tensor(t, out);
}
static HRESULT WINAPI ts_Create2(void *p, void *shape, void **out)
{
    struct factory *f = SELF(factory, v_s1, p);
    INT64 dims[DXOI_MAX_RANK];
    UINT32 rank;
    struct tensor *t;
    HRESULT hr;
    CHECK_PTR(out);
    if (FAILED(hr = read_shape_iterable(shape, dims, &rank))) return hr;
    if (FAILED(hr = tensor_new(f->ki, rank, dims, 1, &t))) return hr;
    return ret_tensor(t, out);
}
static HRESULT WINAPI ts_CreateFromArray(void *p, void *shape, UINT32 len, const void *data, void **out)
{
    struct factory *f = SELF(factory, v_s1, p);
    INT64 dims[DXOI_MAX_RANK];
    UINT32 rank;
    struct tensor *t;
    HRESULT hr;
    CHECK_PTR(out);
    if (FAILED(hr = read_shape_iterable(shape, dims, &rank))) return hr;
    if (FAILED(hr = tensor_new(f->ki, rank, dims, 1, &t))) return hr;
    if (FAILED(hr = tensor_fill(t, len, data))) { obj_release(&t->b); return hr; }
    return ret_tensor(t, out);
}
static HRESULT WINAPI ts_CreateFromIterable(void *p, void *shape, void *data, void **out)
{ (void)p; (void)shape; (void)data; (void)out; NOTIMPL("Tensor*::CreateFromIterable"); }
static HRESULT WINAPI ts_CreateFromShapeArrayAndDataArray(void *p, UINT32 rank, const INT64 *shape, UINT32 len,
                                                           const void *data, void **out)
{
    struct factory *f = SELF(factory, v_s2, p);
    struct tensor *t;
    HRESULT hr;
    CHECK_PTR(out);
    if (FAILED(hr = tensor_new(f->ki, rank, shape, 1, &t))) return hr;
    if (FAILED(hr = tensor_fill(t, len, data))) { obj_release(&t->b); return hr; }
    return ret_tensor(t, out);
}
static HRESULT WINAPI ts_CreateFromBuffer(void *p, UINT32 rank, const INT64 *shape, void *buffer, void **out)
{
    typedef HRESULT (WINAPI *bytes_fn)(void *, BYTE **);
    typedef HRESULT (WINAPI *cap_fn)(void *, UINT32 *);
    struct factory *f = SELF(factory, v_s2, p);
    struct tensor *t;
    void *access = NULL;
    BYTE *bytes = NULL;
    UINT32 cap = 0;
    HRESULT hr;
    CHECK_PTR(out);
    if (!buffer) return E_INVALIDARG;
    if (FAILED(hr = tensor_new(f->ki, rank, shape, 0, &t))) return hr;
    UINT64 need = t->ki->esize;
    for (UINT32 i = 0; i < rank; i++) need *= (UINT64)shape[i];
    if (FAILED(hr = com_qi(buffer, &IID_IBufferByteAccess, &access))) goto fail;
    hr = VCALL(access, 3, bytes_fn)(access, &bytes);
    com_release(access);
    if (FAILED(hr) || FAILED(hr = VCALL(buffer, 6, cap_fn)(buffer, &cap))) goto fail;
    if (cap < need) { hr = E_INVALIDARG; goto fail; }
    t->data = bytes;            /* the tensor aliases the caller's buffer, as WinML does */
    t->nbytes = need;
    t->ext = buffer;
    com_addref(buffer);
    return ret_tensor(t, out);
fail:
    obj_release(&t->b);
    return hr;
}
static void *ts_vtbl[] = { INSP(factory, v_s1), ts_Create, ts_Create2, ts_CreateFromArray, ts_CreateFromIterable };
static void *ts2_vtbl[] = { INSP(factory, v_s2), ts_CreateFromShapeArrayAndDataArray, ts_CreateFromBuffer };
static const struct qi_entry tensor_factory_qi_tbl[] = { { &IID_IActivationFactory, OFF(factory, v_af) }, { 0 } };
static struct factory tensor_factories[N_KINDS];

/* ================================================================== feature descriptors */
struct featdesc { struct base b; void **v_fd, **v_tfd; HSTRING name; char *name8; int tkind; UINT32 rank; INT64 shape[DXOI_MAX_RANK]; };
THUNKS(featdesc, v_fd) THUNKS(featdesc, v_tfd)
static void featdesc_dtor(struct base *b) { struct featdesc *d = (void *)b; WindowsDeleteString(d->name); mem_free(d->name8); mem_free(d); }
static HRESULT WINAPI fd_get_Name(void *p, HSTRING *out) { CHECK_PTR(out); return WindowsDuplicateString(SELF(featdesc, v_fd, p)->name, out); }
static HRESULT WINAPI fd_get_Description(void *p, HSTRING *out) { (void)p; CHECK_PTR(out); *out = NULL; return S_OK; }
static HRESULT WINAPI fd_get_Kind(void *p, int *out) { (void)p; CHECK_PTR(out); *out = FEATURE_TENSOR; return S_OK; }
static HRESULT WINAPI fd_get_IsRequired(void *p, boolean *out) { (void)p; CHECK_PTR(out); *out = 1; return S_OK; }
static HRESULT WINAPI tfd_get_TensorKind(void *p, int *out) { CHECK_PTR(out); *out = SELF(featdesc, v_tfd, p)->tkind; return S_OK; }
static HRESULT WINAPI tfd_get_Shape(void *p, void **out) { struct featdesc *d = SELF(featdesc, v_tfd, p); return i64vec_create(d->shape, d->rank, out); }
static void *fd_vtbl[] = { INSP(featdesc, v_fd), fd_get_Name, fd_get_Description, fd_get_Kind, fd_get_IsRequired };
static void *tfd_vtbl[] = { INSP(featdesc, v_tfd), tfd_get_TensorKind, tfd_get_Shape };
static const struct qi_entry featdesc_qi[] = {
    { &IID_ITensorFeatureDescriptor, OFF(featdesc, v_tfd) }, { &IID_ILearningModelFeatureDescriptor, OFF(featdesc, v_fd) }, { 0 } };

/* IVectorView<ILearningModelFeatureDescriptor> over an array of featdesc */
struct fdvec { struct base b; void **v_view, **v_iterable; UINT32 n; struct featdesc **items; };
struct fditer { struct base b; void **v_it; struct fdvec *vec; UINT32 pos; };
THUNKS(fdvec, v_view) THUNKS(fdvec, v_iterable) THUNKS(fditer, v_it)
static void fdvec_dtor(struct base *b)
{
    struct fdvec *v = (void *)b;
    for (UINT32 i = 0; i < v->n; i++) obj_release(&v->items[i]->b);
    mem_free(v->items);
    mem_free(v);
}
static void fditer_dtor(struct base *b) { struct fditer *it = (void *)b; obj_release(&it->vec->b); mem_free(it); }
static HRESULT WINAPI fdvec_GetAt(void *p, UINT32 i, void **out)
{
    struct fdvec *v = SELF(fdvec, v_view, p);
    CHECK_PTR(out);
    if (i >= v->n) return E_BOUNDS;
    *out = IFACE(v->items[i], v_fd);
    obj_addref(&v->items[i]->b);
    return S_OK;
}
static HRESULT WINAPI fdvec_get_Size(void *p, UINT32 *out) { CHECK_PTR(out); *out = SELF(fdvec, v_view, p)->n; return S_OK; }
static HRESULT WINAPI fdvec_IndexOf(void *p, void *item, UINT32 *idx, boolean *found)
{
    struct fdvec *v = SELF(fdvec, v_view, p);
    CHECK_PTR(idx); CHECK_PTR(found);
    for (UINT32 i = 0; i < v->n; i++)
        if (item == IFACE(v->items[i], v_fd)) { *idx = i; *found = 1; return S_OK; }
    *idx = 0; *found = 0;
    return S_OK;
}
static HRESULT WINAPI fdvec_GetMany(void *p, UINT32 start, UINT32 cap, void **items, UINT32 *actual)
{
    struct fdvec *v = SELF(fdvec, v_view, p);
    CHECK_PTR(actual);
    *actual = 0;
    if (start > v->n) return E_BOUNDS;
    for (UINT32 i = start; i < v->n && *actual < cap; i++) {
        items[(*actual)++] = IFACE(v->items[i], v_fd);
        obj_addref(&v->items[i]->b);
    }
    return S_OK;
}
static const struct qi_entry fditer_qi[] = { { &IID_IIterator_FeatureDesc, OFF(fditer, v_it) }, { 0 } };
static HRESULT WINAPI fditer_get_Current(void *p, void **out)
{
    struct fditer *it = SELF(fditer, v_it, p);
    CHECK_PTR(out);
    if (it->pos >= it->vec->n) return E_BOUNDS;
    *out = IFACE(it->vec->items[it->pos], v_fd);
    obj_addref(&it->vec->items[it->pos]->b);
    return S_OK;
}
static HRESULT WINAPI fditer_get_HasCurrent(void *p, boolean *out)
{ struct fditer *it = SELF(fditer, v_it, p); CHECK_PTR(out); *out = it->pos < it->vec->n; return S_OK; }
static HRESULT WINAPI fditer_MoveNext(void *p, boolean *out)
{ struct fditer *it = SELF(fditer, v_it, p); CHECK_PTR(out); if (it->pos < it->vec->n) it->pos++; *out = it->pos < it->vec->n; return S_OK; }
static HRESULT WINAPI fditer_GetMany(void *p, UINT32 cap, void **items, UINT32 *actual)
{
    struct fditer *it = SELF(fditer, v_it, p);
    CHECK_PTR(actual);
    *actual = 0;
    while (it->pos < it->vec->n && *actual < cap) {
        items[(*actual)++] = IFACE(it->vec->items[it->pos], v_fd);
        obj_addref(&it->vec->items[it->pos++]->b);
    }
    return S_OK;
}
static void *fditer_vtbl[] = { INSP(fditer, v_it), fditer_get_Current, fditer_get_HasCurrent, fditer_MoveNext, fditer_GetMany };
static HRESULT WINAPI fdvec_First(void *p, void **out)
{
    struct fdvec *v = SELF(fdvec, v_iterable, p);
    struct fditer *it;
    CHECK_PTR(out);
    if (!(it = mem_alloc(sizeof(*it)))) return E_OUTOFMEMORY;
    it->b = (struct base){ 1, fditer_qi, L"Windows.Foundation.Collections.IIterator`1<Microsoft.AI.MachineLearning.ILearningModelFeatureDescriptor>", fditer_dtor, NULL };
    it->v_it = fditer_vtbl;
    it->vec = v;
    obj_addref(&v->b);
    *out = IFACE(it, v_it);
    return S_OK;
}
static void *fdvec_view_vtbl[] = { INSP(fdvec, v_view), fdvec_GetAt, fdvec_get_Size, fdvec_IndexOf, fdvec_GetMany };
static void *fdvec_iterable_vtbl[] = { INSP(fdvec, v_iterable), fdvec_First };
static const struct qi_entry fdvec_qi[] = {
    { &IID_IVectorView_FeatureDesc, OFF(fdvec, v_view) }, { &IID_IIterable_FeatureDesc, OFF(fdvec, v_iterable) }, { 0 } };

static HRESULT fdvec_create(struct featdesc **items, UINT32 n, void **out)
{
    struct fdvec *v;
    CHECK_PTR(out);
    if (!(v = mem_alloc(sizeof(*v))) || !(v->items = mem_alloc(n * sizeof(*v->items)))) { mem_free(v); return E_OUTOFMEMORY; }
    v->b = (struct base){ 1, fdvec_qi, L"Windows.Foundation.Collections.IVectorView`1<Microsoft.AI.MachineLearning.ILearningModelFeatureDescriptor>", fdvec_dtor, NULL };
    v->v_view = fdvec_view_vtbl;
    v->v_iterable = fdvec_iterable_vtbl;
    v->n = n;
    for (UINT32 i = 0; i < n; i++) { v->items[i] = items[i]; obj_addref(&items[i]->b); }
    *out = IFACE(v, v_view);
    return S_OK;
}

/* ================================================================== string -> object maps */
struct kvlist { UINT32 n, cap; HSTRING *keys; void **vals; };

static int hstr_eq(HSTRING a, HSTRING b)
{
    UINT32 la, lb;
    const WCHAR *pa = WindowsGetStringRawBuffer(a, &la), *pb = WindowsGetStringRawBuffer(b, &lb);
    return la == lb && !memcmp(pa, pb, la * sizeof(WCHAR));
}
static int hstr_eq_utf8(HSTRING a, const char *s)
{
    char *u = hstr_to_utf8(a);
    int r = u && !strcmp(u, s);
    mem_free(u);
    return r;
}
static int kv_find(struct kvlist *l, HSTRING key)
{
    for (UINT32 i = 0; i < l->n; i++) if (hstr_eq(l->keys[i], key)) return (int)i;
    return -1;
}
static HRESULT kv_set(struct kvlist *l, HSTRING key, void *val)
{
    int i = kv_find(l, key);
    HRESULT hr;
    if (i >= 0) {
        if (val) com_addref(val);
        if (l->vals[i]) com_release(l->vals[i]);
        l->vals[i] = val;
        return S_OK;
    }
    if (l->n == l->cap) {
        UINT32 cap = l->cap ? l->cap * 2 : 8;
        HSTRING *k = mem_realloc(l->keys, cap * sizeof(*k));
        if (!k) return E_OUTOFMEMORY;
        l->keys = k;
        void **v = mem_realloc(l->vals, cap * sizeof(*v));
        if (!v) return E_OUTOFMEMORY;
        l->vals = v;
        l->cap = cap;
    }
    if (FAILED(hr = WindowsDuplicateString(key, &l->keys[l->n]))) return hr;
    if (val) com_addref(val);
    l->vals[l->n++] = val;
    return S_OK;
}
static void kv_clear(struct kvlist *l)
{
    for (UINT32 i = 0; i < l->n; i++) { WindowsDeleteString(l->keys[i]); if (l->vals[i]) com_release(l->vals[i]); }
    mem_free(l->keys); mem_free(l->vals);
    memset(l, 0, sizeof(*l));
}

struct kvp { struct base b; void **v_kvp; HSTRING key; void *val; };
THUNKS(kvp, v_kvp)
static void kvp_dtor(struct base *b) { struct kvp *k = (void *)b; WindowsDeleteString(k->key); if (k->val) com_release(k->val); mem_free(k); }
static HRESULT WINAPI kvp_get_Key(void *p, HSTRING *out) { CHECK_PTR(out); return WindowsDuplicateString(SELF(kvp, v_kvp, p)->key, out); }
static HRESULT WINAPI kvp_get_Value(void *p, void **out)
{ struct kvp *k = SELF(kvp, v_kvp, p); CHECK_PTR(out); *out = k->val; if (k->val) com_addref(k->val); return S_OK; }
static void *kvp_vtbl[] = { INSP(kvp, v_kvp), kvp_get_Key, kvp_get_Value };
static const struct qi_entry kvp_qi[] = { { &IID_IKeyValuePair_String_Object, OFF(kvp, v_kvp) }, { 0 } };

struct kviter { struct base b; void **v_it; struct base *owner; struct kvlist *list; UINT32 pos; };
THUNKS(kviter, v_it)
static void kviter_dtor(struct base *b) { struct kviter *it = (void *)b; obj_release(it->owner); mem_free(it); }
static HRESULT kvp_make(struct kvlist *l, UINT32 i, void **out)
{
    struct kvp *k;
    if (!(k = mem_alloc(sizeof(*k)))) return E_OUTOFMEMORY;
    k->b = (struct base){ 1, kvp_qi, L"Windows.Foundation.Collections.IKeyValuePair`2<String, Object>", kvp_dtor, NULL };
    k->v_kvp = kvp_vtbl;
    WindowsDuplicateString(l->keys[i], &k->key);
    k->val = l->vals[i];
    if (k->val) com_addref(k->val);
    *out = IFACE(k, v_kvp);
    return S_OK;
}
static HRESULT WINAPI kviter_get_Current(void *p, void **out)
{ struct kviter *it = SELF(kviter, v_it, p); CHECK_PTR(out); if (it->pos >= it->list->n) return E_BOUNDS; return kvp_make(it->list, it->pos, out); }
static HRESULT WINAPI kviter_get_HasCurrent(void *p, boolean *out)
{ struct kviter *it = SELF(kviter, v_it, p); CHECK_PTR(out); *out = it->pos < it->list->n; return S_OK; }
static HRESULT WINAPI kviter_MoveNext(void *p, boolean *out)
{ struct kviter *it = SELF(kviter, v_it, p); CHECK_PTR(out); if (it->pos < it->list->n) it->pos++; *out = it->pos < it->list->n; return S_OK; }
static HRESULT WINAPI kviter_GetMany(void *p, UINT32 cap, void **items, UINT32 *actual)
{
    struct kviter *it = SELF(kviter, v_it, p);
    CHECK_PTR(actual);
    *actual = 0;
    while (it->pos < it->list->n && *actual < cap) {
        HRESULT hr = kvp_make(it->list, it->pos, &items[*actual]);
        if (FAILED(hr)) return hr;
        (*actual)++; it->pos++;
    }
    return S_OK;
}
static void *kviter_vtbl[] = { INSP(kviter, v_it), kviter_get_Current, kviter_get_HasCurrent, kviter_MoveNext, kviter_GetMany };
static const struct qi_entry kviter_qi[] = { { &IID_IIterator_KVP_String_Object, OFF(kviter, v_it) }, { 0 } };
static HRESULT kviter_create(struct base *owner, struct kvlist *l, void **out)
{
    struct kviter *it;
    CHECK_PTR(out);
    if (!(it = mem_alloc(sizeof(*it)))) return E_OUTOFMEMORY;
    it->b = (struct base){ 1, kviter_qi, L"Windows.Foundation.Collections.IIterator`1<Windows.Foundation.Collections.IKeyValuePair`2<String, Object>>", kviter_dtor, NULL };
    it->v_it = kviter_vtbl;
    it->owner = owner;
    obj_addref(owner);
    it->list = l;
    *out = IFACE(it, v_it);
    return S_OK;
}

static HRESULT kv_Lookup(struct kvlist *l, HSTRING key, void **out)
{
    int i = kv_find(l, key);
    CHECK_PTR(out);
    if (i < 0) { *out = NULL; return E_BOUNDS; }
    *out = l->vals[i];
    if (*out) com_addref(*out);
    return S_OK;
}
static HRESULT kv_HasKey(struct kvlist *l, HSTRING key, boolean *out) { CHECK_PTR(out); *out = kv_find(l, key) >= 0; return S_OK; }
static HRESULT WINAPI map_Split(void *p, void **a, void **b) { (void)p; CHECK_PTR(a); CHECK_PTR(b); *a = *b = NULL; return S_OK; }

/* Plain IMapView<String, Object> (evaluation outputs) */
struct strmap { struct base b; void **v_map, **v_iterable; struct kvlist list; };
THUNKS(strmap, v_map) THUNKS(strmap, v_iterable)
static void strmap_dtor(struct base *b) { struct strmap *m = (void *)b; kv_clear(&m->list); mem_free(m); }
static HRESULT WINAPI strmap_Lookup(void *p, HSTRING k, void **out) { return kv_Lookup(&SELF(strmap, v_map, p)->list, k, out); }
static HRESULT WINAPI strmap_get_Size(void *p, UINT32 *out) { CHECK_PTR(out); *out = SELF(strmap, v_map, p)->list.n; return S_OK; }
static HRESULT WINAPI strmap_HasKey(void *p, HSTRING k, boolean *out) { return kv_HasKey(&SELF(strmap, v_map, p)->list, k, out); }
static HRESULT WINAPI strmap_First(void *p, void **out) { struct strmap *m = SELF(strmap, v_iterable, p); return kviter_create(&m->b, &m->list, out); }
static void *strmap_map_vtbl[] = { INSP(strmap, v_map), strmap_Lookup, strmap_get_Size, strmap_HasKey, map_Split };
static void *strmap_iterable_vtbl[] = { INSP(strmap, v_iterable), strmap_First };
static const struct qi_entry strmap_qi[] = {
    { &IID_IMapView_String_Object, OFF(strmap, v_map) }, { &IID_IIterable_KVP_String_Object, OFF(strmap, v_iterable) }, { 0 } };
static struct strmap *strmap_new(void)
{
    struct strmap *m = mem_alloc(sizeof(*m));
    if (!m) return NULL;
    m->b = (struct base){ 1, strmap_qi, L"Windows.Foundation.Collections.IMapView`2<String, Object>", strmap_dtor, NULL };
    m->v_map = strmap_map_vtbl;
    m->v_iterable = strmap_iterable_vtbl;
    return m;
}

/* Empty IMapView<String, String> (model metadata) */
struct emptymap { struct base b; void **v_map, **v_iterable; };
struct emptyiter { struct base b; void **v_it; };
THUNKS(emptymap, v_map) THUNKS(emptymap, v_iterable) THUNKS(emptyiter, v_it)
static HRESULT WINAPI emptymap_Lookup(void *p, HSTRING k, HSTRING *out) { (void)p; (void)k; CHECK_PTR(out); *out = NULL; return E_BOUNDS; }
static HRESULT WINAPI emptymap_get_Size(void *p, UINT32 *out) { (void)p; CHECK_PTR(out); *out = 0; return S_OK; }
static HRESULT WINAPI emptymap_HasKey(void *p, HSTRING k, boolean *out) { (void)p; (void)k; CHECK_PTR(out); *out = 0; return S_OK; }
static HRESULT WINAPI emptyiter_get_Current(void *p, void **out) { (void)p; CHECK_PTR(out); *out = NULL; return E_BOUNDS; }
static HRESULT WINAPI emptyiter_get_HasCurrent(void *p, boolean *out) { (void)p; CHECK_PTR(out); *out = 0; return S_OK; }
static HRESULT WINAPI emptyiter_GetMany(void *p, UINT32 cap, void **items, UINT32 *actual) { (void)p; (void)cap; (void)items; CHECK_PTR(actual); *actual = 0; return S_OK; }
static void *emptyiter_vtbl[] = { INSP(emptyiter, v_it), emptyiter_get_Current, emptyiter_get_HasCurrent, emptyiter_get_HasCurrent, emptyiter_GetMany };
static const struct qi_entry emptyiter_qi[] = { { &IID_IIterator_KVP_String_String, OFF(emptyiter, v_it) }, { 0 } };
static struct emptyiter empty_iter = { { 1, emptyiter_qi, L"Windows.Foundation.Collections.IIterator`1<Windows.Foundation.Collections.IKeyValuePair`2<String, String>>", NULL, NULL }, emptyiter_vtbl };
static HRESULT WINAPI emptymap_First(void *p, void **out) { (void)p; CHECK_PTR(out); *out = IFACE(&empty_iter, v_it); return S_OK; }
static void *emptymap_map_vtbl[] = { INSP(emptymap, v_map), emptymap_Lookup, emptymap_get_Size, emptymap_HasKey, map_Split };
static void *emptymap_iterable_vtbl[] = { INSP(emptymap, v_iterable), emptymap_First };
static const struct qi_entry emptymap_qi[] = {
    { &IID_IMapView_String_String, OFF(emptymap, v_map) }, { &IID_IIterable_KVP_String_String, OFF(emptymap, v_iterable) }, { 0 } };
static struct emptymap empty_metadata = { { 1, emptymap_qi, L"Windows.Foundation.Collections.IMapView`2<String, String>", NULL, NULL }, emptymap_map_vtbl, emptymap_iterable_vtbl };

/* ================================================================== completed async operations */
struct asyncop { struct base b; void **v_op, **v_info; const GUID *iid; void *result; void *handler; HRESULT hr; };
THUNKS(asyncop, v_op) THUNKS(asyncop, v_info)
static void asyncop_dtor(struct base *b)
{
    struct asyncop *op = (void *)b;
    if (op->result) com_release(op->result);
    if (op->handler) com_release(op->handler);
    mem_free(op);
}
static HRESULT asyncop_qi_extra(struct base *b, const GUID *iid, void **out)
{
    struct asyncop *op = (void *)b;
    if (!guid_eq(iid, op->iid)) return E_NOINTERFACE;
    *out = IFACE(op, v_op);
    obj_addref(b);
    return S_OK;
}
static HRESULT WINAPI asyncop_put_Completed(void *p, void *handler)
{
    typedef HRESULT (WINAPI *invoke_fn)(void *, void *, int);
    struct asyncop *op = SELF(asyncop, v_op, p);
    CHECK_PTR(handler);
    if (op->handler) return E_ILLEGAL_DELEGATE_ASSIGNMENT;
    com_addref(handler);
    op->handler = handler;
    return VCALL(handler, 3, invoke_fn)(handler, IFACE(op, v_op), FAILED(op->hr) ? ASYNC_ERROR : ASYNC_COMPLETED);
}
static HRESULT WINAPI asyncop_get_Completed(void *p, void **out)
{ struct asyncop *op = SELF(asyncop, v_op, p); CHECK_PTR(out); *out = op->handler; if (op->handler) com_addref(op->handler); return S_OK; }
static HRESULT WINAPI asyncop_GetResults(void *p, void **out)
{
    struct asyncop *op = SELF(asyncop, v_op, p);
    CHECK_PTR(out);
    if (FAILED(op->hr)) return op->hr;
    *out = op->result;
    if (op->result) com_addref(op->result);
    return S_OK;
}
static HRESULT WINAPI info_get_Id(void *p, UINT32 *out) { (void)p; CHECK_PTR(out); *out = 1; return S_OK; }
static HRESULT WINAPI info_get_Status(void *p, int *out) { CHECK_PTR(out); *out = FAILED(SELF(asyncop, v_info, p)->hr) ? ASYNC_ERROR : ASYNC_COMPLETED; return S_OK; }
static HRESULT WINAPI info_get_ErrorCode(void *p, HRESULT *out) { CHECK_PTR(out); *out = SELF(asyncop, v_info, p)->hr; return S_OK; }
static HRESULT WINAPI info_Cancel(void *p) { (void)p; return S_OK; }
static HRESULT WINAPI info_Close(void *p) { (void)p; return S_OK; }
static void *asyncop_op_vtbl[] = { INSP(asyncop, v_op), asyncop_put_Completed, asyncop_get_Completed, asyncop_GetResults };
static void *asyncop_info_vtbl[] = { INSP(asyncop, v_info), info_get_Id, info_get_Status, info_get_ErrorCode, info_Cancel, info_Close };
static const struct qi_entry asyncop_qi[] = { { &IID_IAsyncInfo, OFF(asyncop, v_info) }, { 0 } };

/* Takes ownership of `result` (an interface pointer). */
static HRESULT asyncop_completed(const GUID *iid, void *result, HRESULT hr, void **out)
{
    struct asyncop *op;
    if (!(op = mem_alloc(sizeof(*op)))) { if (result) com_release(result); return E_OUTOFMEMORY; }
    op->b = (struct base){ 1, asyncop_qi, L"Windows.Foundation.IAsyncOperation`1", asyncop_dtor, asyncop_qi_extra };
    op->v_op = asyncop_op_vtbl;
    op->v_info = asyncop_info_vtbl;
    op->iid = iid;
    op->result = result;
    op->hr = hr;
    *out = IFACE(op, v_op);
    return S_OK;
}

/* ================================================================== LearningModel */
struct model {
    struct base b;
    void **v_model, **v_close;
    UINT32 remote_id;
    int closed;
    HSTRING author, name, domain, desc;
    INT64 version;
    UINT32 n_in, n_out;
    struct featdesc **in, **out;
};
THUNKS(model, v_model) THUNKS(model, v_close)

static void model_free_remote(struct model *m)
{
    struct conn *c;
    UINT64 len;
    if (!m->remote_id || FAILED(conn_get(&c))) return;
    struct seg seg = { &m->remote_id, 4 };
    if (SUCCEEDED_HR(rpc_send(c, DXOI_FREE_MODEL, &seg, 1)) && SUCCEEDED_HR(rpc_reply(c, &len)) && SUCCEEDED_HR(rpc_end(c)))
        conn_put(c);
    else conn_drop(c);
    m->remote_id = 0;
}
static void model_dtor(struct base *b)
{
    struct model *m = (void *)b;
    model_free_remote(m);
    for (UINT32 i = 0; i < m->n_in; i++) obj_release(&m->in[i]->b);
    for (UINT32 i = 0; i < m->n_out; i++) obj_release(&m->out[i]->b);
    mem_free(m->in); mem_free(m->out);
    WindowsDeleteString(m->author); WindowsDeleteString(m->name);
    WindowsDeleteString(m->domain); WindowsDeleteString(m->desc);
    mem_free(m);
}
static HRESULT model_qi_extra(struct base *b, const GUID *iid, void **out)
{
    if (!guid_eq(iid, &IID_DxoModel)) return E_NOINTERFACE;
    *out = b; obj_addref(b); return S_OK;
}
static HRESULT WINAPI model_get_Author(void *p, HSTRING *o) { CHECK_PTR(o); return WindowsDuplicateString(SELF(model, v_model, p)->author, o); }
static HRESULT WINAPI model_get_Name(void *p, HSTRING *o) { CHECK_PTR(o); return WindowsDuplicateString(SELF(model, v_model, p)->name, o); }
static HRESULT WINAPI model_get_Domain(void *p, HSTRING *o) { CHECK_PTR(o); return WindowsDuplicateString(SELF(model, v_model, p)->domain, o); }
static HRESULT WINAPI model_get_Description(void *p, HSTRING *o) { CHECK_PTR(o); return WindowsDuplicateString(SELF(model, v_model, p)->desc, o); }
static HRESULT WINAPI model_get_Version(void *p, INT64 *o) { CHECK_PTR(o); *o = SELF(model, v_model, p)->version; return S_OK; }
static HRESULT WINAPI model_get_Metadata(void *p, void **o) { (void)p; CHECK_PTR(o); *o = IFACE(&empty_metadata, v_map); return S_OK; }
static HRESULT WINAPI model_get_InputFeatures(void *p, void **o) { struct model *m = SELF(model, v_model, p); return fdvec_create(m->in, m->n_in, o); }
static HRESULT WINAPI model_get_OutputFeatures(void *p, void **o) { struct model *m = SELF(model, v_model, p); return fdvec_create(m->out, m->n_out, o); }
static HRESULT WINAPI model_Close(void *p)
{
    /* WinML: closing the model frees its memory; existing sessions keep working (the server
     * keeps the bytes as long as a session references them). */
    struct model *m = SELF(model, v_close, p);
    m->closed = 1;
    model_free_remote(m);
    return S_OK;
}
static void *model_vtbl[] = { INSP(model, v_model), model_get_Author, model_get_Name, model_get_Domain, model_get_Description,
                              model_get_Version, model_get_Metadata, model_get_InputFeatures, model_get_OutputFeatures };
static void *model_close_vtbl[] = { INSP(model, v_close), model_Close };
static const struct qi_entry model_qi[] = { { &IID_ILearningModel, OFF(model, v_model) }, { &IID_IClosable, OFF(model, v_close) }, { 0 } };

static HRESULT read_featdescs(struct conn *c, UINT32 *n_out, struct featdesc ***out)
{
    UINT32 n;
    HRESULT hr;
    if (FAILED(hr = rpc_read_u32(c, &n))) return hr;
    if (n > 4096) return E_FAIL;
    *out = mem_alloc(n * sizeof(**out));
    *n_out = 0;
    for (UINT32 i = 0; i < n; i++) {
        struct featdesc *d = mem_alloc(sizeof(*d));
        UINT32 rank;
        if (!d) return E_OUTOFMEMORY;
        d->b = (struct base){ 1, featdesc_qi, L"Microsoft.AI.MachineLearning.TensorFeatureDescriptor", featdesc_dtor, NULL };
        d->v_fd = fd_vtbl; d->v_tfd = tfd_vtbl;
        (*out)[(*n_out)++] = d;
        if (FAILED(hr = rpc_read_str(c, &d->name8))) return hr;
        if (FAILED(hr = hstr_from_utf8(d->name8, (UINT32)strlen(d->name8), &d->name))) return hr;
        if (FAILED(hr = rpc_read_u32(c, (UINT32 *)&d->tkind)) || FAILED(hr = rpc_read_u32(c, &rank))) return hr;
        if (rank > DXOI_MAX_RANK) return E_FAIL;
        d->rank = rank;
        for (UINT32 k = 0; k < rank; k++) if (FAILED(hr = rpc_read_u64(c, (UINT64 *)&d->shape[k]))) return hr;
    }
    return S_OK;
}

static HRESULT model_load_bytes(const void *bytes, UINT64 len, void **out)
{
    struct conn *c;
    struct model *m;
    struct wbuf w = {0};
    UINT64 rlen;
    char *s[4] = {0};
    HRESULT hr;
    double t0 = now_ms();

    if (!(m = mem_alloc(sizeof(*m)))) return E_OUTOFMEMORY;
    m->b = (struct base){ 1, model_qi, L"Microsoft.AI.MachineLearning.LearningModel", model_dtor, model_qi_extra };
    m->v_model = model_vtbl;
    m->v_close = model_close_vtbl;
    if (FAILED(hr = conn_get(&c))) { mem_free(m); return hr; }
    wb_u64(&w, len);
    struct seg segs[2] = { { w.p, w.len }, { bytes, len } };
    hr = rpc_send(c, DXOI_LOAD_MODEL, segs, 2);
    wb_free(&w);
    if (SUCCEEDED_HR(hr)) hr = rpc_reply(c, &rlen);
    if (SUCCEEDED_HR(hr)) hr = rpc_read_u32(c, &m->remote_id);
    for (int i = 0; i < 4 && SUCCEEDED_HR(hr); i++) hr = rpc_read_str(c, &s[i]);
    if (SUCCEEDED_HR(hr)) hr = rpc_read_u64(c, (UINT64 *)&m->version);
    if (SUCCEEDED_HR(hr)) hr = read_featdescs(c, &m->n_in, &m->in);
    if (SUCCEEDED_HR(hr)) hr = read_featdescs(c, &m->n_out, &m->out);
    if (SUCCEEDED_HR(hr)) hr = rpc_end(c);
    if (hr == DXOI_E_SERVER) { rpc_end(c); conn_put(c); }
    else if (SUCCEEDED_HR(hr)) conn_put(c);
    else conn_drop(c);
    if (SUCCEEDED_HR(hr)) {
        hstr_from_utf8(s[0], (UINT32)strlen(s[0]), &m->author);
        hstr_from_utf8(s[1], (UINT32)strlen(s[1]), &m->domain);
        hstr_from_utf8(s[2], (UINT32)strlen(s[2]), &m->name);
        hstr_from_utf8(s[3], (UINT32)strlen(s[3]), &m->desc);
        VLOG("LoadModel: %llu bytes -> model %u '%s' (%u in, %u out) in %.0f ms", len, m->remote_id, s[2],
             m->n_in, m->n_out, now_ms() - t0);
    }
    for (int i = 0; i < 4; i++) mem_free(s[i]);
    if (FAILED(hr)) { logmsg("LoadModel (%llu bytes) failed: %08lx", len, (unsigned long)hr); obj_release(&m->b); return hr; }
    *out = IFACE(m, v_model);
    return S_OK;
}

/* Read all bytes of an IRandomAccessStreamReference (PhotoLab: decrypted model in memory). */
static HRESULT wait_async(void *op)
{
    typedef HRESULT (WINAPI *status_fn)(void *, int *);
    typedef HRESULT (WINAPI *err_fn)(void *, HRESULT *);
    void *info;
    int st = ASYNC_STARTED;
    HRESULT hr, code = S_OK;
    if (FAILED(hr = com_qi(op, &IID_IAsyncInfo, &info))) return hr;
    for (int i = 0; SUCCEEDED_HR(hr = VCALL(info, 7, status_fn)(info, &st)) && st == ASYNC_STARTED; i++) Sleep(i < 100 ? 0 : 1);
    if (SUCCEEDED_HR(hr) && st != ASYNC_COMPLETED) { VCALL(info, 8, err_fn)(info, &code); hr = FAILED(code) ? code : E_FAIL; }
    com_release(info);
    return hr;
}

static HRESULT read_stream_ref(void *ref, BYTE **out, UINT64 *out_len)
{
    typedef HRESULT (WINAPI *open_fn)(void *, void **);
    typedef HRESULT (WINAPI *results_fn)(void *, void **);
    typedef HRESULT (WINAPI *size_fn)(void *, UINT64 *);
    typedef HRESULT (WINAPI *seek_fn)(void *, UINT64);
    typedef HRESULT (WINAPI *create_fn)(void *, UINT32, void **);
    typedef HRESULT (WINAPI *read_fn)(void *, void *, UINT32, int, void **);
    typedef HRESULT (WINAPI *len_fn)(void *, UINT32 *);
    typedef HRESULT (WINAPI *bytes_fn)(void *, BYTE **);
    void *op = NULL, *stream = NULL, *ras = NULL, *input = NULL, *factory = NULL, *buf = NULL, *access = NULL;
    HSTRING cls = NULL;
    UINT64 size = 0, done = 0;
    BYTE *data = NULL, *bytes;
    HRESULT hr;

    if (!ref) return E_INVALIDARG;
    if (FAILED(hr = VCALL(ref, 6, open_fn)(ref, &op))) goto done;                 /* OpenReadAsync */
    if (FAILED(hr = wait_async(op))) goto done;
    if (FAILED(hr = VCALL(op, 8, results_fn)(op, &stream))) goto done;           /* GetResults */
    if (FAILED(hr = com_qi(stream, &IID_IRandomAccessStream, &ras))) goto done;
    if (FAILED(hr = VCALL(ras, 6, size_fn)(ras, &size))) goto done;              /* get_Size */
    VCALL(ras, 11, seek_fn)(ras, 0);                                               /* Seek(0) */
    if (FAILED(hr = com_qi(stream, &IID_IInputStream, &input))) goto done;
    if (!size || size > (4ull << 30) || !(data = VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE))) {
        hr = size ? E_OUTOFMEMORY : E_INVALIDARG;
        goto done;
    }
    /* Windows.Storage.Streams.Buffer, exactly as WinML reads it (Wine implements this path). */
    if (FAILED(hr = hstr_from_w(L"Windows.Storage.Streams.Buffer", &cls))) goto done;
    if (FAILED(hr = RoGetActivationFactory(cls, &IID_IBufferFactory, &factory))) goto done;
    while (done < size) {
        UINT32 chunk = size - done > (64u << 20) ? (64u << 20) : (UINT32)(size - done), got = 0;
        void *rop = NULL, *rbuf = NULL;
        if (FAILED(hr = VCALL(factory, 6, create_fn)(factory, chunk, &buf))) goto done;   /* Create(capacity) */
        hr = VCALL(input, 6, read_fn)(input, buf, chunk, 0, &rop);                          /* ReadAsync */
        if (SUCCEEDED_HR(hr)) hr = wait_async(rop);
        if (SUCCEEDED_HR(hr)) hr = VCALL(rop, 10, results_fn)(rop, &rbuf);                 /* GetResults */
        SAFE_RELEASE(rop);
        if (SUCCEEDED_HR(hr)) hr = VCALL(rbuf, 7, len_fn)(rbuf, &got);                     /* get_Length */
        if (SUCCEEDED_HR(hr)) hr = com_qi(rbuf, &IID_IBufferByteAccess, &access);
        if (SUCCEEDED_HR(hr)) hr = VCALL(access, 3, bytes_fn)(access, &bytes);
        if (SUCCEEDED_HR(hr)) memcpy(data + done, bytes, got);
        SAFE_RELEASE(access); SAFE_RELEASE(rbuf); SAFE_RELEASE(buf);
        if (FAILED(hr)) goto done;
        if (!got) { hr = E_FAIL; goto done; }
        done += got;
    }
    *out = data;
    *out_len = size;
    data = NULL;
done:
    if (data) VirtualFree(data, 0, MEM_RELEASE);
    WindowsDeleteString(cls);
    SAFE_RELEASE(buf); SAFE_RELEASE(factory); SAFE_RELEASE(input); SAFE_RELEASE(ras); SAFE_RELEASE(stream); SAFE_RELEASE(op);
    if (FAILED(hr)) logmsg("reading model stream failed: %08lx (%llu of %llu bytes)", (unsigned long)hr, done, size);
    return hr;
}

static HRESULT read_file_path(HSTRING path, BYTE **out, UINT64 *len)
{
    UINT32 n;
    const WCHAR *w = WindowsGetStringRawBuffer(path, &n);
    WCHAR *z = mem_alloc((n + 1) * sizeof(WCHAR));
    HANDLE f;
    INT64 size = 0;
    BYTE *data;
    UINT64 done = 0;
    if (!z) return E_OUTOFMEMORY;
    memcpy(z, w, n * sizeof(WCHAR));
    f = CreateFileW(z, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    mem_free(z);
    if (f == INVALID_HANDLE_VALUE) return HRESULT_FROM_WIN32(GetLastError());
    if (!GetFileSizeEx(f, &size) || size <= 0 || !(data = VirtualAlloc(NULL, (UINT64)size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE))) {
        CloseHandle(f);
        return E_FAIL;
    }
    while (done < (UINT64)size) {
        DWORD got = 0, want = (UINT64)size - done > (1u << 30) ? (1u << 30) : (DWORD)((UINT64)size - done);
        if (!ReadFile(f, data + done, want, &got, NULL) || !got) { CloseHandle(f); VirtualFree(data, 0, MEM_RELEASE); return E_FAIL; }
        done += got;
    }
    CloseHandle(f);
    *out = data;
    *len = (UINT64)size;
    return S_OK;
}

static HRESULT WINAPI ms_LoadFromStream(void *p, void *ref, void **out)
{
    BYTE *data;
    UINT64 len;
    HRESULT hr;
    (void)p;
    CHECK_PTR(out);
    if (FAILED(hr = read_stream_ref(ref, &data, &len))) return hr;
    hr = model_load_bytes(data, len, out);
    VirtualFree(data, 0, MEM_RELEASE);
    return hr;
}
static HRESULT WINAPI ms_LoadFromFilePath(void *p, HSTRING path, void **out)
{
    BYTE *data;
    UINT64 len;
    HRESULT hr;
    (void)p;
    CHECK_PTR(out);
    if (FAILED(hr = read_file_path(path, &data, &len))) return hr;
    hr = model_load_bytes(data, len, out);
    VirtualFree(data, 0, MEM_RELEASE);
    return hr;
}
static HRESULT WINAPI ms_LoadFromStreamAsync(void *p, void *ref, void **op)
{
    void *m = NULL;
    HRESULT hr = ms_LoadFromStream(p, ref, &m);
    CHECK_PTR(op);
    return asyncop_completed(&IID_IAsyncOperation_LearningModel, m, hr, op);
}
static HRESULT WINAPI ms_LoadFromStorageFileAsync(void *p, void *file, void **op) { (void)p; (void)file; (void)op; NOTIMPL("LearningModel::LoadFromStorageFileAsync"); }
static HRESULT WINAPI ms_LoadFromStorageFileWithOPAsync(void *p, void *file, void *prov, void **op) { (void)prov; return ms_LoadFromStorageFileAsync(p, file, op); }
static HRESULT WINAPI ms_LoadFromStreamWithOPAsync(void *p, void *ref, void *prov, void **op) { (void)prov; return ms_LoadFromStreamAsync(p, ref, op); }
static HRESULT WINAPI ms_LoadFromFilePathWithOP(void *p, HSTRING path, void *prov, void **out) { (void)prov; return ms_LoadFromFilePath(p, path, out); }
static HRESULT WINAPI ms_LoadFromStreamWithOP(void *p, void *ref, void *prov, void **out)
{
    if (prov) VLOG("LoadFromStreamWithOperatorProvider: custom operator provider ignored");
    return ms_LoadFromStream(p, ref, out);
}
static void *model_statics_vtbl[] = { INSP(factory, v_s1), ms_LoadFromStorageFileAsync, ms_LoadFromStreamAsync, ms_LoadFromFilePath,
    ms_LoadFromStream, ms_LoadFromStorageFileWithOPAsync, ms_LoadFromStreamWithOPAsync, ms_LoadFromFilePathWithOP, ms_LoadFromStreamWithOP };
static const struct qi_entry model_factory_qi[] = {
    { &IID_IActivationFactory, OFF(factory, v_af) }, { &IID_ILearningModelStatics, OFF(factory, v_s1) }, { 0 } };
static struct factory model_factory = { { 1, model_factory_qi, L"Microsoft.AI.MachineLearning.LearningModel", NULL, NULL },
                                        factory_af_vtbl, model_statics_vtbl, NULL, NULL, NULL, NULL };

/* ================================================================== LearningModelDevice */
struct device { struct base b; void **v_dev; int kind; void *queue; };
THUNKS(device, v_dev)
static void device_dtor(struct base *b) { struct device *d = (void *)b; if (d->queue) com_release(d->queue); mem_free(d); }
static HRESULT device_qi_extra(struct base *b, const GUID *iid, void **out)
{
    if (!guid_eq(iid, &IID_DxoDevice)) return E_NOINTERFACE;
    *out = b; obj_addref(b); return S_OK;
}
static HRESULT WINAPI device_get_AdapterId(void *p, LUID *out)
{
    typedef HRESULT (WINAPI *getdev_fn)(void *, const GUID *, void **);
    typedef LUID *(WINAPI *luid_fn)(void *, LUID *);
    struct device *d = SELF(device, v_dev, p);
    void *dev = NULL;
    CHECK_PTR(out);
    out->LowPart = 0; out->HighPart = 0;
    /* ID3D12CommandQueue::GetDevice (ID3D12DeviceChild, slot 7) -> ID3D12Device::GetAdapterLuid (slot 43) */
    if (d->queue && SUCCEEDED_HR(VCALL(d->queue, 7, getdev_fn)(d->queue, &IID_ID3D12Device, &dev)) && dev) {
        VCALL(dev, 43, luid_fn)(dev, out);
        com_release(dev);
    }
    return S_OK;
}
static HRESULT WINAPI device_get_Direct3D11Device(void *p, void **out) { (void)p; CHECK_PTR(out); *out = NULL; return S_OK; }
static void *device_vtbl[] = { INSP(device, v_dev), device_get_AdapterId, device_get_Direct3D11Device };
static const struct qi_entry device_qi[] = { { &IID_ILearningModelDevice, OFF(device, v_dev) }, { 0 } };
static HRESULT device_new(int kind, void *queue, void **out)
{
    struct device *d;
    CHECK_PTR(out);
    if (!(d = mem_alloc(sizeof(*d)))) return E_OUTOFMEMORY;
    d->b = (struct base){ 1, device_qi, L"Microsoft.AI.MachineLearning.LearningModelDevice", device_dtor, device_qi_extra };
    d->v_dev = device_vtbl;
    d->kind = kind;
    if ((d->queue = queue)) com_addref(queue);
    VLOG("LearningModelDevice kind %d%s", kind, queue ? " (D3D12 command queue)" : "");
    *out = IFACE(d, v_dev);
    return S_OK;
}
static HRESULT WINAPI df_Create(void *p, int kind, void **out) { (void)p; return device_new(kind, NULL, out); }
static HRESULT WINAPI ds_CreateFromDirect3D11Device(void *p, void *dev, void **out) { (void)p; (void)dev; return device_new(DEV_DIRECTX, NULL, out); }
static HRESULT WINAPI dfn_CreateFromD3D12CommandQueue(void *p, void *queue, void **out)
{
    (void)p;
    if (!queue) return E_INVALIDARG;
    return device_new(DEV_DIRECTX, queue, out);
}
static void *device_factory_vtbl[] = { INSP(factory, v_s1), df_Create };
static void *device_statics_vtbl[] = { INSP(factory, v_s2), ds_CreateFromDirect3D11Device };
static void *device_native_vtbl[] = { UNK(factory, v_s3), dfn_CreateFromD3D12CommandQueue };
static const struct qi_entry device_factory_qi[] = {
    { &IID_IActivationFactory, OFF(factory, v_af) }, { &IID_ILearningModelDeviceFactory, OFF(factory, v_s1) },
    { &IID_ILearningModelDeviceStatics, OFF(factory, v_s2) }, { &IID_ILearningModelDeviceFactoryNative, OFF(factory, v_s3) }, { 0 } };
static struct factory device_factory = { { 1, device_factory_qi, L"Microsoft.AI.MachineLearning.LearningModelDevice", NULL, NULL },
                                         factory_af_vtbl, device_factory_vtbl, device_statics_vtbl, device_native_vtbl, NULL, NULL };

/* ================================================================== LearningModelSessionOptions */
#define MAX_DIM_OVERRIDES 32
struct options { struct base b; void **v_o1, **v_o2, **v_o3; UINT32 batch; boolean close_model; UINT32 n_dims; char *dim_names[MAX_DIM_OVERRIDES]; UINT32 dim_vals[MAX_DIM_OVERRIDES]; };
THUNKS(options, v_o1) THUNKS(options, v_o2) THUNKS(options, v_o3)
static void options_dtor(struct base *b) { struct options *o = (void *)b; for (UINT32 i = 0; i < o->n_dims; i++) mem_free(o->dim_names[i]); mem_free(o); }
static HRESULT options_qi_extra(struct base *b, const GUID *iid, void **out)
{
    if (!guid_eq(iid, &IID_DxoOptions)) return E_NOINTERFACE;
    *out = b; obj_addref(b); return S_OK;
}
static HRESULT WINAPI opt_get_Batch(void *p, UINT32 *o) { CHECK_PTR(o); *o = SELF(options, v_o1, p)->batch; return S_OK; }
static HRESULT WINAPI opt_put_Batch(void *p, UINT32 v) { SELF(options, v_o1, p)->batch = v; return S_OK; }
static HRESULT WINAPI opt_get_Close(void *p, boolean *o) { CHECK_PTR(o); *o = SELF(options, v_o2, p)->close_model; return S_OK; }
static HRESULT WINAPI opt_put_Close(void *p, boolean v) { SELF(options, v_o2, p)->close_model = v; return S_OK; }
static HRESULT WINAPI opt_OverrideNamedDimension(void *p, HSTRING name, UINT32 dim)
{
    struct options *o = SELF(options, v_o3, p);
    char *n = hstr_to_utf8(name);
    if (!n) return E_OUTOFMEMORY;
    for (UINT32 i = 0; i < o->n_dims; i++)
        if (!strcmp(o->dim_names[i], n)) { o->dim_vals[i] = dim; mem_free(n); return S_OK; }
    if (o->n_dims == MAX_DIM_OVERRIDES) { mem_free(n); return E_OUTOFMEMORY; }
    o->dim_names[o->n_dims] = n;
    o->dim_vals[o->n_dims++] = dim;
    return S_OK;
}
static void *opt1_vtbl[] = { INSP(options, v_o1), opt_get_Batch, opt_put_Batch };
static void *opt2_vtbl[] = { INSP(options, v_o2), opt_get_Close, opt_put_Close };
static void *opt3_vtbl[] = { INSP(options, v_o3), opt_OverrideNamedDimension };
static const struct qi_entry options_qi[] = {
    { &IID_ILearningModelSessionOptions, OFF(options, v_o1) }, { &IID_ILearningModelSessionOptions2, OFF(options, v_o2) },
    { &IID_ILearningModelSessionOptions3, OFF(options, v_o3) }, { 0 } };
static HRESULT WINAPI options_ActivateInstance(void *p, void **out)
{
    struct options *o;
    (void)p;
    CHECK_PTR(out);
    if (!(o = mem_alloc(sizeof(*o)))) return E_OUTOFMEMORY;
    o->b = (struct base){ 1, options_qi, L"Microsoft.AI.MachineLearning.LearningModelSessionOptions", options_dtor, options_qi_extra };
    o->v_o1 = opt1_vtbl; o->v_o2 = opt2_vtbl; o->v_o3 = opt3_vtbl;
    o->batch = 1;
    *out = IFACE(o, v_o1);
    return S_OK;
}
static void *options_af_vtbl[] = { INSP(factory, v_af), options_ActivateInstance };
static const struct qi_entry options_factory_qi[] = { { &IID_IActivationFactory, OFF(factory, v_af) }, { 0 } };
static struct factory options_factory = { { 1, options_factory_qi, L"Microsoft.AI.MachineLearning.LearningModelSessionOptions", NULL, NULL },
                                          options_af_vtbl, NULL, NULL, NULL, NULL, NULL };

/* ================================================================== LearningModelSession */
struct session { struct base b; void **v_sess, **v_close; struct model *model; void *device; UINT32 remote_id; };
THUNKS(session, v_sess) THUNKS(session, v_close)

static void session_free_remote(struct session *s)
{
    struct conn *c;
    UINT64 len;
    if (!s->remote_id || FAILED(conn_get(&c))) return;
    struct seg seg = { &s->remote_id, 4 };
    if (SUCCEEDED_HR(rpc_send(c, DXOI_FREE_SESSION, &seg, 1)) && SUCCEEDED_HR(rpc_reply(c, &len)) && SUCCEEDED_HR(rpc_end(c)))
        conn_put(c);
    else conn_drop(c);
    s->remote_id = 0;
}
static void session_dtor(struct base *b)
{
    struct session *s = (void *)b;
    session_free_remote(s);
    if (s->model) obj_release(&s->model->b);
    if (s->device) com_release(s->device);
    mem_free(s);
}

struct binding { struct base b; void **v_bind, **v_map, **v_iterable; struct session *sess; struct kvlist list; };

static struct tensor *as_tensor(void *v)
{
    struct tensor *t = NULL;
    if (!v || FAILED(com_qi(v, &IID_DxoTensor, (void **)&t))) return NULL;
    return t;  /* referenced */
}

struct evalresult { struct base b; void **v_res; HSTRING corr; struct strmap *outputs; };
THUNKS(evalresult, v_res)
static void evalresult_dtor(struct base *b) { struct evalresult *r = (void *)b; WindowsDeleteString(r->corr); if (r->outputs) obj_release(&r->outputs->b); mem_free(r); }
static HRESULT WINAPI er_get_CorrelationId(void *p, HSTRING *o) { CHECK_PTR(o); return WindowsDuplicateString(SELF(evalresult, v_res, p)->corr, o); }
static HRESULT WINAPI er_get_ErrorStatus(void *p, INT32 *o) { (void)p; CHECK_PTR(o); *o = 0; return S_OK; }
static HRESULT WINAPI er_get_Succeeded(void *p, boolean *o) { (void)p; CHECK_PTR(o); *o = 1; return S_OK; }
static HRESULT WINAPI er_get_Outputs(void *p, void **o)
{ struct evalresult *r = SELF(evalresult, v_res, p); CHECK_PTR(o); *o = IFACE(r->outputs, v_map); obj_addref(&r->outputs->b); return S_OK; }
static void *evalresult_vtbl[] = { INSP(evalresult, v_res), er_get_CorrelationId, er_get_ErrorStatus, er_get_Succeeded, er_get_Outputs };
static const struct qi_entry evalresult_qi[] = { { &IID_ILearningModelEvaluationResult, OFF(evalresult, v_res) }, { 0 } };

static HRESULT session_evaluate(struct session *s, struct binding *bd, HSTRING corr, void **out)
{
    struct model *m = s->model;
    struct tensor **in = NULL;
    struct conn *c = NULL;
    struct wbuf w = {0};
    struct seg *segs = NULL;
    struct strmap *outputs = NULL;
    struct evalresult *res = NULL;
    UINT32 nseg = 0, n_out;
    UINT64 len, *meta_end = NULL;
    HRESULT hr = S_OK;
    double t0 = now_ms(), t1;

    if (!s->remote_id) return RO_E_CLOSED;
    if (!(in = mem_alloc(m->n_in * sizeof(*in))) || !(segs = mem_alloc((2 * m->n_in + 2) * sizeof(*segs)))
        || !(meta_end = mem_alloc((m->n_in + 1) * sizeof(*meta_end))) || !(outputs = strmap_new())) {
        hr = E_OUTOFMEMORY;
        goto done;
    }
    /* RUN request: metadata goes into one buffer; tensor bytes are sent straight from the
     * tensors, so the buffer is split into segments around them. */
    wb_u32(&w, s->remote_id);
    wb_u32(&w, m->n_in);
    for (UINT32 i = 0; i < m->n_in; i++) {
        int k = -1;
        for (UINT32 j = 0; j < bd->list.n && k < 0; j++) if (hstr_eq_utf8(bd->list.keys[j], m->in[i]->name8)) k = (int)j;
        if (k < 0) { logmsg("Evaluate: input '%s' is not bound", m->in[i]->name8); hr = E_INVALIDARG; goto done; }
        if (!(in[i] = as_tensor(bd->list.vals[k]))) {
            logmsg("Evaluate: input '%s' is not a tensor created by this WinML", m->in[i]->name8);
            hr = E_INVALIDARG;
            goto done;
        }
        if (!in[i]->data && in[i]->nbytes) { hr = RO_E_CLOSED; goto done; }
        wb_str(&w, m->in[i]->name8);
        wb_u32(&w, (UINT32)in[i]->ki->kind);
        wb_u32(&w, in[i]->rank);
        for (UINT32 d = 0; d < in[i]->rank; d++) wb_u64(&w, (UINT64)in[i]->shape[d]);
        wb_u64(&w, in[i]->nbytes);
        meta_end[i] = w.len;
    }
    wb_u32(&w, m->n_out);
    for (UINT32 i = 0; i < m->n_out; i++) wb_str(&w, m->out[i]->name8);
    if (w.oom) { hr = E_OUTOFMEMORY; goto done; }
    {
        UINT64 pos = 0;
        for (UINT32 i = 0; i < m->n_in; i++) {
            segs[nseg++] = (struct seg){ w.p + pos, meta_end[i] - pos };
            segs[nseg++] = (struct seg){ in[i]->data, in[i]->nbytes };
            pos = meta_end[i];
        }
        segs[nseg++] = (struct seg){ w.p + pos, w.len - pos };
    }
    if (FAILED(hr = conn_get(&c))) goto done;
    if (FAILED(hr = rpc_send(c, DXOI_RUN, segs, (int)nseg))) goto io;
    if (FAILED(hr = rpc_reply(c, &len))) goto io;
    t1 = now_ms();
    if (FAILED(hr = rpc_read_u32(c, &n_out))) goto io;
    for (UINT32 i = 0; i < n_out; i++) {
        char *name = NULL;
        UINT32 kind, rank;
        INT64 dims[DXOI_MAX_RANK];
        UINT64 nbytes;
        struct tensor *t = NULL;
        HSTRING key = NULL;
        if (FAILED(hr = rpc_read_str(c, &name))) goto io;
        hr = rpc_read_u32(c, &kind);
        if (SUCCEEDED_HR(hr)) hr = rpc_read_u32(c, &rank);
        if (SUCCEEDED_HR(hr) && rank > DXOI_MAX_RANK) hr = E_FAIL;
        for (UINT32 d = 0; SUCCEEDED_HR(hr) && d < rank; d++) hr = rpc_read_u64(c, (UINT64 *)&dims[d]);
        if (SUCCEEDED_HR(hr)) hr = rpc_read_u64(c, &nbytes);
        if (FAILED(hr)) { mem_free(name); goto io; }
        /* Write into the tensor PhotoLab bound for this output, else hand out a new one. */
        for (UINT32 j = 0; j < bd->list.n && !t; j++)
            if (hstr_eq_utf8(bd->list.keys[j], name)) t = as_tensor(bd->list.vals[j]);
        if (t && t->ki->kind != (int)kind) { obj_release(&t->b); t = NULL; }
        if (t) {
            if (t->nbytes != nbytes || t->unshaped || t->rank != rank) {
                if (t->ext) { logmsg("Evaluate: bound output '%s' has the wrong size", name); hr = E_INVALIDARG; }
                else hr = tensor_alloc_data(t, nbytes);
                t->rank = rank;
                for (UINT32 d = 0; d < rank; d++) t->shape[d] = dims[d];
                t->unshaped = 0;
            }
        } else {
            const struct kindinfo *ki = kind_find((int)kind);
            hr = ki ? tensor_new(ki, rank, dims, 1, &t) : E_FAIL;
        }
        if (SUCCEEDED_HR(hr) && t->nbytes != nbytes) hr = E_FAIL;
        if (SUCCEEDED_HR(hr)) hr = rpc_read(c, t->data, nbytes);
        if (SUCCEEDED_HR(hr)) hr = hstr_from_utf8(name, (UINT32)strlen(name), &key);
        if (SUCCEEDED_HR(hr)) hr = kv_set(&outputs->list, key, IFACE(t, v_typed));
        WindowsDeleteString(key);
        mem_free(name);
        if (t) obj_release(&t->b);
        if (FAILED(hr)) goto io;
    }
    if (FAILED(hr = rpc_end(c))) goto io;
    conn_put(c);
    c = NULL;
    if (!(res = mem_alloc(sizeof(*res)))) { hr = E_OUTOFMEMORY; goto done; }
    res->b = (struct base){ 1, evalresult_qi, L"Microsoft.AI.MachineLearning.LearningModelEvaluationResult", evalresult_dtor, NULL };
    res->v_res = evalresult_vtbl;
    WindowsDuplicateString(corr, &res->corr);
    res->outputs = outputs;
    outputs = NULL;
    *out = IFACE(res, v_res);
    VLOG("Evaluate model %u: %.1f ms round trip, %.1f ms reading outputs", m->remote_id, now_ms() - t0, now_ms() - t1);
    goto done;
io:
    if (hr == DXOI_E_SERVER) { rpc_end(c); conn_put(c); }
    else conn_drop(c);
    c = NULL;
done:
    if (FAILED(hr)) logmsg("Evaluate model %u failed: %08lx", m->remote_id, (unsigned long)hr);
    for (UINT32 i = 0; in && i < m->n_in; i++) if (in[i]) obj_release(&in[i]->b);
    mem_free(in); mem_free(segs); mem_free(meta_end);
    wb_free(&w);
    if (outputs) obj_release(&outputs->b);
    return hr;
}

static struct binding *as_binding(void *v)
{
    struct binding *b = NULL;
    if (!v || FAILED(com_qi(v, &IID_DxoBinding, (void **)&b))) return NULL;
    return b;
}

static HRESULT WINAPI sess_get_Model(void *p, void **o) { struct session *s = SELF(session, v_sess, p); CHECK_PTR(o); *o = IFACE(s->model, v_model); obj_addref(&s->model->b); return S_OK; }
static HRESULT WINAPI sess_get_Device(void *p, void **o)
{
    struct session *s = SELF(session, v_sess, p);
    CHECK_PTR(o);
    if (!s->device) return device_new(DEV_DEFAULT, NULL, o);
    *o = s->device;
    com_addref(s->device);
    return S_OK;
}
static HRESULT WINAPI sess_get_EvaluationProperties(void *p, void **o) { (void)p; (void)o; NOTIMPL("LearningModelSession::EvaluationProperties"); }
static HRESULT WINAPI sess_Evaluate(void *p, void *bindings, HSTRING corr, void **o)
{
    struct session *s = SELF(session, v_sess, p);
    struct binding *bd = as_binding(bindings);
    HRESULT hr;
    CHECK_PTR(o);
    if (!bd) { logmsg("Evaluate: binding was not created by this WinML"); return E_INVALIDARG; }
    hr = session_evaluate(s, bd, corr, o);
    obj_release(&bd->b);
    return hr;
}
static HRESULT WINAPI sess_EvaluateAsync(void *p, void *bindings, HSTRING corr, void **op)
{
    void *r = NULL;
    HRESULT hr = sess_Evaluate(p, bindings, corr, &r);
    CHECK_PTR(op);
    return asyncop_completed(&IID_IAsyncOperation_EvalResult, r, hr, op);
}
static HRESULT WINAPI sess_EvaluateFeatures(void *p, void *f, HSTRING c, void **o) { (void)p; (void)f; (void)c; (void)o; NOTIMPL("LearningModelSession::EvaluateFeatures"); }
static HRESULT WINAPI sess_EvaluateFeaturesAsync(void *p, void *f, HSTRING c, void **o) { (void)p; (void)f; (void)c; (void)o; NOTIMPL("LearningModelSession::EvaluateFeaturesAsync"); }
static HRESULT WINAPI sess_Close(void *p) { session_free_remote(SELF(session, v_close, p)); return S_OK; }
static void *session_vtbl[] = { INSP(session, v_sess), sess_get_Model, sess_get_Device, sess_get_EvaluationProperties,
                                sess_EvaluateAsync, sess_EvaluateFeaturesAsync, sess_Evaluate, sess_EvaluateFeatures };
static void *session_close_vtbl[] = { INSP(session, v_close), sess_Close };
static const struct qi_entry session_qi[] = { { &IID_ILearningModelSession, OFF(session, v_sess) }, { &IID_IClosable, OFF(session, v_close) }, { 0 } };

static HRESULT session_create(void *model_iface, void *device_iface, void *options_iface, void **out)
{
    struct model *m = NULL;
    struct device *dev = NULL;
    struct options *opt = NULL;
    struct session *s = NULL;
    struct conn *c = NULL;
    struct wbuf w = {0};
    UINT64 len;
    UINT32 flags = 0;
    HRESULT hr;
    double t0 = now_ms();

    CHECK_PTR(out);
    if (!model_iface || FAILED(com_qi(model_iface, &IID_DxoModel, (void **)&m))) return E_INVALIDARG;
    if (device_iface && FAILED(com_qi(device_iface, &IID_DxoDevice, (void **)&dev))) { hr = E_INVALIDARG; goto done; }
    if (options_iface && FAILED(com_qi(options_iface, &IID_DxoOptions, (void **)&opt))) { hr = E_INVALIDARG; goto done; }
    if (!m->remote_id) { hr = RO_E_CLOSED; goto done; }
    /* WinML: no device / Default / Cpu run on the CPU; DirectX kinds and D3D12 queues on the GPU. */
    if (!dev || dev->kind == DEV_DEFAULT || dev->kind == DEV_CPU) flags |= DXOI_SESSION_CPU;
    wb_u32(&w, m->remote_id);
    wb_u32(&w, flags);
    wb_u32(&w, opt ? opt->n_dims : 0);
    for (UINT32 i = 0; opt && i < opt->n_dims; i++) { wb_str(&w, opt->dim_names[i]); wb_u64(&w, opt->dim_vals[i]); }
    if (!(s = mem_alloc(sizeof(*s)))) { hr = E_OUTOFMEMORY; goto done; }
    s->b = (struct base){ 1, session_qi, L"Microsoft.AI.MachineLearning.LearningModelSession", session_dtor, NULL };
    s->v_sess = session_vtbl;
    s->v_close = session_close_vtbl;
    if (FAILED(hr = conn_get(&c))) goto done;
    struct seg seg = { w.p, w.len };
    hr = rpc_send(c, DXOI_CREATE_SESSION, &seg, 1);
    if (SUCCEEDED_HR(hr)) hr = rpc_reply(c, &len);
    if (SUCCEEDED_HR(hr)) hr = rpc_read_u32(c, &s->remote_id);
    if (SUCCEEDED_HR(hr)) hr = rpc_end(c);
    if (hr == DXOI_E_SERVER) { rpc_end(c); conn_put(c); }
    else if (SUCCEEDED_HR(hr)) conn_put(c);
    else conn_drop(c);
    if (FAILED(hr)) goto done;
    s->model = m; m = NULL;
    if (device_iface) { s->device = device_iface; com_addref(device_iface); }
    VLOG("LearningModelSession %u for model %u: device %s -> %s backend, created in %.0f ms", s->remote_id,
         s->model->remote_id, !dev ? "none" : dev->queue ? "D3D12 queue" : dev->kind == DEV_CPU ? "Cpu" : "DirectX",
         (flags & DXOI_SESSION_CPU) ? "CPU" : g_backend_name, now_ms() - t0);
    *out = IFACE(s, v_sess);
    s = NULL;
    if (opt && opt->close_model) model_Close(IFACE(SELF(session, v_sess, *out)->model, v_close));
done:
    if (FAILED(hr)) logmsg("CreateSession failed: %08lx", (unsigned long)hr);
    if (s) obj_release(&s->b);
    if (m) obj_release(&m->b);
    if (dev) obj_release(&dev->b);
    if (opt) obj_release(&opt->b);
    wb_free(&w);
    return hr;
}
static HRESULT WINAPI sf_CreateFromModel(void *p, void *model, void **out) { (void)p; return session_create(model, NULL, NULL, out); }
static HRESULT WINAPI sf_CreateFromModelOnDevice(void *p, void *model, void *dev, void **out) { (void)p; return session_create(model, dev, NULL, out); }
static HRESULT WINAPI sf2_CreateWithOptions(void *p, void *model, void *dev, void *opt, void **out) { (void)p; return session_create(model, dev, opt, out); }
static void *session_factory_vtbl[] = { INSP(factory, v_s1), sf_CreateFromModel, sf_CreateFromModelOnDevice };
static void *session_factory2_vtbl[] = { INSP(factory, v_s2), sf2_CreateWithOptions };
static const struct qi_entry session_factory_qi[] = {
    { &IID_IActivationFactory, OFF(factory, v_af) }, { &IID_ILearningModelSessionFactory, OFF(factory, v_s1) },
    { &IID_ILearningModelSessionFactory2, OFF(factory, v_s2) }, { 0 } };
static struct factory session_factory = { { 1, session_factory_qi, L"Microsoft.AI.MachineLearning.LearningModelSession", NULL, NULL },
                                          factory_af_vtbl, session_factory_vtbl, session_factory2_vtbl, NULL, NULL, NULL };

/* ================================================================== LearningModelBinding */
THUNKS(binding, v_bind) THUNKS(binding, v_map) THUNKS(binding, v_iterable)
static void binding_dtor(struct base *b) { struct binding *bd = (void *)b; kv_clear(&bd->list); if (bd->sess) obj_release(&bd->sess->b); mem_free(bd); }
static HRESULT binding_qi_extra(struct base *b, const GUID *iid, void **out)
{
    if (!guid_eq(iid, &IID_DxoBinding)) return E_NOINTERFACE;
    *out = b; obj_addref(b); return S_OK;
}
static HRESULT WINAPI bind_Bind(void *p, HSTRING name, void *value)
{
    struct binding *bd = SELF(binding, v_bind, p);
    if (g_log_verbose) {
        struct tensor *t = as_tensor(value);
        char *n = hstr_to_utf8(name);
        if (t) VLOG("Bind '%s': kind %d rank %u [%lld %lld %lld %lld] %llu bytes", n, t->ki->kind, t->rank, t->shape[0],
                    t->shape[1], t->shape[2], t->shape[3], t->nbytes);
        else VLOG("Bind '%s': not a tensor", n);
        if (t) obj_release(&t->b);
        mem_free(n);
    }
    return kv_set(&bd->list, name, value);
}
static HRESULT WINAPI bind_BindWithProperties(void *p, HSTRING name, void *value, void *props) { (void)props; return bind_Bind(p, name, value); }
static HRESULT WINAPI bind_Clear(void *p) { kv_clear(&SELF(binding, v_bind, p)->list); return S_OK; }
static HRESULT WINAPI bind_Lookup(void *p, HSTRING k, void **o) { return kv_Lookup(&SELF(binding, v_map, p)->list, k, o); }
static HRESULT WINAPI bind_get_Size(void *p, UINT32 *o) { CHECK_PTR(o); *o = SELF(binding, v_map, p)->list.n; return S_OK; }
static HRESULT WINAPI bind_HasKey(void *p, HSTRING k, boolean *o) { return kv_HasKey(&SELF(binding, v_map, p)->list, k, o); }
static HRESULT WINAPI bind_First(void *p, void **o) { struct binding *bd = SELF(binding, v_iterable, p); return kviter_create(&bd->b, &bd->list, o); }
static void *binding_vtbl[] = { INSP(binding, v_bind), bind_Bind, bind_BindWithProperties, bind_Clear };
static void *binding_map_vtbl[] = { INSP(binding, v_map), bind_Lookup, bind_get_Size, bind_HasKey, map_Split };
static void *binding_iterable_vtbl[] = { INSP(binding, v_iterable), bind_First };
static const struct qi_entry binding_qi[] = {
    { &IID_ILearningModelBinding, OFF(binding, v_bind) }, { &IID_IMapView_String_Object, OFF(binding, v_map) },
    { &IID_IIterable_KVP_String_Object, OFF(binding, v_iterable) }, { 0 } };
static HRESULT WINAPI bf_CreateFromSession(void *p, void *session, void **out)
{
    struct binding *bd;
    (void)p;
    CHECK_PTR(out);
    if (!session) return E_INVALIDARG;
    if (!(bd = mem_alloc(sizeof(*bd)))) return E_OUTOFMEMORY;
    bd->b = (struct base){ 1, binding_qi, L"Microsoft.AI.MachineLearning.LearningModelBinding", binding_dtor, binding_qi_extra };
    bd->v_bind = binding_vtbl; bd->v_map = binding_map_vtbl; bd->v_iterable = binding_iterable_vtbl;
    bd->sess = SELF(session, v_sess, session);  /* only our sessions exist in bridge mode */
    obj_addref(&bd->sess->b);
    *out = IFACE(bd, v_bind);
    return S_OK;
}
static void *binding_factory_vtbl[] = { INSP(factory, v_s1), bf_CreateFromSession };
static const struct qi_entry binding_factory_qi[] = {
    { &IID_IActivationFactory, OFF(factory, v_af) }, { &IID_ILearningModelBindingFactory, OFF(factory, v_s1) }, { 0 } };
static struct factory binding_factory = { { 1, binding_factory_qi, L"Microsoft.AI.MachineLearning.LearningModelBinding", NULL, NULL },
                                          factory_af_vtbl, binding_factory_vtbl, NULL, NULL, NULL, NULL };

/* ================================================================== DLL entry points */
typedef HRESULT (WINAPI *dllgaf_fn)(HSTRING, void **);
typedef HRESULT (WINAPI *mlreg_fn)(void **);
enum { MODE_UNDECIDED, MODE_BRIDGE, MODE_PASSTHROUGH };
static int g_mode;
static HMODULE g_orig;

static HMODULE load_original(void)
{
    WCHAR path[1024];
    const WCHAR *name = L"Microsoft.AI.MachineLearning.orig.dll";
    DWORD n = GetModuleFileNameW(g_module, path, 900);
    if (g_orig) return g_orig;
    while (n && path[n - 1] != L'\\' && path[n - 1] != L'/') n--;
    for (DWORD i = 0; (path[n + i] = name[i]); i++) ;
    if (!(g_orig = LoadLibraryW(path))) logmsg("cannot load the original WinML (%lu)", GetLastError());
    return g_orig;
}

static int decide_mode(void)
{
    WCHAR v[8];
    if (g_mode != MODE_UNDECIDED) return g_mode;
    EnterCriticalSection(&g_cs);
    if (g_mode == MODE_UNDECIDED) {
        if (GetEnvironmentVariableW(L"DXO_WINML_BRIDGE", v, 8) && v[0] == L'0') {
            logmsg("disabled by DXO_WINML_BRIDGE=0: using the original WinML (DirectML)");
            g_mode = MODE_PASSTHROUGH;
        } else if (client_connect_check()) {
            logmsg("bridge active: inference runs in dxo-inferd, backend %s (%s)", g_backend_name, g_backend_device);
            g_mode = MODE_BRIDGE;
        } else {
            logmsg("dxo-inferd not reachable ($DXO_INFERD_SOCKET): using the original WinML (DirectML)");
            g_mode = MODE_PASSTHROUGH;
        }
    }
    LeaveCriticalSection(&g_cs);
    return g_mode;
}

__declspec(dllexport) HRESULT WINAPI DllGetActivationFactory(HSTRING cls, void **factory)
{
    struct factory *f = NULL;
    UINT32 len;
    const WCHAR *name;
    if (!factory) return E_POINTER;
    *factory = NULL;
    if (decide_mode() == MODE_PASSTHROUGH) {
        HMODULE orig = load_original();
        dllgaf_fn fn = orig ? (dllgaf_fn)GetProcAddress(orig, "DllGetActivationFactory") : NULL;
        return fn ? fn(cls, factory) : CLASS_E_CLASSNOTAVAILABLE;
    }
    name = WindowsGetStringRawBuffer(cls, &len);
    char *n8 = wstr_to_utf8(name, (int)len);
    static const struct { const char *name; struct factory *f; } classes[] = {
        { "Microsoft.AI.MachineLearning.LearningModel", &model_factory },
        { "Microsoft.AI.MachineLearning.LearningModelDevice", &device_factory },
        { "Microsoft.AI.MachineLearning.LearningModelSession", &session_factory },
        { "Microsoft.AI.MachineLearning.LearningModelSessionOptions", &options_factory },
        { "Microsoft.AI.MachineLearning.LearningModelBinding", &binding_factory },
    };
    for (unsigned i = 0; i < sizeof(classes) / sizeof(classes[0]) && !f; i++)
        if (n8 && !strcmp(n8, classes[i].name)) f = classes[i].f;
    for (unsigned i = 0; i < N_KINDS && !f; i++) {
        char *k8 = wstr_to_utf8(kinds[i].cls, -1);
        if (n8 && k8 && !strcmp(n8, k8)) f = &tensor_factories[i];
        mem_free(k8);
    }
    VLOG("DllGetActivationFactory(%s)%s", n8 ? n8 : "?", f ? "" : ": not provided");
    if (!f) logmsg("class %s is not provided by the bridge", n8 ? n8 : "?");
    mem_free(n8);
    if (!f) return CLASS_E_CLASSNOTAVAILABLE;
    return obj_qi(&f->b, &IID_IActivationFactory, factory);
}

__declspec(dllexport) HRESULT WINAPI DllCanUnloadNow(void) { return S_FALSE; }

__declspec(dllexport) HRESULT WINAPI MLCreateOperatorRegistry(void **registry)
{
    HMODULE orig = load_original();
    mlreg_fn fn = orig ? (mlreg_fn)GetProcAddress(orig, "MLCreateOperatorRegistry") : NULL;
    if (decide_mode() == MODE_BRIDGE) logmsg("MLCreateOperatorRegistry: custom operators are not supported by the bridge");
    return fn ? fn(registry) : E_NOTIMPL;
}

BOOL WINAPI DllMain(HMODULE mod, DWORD reason, void *reserved)
{
    (void)reserved;
    if (reason == 1 /* DLL_PROCESS_ATTACH */) {
        g_module = mod;
        DisableThreadLibraryCalls(mod);
        InitializeCriticalSection(&g_cs);
        client_init();
        for (unsigned i = 0; i < N_KINDS; i++) {
            struct factory *f = &tensor_factories[i];
            f->b = (struct base){ 1, tensor_factory_qi_tbl, kinds[i].cls, NULL, tensor_factory_qi };
            f->v_af = factory_af_vtbl;
            f->v_s1 = ts_vtbl;
            f->v_s2 = ts2_vtbl;
            f->ki = &kinds[i];
        }
    }
    return 1;
}
