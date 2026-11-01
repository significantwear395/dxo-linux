/*
 * WinRT activation shim: Windows.Storage.Streams.RandomAccessStreamReference.CreateFromStream
 *
 * Wine (as of 11.x) stubs RandomAccessStreamReferenceStatics::CreateFromStream with
 * E_NOTIMPL. DxO PhotoLab loads its DeepPRIME networks through WinML
 * (Microsoft.AI.MachineLearning), which wraps the model bytes in an
 * InMemoryRandomAccessStream and calls CreateFromStream, so every DeepPRIME render
 * fails with "HResult error (0x80004001): Not implemented".
 *
 * This DLL is registered as the DllPath for that single activatable class. It:
 *   - implements CreateFromStream -> IRandomAccessStreamReference whose OpenReadAsync()
 *     returns an already-completed IAsyncOperation<IRandomAccessStreamWithContentType>
 *     wrapping a clone of the stream (or the stream rewound to 0 if cloning fails);
 *   - forwards ActivateInstance / CreateFromFile / CreateFromUri (and any other class)
 *     to Wine's own windows.storage.dll.
 *
 * Freestanding C (no CRT / SDK headers); vtable layouts and GUIDs match Wine's
 * windows.storage.streams.h. Build with build.sh (clang + lld-link).
 */
typedef long HRESULT;
typedef unsigned long ULONG;
typedef unsigned int UINT32;
typedef unsigned long long UINT64;
typedef __WCHAR_TYPE__ WCHAR;
typedef void *HSTRING;
typedef void *HMODULE;
typedef void *HANDLE;
typedef struct { unsigned int d1; unsigned short d2, d3; unsigned char d4[8]; } GUID;

#define WINAPI __stdcall
#define S_OK ((HRESULT)0)
#define S_FALSE ((HRESULT)1)
#define E_NOTIMPL ((HRESULT)0x80004001L)
#define E_NOINTERFACE ((HRESULT)0x80004002L)
#define E_POINTER ((HRESULT)0x80004003L)
#define E_OUTOFMEMORY ((HRESULT)0x8007000EL)
#define E_ILLEGAL_DELEGATE_ASSIGNMENT ((HRESULT)0x80000018L)
#define CLASS_E_CLASSNOTAVAILABLE ((HRESULT)0x80040111L)
#define ASYNC_COMPLETED 1

__declspec(dllimport) HANDLE WINAPI GetProcessHeap(void);
__declspec(dllimport) void *WINAPI HeapAlloc(HANDLE heap, unsigned flags, unsigned long long size);
__declspec(dllimport) int WINAPI HeapFree(HANDLE heap, unsigned flags, void *mem);
__declspec(dllimport) HMODULE WINAPI LoadLibraryW(const WCHAR *name);
__declspec(dllimport) void *WINAPI GetProcAddress(HMODULE mod, const char *name);
__declspec(dllimport) unsigned WINAPI GetSystemDirectoryW(WCHAR *buf, unsigned size);
__declspec(dllimport) HRESULT WINAPI WindowsCreateString(const WCHAR *s, UINT32 len, HSTRING *out);
__declspec(dllimport) const WCHAR *WINAPI WindowsGetStringRawBuffer(HSTRING s, UINT32 *len);

static const GUID IID_IUnknown        = {0x00000000,0x0000,0x0000,{0xc0,0x00,0x00,0x00,0x00,0x00,0x00,0x46}};
static const GUID IID_IInspectable    = {0xaf86e2e0,0xb12d,0x4c6a,{0x9c,0x5a,0xd7,0xaa,0x65,0x10,0x1e,0x90}};
static const GUID IID_IAgileObject    = {0x94ea2b94,0xe9cc,0x49e0,{0xc0,0xff,0xee,0x64,0xca,0x8f,0x5b,0x90}};
static const GUID IID_IActivationFactory = {0x00000035,0x0000,0x0000,{0xc0,0x00,0x00,0x00,0x00,0x00,0x00,0x46}};
static const GUID IID_IAsyncInfo      = {0x00000036,0x0000,0x0000,{0xc0,0x00,0x00,0x00,0x00,0x00,0x00,0x46}};
static const GUID IID_IRASRefStatics  = {0x857309dc,0x3fbf,0x4e7d,{0x98,0x6f,0xef,0x3b,0x1a,0x07,0xa9,0x64}};
static const GUID IID_IRASRef         = {0x33ee3134,0x1dd6,0x4e3a,{0x80,0x67,0xd1,0xc1,0x62,0xe8,0x64,0x2b}};
static const GUID IID_IRASWithCT      = {0xcc254827,0x4b3d,0x438f,{0x92,0x32,0x10,0xc7,0x6b,0xc7,0xe0,0x38}};
static const GUID IID_IContentTypeProvider = {0x97d098a5,0x3b99,0x4de9,{0x88,0xa5,0xe1,0x1d,0x2f,0x50,0xc7,0x95}};
static const GUID IID_IRandomAccessStream  = {0x905a0fe1,0xbc53,0x11df,{0x8c,0x49,0x00,0x1e,0x4f,0xc6,0x86,0xda}};
/* IAsyncOperation<IRandomAccessStreamWithContentType> */
static const GUID IID_IAsyncOpRASWithCT = {0xc4a57c5e,0x32b0,0x55b3,{0xad,0x13,0xce,0x1c,0x23,0x04,0x1e,0xd6}};

static int guid_eq(const GUID *a, const GUID *b)
{
    const unsigned char *x = (const unsigned char *)a, *y = (const unsigned char *)b;
    for (int i = 0; i < 16; i++) if (x[i] != y[i]) return 0;
    return 1;
}

/* Minimal COM views: every interface pointer points at a vtable of function pointers. */
typedef struct { void **vtbl; } COMOBJ;
#define VCALL(obj, idx, type) ((type)((COMOBJ *)(obj))->vtbl[idx])
typedef HRESULT (WINAPI *qi_fn)(void *, const GUID *, void **);
typedef ULONG (WINAPI *ref_fn)(void *);
static HRESULT com_qi(void *o, const GUID *iid, void **out) { return VCALL(o, 0, qi_fn)(o, iid, out); }
static ULONG com_addref(void *o) { return VCALL(o, 1, ref_fn)(o); }
static ULONG com_release(void *o) { return VCALL(o, 2, ref_fn)(o); }

static void *mem_alloc(unsigned long long n) { return HeapAlloc(GetProcessHeap(), 8 /* HEAP_ZERO_MEMORY */, n); }
static void mem_free(void *p) { HeapFree(GetProcessHeap(), 0, p); }
static ULONG inc(volatile long *r) { return (ULONG)__atomic_add_fetch(r, 1, __ATOMIC_SEQ_CST); }
static ULONG dec(volatile long *r) { return (ULONG)__atomic_sub_fetch(r, 1, __ATOMIC_SEQ_CST); }

/* Shared IInspectable helpers. */
static HRESULT WINAPI insp_GetIids(void *self, ULONG *count, GUID **iids)
{ (void)self; if (!count || !iids) return E_POINTER; *count = 0; *iids = 0; return S_OK; }
static HRESULT WINAPI insp_GetTrustLevel(void *self, int *level)
{ (void)self; if (!level) return E_POINTER; *level = 0; return S_OK; }
static HRESULT make_hstring(const WCHAR *s, HSTRING *out)
{ UINT32 n = 0; while (s[n]) n++; return WindowsCreateString(s, n, out); }

/* ---------------------------------------------------------------- Wine's factory */
typedef HRESULT (WINAPI *dllgaf_fn)(HSTRING, void **);
static dllgaf_fn wine_dllgaf;

static dllgaf_fn get_wine_dllgaf(void)
{
    WCHAR path[600];
    const WCHAR *name = L"\\windows.storage.dll";
    unsigned n, i = 0;
    HMODULE mod;
    if (wine_dllgaf) return wine_dllgaf;
    if (!(n = GetSystemDirectoryW(path, 520))) return 0;
    while ((path[n + i] = name[i])) i++;
    if (!(mod = LoadLibraryW(path))) return 0;
    wine_dllgaf = (dllgaf_fn)GetProcAddress(mod, "DllGetActivationFactory");
    return wine_dllgaf;
}

/* ---------------------------------------------------------------- async operation */
struct asyncop {
    void **op_vtbl;    /* IAsyncOperation<IRandomAccessStreamWithContentType> */
    void **info_vtbl;  /* IAsyncInfo */
    volatile long ref;
    void *result;      /* IRandomAccessStreamWithContentType* */
    void *handler;     /* AsyncOperationCompletedHandler<...>* */
};
#define OP_FROM_INFO(p) ((struct asyncop *)((char *)(p) - sizeof(void *)))

static HRESULT WINAPI op_QueryInterface(struct asyncop *self, const GUID *iid, void **out)
{
    if (!out) return E_POINTER;
    if (guid_eq(iid, &IID_IUnknown) || guid_eq(iid, &IID_IInspectable) || guid_eq(iid, &IID_IAgileObject)
        || guid_eq(iid, &IID_IAsyncOpRASWithCT)) *out = &self->op_vtbl;
    else if (guid_eq(iid, &IID_IAsyncInfo)) *out = &self->info_vtbl;
    else { *out = 0; return E_NOINTERFACE; }
    inc(&self->ref);
    return S_OK;
}
static ULONG WINAPI op_AddRef(struct asyncop *self) { return inc(&self->ref); }
static ULONG WINAPI op_Release(struct asyncop *self)
{
    ULONG r = dec(&self->ref);
    if (!r) {
        if (self->result) com_release(self->result);
        if (self->handler) com_release(self->handler);
        mem_free(self);
    }
    return r;
}
static HRESULT WINAPI op_GetRuntimeClassName(void *self, HSTRING *name)
{ (void)self; return make_hstring(L"Windows.Foundation.IAsyncOperation`1<Windows.Storage.Streams.IRandomAccessStreamWithContentType>", name); }
static HRESULT WINAPI op_put_Completed(struct asyncop *self, void *handler)
{
    typedef HRESULT (WINAPI *invoke_fn)(void *, void *, int);
    if (!handler) return E_POINTER;
    if (self->handler) return E_ILLEGAL_DELEGATE_ASSIGNMENT;
    com_addref(handler);
    self->handler = handler;
    /* The operation is already complete: invoke the handler synchronously. */
    return VCALL(handler, 3, invoke_fn)(handler, &self->op_vtbl, ASYNC_COMPLETED);
}
static HRESULT WINAPI op_get_Completed(struct asyncop *self, void **handler)
{
    if (!handler) return E_POINTER;
    *handler = self->handler;
    if (self->handler) com_addref(self->handler);
    return S_OK;
}
static HRESULT WINAPI op_GetResults(struct asyncop *self, void **result)
{
    if (!result) return E_POINTER;
    *result = self->result;
    com_addref(self->result);
    return S_OK;
}
static void *op_vtbl[] = { op_QueryInterface, op_AddRef, op_Release, insp_GetIids, op_GetRuntimeClassName,
                           insp_GetTrustLevel, op_put_Completed, op_get_Completed, op_GetResults };

static HRESULT WINAPI info_QueryInterface(void *p, const GUID *iid, void **out) { return op_QueryInterface(OP_FROM_INFO(p), iid, out); }
static ULONG WINAPI info_AddRef(void *p) { return op_AddRef(OP_FROM_INFO(p)); }
static ULONG WINAPI info_Release(void *p) { return op_Release(OP_FROM_INFO(p)); }
static HRESULT WINAPI info_get_Id(void *p, UINT32 *id) { (void)p; if (!id) return E_POINTER; *id = 1; return S_OK; }
static HRESULT WINAPI info_get_Status(void *p, int *st) { (void)p; if (!st) return E_POINTER; *st = ASYNC_COMPLETED; return S_OK; }
static HRESULT WINAPI info_get_ErrorCode(void *p, HRESULT *hr) { (void)p; if (!hr) return E_POINTER; *hr = S_OK; return S_OK; }
static HRESULT WINAPI info_Cancel(void *p) { (void)p; return S_OK; }
static HRESULT WINAPI info_Close(void *p) { (void)p; return S_OK; }
static void *info_vtbl[] = { info_QueryInterface, info_AddRef, info_Release, insp_GetIids, op_GetRuntimeClassName,
                             insp_GetTrustLevel, info_get_Id, info_get_Status, info_get_ErrorCode, info_Cancel, info_Close };

/* ---------------------------------------------------------------- stream wrapper */
struct streamwrap {
    void **wct_vtbl;   /* IRandomAccessStreamWithContentType (IInspectable only) */
    void **ctp_vtbl;   /* IContentTypeProvider */
    volatile long ref;
    void *inner;       /* IRandomAccessStream* */
};
#define WRAP_FROM_CTP(p) ((struct streamwrap *)((char *)(p) - sizeof(void *)))

static HRESULT WINAPI wrap_QueryInterface(struct streamwrap *self, const GUID *iid, void **out)
{
    if (!out) return E_POINTER;
    if (guid_eq(iid, &IID_IUnknown) || guid_eq(iid, &IID_IInspectable) || guid_eq(iid, &IID_IAgileObject)
        || guid_eq(iid, &IID_IRASWithCT)) *out = &self->wct_vtbl;
    else if (guid_eq(iid, &IID_IContentTypeProvider)) *out = &self->ctp_vtbl;
    else return com_qi(self->inner, iid, out);  /* IRandomAccessStream, IInputStream, IOutputStream, IClosable */
    inc(&self->ref);
    return S_OK;
}
static ULONG WINAPI wrap_AddRef(struct streamwrap *self) { return inc(&self->ref); }
static ULONG WINAPI wrap_Release(struct streamwrap *self)
{
    ULONG r = dec(&self->ref);
    if (!r) { com_release(self->inner); mem_free(self); }
    return r;
}
static HRESULT WINAPI wrap_GetRuntimeClassName(void *self, HSTRING *name)
{ (void)self; return make_hstring(L"Windows.Storage.Streams.InMemoryRandomAccessStream", name); }
static void *wct_vtbl[] = { wrap_QueryInterface, wrap_AddRef, wrap_Release, insp_GetIids, wrap_GetRuntimeClassName, insp_GetTrustLevel };

static HRESULT WINAPI ctp_QueryInterface(void *p, const GUID *iid, void **out) { return wrap_QueryInterface(WRAP_FROM_CTP(p), iid, out); }
static ULONG WINAPI ctp_AddRef(void *p) { return wrap_AddRef(WRAP_FROM_CTP(p)); }
static ULONG WINAPI ctp_Release(void *p) { return wrap_Release(WRAP_FROM_CTP(p)); }
static HRESULT WINAPI ctp_get_ContentType(void *p, HSTRING *value) { (void)p; return make_hstring(L"application/octet-stream", value); }
static void *ctp_vtbl[] = { ctp_QueryInterface, ctp_AddRef, ctp_Release, insp_GetIids, wrap_GetRuntimeClassName, insp_GetTrustLevel, ctp_get_ContentType };

/* ---------------------------------------------------------------- stream reference */
struct streamref {
    void **vtbl;       /* IRandomAccessStreamReference */
    volatile long ref;
    void *stream;      /* IRandomAccessStream* */
};

static HRESULT WINAPI ref_QueryInterface(struct streamref *self, const GUID *iid, void **out)
{
    if (!out) return E_POINTER;
    if (guid_eq(iid, &IID_IUnknown) || guid_eq(iid, &IID_IInspectable) || guid_eq(iid, &IID_IAgileObject)
        || guid_eq(iid, &IID_IRASRef)) { *out = self; inc(&self->ref); return S_OK; }
    *out = 0;
    return E_NOINTERFACE;
}
static ULONG WINAPI ref_AddRef(struct streamref *self) { return inc(&self->ref); }
static ULONG WINAPI ref_Release(struct streamref *self)
{
    ULONG r = dec(&self->ref);
    if (!r) { com_release(self->stream); mem_free(self); }
    return r;
}
static HRESULT WINAPI ref_GetRuntimeClassName(void *self, HSTRING *name)
{ (void)self; return make_hstring(L"Windows.Storage.Streams.RandomAccessStreamReference", name); }

static HRESULT WINAPI ref_OpenReadAsync(struct streamref *self, void **operation)
{
    typedef HRESULT (WINAPI *clone_fn)(void *, void **);
    typedef HRESULT (WINAPI *seek_fn)(void *, UINT64);
    struct streamwrap *w;
    struct asyncop *op;
    void *stream = 0;

    if (!operation) return E_POINTER;
    /* Like Windows, hand out an independent stream positioned at 0. */
    if (VCALL(self->stream, 12, clone_fn)(self->stream, &stream) < 0 || !stream) {
        stream = self->stream;
        com_addref(stream);
    }
    VCALL(stream, 11, seek_fn)(stream, 0);

    if (!(w = mem_alloc(sizeof(*w)))) { com_release(stream); return E_OUTOFMEMORY; }
    w->wct_vtbl = wct_vtbl; w->ctp_vtbl = ctp_vtbl; w->ref = 1; w->inner = stream;

    if (!(op = mem_alloc(sizeof(*op)))) { wrap_Release(w); return E_OUTOFMEMORY; }
    op->op_vtbl = op_vtbl; op->info_vtbl = info_vtbl; op->ref = 1;
    op->result = &w->wct_vtbl;   /* owns the reference taken at creation */
    *operation = &op->op_vtbl;
    return S_OK;
}
static void *ref_vtbl[] = { ref_QueryInterface, ref_AddRef, ref_Release, insp_GetIids, ref_GetRuntimeClassName,
                            insp_GetTrustLevel, ref_OpenReadAsync };

/* ---------------------------------------------------------------- activation factory */
static struct {
    void **af_vtbl;    /* IActivationFactory */
    void **st_vtbl;    /* IRandomAccessStreamReferenceStatics */
    void *wine;        /* Wine's IActivationFactory for this class (may be NULL) */
} factory;
#define FACTORY_AF ((void *)&factory.af_vtbl)
#define FACTORY_ST ((void *)&factory.st_vtbl)

static HRESULT WINAPI fac_QueryInterface(void *self, const GUID *iid, void **out)
{
    (void)self;
    if (!out) return E_POINTER;
    if (guid_eq(iid, &IID_IUnknown) || guid_eq(iid, &IID_IInspectable) || guid_eq(iid, &IID_IAgileObject)
        || guid_eq(iid, &IID_IActivationFactory)) { *out = FACTORY_AF; return S_OK; }
    if (guid_eq(iid, &IID_IRASRefStatics)) { *out = FACTORY_ST; return S_OK; }
    *out = 0;
    return E_NOINTERFACE;
}
static ULONG WINAPI fac_AddRef(void *self) { (void)self; return 2; }
static ULONG WINAPI fac_Release(void *self) { (void)self; return 1; }
static HRESULT WINAPI fac_GetRuntimeClassName(void *self, HSTRING *name) { return ref_GetRuntimeClassName(self, name); }
static HRESULT WINAPI fac_ActivateInstance(void *self, void **instance)
{
    typedef HRESULT (WINAPI *act_fn)(void *, void **);
    (void)self;
    if (!factory.wine) return E_NOTIMPL;
    return VCALL(factory.wine, 6, act_fn)(factory.wine, instance);
}
static void *af_vtbl[] = { fac_QueryInterface, fac_AddRef, fac_Release, insp_GetIids, fac_GetRuntimeClassName,
                           insp_GetTrustLevel, fac_ActivateInstance };

/* CreateFromFile (idx 6) / CreateFromUri (idx 7): delegate to Wine's statics. */
static HRESULT forward_statics(int idx, void *arg, void **out)
{
    typedef HRESULT (WINAPI *create_fn)(void *, void *, void **);
    void *st = 0;
    HRESULT hr;
    if (!factory.wine || com_qi(factory.wine, &IID_IRASRefStatics, &st) < 0) return E_NOTIMPL;
    hr = VCALL(st, idx, create_fn)(st, arg, out);
    com_release(st);
    return hr;
}
static HRESULT WINAPI st_CreateFromFile(void *self, void *file, void **out) { (void)self; return forward_statics(6, file, out); }
static HRESULT WINAPI st_CreateFromUri(void *self, void *uri, void **out) { (void)self; return forward_statics(7, uri, out); }
static HRESULT WINAPI st_CreateFromStream(void *self, void *stream, void **out)
{
    struct streamref *r;
    void *ras = 0;
    (void)self;
    if (!stream || !out) return E_POINTER;
    if (com_qi(stream, &IID_IRandomAccessStream, &ras) < 0) return E_NOINTERFACE;
    if (!(r = mem_alloc(sizeof(*r)))) { com_release(ras); return E_OUTOFMEMORY; }
    r->vtbl = ref_vtbl; r->ref = 1; r->stream = ras;
    *out = r;
    return S_OK;
}
static void *st_vtbl[] = { fac_QueryInterface, fac_AddRef, fac_Release, insp_GetIids, fac_GetRuntimeClassName,
                           insp_GetTrustLevel, st_CreateFromFile, st_CreateFromUri, st_CreateFromStream };

/* ---------------------------------------------------------------- exports */
static int hstring_is(HSTRING s, const WCHAR *lit)
{
    UINT32 len = 0, i = 0;
    const WCHAR *buf = WindowsGetStringRawBuffer(s, &len);
    if (!buf) return 0;
    for (; i < len && lit[i]; i++) if (buf[i] != lit[i]) return 0;
    return i == len && !lit[i];
}

HRESULT WINAPI DllGetActivationFactory(HSTRING classid, void **out)
{
    dllgaf_fn wine = get_wine_dllgaf();
    if (!out) return E_POINTER;
    if (!hstring_is(classid, L"Windows.Storage.Streams.RandomAccessStreamReference"))
        return wine ? wine(classid, out) : CLASS_E_CLASSNOTAVAILABLE;
    if (!factory.af_vtbl) {
        factory.af_vtbl = af_vtbl;
        factory.st_vtbl = st_vtbl;
        if (wine) wine(classid, &factory.wine);
    }
    *out = FACTORY_AF;
    return S_OK;
}

HRESULT WINAPI DllCanUnloadNow(void) { return S_FALSE; }

int WINAPI DllMain(void *inst, unsigned reason, void *reserved) { (void)inst; (void)reason; (void)reserved; return 1; }
