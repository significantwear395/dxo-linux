/*
 * WinML API smoke test / benchmark. Uses Microsoft.AI.MachineLearning.dll from its own
 * directory the way PhotoLab's LibInferenceWinML.dll does (DllGetActivationFactory, a device
 * from a kind, session options with named-dimension overrides, a binding, CPU tensors read
 * back through ITensorNative). Works against the bridge and against the original WinML, so
 * the outputs of both can be compared.
 *
 *   WT_MODEL   Windows path of an ONNX model with a single image input "input" [1,3,H,W]
 *   WT_SIZE    H = W (default 1024)          WT_ITERS  timed runs (default 10)
 *   WT_DEVICE  cpu | gpu (default gpu: a D3D12 compute queue, as PhotoLab passes it)
 *   WT_FP16    1 = model takes float16 (default 1)
 *   WT_DUMP    Windows path: write the output tensor bytes there
 */
#include "../rt.h"
#include "../winml_iids.h"

__declspec(dllimport) void *WINAPI GetStdHandle(DWORD);
__declspec(dllimport) void WINAPI ExitProcess(UINT32);
__declspec(dllimport) DWORD WINAPI GetEnvironmentVariableA(const char *, char *, DWORD);
__declspec(dllimport) HRESULT WINAPI RoInitialize(int);
__declspec(dllimport) HRESULT WINAPI D3D12CreateDevice(void *, int, const GUID *, void **);
static const GUID IID_ID3D12CommandQueue = {0x0ec870a6,0x5d7e,0x4c22,{0x8c,0xfc,0x5b,0xaa,0xe0,0x76,0x16,0xed}};
#define CREATE_ALWAYS 2u
#define GENERIC_WRITE 0x40000000u

static void out(const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    DWORD w;
    va_start(ap, fmt);
    int n = _vsnprintf(buf, sizeof(buf) - 1, fmt, ap);
    va_end(ap);
    if (n < 0) n = sizeof(buf) - 1;
    WriteFile(GetStdHandle((DWORD)-11), buf, (DWORD)n, &w, NULL);
}
#define CHECK(expr) do { HRESULT hr_ = (expr); if (FAILED(hr_)) { out("FAILED %08lx: %s (line %d)\n", (unsigned long)hr_, #expr, __LINE__); ExitProcess(1); } } while (0)

static int env_int(const char *name, int def)
{
    char b[32];
    if (!GetEnvironmentVariableA(name, b, sizeof(b))) return def;
    int v = 0;
    for (char *p = b; *p >= '0' && *p <= '9'; p++) v = v * 10 + (*p - '0');
    return v;
}

typedef HRESULT (WINAPI *dllgaf_fn)(HSTRING, void **);
static dllgaf_fn gaf;

static void *factory(const WCHAR *cls, const GUID *iid)
{
    HSTRING h;
    void *af, *f;
    CHECK(hstr_from_w(cls, &h));
    CHECK(gaf(h, &af));
    CHECK(com_qi(af, iid, &f));
    com_release(af);
    WindowsDeleteString(h);
    return f;
}

static float h2f(UINT16 h)
{
    UINT32 sign = (UINT32)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, x;
    if (!exp) { if (!man) x = sign; else { exp = 1; while (!(man & 0x400)) { man <<= 1; exp--; } man &= 0x3ff; x = sign | ((exp + 112) << 23) | (man << 13); } }
    else if (exp == 31) x = sign | 0x7f800000 | (man << 13);
    else x = sign | ((exp + 112) << 23) | (man << 13);
    float f; memcpy(&f, &x, 4); return f;
}

void mainCRTStartup(void)
{
    typedef HRESULT (WINAPI *load_fn)(void *, HSTRING, void **);
    typedef HRESULT (WINAPI *dev_fn)(void *, int, void **);
    typedef HRESULT (WINAPI *act_fn)(void *, void **);
    typedef HRESULT (WINAPI *ovr_fn)(void *, HSTRING, UINT32);
    typedef HRESULT (WINAPI *sess_fn)(void *, void *, void *, void *, void **);
    typedef HRESULT (WINAPI *bindf_fn)(void *, void *, void **);
    typedef HRESULT (WINAPI *mk_fn)(void *, UINT32, const INT64 *, UINT32, const float *, void **);
    typedef HRESULT (WINAPI *create_fn)(void *, void **);
    typedef HRESULT (WINAPI *bind_fn)(void *, HSTRING, void *);
    typedef HRESULT (WINAPI *eval_fn)(void *, void *, HSTRING, void **);
    typedef HRESULT (WINAPI *outs_fn)(void *, void **);
    typedef HRESULT (WINAPI *lookup_fn)(void *, HSTRING, void **);
    typedef HRESULT (WINAPI *buf_fn)(void *, BYTE **, UINT32 *);
    typedef HRESULT (WINAPI *vec_fn)(void *, void **);
    typedef HRESULT (WINAPI *size_fn)(void *, UINT32 *);
    typedef HRESULT (WINAPI *str_fn)(void *, HSTRING *);
    char model8[600];
    WCHAR model[600];
    int size = env_int("WT_SIZE", 1024), iters = env_int("WT_ITERS", 10), fp16 = env_int("WT_FP16", 1);
    char dev[16] = "gpu";
    HSTRING path, in_name, out_name, corr, dim_h, dim_w;
    void *statics, *model_obj, *devf, *device, *optf, *opts, *opts3, *sessf2, *session, *bindf, *binding;
    void *tstat2, *tstatics, *input, *output_placeholder, *result = NULL, *outputs, *outv, *native, *feats;
    double t0, best = 1e30, sum = 0;

    RoInitialize(1 /* RO_INIT_MULTITHREADED */);
    if (!GetEnvironmentVariableA("WT_MODEL", model8, sizeof(model8))) { out("set WT_MODEL\n"); ExitProcess(2); }
    GetEnvironmentVariableA("WT_DEVICE", dev, sizeof(dev));
    MultiByteToWideChar(CP_UTF8, 0, model8, -1, model, 600);
    HMODULE ml = LoadLibraryW(L"Microsoft.AI.MachineLearning.dll");
    if (!ml || !(gaf = (dllgaf_fn)GetProcAddress(ml, "DllGetActivationFactory"))) { out("cannot load WinML\n"); ExitProcess(2); }

    t0 = now_ms();
    statics = factory(L"Microsoft.AI.MachineLearning.LearningModel", &IID_ILearningModelStatics);
    CHECK(hstr_from_w(model, &path));
    CHECK(VCALL(statics, 8, load_fn)(statics, path, &model_obj));           /* LoadFromFilePath */
    CHECK(VCALL(model_obj, 12, vec_fn)(model_obj, &feats));                 /* InputFeatures */
    UINT32 n_in = 0; CHECK(VCALL(feats, 7, size_fn)(feats, &n_in));
    HSTRING mname = NULL; CHECK(VCALL(model_obj, 7, str_fn)(model_obj, &mname));
    out("model loaded in %.0f ms: '%s', %u input(s)\n", now_ms() - t0, hstr_to_utf8(mname), n_in);

    if (dev[0] == 'c') {
        devf = factory(L"Microsoft.AI.MachineLearning.LearningModelDevice", &IID_ILearningModelDeviceFactory);
        CHECK(VCALL(devf, 6, dev_fn)(devf, 1 /* Cpu */, &device));
    } else {
        typedef HRESULT (WINAPI *cq_fn)(void *, const void *, const GUID *, void **);
        typedef HRESULT (WINAPI *native_fn)(void *, void *, void **);
        struct { int type, priority, flags; UINT32 node_mask; } qdesc = { 2 /* COMPUTE */, 0, 0, 0 };
        void *d3d, *queue, *nat;
        CHECK(D3D12CreateDevice(NULL, 0xb000 /* D3D_FEATURE_LEVEL_11_0 */, &IID_ID3D12Device, &d3d));
        CHECK(VCALL(d3d, 8, cq_fn)(d3d, &qdesc, &IID_ID3D12CommandQueue, &queue));   /* CreateCommandQueue */
        nat = factory(L"Microsoft.AI.MachineLearning.LearningModelDevice", &IID_ILearningModelDeviceFactoryNative);
        CHECK(VCALL(nat, 3, native_fn)(nat, queue, &device));                         /* CreateFromD3D12CommandQueue */
    }
    optf = factory(L"Microsoft.AI.MachineLearning.LearningModelSessionOptions", &IID_IActivationFactory);
    CHECK(VCALL(optf, 6, act_fn)(optf, &opts));
    CHECK(com_qi(opts, &IID_ILearningModelSessionOptions3, &opts3));
    hstr_from_w(L"height", &dim_h); hstr_from_w(L"width", &dim_w);
    CHECK(VCALL(opts3, 6, ovr_fn)(opts3, dim_h, (UINT32)size));
    CHECK(VCALL(opts3, 6, ovr_fn)(opts3, dim_w, (UINT32)size));
    sessf2 = factory(L"Microsoft.AI.MachineLearning.LearningModelSession", &IID_ILearningModelSessionFactory2);
    t0 = now_ms();
    CHECK(VCALL(sessf2, 6, sess_fn)(sessf2, model_obj, device, opts, &session));
    out("session created in %.0f ms (device %s)\n", now_ms() - t0, dev);
    bindf = factory(L"Microsoft.AI.MachineLearning.LearningModelBinding", &IID_ILearningModelBindingFactory);
    CHECK(VCALL(bindf, 6, bindf_fn)(bindf, session, &binding));

    /* input: deterministic pattern in [0,1) */
    UINT64 count = 3ull * size * size;
    float *data = VirtualAlloc(NULL, count * 4, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    UINT32 seed = 1234;
    for (UINT64 i = 0; i < count; i++) { seed = seed * 1103515245u + 12345u; data[i] = (float)(seed >> 8) / 16777216.0f; }
    INT64 shape[4] = { 1, 3, size, size };
    tstat2 = factory(fp16 ? L"Microsoft.AI.MachineLearning.TensorFloat16Bit" : L"Microsoft.AI.MachineLearning.TensorFloat",
                     fp16 ? &IID_ITensorFloat16BitStatics2 : &IID_ITensorFloatStatics2);
    tstatics = factory(fp16 ? L"Microsoft.AI.MachineLearning.TensorFloat16Bit" : L"Microsoft.AI.MachineLearning.TensorFloat",
                       fp16 ? &IID_ITensorFloat16BitStatics : &IID_ITensorFloatStatics);
    CHECK(VCALL(tstat2, 6, mk_fn)(tstat2, 4, shape, (UINT32)count, data, &input));
    CHECK(VCALL(tstatics, 6, create_fn)(tstatics, &output_placeholder));    /* Create(): unshaped output */
    hstr_from_w(L"input", &in_name); hstr_from_w(L"output", &out_name); hstr_from_w(L"test", &corr);
    CHECK(VCALL(binding, 6, bind_fn)(binding, in_name, input));
    CHECK(VCALL(binding, 6, bind_fn)(binding, out_name, output_placeholder));

    for (int it = -1; it < iters; it++) {
        if (result) { com_release(result); result = NULL; }
        t0 = now_ms();
        CHECK(VCALL(session, 11, eval_fn)(session, binding, corr, &result));   /* Evaluate */
        double dt = now_ms() - t0;
        if (it < 0) out("first evaluation: %.1f ms\n", dt);
        else { sum += dt; if (dt < best) best = dt; }
    }
    out("%d evaluations: mean %.1f ms, best %.1f ms\n", iters, sum / iters, best);

    CHECK(VCALL(result, 9, outs_fn)(result, &outputs));                      /* Outputs */
    CHECK(VCALL(outputs, 6, lookup_fn)(outputs, out_name, &outv));
    CHECK(com_qi(outv, &IID_ITensorNative, &native));
    BYTE *ob; UINT32 cap;
    CHECK(VCALL(native, 3, buf_fn)(native, &ob, &cap));
    double s = 0, mx = 0;
    UINT64 n = cap / (fp16 ? 2 : 4);
    for (UINT64 i = 0; i < n; i++) {
        float v = fp16 ? h2f(((UINT16 *)ob)[i]) : ((float *)ob)[i];
        s += v; if (v > mx) mx = v; if (-v > mx) mx = -v;
    }
    out("output: %u bytes, %llu values, sum %.6f, max|v| %.6f, v[0..2] %.5f %.5f %.5f\n", cap, n, s, mx,
        fp16 ? h2f(((UINT16 *)ob)[0]) : ((float *)ob)[0], fp16 ? h2f(((UINT16 *)ob)[1]) : ((float *)ob)[1],
        fp16 ? h2f(((UINT16 *)ob)[2]) : ((float *)ob)[2]);
    /* the bound placeholder must hold the same data */
    void *pn; BYTE *pb; UINT32 pcap;
    CHECK(com_qi(output_placeholder, &IID_ITensorNative, &pn));
    CHECK(VCALL(pn, 3, buf_fn)(pn, &pb, &pcap));
    out("bound output tensor: %u bytes, %s\n", pcap, pcap == cap && !memcmp(pb, ob, cap) ? "matches" : "DIFFERS");
    char dump8[600];
    if (GetEnvironmentVariableA("WT_DUMP", dump8, sizeof(dump8))) {
        WCHAR dump[600]; DWORD w;
        MultiByteToWideChar(CP_UTF8, 0, dump8, -1, dump, 600);
        HANDLE f = CreateFileW(dump, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
        WriteFile(f, ob, cap, &w, NULL);
        CloseHandle(f);
    }
    out("RESULT: OK\n");
    ExitProcess(0);
}
