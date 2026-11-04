/* Object framework, strings and logging for the WinML bridge (see rt.h). */
#include "rt.h"

int g_log_verbose;
int _fltused = 0;  /* MSVC-target codegen references this when floating point is used */
static CRITICAL_SECTION log_cs;
static HANDLE log_file = INVALID_HANDLE_VALUE;
static int log_init_done;

/* ------------------------------------------------------------------ objects */
HRESULT obj_qi(struct base *b, const GUID *iid, void **out)
{
    if (!out) return E_POINTER;
    if (guid_eq(iid, &IID_IUnknown) || guid_eq(iid, &IID_IInspectable) || guid_eq(iid, &IID_IAgileObject)) {
        *out = (char *)b + b->qi[0].off;
        obj_addref(b);
        return S_OK;
    }
    for (const struct qi_entry *e = b->qi; e->iid; e++)
        if (guid_eq(iid, e->iid)) {
            *out = (char *)b + e->off;
            obj_addref(b);
            return S_OK;
        }
    if (b->qi_extra && b->qi_extra(b, iid, out) == S_OK) return S_OK;
    *out = NULL;
    VLOG("QueryInterface %s: unsupported {%08x-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x}",
         b->cls ? wstr_to_utf8(b->cls, -1) : "?", iid->d1, iid->d2, iid->d3, iid->d4[0], iid->d4[1],
         iid->d4[2], iid->d4[3], iid->d4[4], iid->d4[5], iid->d4[6], iid->d4[7]);
    return E_NOINTERFACE;
}

ULONG obj_addref(struct base *b)
{
    return b->dtor ? (ULONG)atomic_inc(&b->ref) : 2;
}

ULONG obj_release(struct base *b)
{
    if (!b->dtor) return 1;
    long r = atomic_dec(&b->ref);
    if (!r) b->dtor(b);
    return (ULONG)r;
}

HRESULT obj_rcn(struct base *b, HSTRING *out)
{
    if (!out) return E_POINTER;
    return hstr_from_w(b->cls ? b->cls : L"", out);
}

HRESULT WINAPI insp_GetIids(void *self, ULONG *count, GUID **iids)
{
    (void)self;
    if (!count || !iids) return E_POINTER;
    *count = 0;
    *iids = NULL;
    return S_OK;
}

HRESULT WINAPI insp_GetTrustLevel(void *self, int *level)
{
    (void)self;
    if (!level) return E_POINTER;
    *level = 0;
    return S_OK;
}

/* ------------------------------------------------------------------ strings */
HRESULT hstr_from_w(const WCHAR *s, HSTRING *out)
{
    UINT32 n = 0;
    while (s[n]) n++;
    return WindowsCreateString(s, n, out);
}

HRESULT hstr_from_utf8(const char *s, UINT32 len, HSTRING *out)
{
    HRESULT hr;
    int n;
    WCHAR *w;
    *out = NULL;
    if (!len) return S_OK;  /* NULL HSTRING is the empty string */
    n = MultiByteToWideChar(CP_UTF8, 0, s, (int)len, NULL, 0);
    if (!(w = mem_alloc((n + 1) * sizeof(WCHAR)))) return E_OUTOFMEMORY;
    MultiByteToWideChar(CP_UTF8, 0, s, (int)len, w, n);
    hr = WindowsCreateString(w, (UINT32)n, out);
    mem_free(w);
    return hr;
}

char *wstr_to_utf8(const WCHAR *s, int len)
{
    int n = WideCharToMultiByte(CP_UTF8, 0, s, len, NULL, 0, NULL, NULL);
    char *r = mem_alloc(n + 1);
    if (r && n) WideCharToMultiByte(CP_UTF8, 0, s, len, r, n, NULL, NULL);
    if (r && len < 0 && n) r[n - 1] = 0;
    return r;
}

char *hstr_to_utf8(HSTRING h)
{
    UINT32 len = 0;
    const WCHAR *w = WindowsGetStringRawBuffer(h, &len);
    if (!len) return mem_alloc(1);
    return wstr_to_utf8(w, (int)len);
}

/* ------------------------------------------------------------------ logging
 * DXO_WINML_BRIDGE_LOG=<Linux or Windows path> appends to that file; errors also go to
 * OutputDebugString (visible with WINEDEBUG=+debugstr). DXO_WINML_BRIDGE_VERBOSE=1 logs calls. */
static void log_init(void)
{
    WCHAR path[1024], v[8];
    DWORD n;
    InitializeCriticalSection(&log_cs);
    if (GetEnvironmentVariableW(L"DXO_WINML_BRIDGE_VERBOSE", v, 8)) g_log_verbose = v[0] != L'0';
    n = GetEnvironmentVariableW(L"DXO_WINML_BRIDGE_LOG", path + 2, 1000);
    if (!n || n >= 1000) return;
    if (path[2] == L'/') {  /* Linux path: reach it through Wine's Z: drive */
        path[0] = L'Z'; path[1] = L':';
        for (WCHAR *p = path; *p; p++) if (*p == L'/') *p = L'\\';
        log_file = CreateFileW(path, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_ALWAYS, 0, NULL);
    } else
        log_file = CreateFileW(path + 2, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_ALWAYS, 0, NULL);
}

static int fmt_buf(char *buf, SIZE_T n, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int r = _vsnprintf(buf, n, fmt, ap);
    va_end(ap);
    return r;
}

void logmsg(const char *fmt, ...)
{
    char buf[2048];
    SYSTEMTIME t;
    va_list ap;
    int n;
    if (!log_init_done) { log_init_done = 1; log_init(); }
    GetLocalTime(&t);
    n = fmt_buf(buf, sizeof(buf), "%02u:%02u:%02u.%03u [%lu:%lu] winml-bridge: ", t.wHour, t.wMinute,
                           t.wSecond, t.wMilliseconds, GetCurrentProcessId(), GetCurrentThreadId());
    if (n < 0) n = 0;
    va_start(ap, fmt);
    int m = _vsnprintf(buf + n, sizeof(buf) - n - 2, fmt, ap);
    va_end(ap);
    n = m < 0 ? (int)sizeof(buf) - 2 : n + m;
    buf[n++] = '\n';
    buf[n] = 0;
    EnterCriticalSection(&log_cs);
    if (log_file != INVALID_HANDLE_VALUE) {
        DWORD w;
        WriteFile(log_file, buf, (DWORD)n, &w, NULL);
    }
    LeaveCriticalSection(&log_cs);
    OutputDebugStringA(buf);
}

double now_ms(void)
{
    static INT64 freq;
    INT64 c;
    if (!freq) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (double)c * 1000.0 / (double)freq;
}
