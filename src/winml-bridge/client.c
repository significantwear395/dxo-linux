/*
 * Connection pool + request/response framing for talking to dxo-inferd (see
 * src/inferd/protocol.h) over an AF_UNIX socket from inside Wine.
 */
#include "rt.h"
#include "client.h"

struct conn { SOCKET s; UINT64 remaining; struct conn *next; };

static CRITICAL_SECTION pool_cs;
static struct conn *pool;
static char sock_path[108];
static UINT64 client_token;
static int wsa_ok;
char g_backend_name[64], g_backend_device[256];

void client_init(void)
{
    InitializeCriticalSection(&pool_cs);
}

static int send_all(SOCKET s, const void *p, UINT64 n)
{
    const char *c = p;
    while (n) {
        int chunk = n > (1u << 30) ? (1 << 30) : (int)n;
        int r = send(s, c, chunk, 0);
        if (r <= 0) return -1;
        c += r; n -= (UINT64)r;
    }
    return 0;
}

static int recv_all(SOCKET s, void *p, UINT64 n)
{
    char *c = p;
    while (n) {
        int chunk = n > (1u << 30) ? (1 << 30) : (int)n;
        int r = recv(s, c, chunk, 0);
        if (r <= 0) return -1;
        c += r; n -= (UINT64)r;
    }
    return 0;
}

/* ------------------------------------------------------------------ request building */
void wb_bytes(struct wbuf *w, const void *p, UINT64 n)
{
    if (w->oom) return;
    if (w->len + n > w->cap) {
        UINT64 cap = (w->len + n) * 2 + 256;
        BYTE *np = mem_realloc(w->p, cap);
        if (!np) { w->oom = 1; return; }
        w->p = np; w->cap = cap;
    }
    memcpy(w->p + w->len, p, n);
    w->len += n;
}
void wb_u32(struct wbuf *w, UINT32 v) { wb_bytes(w, &v, 4); }
void wb_u64(struct wbuf *w, UINT64 v) { wb_bytes(w, &v, 8); }
void wb_str(struct wbuf *w, const char *s)
{
    UINT32 n = (UINT32)strlen(s);
    wb_u32(w, n);
    wb_bytes(w, s, n);
}
void wb_free(struct wbuf *w) { mem_free(w->p); w->p = NULL; w->len = w->cap = 0; }

/* ------------------------------------------------------------------ connections */
static HRESULT conn_open(struct conn **out)
{
    struct { UINT16 family; char path[108]; } addr = { 1 /* AF_UNIX */ };
    struct conn *c;
    struct wbuf w = {0};
    UINT64 len;
    HRESULT hr;

    *out = NULL;
    if (!wsa_ok) {
        struct WSAData d;
        if (WSAStartup(0x202, &d)) return E_FAIL;
        wsa_ok = 1;
    }
    memcpy(addr.path, sock_path, sizeof(sock_path));
    if (!(c = mem_alloc(sizeof(*c)))) return E_OUTOFMEMORY;
    c->s = socket(1 /* AF_UNIX */, 1 /* SOCK_STREAM */, 0);
    if (c->s == INVALID_SOCKET) { mem_free(c); return E_FAIL; }
    if (connect(c->s, &addr, sizeof(addr))) {
        VLOG("connect %s failed: %d", sock_path, WSAGetLastError());
        closesocket(c->s);
        mem_free(c);
        return HRESULT_FROM_WIN32(1225); /* ERROR_CONNECTION_REFUSED */
    }
    wb_u32(&w, DXOI_VERSION);
    wb_u64(&w, client_token);
    wb_u32(&w, GetCurrentProcessId());
    struct seg seg = { w.p, w.len };
    hr = rpc_send(c, DXOI_HELLO, &seg, 1);
    wb_free(&w);
    if (SUCCEEDED_HR(hr)) hr = rpc_reply(c, &len);
    if (SUCCEEDED_HR(hr) && !g_backend_name[0]) {
        char *b = NULL, *d = NULL;
        if (SUCCEEDED_HR(hr = rpc_read_str(c, &b)) && SUCCEEDED_HR(hr = rpc_read_str(c, &d))) {
            memcpy(g_backend_name, b, strlen(b) < 63 ? strlen(b) + 1 : 63);
            memcpy(g_backend_device, d, strlen(d) < 255 ? strlen(d) + 1 : 255);
        }
        mem_free(b); mem_free(d);
    }
    if (SUCCEEDED_HR(hr)) hr = rpc_end(c);
    if (FAILED(hr)) { closesocket(c->s); mem_free(c); return hr; }
    *out = c;
    return S_OK;
}

int client_connect_check(void)
{
    WCHAR w[108];
    DWORD n = GetEnvironmentVariableW(L"DXO_INFERD_SOCKET", w, 108);
    struct conn *c;
    INT64 t;
    if (!n || n >= 107) return 0;
    for (DWORD i = 0; i <= n; i++) sock_path[i] = (char)w[i];  /* path is ASCII ($XDG_RUNTIME_DIR) */
    QueryPerformanceCounter(&t);
    client_token = ((UINT64)GetCurrentProcessId() << 40) ^ (UINT64)t;
    if (FAILED(conn_open(&c))) return 0;
    conn_put(c);
    return 1;
}

HRESULT conn_get(struct conn **out)
{
    EnterCriticalSection(&pool_cs);
    if ((*out = pool)) pool = pool->next;
    LeaveCriticalSection(&pool_cs);
    if (*out) return S_OK;
    return conn_open(out);
}

/* Connections are never closed while the process lives: the server frees a client's objects
 * when its last connection goes away. */
void conn_put(struct conn *c)
{
    EnterCriticalSection(&pool_cs);
    c->next = pool;
    pool = c;
    LeaveCriticalSection(&pool_cs);
}

void conn_drop(struct conn *c)
{
    if (!c) return;
    closesocket(c->s);
    mem_free(c);
}

/* ------------------------------------------------------------------ framing */
HRESULT rpc_send(struct conn *c, UINT32 op, const struct seg *segs, int nseg)
{
    BYTE hdr[16];
    UINT32 magic = DXOI_MAGIC;
    UINT64 total = 0;
    for (int i = 0; i < nseg; i++) total += segs[i].len;
    memcpy(hdr, &magic, 4); memcpy(hdr + 4, &op, 4); memcpy(hdr + 8, &total, 8);
    if (send_all(c->s, hdr, 16)) return E_FAIL;
    for (int i = 0; i < nseg; i++)
        if (segs[i].len && send_all(c->s, segs[i].p, segs[i].len)) return E_FAIL;
    return S_OK;
}

HRESULT rpc_reply(struct conn *c, UINT64 *len)
{
    BYTE hdr[12];
    UINT32 status;
    if (recv_all(c->s, hdr, 12)) return E_FAIL;
    memcpy(&status, hdr, 4);
    memcpy(len, hdr + 4, 8);
    c->remaining = *len;
    if (status) {
        char msg[1024];
        UINT64 n = *len < sizeof(msg) - 1 ? *len : sizeof(msg) - 1;
        if (recv_all(c->s, msg, n)) return E_FAIL;
        msg[n] = 0;
        c->remaining -= n;
        if (c->remaining && rpc_skip(c, c->remaining)) return E_FAIL;
        logmsg("dxo-inferd error: %s", msg);
        return DXOI_E_SERVER;
    }
    return S_OK;
}

HRESULT rpc_read(struct conn *c, void *p, UINT64 n)
{
    if (n > c->remaining || recv_all(c->s, p, n)) return E_FAIL;
    c->remaining -= n;
    return S_OK;
}

HRESULT rpc_skip(struct conn *c, UINT64 n)
{
    BYTE buf[4096];
    while (n) {
        UINT64 k = n < sizeof(buf) ? n : sizeof(buf);
        if (recv_all(c->s, buf, k)) return E_FAIL;
        n -= k;
        c->remaining -= k < c->remaining ? k : c->remaining;
    }
    return S_OK;
}

HRESULT rpc_read_u32(struct conn *c, UINT32 *v) { return rpc_read(c, v, 4); }
HRESULT rpc_read_u64(struct conn *c, UINT64 *v) { return rpc_read(c, v, 8); }

HRESULT rpc_read_str(struct conn *c, char **out)
{
    UINT32 n;
    HRESULT hr;
    *out = NULL;
    if (FAILED(hr = rpc_read_u32(c, &n))) return hr;
    if (n > c->remaining || !(*out = mem_alloc(n + 1))) return E_FAIL;
    return rpc_read(c, *out, n);
}

/* A reply must be consumed completely to keep the stream in sync. */
HRESULT rpc_end(struct conn *c)
{
    return c->remaining ? rpc_skip(c, c->remaining) : S_OK;
}
