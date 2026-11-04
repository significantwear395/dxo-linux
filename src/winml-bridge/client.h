#pragma once
#include "rt.h"
#include "../inferd/protocol.h"

#define SUCCEEDED_HR(hr) ((HRESULT)(hr) >= 0)
#define DXOI_E_SERVER ((HRESULT)0x80040D01L) /* dxo-inferd reported an error (message in the bridge log); the connection is still in sync */

struct conn;
struct seg { const void *p; UINT64 len; };
struct wbuf { BYTE *p; UINT64 len, cap; int oom; };

extern char g_backend_name[64], g_backend_device[256];

void client_init(void);
int client_connect_check(void);   /* DXO_INFERD_SOCKET set and server answers HELLO */
HRESULT conn_get(struct conn **out);
void conn_put(struct conn *c);    /* after a complete request/reply */
void conn_drop(struct conn *c);   /* after an I/O error */

void wb_bytes(struct wbuf *w, const void *p, UINT64 n);
void wb_u32(struct wbuf *w, UINT32 v);
void wb_u64(struct wbuf *w, UINT64 v);
void wb_str(struct wbuf *w, const char *s);
void wb_free(struct wbuf *w);

HRESULT rpc_send(struct conn *c, UINT32 op, const struct seg *segs, int nseg);
HRESULT rpc_reply(struct conn *c, UINT64 *len);  /* DXOI_E_SERVER on a server-side error */
HRESULT rpc_read(struct conn *c, void *p, UINT64 n);
HRESULT rpc_read_u32(struct conn *c, UINT32 *v);
HRESULT rpc_read_u64(struct conn *c, UINT64 *v);
HRESULT rpc_read_str(struct conn *c, char **out);
HRESULT rpc_skip(struct conn *c, UINT64 n);
HRESULT rpc_end(struct conn *c);
