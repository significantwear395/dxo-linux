/*
 * Wire protocol between the WinML bridge (Microsoft.AI.MachineLearning.dll inside Wine) and
 * dxo-inferd (native Linux). Shared by both sides; plain C, no OS headers.
 *
 * Transport: AF_UNIX stream socket ($DXO_INFERD_SOCKET). Little-endian, no padding.
 *   request : u32 magic, u32 op, u64 payload_len, payload
 *   response: u32 status (0 = ok), u64 payload_len, payload (on error: UTF-8 message)
 * Strings are u32 length + bytes (no terminator).
 *
 * Element types use the ONNX TensorProto.DataType numbering, which WinML's TensorKind and
 * ONNX Runtime's ONNXTensorElementDataType share (1 = float, 10 = float16, ...).
 *
 *   HELLO          u32 version, u64 client token, u32 pid
 *                  -> str backend, str device
 *   LOAD_MODEL     u64 len, bytes (ONNX ModelProto)
 *                  -> u32 model id, str producer, str domain, str graph name, str doc, i64 version,
 *                     u32 n_in, iodesc[n_in], u32 n_out, iodesc[n_out]
 *                     iodesc = str name, u32 elem_type, u32 rank, i64 dims[rank] (-1 = free)
 *   CREATE_SESSION u32 model id, u32 flags (DXOI_SESSION_*), u32 n, {str name, i64 value}[n]
 *                  (free-dimension overrides) -> u32 session id
 *   RUN            u32 session id, u32 n_in, tensor[n_in], u32 n_out, str name[n_out]
 *                  -> u32 n, tensor[n]   (same order as requested)
 *                     tensor = str name, u32 elem_type, u32 rank, i64 dims[rank], u64 nbytes, bytes
 *   FREE_MODEL     u32 id      FREE_SESSION u32 id
 */
#pragma once

#define DXOI_MAGIC 0x494f5844u /* "DXOI" */
#define DXOI_VERSION 1
#define DXOI_MAX_RANK 8

enum dxoi_op {
    DXOI_HELLO = 1,
    DXOI_LOAD_MODEL = 2,
    DXOI_CREATE_SESSION = 3,
    DXOI_RUN = 4,
    DXOI_FREE_MODEL = 5,
    DXOI_FREE_SESSION = 6,
};

/* CREATE_SESSION flags */
#define DXOI_SESSION_CPU 1u  /* WinML device kind Cpu ("Use CPU only"): run on the CPU backend */

enum dxoi_elem {
    DXOI_FLOAT = 1, DXOI_UINT8 = 2, DXOI_INT8 = 3, DXOI_UINT16 = 4, DXOI_INT16 = 5, DXOI_INT32 = 6,
    DXOI_INT64 = 7, DXOI_STRING = 8, DXOI_BOOL = 9, DXOI_FLOAT16 = 10, DXOI_DOUBLE = 11,
    DXOI_UINT32 = 12, DXOI_UINT64 = 13,
};

static inline unsigned dxoi_elem_size(unsigned t)
{
    switch (t) {
    case DXOI_UINT8: case DXOI_INT8: case DXOI_BOOL: return 1;
    case DXOI_UINT16: case DXOI_INT16: case DXOI_FLOAT16: return 2;
    case DXOI_FLOAT: case DXOI_INT32: case DXOI_UINT32: return 4;
    case DXOI_INT64: case DXOI_DOUBLE: case DXOI_UINT64: return 8;
    default: return 0;
    }
}
