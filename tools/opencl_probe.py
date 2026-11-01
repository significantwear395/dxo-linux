"""List OpenCL platforms/devices visible to Windows apps in the Wine prefix."""
import ctypes, sys
try:
    cl = ctypes.WinDLL("OpenCL.dll")
except OSError as e:
    print("Cannot load OpenCL.dll:", e); sys.exit(1)
n = ctypes.c_uint(0)
err = cl.clGetPlatformIDs(0, None, ctypes.byref(n))
print("clGetPlatformIDs err", err, "platforms", n.value)
ids = (ctypes.c_void_p * max(n.value, 1))()
cl.clGetPlatformIDs(n.value, ids, None)
buf = ctypes.create_string_buffer(1024)
for p in ids[: n.value]:
    for name, param in (("NAME", 0x0902), ("VERSION", 0x0901), ("VENDOR", 0x0903)):
        cl.clGetPlatformInfo(ctypes.c_void_p(p), param, 1024, buf, None)
        print(f"  platform {name}: {buf.value.decode(errors='replace')}")
    nd = ctypes.c_uint(0)
    cl.clGetDeviceIDs(ctypes.c_void_p(p), ctypes.c_ulonglong(0xFFFFFFFF), 0, None, ctypes.byref(nd))
    dev = (ctypes.c_void_p * max(nd.value, 1))()
    cl.clGetDeviceIDs(ctypes.c_void_p(p), ctypes.c_ulonglong(0xFFFFFFFF), nd.value, dev, None)
    for d in dev[: nd.value]:
        cl.clGetDeviceInfo(ctypes.c_void_p(d), 0x102B, 1024, buf, None)
        name = buf.value.decode(errors="replace")
        cl.clGetDeviceInfo(ctypes.c_void_p(d), 0x102F, 1024, buf, None)
        print(f"    device: {name} | {buf.value.decode(errors='replace')}")
