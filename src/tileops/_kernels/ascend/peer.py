"""One-process Ascend 950 peer transport. CANN VMM maps HBM, TileLang moves data."""

import ctypes as ct
from contextlib import ExitStack
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch


@lru_cache(maxsize=64)
def _transfer(n: int):
    tile = 1024
    if n < tile or n % tile:
        raise ValueError("Expected a positive multiple of 1024 BF16 elements")

    @T.prim_func
    def peer_copy(src: T.Tensor((n,), "bfloat16"), dst: T.Tensor((n,), "bfloat16")):
        with T.Kernel(n // tile) as bid:
            buf = T.alloc_shared((tile,), "bfloat16")
            T.copy(src[bid * tile : (bid + 1) * tile], buf)
            T.copy(buf, dst[bid * tile : (bid + 1) * tile])

    return tilelang.compile(peer_copy, target="ascend")


# CANN acl/acl_rt.h. Both mappings use process-local logical device IDs.
class _Location(ct.Structure):
    _fields_ = [("id", ct.c_uint32), ("type", ct.c_int)]


class _Physical(ct.Structure):
    _fields_ = [
        ("handleType", ct.c_int),
        ("allocationType", ct.c_int),
        ("memAttr", ct.c_int),
        ("location", _Location),
        ("reserve", ct.c_uint64),
    ]


class _Access(ct.Structure):
    _fields_ = [("flags", ct.c_int), ("location", _Location), ("reserved", ct.c_byte * 12)]


@lru_cache
def _acl():
    return ct.CDLL("libascendcl.so")


def _call(name, *args):
    rc = getattr(_acl(), name)(*args)
    if rc:
        raise RuntimeError(f"{name} failed with ACL error {rc}")


@lru_cache
def _enable(receiver: int, owner: int):
    with torch.npu.device(receiver):
        allowed = ct.c_int()
        _call("aclrtDeviceCanAccessPeer", ct.byref(allowed), receiver, owner)
        if not allowed.value:
            raise RuntimeError(f"No P2P access from npu:{receiver} to npu:{owner}")
        _call("aclrtDeviceEnablePeerAccess", owner, 0)


class PeerChannel:
    """Blocking BF16 channel. The caller owns one channel per directed edge.

    A source-side TileLang launch publishes a contiguous slab. The receiving
    AIV reads the same allocation through an ACL peer mapping. Stream fences
    order producer, consumer and buffer reuse. No host payload or collective.
    """

    def __init__(self, src: int, dst: int, capacity: int):
        if src == dst or capacity <= 0:
            raise ValueError("Need distinct NPUs and a positive element capacity")
        self.src, self.dst = src, dst
        self.capacity = capacity
        self.calls = self.bytes = 0
        for device in (src, dst):
            with torch.npu.device(device):
                torch.npu.current_stream().synchronize()
        _enable(dst, src)
        # ACL_HBM_MEM_HUGE, ACL_MEM_LOCATION_TYPE_DEVICE, 2 MiB pages
        size = ct.c_size_t(((capacity * 2 + 2097151) // 2097152) * 2097152)
        prop = _Physical(0, 0, 4, _Location(src, 1), 0)
        access = _Access(3, _Location(dst, 1))  # ACL_RT_MEM_ACCESS_FLAGS_READWRITE
        handle, self.ptr = ct.c_void_p(), ct.c_void_p()
        with torch.npu.device(src), ExitStack() as cleanup:
            _call("aclrtMallocPhysical", ct.byref(handle), size, ct.byref(prop), 0)
            cleanup.callback(_call, "aclrtFreePhysical", handle)
            _call("aclrtReserveMemAddress", ct.byref(self.ptr), size, 0, None, 0)
            cleanup.callback(_call, "aclrtReleaseMemAddress", self.ptr)
            _call("aclrtMapMem", self.ptr, size, 0, handle, 0)
            cleanup.callback(_call, "aclrtUnmapMem", self.ptr)
            _call("aclrtMemSetAccess", self.ptr, size, ct.byref(access), 1)
            # Bind one non-owning view per device for the entire mapping lifetime.
            # Rebinding foreign storage with set_ on every message is unsafe on NPU.
            self._publish = self._view(src, capacity)
            with torch.npu.device(dst):
                self._receive = self._view(dst, capacity)
            self._cleanup = cleanup.pop_all()

    def _view(self, device, n):
        # Non-owning torch view for the TileLang packed ABI, never returned to callers.
        dev = torch.device("npu", device)
        storage = torch._C._construct_storage_from_data_pointer(self.ptr.value, dev, n * 2)
        return torch.empty(0, device=dev, dtype=torch.bfloat16).set_(storage, 0, (n,), (1,))

    def __call__(self, x):
        n = x.numel()
        if self.ptr is None or n > self.capacity or x.device != torch.device("npu", self.src):
            raise ValueError("Closed channel, wrong source device or message exceeds capacity")
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("Peer transport requires contiguous BF16")
        with torch.npu.device(self.src):
            copy = _transfer(n)
            copy(x.view(-1), self._publish[:n])
            torch.npu.current_stream().synchronize()
        with torch.npu.device(self.dst):
            y = torch.empty(x.shape, dtype=x.dtype, device=f"npu:{self.dst}")
            copy(self._receive[:n], y.view(-1))
            torch.npu.current_stream().synchronize()
        self.calls += 1
        self.bytes += x.nbytes
        return y

    def close(self):
        if self.ptr is not None:
            with torch.npu.device(self.src):
                self._publish = self._receive = None
                self._cleanup.close()
            self.ptr = None
