"""Minimal synchronous PyACL OM runner; all device buffers have explicit owners."""
import time

import numpy as np

# ACL data type enum values. Unsupported layouts/dtypes are rejected.
DTYPES = {0: np.float32, 1: np.float16, 2: np.int8, 3: np.int32, 4: np.uint8,
          6: np.int16, 7: np.uint16, 8: np.uint32, 9: np.int64,
          10: np.uint64, 11: np.float64, 12: np.bool_}


def check(ret, operation):
    if ret != 0:
        raise RuntimeError(f"{operation} failed (ACL error {ret})")


class AclModel:
    """Own a single ACL context/model; use as a context manager on one thread."""

    _runtime_users = 0
    _runtime_device = None

    def __init__(self, model_path, device=0):
        import acl  # Available after sourcing the board CANN environment.
        from pathlib import Path
        self.acl = acl
        self.device = device
        self.initialized = self.device_set = False
        self.context = self.model_id = self.desc = None
        self.datasets = []
        self.buffers = []
        self.device_ptrs = []
        self.host_ptrs = []
        self.inputs = []
        self.outputs = []
        self.output_hosts = []
        path = Path(model_path).resolve()
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"OM does not exist or is empty: {path}")
        try:
            if AclModel._runtime_users and AclModel._runtime_device != device:
                raise ValueError("simultaneously loaded models must use the same ACL device")
            if not AclModel._runtime_users:
                check(acl.init(), "acl.init")
                try:
                    check(acl.rt.set_device(device), "acl.rt.set_device")
                except BaseException:
                    acl.finalize()
                    raise
                AclModel._runtime_device = device
            AclModel._runtime_users += 1
            self.initialized = True
            self.context, ret = acl.rt.create_context(device)
            check(ret, "acl.rt.create_context")
            self.model_id, ret = acl.mdl.load_from_file(str(path))
            check(ret, "acl.mdl.load_from_file")
            self.desc = acl.mdl.create_desc()
            check(acl.mdl.get_desc(self.desc, self.model_id), "acl.mdl.get_desc")
            self.inputs = self._describe("input")
            self.outputs = self._describe("output")
            self.input_dataset = self._allocate_dataset(self.inputs)
            self.output_dataset = self._allocate_dataset(self.outputs)
            for spec in self.outputs:
                ptr, ret = acl.rt.malloc_host(spec["size"])
                check(ret, "acl.rt.malloc_host")
                self.host_ptrs.append(ptr)
                self.output_hosts.append(ptr)
        except BaseException:
            self.close()
            raise

    def _describe(self, kind):
        mdl = self.acl.mdl
        specs = []
        for i in range(getattr(mdl, f"get_num_{kind}s")(self.desc)):
            dims, ret = getattr(mdl, f"get_{kind}_dims")(self.desc, i)
            check(ret, f"acl.mdl.get_{kind}_dims")
            dtype_id = getattr(mdl, f"get_{kind}_data_type")(self.desc, i)
            if dtype_id not in DTYPES:
                raise ValueError(f"unsupported {kind} dtype {dtype_id}")
            shape = tuple(dims["dims"])
            dtype = np.dtype(DTYPES[dtype_id])
            size = getattr(mdl, f"get_{kind}_size_by_index")(self.desc, i)
            if not shape or min(shape) <= 0 or int(np.prod(shape)) * dtype.itemsize != size:
                raise ValueError(f"expected static dense ND {kind}, got shape={shape}, bytes={size}")
            name = getattr(mdl, f"get_{kind}_name_by_index")(self.desc, i)
            specs.append(dict(name=name, shape=shape, dtype=dtype, size=size))
        return specs

    def _allocate_dataset(self, specs):
        acl = self.acl
        dataset = acl.mdl.create_dataset()
        if dataset is None:
            raise RuntimeError("acl.mdl.create_dataset returned None")
        self.datasets.append(dataset)
        for spec in specs:
            ptr, ret = acl.rt.malloc(spec["size"], 0)  # ACL_MEM_MALLOC_HUGE_FIRST
            check(ret, "acl.rt.malloc")
            self.device_ptrs.append(ptr)
            spec["ptr"] = ptr
            buffer = acl.create_data_buffer(ptr, spec["size"])
            if buffer is None:
                raise RuntimeError("acl.create_data_buffer returned None")
            self.buffers.append(buffer)
            _, ret = acl.mdl.add_dataset_buffer(dataset, buffer)
            check(ret, "acl.mdl.add_dataset_buffer")
        return dataset

    def infer(self, arrays):
        if self.model_id is None:
            raise RuntimeError("model is closed")
        acl = self.acl
        check(acl.rt.set_context(self.context), "acl.rt.set_context")
        expected = {s["name"] for s in self.inputs}
        if arrays.keys() != expected:
            raise ValueError(f"input names differ: expected {expected}, received {set(arrays)}")
        for spec in self.inputs:
            value = np.asarray(arrays[spec["name"]])
            if value.shape != spec["shape"]:
                raise ValueError(f"{spec['name']}: expected {spec['shape']}, got {value.shape}")
            value = np.ascontiguousarray(value, dtype=spec["dtype"])
            # Keep payload alive through synchronous memcpy.
            payload = value.tobytes()
            src = acl.util.bytes_to_ptr(payload)
            check(acl.rt.memcpy(spec["ptr"], spec["size"], src, len(payload), 1), "memcpy host to device")
        start = time.perf_counter()
        check(acl.mdl.execute(self.model_id, self.input_dataset, self.output_dataset), "acl.mdl.execute")
        execute_ms = (time.perf_counter() - start) * 1000
        result = {}
        for spec, host in zip(self.outputs, self.output_hosts):
            check(acl.rt.memcpy(host, spec["size"], spec["ptr"], spec["size"], 2), "memcpy device to host")
            payload = acl.util.ptr_to_bytes(host, spec["size"])
            result[spec["name"].rsplit(":", 1)[-1]] = np.frombuffer(payload, dtype=spec["dtype"]).reshape(spec["shape"]).copy()
        return result, execute_ms

    def close(self):
        # Best effort cleanup also works if initialization failed halfway.
        acl = self.acl
        if self.context is not None:
            acl.rt.set_context(self.context)
        for buffer in reversed(self.buffers):
            acl.destroy_data_buffer(buffer)
        self.buffers.clear()
        for dataset in reversed(self.datasets):
            acl.mdl.destroy_dataset(dataset)
        self.datasets.clear()
        for ptr in reversed(self.device_ptrs):
            acl.rt.free(ptr)
        self.device_ptrs.clear()
        for ptr in reversed(self.host_ptrs):
            acl.rt.free_host(ptr)
        self.host_ptrs.clear()
        if self.model_id is not None:
            acl.mdl.unload(self.model_id)
            self.model_id = None
        if self.desc is not None:
            acl.mdl.destroy_desc(self.desc)
            self.desc = None
        if self.context is not None:
            acl.rt.destroy_context(self.context)
            self.context = None
        if self.initialized:
            AclModel._runtime_users -= 1
            self.initialized = False
            if not AclModel._runtime_users:
                acl.rt.reset_device(self.device)
                acl.finalize()
                AclModel._runtime_device = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
