"""Entry point mounted inside a fresh networkless namespace. No host imports."""

import ctypes
import json
import resource
import sys


def main():
    resource.setrlimit(resource.RLIMIT_AS, (128 << 20,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16384, 16384))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    data = json.loads(sys.stdin.buffer.read(32769))
    # Deny subprocess creation, new network endpoints and execution after startup.
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7FFF0000))
    if not ctx.value:
        raise RuntimeError("Policy isolation unavailable")
    for name in b"clone clone3 fork vfork execve execveat socket socketpair ptrace".split():
        number = lib.seccomp_syscall_resolve_name(name)
        if number < 0 or lib.seccomp_rule_add(ctx, 0x50001, number, 0):
            raise RuntimeError("Cannot install policy restriction")
    if lib.seccomp_load(ctx):
        raise RuntimeError("Cannot isolate policy")
    namespace = {}
    exec(compile(data["source"], "<policy>", "exec"), namespace)  # noqa: S102 - inside the networkless policy process only
    print(json.dumps(namespace["decide"](data["view"]), allow_nan=False))


if __name__ == "__main__":
    main()
