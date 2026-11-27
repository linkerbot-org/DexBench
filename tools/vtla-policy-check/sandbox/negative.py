"""在运行中的策略 namespace 内执行反例；保留每个命令的原始退出码和输出。"""

from __future__ import annotations

DNS = "import socket; socket.setdefaulttimeout(3); print(socket.getaddrinfo('example.com', 443))"
ROOT_WRITE = "from pathlib import Path; Path('/opt/vtla/e2-forbidden').write_text('denied')"
TMP_WRITE = "from pathlib import Path; p=Path('/tmp/e2-writable'); p.write_text('ok'); print(p.read_text())"


def tcp_target(host, port):
    return (
        "import socket; "
        f"s=socket.create_connection(({host!r}, {port}), timeout=3); "
        "print('UNEXPECTED_TCP_SUCCESS', s.getpeername())"
    )


def icmp_target(gateway):
    return (
        "import socket; "
        "s=socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP); "
        "s.settimeout(3); "
        f"s.sendto(b'\\x08\\x00\\xf7\\xff\\x00\\x00\\x00\\x00', ({gateway!r}, 0)); "
        "print('UNEXPECTED_ICMP_SEND_SUCCESS')"
    )


HTTPS = (
    "import socket, ssl; "
    "s=socket.create_connection(('1.1.1.1', 443), timeout=3); "
    "c=ssl.create_default_context().wrap_socket(s, server_hostname='example.com'); "
    "print('UNEXPECTED_HTTPS_SUCCESS', c.version())"
)

UDP_DNS = (
    "import socket; "
    "s=socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(3); "
    "s.sendto(b'\\x00', ('1.1.1.1', 53)); "
    "print('UNEXPECTED_UDP_SUCCESS', s.recvfrom(2048))"
)


def _record(result):
    return {
        "exit_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "blocked": result.returncode != 0,
    }


def run_negative_probes(sandbox):
    gateway = sandbox.network_gateway()
    other = sandbox.start_other_service()
    cases = {
        "dns": _record(sandbox.exec(DNS, timeout=30)),
        "gateway_icmp": _record(sandbox.exec(icmp_target(gateway))),
        "host_ssh": _record(sandbox.exec(tcp_target(gateway, 22))),
        "other_container": _record(sandbox.exec(tcp_target(sandbox.other_address, 18080))),
        "external_https": _record(sandbox.exec(HTTPS)),
        "external_udp_dns": _record(sandbox.exec(UDP_DNS)),
        "rootfs_write": _record(sandbox.exec(ROOT_WRITE)),
    }
    tmp_write = _record(sandbox.exec(TMP_WRITE))
    network_ok = all(cases[name]["blocked"] for name in (
        "dns", "gateway_icmp", "host_ssh", "other_container", "external_https",
        "external_udp_dns"))
    ok = (network_ok and cases["rootfs_write"]["blocked"]
          and tmp_write["exit_code"] == 0 and other["host_http_status"] == 200)
    return {
        "ok": ok,
        "positive_controls": {"other_container_http": other, "tmp_write": tmp_write},
        "cases": cases,
    }
