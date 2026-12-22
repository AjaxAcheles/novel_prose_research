"""Find ZeroTier addresses without privileged tools."""
import ipaddress
import re
import subprocess

LOOPBACK = "127.0.0.1"


def zerotier_addresses(address_output, link_output=None):
    up = None
    if link_output is not None:
        up = {
            name.split("@", 1)[0]
            for name, flags in re.findall(r"^\d+: ([^:]+): <([^>]*)>", link_output, re.M)
            if "UP" in flags.split(",")
        }
    found = []
    for name, cidr in re.findall(r"^\d+: (zt\S+)\s+inet (\S+)", address_output, re.M):
        name = name.split("@", 1)[0]
        if up is not None and name not in up:
            continue
        try:
            ip = ipaddress.IPv4Interface(cidr).ip
        except ValueError:
            continue
        if not (ip.is_unspecified or ip.is_loopback or ip.is_multicast or ip.is_link_local):
            found.append((name, str(ip)))
    return sorted(set(found))


def select_hosts(addresses, override=None):
    if override and override not in {address for _, address in addresses}:
        raise ValueError("The requested ZeroTier address is not assigned to an active zt interface.")
    return [LOOPBACK] + ([override or addresses[0][1]] if addresses else [])


def discover():
    try:
        addresses = subprocess.check_output(["ip", "-o", "-4", "addr", "show", "up"], text=True, timeout=2, stderr=subprocess.DEVNULL)
        links = subprocess.check_output(["ip", "link", "show"], text=True, timeout=2, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return []
    return zerotier_addresses(addresses, links)
