"""Which IP addresses count as public, shared by push delivery and media output."""

from __future__ import annotations

import ipaddress

# IPv6 forms that embed an IPv4 address in their last 32 bits; several
# report is_global even when the embedded address is private.
_EMBEDS_IPV4 = (
    ipaddress.ip_network("64:ff9b::/96"),  # NAT64
    ipaddress.ip_network("::/96"),  # deprecated IPv4-compatible
    ipaddress.ip_network("::ffff:0:0:0/96"),  # IPv4-translated (SIIT)
)
_SITE_LOCAL = ipaddress.ip_network("fec0::/10")  # deprecated; is_global says True


def is_public_ip(text: str) -> bool:
    """Whether the IP literal ``text`` is a public unicast address.

    Raises ValueError if ``text`` is not an IP address.
    """
    ip = ipaddress.ip_address(text.split("%", 1)[0])  # drop an IPv6 zone id
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in _SITE_LOCAL:
            return False
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif any(ip in net for net in _EMBEDS_IPV4):
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)  # :: and ::1 map to 0.0.0.x
    # is_global is False for loopback, RFC 1918, link-local (cloud metadata),
    # CGNAT, unique-local, unspecified and reserved; multicast can be global.
    return ip.is_global and not ip.is_multicast
