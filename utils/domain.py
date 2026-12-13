"""
Tiny dependency-free domain splitter (replaces `tldextract`, which tries to
download the public-suffix list over the network).

Handles the common multi-part suffixes (co.uk, co.in, com.au ...). It is used
for BOTH training and inference, so features always stay consistent.
"""

from collections import namedtuple

ExtractResult = namedtuple("ExtractResult", "subdomain domain suffix")

_SECOND_LEVEL = {"co", "com", "net", "org", "gov", "edu", "ac", "nic", "res", "mil", "ltd", "plc"}
_COUNTRY_TLDS = {"uk", "in", "au", "nz", "za", "jp", "kr", "br", "mx", "sg", "my", "pk",
                 "bd", "lk", "ng", "ke", "tr", "tw", "hk", "id", "ph", "ar", "cn"}


def extract(url_or_host: str) -> ExtractResult:
    host = (url_or_host or "").strip()
    if "://" in host:
        host = host.split("://", 1)[1]
    host = host.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    host = host.rsplit("@", 1)[-1]          # drop user:pass@
    if host.startswith("["):                # IPv6 literal
        return ExtractResult("", host, "")
    host = host.split(":", 1)[0].strip(".").lower()

    if not host:
        return ExtractResult("", "", "")
    parts = host.split(".")
    if all(p.isdigit() for p in parts) and len(parts) == 4:   # IPv4
        return ExtractResult("", host, "")
    if len(parts) == 1:
        return ExtractResult("", parts[0], "")

    suffix_len = 1
    if len(parts) >= 3 and parts[-1] in _COUNTRY_TLDS and parts[-2] in _SECOND_LEVEL:
        suffix_len = 2
    suffix = ".".join(parts[-suffix_len:])
    domain = parts[-suffix_len - 1]
    subdomain = ".".join(parts[:-suffix_len - 1])
    return ExtractResult(subdomain, domain, suffix)
