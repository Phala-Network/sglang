from typing import List


def expand_base_rid(rid: str, num: int) -> List[str]:
    from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX

    if not rid:
        raise ValueError("The rid should be a non-empty string.")
    # Sub-rids keep the base prefix, so a health-check one would mark them internal.
    if rid.startswith(HEALTH_CHECK_RID_PREFIX):
        raise ValueError(
            f"The rid must not start with the reserved prefix "
            f"{HEALTH_CHECK_RID_PREFIX!r}."
        )
    # Zero-padded since aborts once matched by prefix (<rid>_1 hit <rid>_10);
    # kept so the sub-rid format does not change.
    width = len(str(num - 1)) if num > 1 else 1
    return [f"{rid}_{i:0{width}d}" for i in range(num)]
