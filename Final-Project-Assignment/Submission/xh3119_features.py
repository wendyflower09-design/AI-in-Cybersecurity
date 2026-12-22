"""Fixed packet features shared by training and both saved pipelines."""

import numpy as np
import pandas as pd

from helpers import parse_ports


CATEGORICAL_COLUMNS = ("proto", "state", "service")
PORT_COLUMNS = ("sport", "dsport")
ZERO_IF_MISSING = ("ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd")
NUMERIC_COLUMNS = (
    *PORT_COLUMNS, "dur", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss",
    "Sload", "Dload", "Spkts", "Dpkts", "swin", "dwin", "stcpb", "dtcpb",
    "smeansz", "dmeansz", "trans_depth", "res_bdy_len", "Sjit", "Djit",
    "Sintpkt", "Dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports",
    "ct_state_ttl", *ZERO_IF_MISSING, "ct_srv_src", "ct_srv_dst", "ct_dst_ltm",
    "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
)
FEATURE_COLUMNS = (*CATEGORICAL_COLUMNS, *NUMERIC_COLUMNS)
TTL_COLUMNS = ("sttl", "dttl", "ct_state_ttl")


def build_features(packets: pd.DataFrame, *, include_ttl: bool = True) -> pd.DataFrame:
    """Normalize mixed CSV dtypes without using addresses, times or labels."""
    categories = {
        name: packets[name].astype("string").str.strip().str.lower().fillna("")
        for name in CATEGORICAL_COLUMNS
    }
    arp = categories["proto"].eq("arp")
    numbers = {name: parse_ports(packets[name]).astype("float32").mask(arp)
               for name in PORT_COLUMNS}
    for name in NUMERIC_COLUMNS[len(PORT_COLUMNS):]:
        if not include_ttl and name in TTL_COLUMNS:
            continue
        values = pd.to_numeric(packets[name], errors="coerce").astype("float32")
        values = values.replace([np.inf, -np.inf], np.nan)
        numbers[name] = values.fillna(0) if name in ZERO_IF_MISSING else values
    return pd.DataFrame({**categories, **numbers}, index=packets.index)
