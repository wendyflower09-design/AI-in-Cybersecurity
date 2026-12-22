"""Rebuild the Final Project data from the local copies in data/raw."""

import csv
import re
import subprocess
import sys
from collections import defaultdict
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import yaml


PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
RAW = DATA / "raw"
SOURCE = PROJECT.parent / "midterm-assignment" / "AI_CYBER_PUBLIC_FOLDER"
SAMPLE = PROJECT / "UNSW_NB15_final_project_30k.csv"
REQUIREMENTS = PROJECT / "StudentTemplates" / "requirements.txt"
CSV_OPTIONS = dict(dtype=str, keep_default_na=False, encoding="utf-8-sig", low_memory=False)
SEED = 42
CATEGORIES = (
    "Normal", "Generic", "Exploits", "Fuzzers", "Reconnaissance",
    "Analysis", "Backdoor", "Shellcode", "Worms",
)
DEDUP_EXCLUSIONS = {"srcip", "dstip", "Stime", "Ltime", "timestamp", "source_file"}
LABEL_COLUMNS = {"attack_cat", "Label", "verdict"}
PORT_COLUMNS = ["sport", "dsport"]
HEX_PORT = re.compile(r"0[xX][0-9a-fA-F]+")
DECIMAL_PORT = re.compile(r"[+-]?[0-9]+")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def environment_report():
    require(sys.version_info[:2] == (3, 12), "Run this script with Python 3.12.")
    requirements = REQUIREMENTS.read_text(encoding="utf-8")
    for line in requirements.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            package, expected = line.split("==")
            require(version(package) == expected, f"{package} must be {expected}.")
    packages = subprocess.check_output(
        [sys.executable, "-m", "pip", "list", "--disable-pip-version-check"], text=True
    )
    return (
        f"Python {sys.version.split()[0]}\n\n"
        f"```text\n{packages.rstrip()}\n```\n\n"
        f"`StudentTemplates/requirements.txt` 完整内容\n\n"
        f"```text\n{requirements}```\n"
    )


def raw_manifest():
    copies = {path.relative_to(RAW): path.stat().st_size
              for path in RAW.rglob("*") if path.is_file()}
    if SOURCE.is_dir():
        originals = {path.relative_to(SOURCE): path.stat().st_size
                     for path in SOURCE.rglob("*") if path.is_file()}
        require(copies == originals, "Raw copy file names or byte sizes differ from source.")
        status = "文件名与字节数均和源目录一致。"
    else:
        status = "源目录不可用，本次统计使用本地副本的字节数。"
    rows = ["| 文件 | 字节数 |", "| --- | ---: |"]
    rows.extend(f"| {name.as_posix()} | {size:,} |" for name, size in sorted(copies.items()))
    return status + "\n\n" + "\n".join(rows)


def read_sample_and_schema():
    sample = pd.read_csv(SAMPLE, **CSV_OPTIONS)
    require(list(sample.columns[:2]) == ["packet_id", "timestamp"]
            and sample.columns[-1] == "verdict", "Unexpected 30k header.")
    columns = list(sample.columns[2:-1])
    require(len(columns) == 49 and columns[0] == "srcip" and columns[-1] == "Label",
            "Expected 49 original columns from srcip through Label.")

    features = pd.read_csv(RAW / "NUSW-NB15_features.csv", **(CSV_OPTIONS | {"encoding": "cp1252"}))
    names = features["Name"].tolist()
    require(len(names) == len(columns), "Features file and 30k have different column counts.")
    require(features["No."].tolist() == [str(i) for i in range(1, 50)],
            "Unexpected numbering in features file.")
    differences = []
    for position, (original, canonical) in enumerate(zip(names, columns), start=1):
        require(original.replace(" ", "") == canonical,
                f"Column {position} differs: features {original!r}, 30k {canonical!r}.")
        if original != canonical:
            differences.append(f"第 {position} 列，features 为 `{original}`，30k 为 `{canonical}`")
    schema = "列名取自 30k CSV 的第 3 列到倒数第 2 列，已与 features 文件逐一核对 49 个位置。"
    if differences:
        schema += "拼写差异为" + "、".join(differences) + "。"
    return sample, columns, schema


def load_policy_ports():
    document = yaml.safe_load((PROJECT / "policy.yaml").read_text(encoding="utf-8"))
    ports_by_transport = defaultdict(set)
    for policy in document["policies"]:
        ports = ports_by_transport[policy["transport"].casefold()]
        for spec in policy["ports"]:
            if isinstance(spec, int):
                first = last = spec
            else:
                first, last = map(int, spec.split("-"))
            require(0 <= first <= last <= 65535, f"Invalid policy port specification: {spec!r}")
            ports.update(range(first, last + 1))
    return ports_by_transport


def parse_port(raw_value):
    value = raw_value.strip()
    try:
        if HEX_PORT.fullmatch(value):
            port = int(value, 16)
        elif DECIMAL_PORT.fullmatch(value):
            port = int(value, 10)
        else:
            return -1
    except ValueError:
        return -1
    return port if 0 <= port <= 65535 else -1


def parse_ports(frame):
    mapping = {value: parse_port(value) for column in PORT_COLUMNS
               for value in frame[column].unique()}
    return frame["sport"].map(mapping), frame["dsport"].map(mapping)


def calculate_verdict(frame, policy_ports, parsed_ports):
    require(frame["Label"].isin(["0", "1"]).all(), "Encountered a Label other than 0 or 1.")
    sport, dsport = parsed_ports
    protocol = frame["proto"].str.casefold()
    denied = pd.Series(False, index=frame.index)
    for transport, ports in policy_ports.items():
        denied |= protocol.eq(transport) & (sport.isin(ports) | dsport.isin(ports))
    return frame["Label"].map({"0": "PERMIT", "1": "DROP"}).mask(denied, "DENY")


def verify_sample(sample, policy_ports):
    computed = calculate_verdict(sample, policy_ports, parse_ports(sample))
    matching = computed.eq(sample["verdict"])
    if not matching.all():
        fields = ["packet_id", "proto", "sport", "dsport", "Label", "verdict"]
        examples = sample.loc[~matching, fields].head(10).assign(calculated=computed)
        print(examples.to_string(index=False), flush=True)
    require(matching.all(), f"30k verdict validation failed: {matching.sum()} / {len(sample)}.")
    return int(matching.sum()), len(sample)


def read_raw(columns):
    frames = []
    counts = {}
    for source in range(1, 5):
        path = RAW / f"UNSW-NB15_{source}.csv"
        frame = pd.read_csv(path, header=None, **CSV_OPTIONS)
        require(frame.shape[1] == len(columns), f"{path.name} does not have 49 columns.")
        frame.columns = columns
        frame["source_file"] = str(source)
        frames.append(frame)
        counts[source] = len(frame)
        print(f"Read {path.name}: {len(frame):,} rows", flush=True)
    return pd.concat(frames, ignore_index=True), counts


def counts_table(series_by_stage, *, raw_strings=False):
    counts = pd.DataFrame({
        stage: series.value_counts() for stage, series in series_by_stage.items()
    }).fillna(0).astype("int64").sort_index()
    rows = ["| 值 | " + " | ".join(counts.columns) + " |",
            "| --- |" + " ---: |" * len(counts.columns)]
    for value, *numbers in counts.itertuples(name=None):
        cell = repr(value) if raw_strings else str(value)
        rows.append(f"| `{cell}` | " + " | ".join(f"{n:,}" for n in numbers) + " |")
    return "\n".join(rows)


def clean_raw(frame, policy_ports):
    raw_categories = frame["attack_cat"].copy()
    frame["attack_cat"] = frame["attack_cat"].str.strip().replace({
        "": "Normal", "Backdoors": "Backdoor"
    })
    normalized = frame["attack_cat"].copy()
    dos = frame["attack_cat"].eq("DoS")
    require(frame["Label"].isin(["0", "1"]).all(), "Raw Label values must be 0 or 1.")
    mismatch = frame["Label"].eq("0").ne(frame["attack_cat"].eq("Normal"))
    frame = frame.loc[~dos].copy()
    unexpected = set(frame["attack_cat"].unique()) - set(CATEGORIES)
    require(not unexpected, f"Unexpected attack categories: {sorted(unexpected)}")
    clean_categories = counts_table({
        "原始值": raw_categories,
        "标准化后，删除 DoS 前": normalized,
        "删除 DoS 后": frame["attack_cat"],
    }, raw_strings=True)

    start = pd.to_numeric(frame["Stime"], errors="coerce")
    utc = pd.to_datetime(start, unit="s", utc=True, errors="coerce")
    frame["timestamp"] = (utc.dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:23] + "Z").fillna("")
    frame["verdict"] = calculate_verdict(frame, policy_ports, parse_ports(frame))
    notes = (
        f"删除 DoS {dos.sum():,} 行。Label 与类别不一致共 {mismatch.sum():,} 行，"
        f"其中删除 DoS 后仍有 {mismatch[~dos].sum():,} 行。"
        f"这些不一致行没有作为筛选条件。无法解析 Stime 的有 {utc.isna().sum():,} 行。"
    )
    return frame, clean_categories, notes


def port_masks(frame):
    sport_text = frame["sport"].str.strip()
    dsport_text = frame["dsport"].str.strip()
    sport, dsport = parse_ports(frame)
    return {
        "-": sport_text.eq("-") | dsport_text.eq("-"),
        "十六进制": sport_text.str.match(r"0[xX]") | dsport_text.str.match(r"0[xX]"),
        "无效": sport.eq(-1) | dsport.eq(-1),
    }


def port_statistics(stages):
    by_stage = {stage: port_masks(frame) for stage, frame in stages.items()}
    rows = ["| 端口类型 | " + " | ".join(stages) + " |",
            "| --- |" + " ---: |" * len(stages)]
    for kind in next(iter(by_stage.values())):
        numbers = " | ".join(f"{masks[kind].sum():,}" for masks in by_stage.values())
        rows.append(f"| {kind} | {numbers} |")
    return "\n".join(rows)


def raw_positions(sampled, row_counts):
    """Translate preserved concatenation indices into source-file row offsets."""
    offsets = {}
    offset = 0
    for source, count in row_counts.items():
        offsets[source] = offset
        offset += count
    for index, row in sampled.iterrows():
        source = int(row["source_file"])
        yield source, index - offsets[source], row["packet_id"], (row["sport"], row["dsport"])


def verify_roundtrip(path, expected, output_columns):
    with path.open("rb") as handle:
        require(handle.read(3) != b"\xef\xbb\xbf", f"{path.name} has a BOM.")
    actual_columns = list(pd.read_csv(path, nrows=0, **CSV_OPTIONS).columns)
    require(actual_columns == output_columns, f"{path.name} has the wrong column order.")
    offset = 0
    with pd.read_csv(path, chunksize=100_000, **CSV_OPTIONS) as reader:
        for chunk in reader:
            end = offset + len(chunk)
            expected_chunk = expected.iloc[offset:end].reset_index(drop=True).copy()
            expected_chunk["packet_id"] = expected_chunk["packet_id"].astype(str)
            require(expected_chunk.equals(chunk.reset_index(drop=True)),
                    f"{path.name} differs on round trip in rows {offset} to {end - 1}.")
            offset = end
    require(offset == len(expected), f"{path.name} has the wrong row count.")


def verify_original_ports(outputs, row_counts, columns):
    checks = defaultdict(lambda: defaultdict(list))
    samples = []
    coverage = []
    for name, frame in outputs.items():
        masks = port_masks(frame)
        for kind in ("十六进制", "-"):
            candidates = frame.loc[masks[kind], ["packet_id", "source_file", *PORT_COLUMNS]]
            if name == "unsw_clean_full.csv":
                require(len(candidates) >= 3, f"{name} has fewer than three {kind} rows.")
            sampled = candidates.sample(n=min(3, len(candidates)), random_state=SEED)
            coverage.append(
                f"- `{name}` 的 {kind} 端口行核对 {len(sampled):,} / {len(candidates):,}。"
            )
            for source, offset, packet_id, ports in raw_positions(sampled, row_counts):
                checks[source][offset].append(ports)
                samples.append(f"| {name} | {kind} | {packet_id} | "
                               f"UNSW-NB15_{source}.csv | {offset + 1:,} | "
                               f"`{ports[0]!r}` | `{ports[1]!r}` |")
    sport_index, dsport_index = (columns.index(column) for column in PORT_COLUMNS)
    for source, expected_rows in checks.items():
        with (RAW / f"UNSW-NB15_{source}.csv").open(encoding="utf-8-sig", newline="") as handle:
            for offset, row in enumerate(csv.reader(handle)):
                if offset in expected_rows:
                    original = (row[sport_index], row[dsport_index])
                    require(all(original == ports for ports in expected_rows.pop(offset)),
                            f"Port mismatch in source {source}, row {offset + 1}.")
                if not expected_rows:
                    break
        require(not expected_rows, f"Missing sampled rows in source {source}.")
    return "\n".join(coverage) + "\n\n" + "\n".join([
        "| 输出文件 | 抽样类型 | packet_id | 原始文件 | 原始行号（从 1 开始） | sport | dsport |",
        "| --- | --- | ---: | --- | ---: | --- | --- |",
        *samples,
    ])


def main():
    environment = environment_report()
    manifest = raw_manifest()
    sample, columns, schema = read_sample_and_schema()
    policies = load_policy_ports()
    matched, total = verify_sample(sample, policies)
    print(f"30k verdict validation: {matched:,} / {total:,}", flush=True)

    raw, row_counts = read_raw(columns)
    cleaned, clean_categories, clean_notes = clean_raw(raw, policies)
    output_columns = ["packet_id", "timestamp", *columns, "verdict", "source_file"]
    dedup_columns = [
        column for column in output_columns[1:] if column not in DEDUP_EXCLUSIONS
    ]
    feature_columns = [column for column in dedup_columns if column not in LABEL_COLUMNS]
    full = cleaned.drop_duplicates(subset=dedup_columns, keep="first")
    # After deduplication each row represents a distinct feature / ground-truth combination.
    conflicts = full.loc[full.duplicated(subset=feature_columns), feature_columns]
    conflict_groups = len(conflicts.drop_duplicates())
    before_after = {
        "去重前": cleaned,
        "去重后": full,
    }
    dedup_counts = [
        "| 阶段 | 总行数 | 正常（Label=0） | 攻击（Label=1） |",
        "| --- | ---: | ---: | ---: |",
    ]
    for stage, frame in before_after.items():
        dedup_counts.append(
            f"| {stage} | {len(frame):,} | {frame['Label'].eq('0').sum():,} | "
            f"{frame['Label'].eq('1').sum():,} |"
        )
    dedup_categories = counts_table({
        stage: frame["attack_cat"] for stage, frame in before_after.items()
    })
    print(f"Deduplicated {len(cleaned):,} rows to {len(full):,}", flush=True)

    attack = full.loc[full["Label"].eq("1")]
    normal = full.loc[full["Label"].eq("0")].sample(
        n=len(attack), replace=False, random_state=SEED
    )
    balanced = pd.concat([attack, normal]).sample(frac=1, random_state=SEED)
    output_frames = {
        "unsw_clean_full.csv": full,
        "unsw_balanced_50_50.csv": balanced,
    }
    ports = port_statistics({"原始数据": raw, "去重前": cleaned, **output_frames})
    distributions = []
    for name, frame in output_frames.items():
        sections = [f"### {name}", f"总行数 {len(frame):,}。"]
        for column in ("attack_cat", "Label", "verdict", "source_file"):
            sections.extend([f"#### {column}", counts_table({"行数": frame[column]})])
        distributions.append("\n\n".join(sections))

    processed = DATA / "processed"
    processed.mkdir(exist_ok=True)
    # Stage files directly in processed so Windows gives them its inherited ACL.
    with ExitStack() as cleanup:
        staged = {}
        outputs = {}
        for name, frame in output_frames.items():
            output = frame.assign(packet_id=range(len(frame)))[output_columns]
            with NamedTemporaryFile(dir=processed, prefix=f".{name}.", suffix=".tmp",
                                    delete=False) as handle:
                path = Path(handle.name)
            cleanup.callback(path.unlink, missing_ok=True)
            output.to_csv(path, index=False, encoding="utf-8")
            staged[name] = path
            outputs[name] = output

        for name, output in outputs.items():
            require(output["attack_cat"].isin(CATEGORIES).all(), f"{name} has an invalid category.")
            require(output["verdict"].isin(["DENY", "PERMIT", "DROP"]).all(),
                    f"{name} has an invalid verdict.")
            verify_roundtrip(staged[name], output, output_columns)
            print(f"Verified {name}: {len(output):,} rows", flush=True)
        require(balanced["Label"].eq("0").sum() == balanced["Label"].eq("1").sum() == len(attack),
                "Balanced output must contain every attack with an equal number of normals.")
        require(not balanced.duplicated(subset=dedup_columns).any(),
                "Balanced output has duplicate rows.")
        port_samples = verify_original_ports(outputs, row_counts, columns)
        for name, path in staged.items():
            path.replace(processed / name)

    file_rows = "\n".join(f"| UNSW-NB15_{source}.csv | {count:,} |"
                          for source, count in row_counts.items())
    report = [
        "# Final Project 第 1 部分数据准备报告",
        "## 1. 环境与依赖", environment,
        "## 2. 原始数据副本", manifest,
        "## 3. 读取与清洗", schema,
        "| 文件 | 原始行数 |\n| --- | ---: |\n" + file_rows
        + f"\n| 合计 | {sum(row_counts.values()):,} |",
        clean_categories, clean_notes,
        "## 4. 30k 策略验证",
        f"用处理原始数据的同一函数逐行重算，verdict 一致 {matched:,} / {total:,}（100%）。",
        "## 5. 去重与标签冲突", "\n".join(dedup_counts), dedup_categories,
        f"删除 {len(cleaned) - len(full):,} 个重复行，保留首次出现的记录。"
        f"共 {conflict_groups:,} 组去重特征完全相同且 Label 或 attack_cat 不同的记录。"
        "冲突统计使用相同的特征列并排除两个标签及由策略和 Label 派生的 verdict。"
        "冲突组中的不同标签组合都保留。",
        "## 6. 输出分布", *distributions,
        "## 7. 端口统计",
        "任一端口满足条件的行计一次，各类型可重叠。无效包含 `-`、空值、格式错误和越界值。"
        "十六进制按去掉首尾空格后的 `0x` 或 `0X` 前缀统计，包含越界值。",
        ports,
        "## 8. 自检",
        "- 两个 CSV 的列名、顺序和从 0 开始的连续 packet_id 均通过检查。"
        "已从磁盘逐块读回并逐字段比较，确认编码为 UTF-8 且无 BOM。\n"
        "- 两个 CSV 均只含允许的类别和 verdict，DoS 行数为 0。\n"
        "- 平衡 CSV 保留全部攻击行，Label 0 和 1 严格等量，按指定列查重为 0。\n"
        "- 完整 CSV 用 random_state=42 各抽查 3 行十六进制端口和 3 行 `-` 端口。"
        "平衡 CSV 每类最多额外抽查 3 行，候选不足 3 行时逐行核对。"
        "所核对行的两个端口字段均与原始记录一致。",
        port_samples,
        "## 9. 环境问题与处理决定",
        "- Windows 的 `py -3.12` 启动器未识别已安装的 Python 3.12.10。"
        "创建虚拟环境时直接使用该解释器运行 `-m venv .venv`。\n"
        "- 沙箱首次升级 pip 时拦截网络连接（WinError 10013）。"
        "通过审批重试后升级并安装成功，所有固定版本均照原样安装。\n"
        "- features 文件的说明中含 Windows-1252 字节，使用该编码核对列名。"
        "四个原始包 CSV 和 30k 样例仍按 UTF-8-sig 读取。\n"
        "- 首次自检发现平衡集带 `-` 的候选数不足 3 行。"
        "完整集满足每类抽查 3 行的要求，平衡集核对所有可用的 `-` 行，抽样规则保持不变。\n"
        "- 平衡与正常、攻击汇总以原始 Label 为准。"
        "原始端口值只用于解析与验证，解析结果不写回原始列。",
    ]
    (DATA / "PREP_REPORT.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print("Preparation complete; see data/PREP_REPORT.md", flush=True)


if __name__ == "__main__":
    main()
