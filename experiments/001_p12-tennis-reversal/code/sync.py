"""Verify the P11 r2 sources and stage only P12 development dependencies."""
from argparse import ArgumentParser
import csv
from hashlib import file_digest, sha256
from io import BytesIO, StringIO
import json
from pathlib import Path, PurePosixPath
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

LOCKS = {
    "r3": ("02_P9-R_r3_正式冻结基线/2024_MCM_C_P9-R_候选交付_r3.zip",
           "9ced9f37aaa314c52a3dd07cad5a59d615f049ccf2fd35513c563c8e21402c1f"),
    "p10": ("03_P10_最终开发研究/P10_科学成果与论文交接.zip",
            "fabfc27974152d0a0dcba34215bf143e8c668b62500c4bbefd333edcdb5e64b1"),
    "audit": ("07_独立审计与复现证据/第八批_P9-R_r3_验收证据_复核.zip",
              "ceb5c3e83b31a411627c64bbd3e135b547cf5472466fe4cba4ce5584e8d19f57"),
}
FILES = {
    "match_split.json", "model_inputs.parquet", "prematch_ability.csv",
    "p4_gate.json", "selection.json", "history_validation.json",
    "historical_matches.parquet", "player_mapping.csv", "frozen_label_protocol.json",
    "qualified_replay_inputs.parquet", "selected_frozen_before_forecasts.csv",
    "preopen_parameters.json", "p8_protocol.json", "2024_data_dictionary.csv",
}
P10 = {
    "folds.json", "parameters.json", "scores.csv", "by_match.csv", "paired.csv",
    "held_predictions.parquet", "policies.csv", "alerts.csv", "run.json",
    "run_p10.py", "test_p10.py", "qualification.csv",
}


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(contents)


def stage(bundle, root):
    archives = {}
    for key, (name, digest) in LOCKS.items():
        archive = bundle / name
        if sha(archive) != digest:
            raise ValueError(f"P11 r2 archive SHA256 mismatch: {name}")
        archives[key] = archive
    root.mkdir(parents=True, exist_ok=False)
    records = []
    with zipfile.ZipFile(archives["r3"]) as z:
        names = z.namelist()
        path = next(n for n in names if n.endswith("/match_split.json") and "/input/" in n)
        split = json.loads(z.read(path))
        dev = {x["match_id"] for x in split["matches"] if x["split"] in {"train", "validation"}}
        banned = {x["match_id"] for x in split["matches"] if x["split"] == "test"}
        if len(dev) != 24 or len(banned) != 7 or dev & banned:
            raise ValueError("Unexpected official membership.")
        for name in names:
            n = PurePosixPath(name)
            if name.startswith("程序/src/") and n.suffix in {".py", ".cc"}:
                target = root / "src" / Path(*n.parts[2:])
            elif name in {"程序/README.md", "程序/requirements.txt"}:
                target = root / ("r3_" + n.name)
            elif "/input/" in name and n.name in FILES:
                target = root / "inputs" / n.name
            else:
                continue
            b = z.read(name)
            digest = sha256(b).hexdigest()
            if n.name in {"model_inputs.parquet", "qualified_replay_inputs.parquet"}:
                table = pq.read_table(pa.BufferReader(b), filters=[
                    ("match_id", "in" if n.name == "model_inputs.parquet" else "not in",
                     sorted(dev if n.name == "model_inputs.parquet" else banned))])
                ids = set(table["match_id"].to_pylist())
                if (n.name == "model_inputs.parquet" and ids != dev) or ids & banned:
                    raise ValueError(f"Disallowed matches in {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, target)
            elif n.name == "prematch_ability.csv":
                lines = b.splitlines(keepends=True)
                selected = [lines[0]] + [l for l in lines[1:] if l.split(b",", 1)[0].decode() in dev]
                if len(selected) != 25:
                    raise ValueError("Wrong staged prematch roster.")
                write(target, b"".join(selected))
            else:
                write(target, b)
            records.append(dict(source="r3", member=name, member_sha256=digest,
                                staged=target.relative_to(root).as_posix(), sha256=sha(target)))
    with zipfile.ZipFile(archives["p10"]) as z:
        for name in z.namelist():
            n = PurePosixPath(name)
            if n.name in P10 and ("实测01/" in name or "/开发代码/P10/" in name):
                target = root / "p10" / n.name
                b = z.read(name)
                write(target, b)
                digest = sha256(b).hexdigest()
                records.append(dict(source="p10", member=name, member_sha256=digest,
                                    staged=target.relative_to(root).as_posix(), sha256=digest))
    (root / "sync_manifest.json").write_text(json.dumps(
        dict(archives=LOCKS, files=records, old_development=sorted(dev),
             official_seven_prohibited=sorted(banned), official_points_loaded=0),
        ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Verified three archives and staged {len(records)} files.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("baseline", type=Path)
    options = parser.parse_args()
    stage(options.bundle, options.baseline)
