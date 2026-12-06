"""Live buffer-function recovery and independent exact conformance checks."""

import argparse
import ctypes as ct
import itertools
import json
import random
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from native import compile_library
from run import SOURCE_REV

from pysr.recursive.byte_stream import ByteRecurrence, fit_byte_callable

TASKS = {
    8: "crc_crc8 crc8_generic crc8_dvb_s2_update crc8_dvb_update crc8_maxim crc8_sae crc_sum_of_bytes crc_sum8_with_carry",
    16: "crc_xmodem crc_crc16_ibm crc16_ccitt crc16_ccitt_r crc16_ccitt_GDL90 calc_crc_modbus crc_sum_of_bytes_16 crc_fletcher16",
    32: "crc_crc32 crc32_small crc_crc24",
}


def verify(model, oracle, inputs):
    total = failures = 0
    first = None
    for data in inputs:
        total += 1
        expected = oracle(data)
        predicted = model.predict(data)
        if predicted != expected:
            failures += 1
            if first is None:
                first = {
                    "input": data.hex(),
                    "expected": expected,
                    "predicted": predicted,
                }
    return {"calls": total, "failures": failures, "first_failure": first}


def run(source, out):
    bind = compile_library(source, out, "AP_Math/crc.cpp", "byte_probe.cpp")
    manifest = {
        "source": SOURCE_REV,
        "source_file": "libraries/AP_Math/crc.cpp",
        "wrapper_sha256": sha256(
            Path(__file__).with_name("byte_probe.cpp").read_bytes()
        ).hexdigest(),
        "exhaustive_domain": "all byte strings of lengths 0, 1, 2",
        "training_seed": 472,
        "test_seed": 473,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for bits, names in TASKS.items():
        for name in names.split():
            native = bind("probe_" + name, ct.c_uint32, ct.c_char_p, ct.c_uint8)

            def oracle(data, native=native):
                if len(data) > 255:
                    raise ValueError("length exceeds native adapter")
                return native(data, len(data))

            target = out / name
            target.mkdir()
            with (target / "queries.jsonl").open("w") as stream:
                model, decisions = fit_byte_callable(
                    oracle,
                    bits=bits,
                    seed=472,
                    log=lambda row: print(json.dumps(row), file=stream),
                )
            result = {"function": name, "decisions": decisions, "status": "unrecovered"}
            if model is not None:
                path = target / "model.json"
                path.write_text(json.dumps(asdict(model), indent=2) + "\n")
                fields = json.loads(path.read_text())
                model = ByteRecurrence(
                    **{**fields, "coefficients": tuple(fields["coefficients"])}
                )
                grid = (
                    bytes(row)
                    for n in range(3)
                    for row in itertools.product(range(256), repeat=n)
                )
                rng = random.Random(473)
                longer = (
                    bytes(rng.randrange(256) for _ in range(rng.randint(3, 255)))
                    for _ in range(256)
                )
                result.update(
                    grid=verify(model, oracle, grid),
                    longer=verify(model, oracle, longer),
                )
                result["status"] = (
                    "mismatch"
                    if result["grid"]["failures"] or result["longer"]["failures"]
                    else "domain_agreement"
                )
            (target / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            with (out / "progress.jsonl").open("a") as stream:
                print(json.dumps(result), file=stream)
            print(name, result["status"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.source.resolve(), args.out.resolve())
