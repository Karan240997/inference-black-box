"""Run the launch study from the profile directory beside ../gpu.cu and ../model.hpp."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def output(args, **kwargs):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          check=True, **kwargs).stdout


def variant_header(source):
    # Keep cuRAND, path evolution, payout and per-block reduction text from the working pricer.
    segment = source.split("__host__ __device__ void accumulate", 1)[1].split("struct DeviceBuffer", 1)[0]
    start = "__global__ void simulate("
    if segment.count(start) != 1:
        raise ValueError("cannot identify the pricer kernel; review source")
    return "__host__ __device__ void accumulate" + segment.replace(
        start, "template<unsigned threads_per_block>\n" + start)


def calc_occupancy(device, config):
    # Work with the calculator bundled with Nsight Compute, without a restricted perf counter session.
    calc = ncu.OccupancyCalculator(device["cc_major"], device["cc_minor"])
    params = ncu.OccupancyParameters()
    params.threads_per_block = config["threads"]
    params.registers_per_thread = config["registers_per_thread"]
    params.shared_mem_per_block = config["static_shared_bytes"]
    params.shared_mem_size = device["max_shared_per_sm"]
    params.num_block_barriers = 1
    usage = calc.get_resource_utilization(params)
    return {"allocated_blocks":int(usage["allocated_blocks"]),
            "sm_occupancy":float(calc.get_sm_occupancy(params)),
            "limiters":[getattr(x, "name", str(x)) for x in calc.get_occupancy_limiters(params)]}


def find_offline_calculator():
    ncu_path = shutil.which("ncu")
    if not ncu_path:
        return False
    root_candidates = [Path(ncu_path).resolve().parent, Path("/opt/nvidia/nsight-compute"),
                       Path("/opt/nvidia"), Path("/usr/local/cuda")]
    paths = []
    for base in root_candidates:
        if base.exists():
            for pattern in ("extras/python", "*/extras/python", "nsight-compute-*/extras/python", "nsight-compute/*/extras/python"):
                paths.extend(base.glob(pattern))
    sys.path[:0] = [str(p) for p in paths if p.is_dir()]
    global ncu
    try:
        import ncu_occupancy as ncu
        return True
    except (ImportError, OSError):
        return False


def main():
    base = HERE.parent
    source = (base / "gpu.cu").read_bytes()
    result = {"pricer_source_sha256": hashlib.sha256(source).hexdigest(),
              "source_file_sha256": {f: hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                                     for f in ("launch_probe.cu","run_profile.py")}}
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        work = Path(temp)
        (work/"kernel_variants.cuh").write_text(variant_header(source.decode()))
        cap = output(["nvidia-smi","--query-gpu=compute_cap","--format=csv,noheader"]).splitlines()[0].strip()
        if not re.fullmatch(r"[0-9]{1,2}\.[0-9]",cap):
            raise ValueError("unexpected hardware compute capability")
        build = ["nvcc","-std=c++17","-O3","-arch=sm_"+cap.replace(".",""),"-Xptxas=-v",
                 "-I"+str(work),str(HERE/"launch_probe.cu"),"-o",str(work/"probe")]
        result["nvcc"] = output(["nvcc","--version"]).splitlines()[-2:]
        result["ptxas_output"] = [re.sub(r"Compile time = .*","",s).strip() for s in output(build).splitlines()
                                  if "Compile time =" not in s]
        rows=[json.loads(l) for l in output([str(work/"probe")]).splitlines() if l.strip()]
        device=next(r for r in rows if r["type"]=="device")
        configs=[r for r in rows if r["type"]=="config"]
        result["observations"]=rows
        if find_offline_calculator():
            try:
                for c in configs:
                    c["nsight_compute_calculator"] = calc_occupancy(device,c)
            except (AttributeError,ValueError,TypeError,RuntimeError,KeyError) as e:
                result["ncu_calculator_error"]=str(e)
        if shutil.which("ncu"):
            result["ncu_version"]=output(["ncu","--version"]).splitlines()[-1]
            # Filter out process IDs, file-system locations, and address information from the log.
            p=subprocess.run(["ncu","--metrics","launch__block_size,launch__registers_per_thread,"
                       "launch__shared_mem_per_block_static","--csv","--page","raw",
                       "--launch-count","1",str(work/"probe"),"--single"],cwd=work,text=True,
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            result["ncu_launch_only_status"]=p.returncode
            if "ERR_NVGPUCTRPERM" in p.stdout:
                result["ncu_launch_only_outcome"]="ERR_NVGPUCTRPERM"
            elif p.returncode==0:
                import csv,io
                for records in (list(csv.reader(io.StringIO(p.stdout))),):
                    header = next((r for r in records if "launch__block_size" in r),None)
                    if header:
                        names=[s for s in header if s.startswith("launch__")]
                        result["ncu_launch_metrics"]=[{s:r[header.index(s)] for s in names}
                                                       for r in records if len(r)==len(header) and r!=header]
            else:
                result["ncu_launch_only_outcome"]="no successful launch-only collection"
            if p.returncode and "ERR_NVGPUCTRPERM" not in p.stdout:
                print("NCU launch-only diagnostic:",p.stdout[-1000:])
    out=HERE/"launch-results.json"
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Stored",out)
    for c in configs: print(c)
    print("NCU launch-only:",result.get("ncu_launch_only_outcome",result.get("ncu_launch_metrics","not available")))


if __name__=="__main__":
    main()
