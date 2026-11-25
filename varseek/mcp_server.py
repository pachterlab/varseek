"""Model Context Protocol (MCP) server for varseek.

Exposes varseek as tools that an MCP client (e.g., Claude Desktop, Claude Code, or any other
MCP-compatible agent) can call to build or download variant references, genotype local FASTQ
files, and screen public Sequence Read Archive (SRA) runs against a variant catalog such as COSMIC.

Long-running work (genotyping, SRA screens) runs as background jobs: a tool call returns a job ID
immediately, and `job_status` reports progress and the path of the results table when finished.

Usage:
    varseek-mcp                     # stdio transport (default; what most MCP clients expect)
    varseek-mcp --transport streamable-http

Example client configuration (Claude Desktop / Claude Code):
    {"mcpServers": {"varseek": {"command": "varseek-mcp"}}}

Requires the optional dependency `mcp` (pip install "varseek[mcp]"). SRA screening additionally
requires the SRA Toolkit (`prefetch`, `fasterq-dump`) on PATH.
"""

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
import uuid

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

INSTRUCTIONS = """varseek genotypes sequencing reads against a catalog of known variants (e.g., COSMIC)
by pseudoaligning reads to variant-containing reference sequences (VCRSs). Typical workflow:
1) obtain a reference with `list_downloadable_references` + `download_reference` (or `build_reference`);
2) genotype with `genotype_fastqs` (local files) or `screen_sra` (public SRA run accessions);
3) poll `job_status` until the job is finished; 4) inspect calls with `query_variants`.
A variant is reported in a sample when at least `min_fragments` distinct fragments support it.
Calls from RNA are not somatic by default: germline variants and RNA editing must be filtered
(e.g., with population allele frequencies) before interpreting a call as a somatic mutation."""

mcp = _Server(name="varseek", instructions=INSTRUCTIONS)

_JOBS = {}
_LOCK = threading.Lock()


# ----------------------------------------------------------------------------- helpers
def _run(cmd, log):
    with open(log, "a") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode


def _set(job_id, **kw):
    with _LOCK:
        _JOBS[job_id].update(kw)
        out = _JOBS[job_id].get("out")
        if out:
            with open(os.path.join(out, "job.json"), "w") as fh:
                json.dump(_JOBS[job_id], fh, indent=2)


def _new_job(kind, out, **params):
    os.makedirs(out, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    with _LOCK:
        _JOBS[job_id] = {"job_id": job_id, "kind": kind, "out": os.path.abspath(out), "state": "queued",
                         "started": time.time(), "params": params, "log": os.path.join(os.path.abspath(out), "job.log")}
    return job_id


def _resolve_reference(reference_dir=None, index=None, t2g=None):
    if reference_dir:
        files = os.listdir(reference_dir)
        idx = [f for f in files if f.endswith(".idx")]
        t2 = [f for f in files if "t2g" in f and f.endswith(".txt")]
        if not idx or not t2:
            raise ValueError(f"No .idx and t2g .txt file found in {reference_dir}")
        index = index or os.path.join(reference_dir, idx[0])
        t2g = t2g or os.path.join(reference_dir, t2[0])
    if not (index and t2g):
        raise ValueError("Provide reference_dir, or both index and t2g")
    return index, t2g


def bus_to_variant_table(kb_dir, sample_names, out_path):
    """Per-sample, per-VCRS counts from a multiplexed kb run (one synthetic barcode per FASTQ).

    FASTQs were passed in mate order (sample j -> files 2j, 2j+1). Reads are taken from the raw BUS
    file, so kb's barcode whitelisting/correction (not meaningful for synthetic per-file barcodes) is
    bypassed. Counts are kept per mate; `min_fragments` = max(r1, r2) is a lower bound on the number
    of distinct fragments supporting the variant (a fragment contributes at most one read per mate).
    """
    import numpy as np
    import pandas as pd

    enc_map = {"A": 0, "C": 1, "G": 2, "T": 3}

    def enc(s):
        v = 0
        for ch in s:
            v = (v << 2) | enc_map[ch]
        return v

    with open(os.path.join(kb_dir, "output.bus"), "rb") as f:
        assert f.read(4) == b"BUS\x00", "not a BUS file"
        _, _, _, tlen = np.frombuffer(f.read(16), dtype="<u4")
        f.read(int(tlen))
        rec = np.fromfile(f, dtype=np.dtype([("bc", "<u8"), ("umi", "<u8"), ("ec", "<i4"), ("count", "<u4"), ("flags", "<u4"), ("pad", "<u4")]))
    bcs = [l.strip() for l in open(os.path.join(kb_dir, "matrix.sample.barcodes")) if l.strip()]
    if len(bcs) != 2 * len(sample_names):
        raise ValueError(f"{len(bcs)} barcodes for {len(sample_names)} paired samples")
    bc2file = pd.Series(np.arange(len(bcs)), index=[enc(b) for b in bcs])
    df = pd.DataFrame({"bc": rec["bc"], "ec": rec["ec"], "count": rec["count"].astype(np.int64)})
    df = df.groupby(["bc", "ec"], sort=False)["count"].sum().reset_index()
    df["file"] = bc2file.reindex(df.bc.values).values.astype(int)
    df["sample"], df["mate"] = df.file // 2, df.file % 2
    ec = pd.read_csv(os.path.join(kb_dir, "matrix.ec"), sep="\t", header=None, names=["ec", "t"], dtype={"t": str})
    ec = ec[ec.ec.isin(df.ec.unique())]
    ec["t"] = ec.t.str.split(",")
    ec = ec.explode("t")
    ec["t"] = ec.t.astype(np.int64)
    names = pd.read_csv(os.path.join(kb_dir, "transcripts.txt"), header=None)[0].values
    m = df.merge(ec, on="ec").groupby(["sample", "t", "mate"], sort=False)["count"].sum().unstack("mate", fill_value=0).reset_index()
    for k in (0, 1):
        if k not in m.columns:
            m[k] = 0
    res = pd.DataFrame({"sample": np.array(sample_names)[m["sample"].values], "variant": names[m.t.values],
                        "r1": m[0].astype(np.int32).values, "r2": m[1].astype(np.int32).values})
    res["reads"] = res.r1 + res.r2
    res["min_fragments"] = np.maximum(res.r1, res.r2)
    res.to_parquet(out_path)
    return res


def _genotype_pairs(job_id, pairs, sample_names, index, t2g, k, threads, out):
    """Run vk count on mate-ordered FASTQ pairs (multiplexed) and write variants.parquet."""
    import varseek  # noqa: F401  (fail early if not importable)

    log = _JOBS[job_id]["log"]
    files = [f for p in pairs for f in p]
    _set(job_id, state="genotyping", n_samples=len(sample_names))
    t0 = time.time()
    rc = _run(["vk", "count", "-i", index, "-g", t2g, "-x", "SMARTSEQ2", "-k", str(k), "-t", str(threads),
               "--disable_clean", "-o", os.path.join(out, "vkout")] + files, log)
    if rc != 0:
        raise RuntimeError(f"vk count failed (exit {rc}); see {log}")
    _set(job_id, genotyping_seconds=round(time.time() - t0))
    table = os.path.join(out, "variants.parquet")
    res = bus_to_variant_table(os.path.join(out, "vkout", "kb_count_out_vcrs"), sample_names, table)
    return table, res


def _job_wrapper(job_id, fn, *args):
    try:
        fn(job_id, *args)
    except Exception as e:  # report failures through job_status
        _set(job_id, state="failed", error=f"{type(e).__name__}: {e}", finished=time.time())


# ----------------------------------------------------------------------------- tools
@mcp.tool()
def list_downloadable_references() -> str:
    """List prebuilt varseek references (e.g., COSMIC Cancer Mutation Census) and the arguments
    needed to download each with `download_reference`."""
    p = subprocess.run(["vk", "ref", "--list_downloadable_references", "-v", "x", "-s", "x"], capture_output=True, text=True)
    lines = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith(("Description", "Download command"))]
    return "\n".join(lines) or (p.stdout + p.stderr)[-4000:]


@mcp.tool()
def download_reference(variants: str, sequences: str, out: str) -> dict:
    """Download a prebuilt varseek reference (index + t2g + VCRS fasta) into `out`.

    Args:
        variants: database name as listed by list_downloadable_references (e.g., "cosmic_cmc").
        sequences: sequence source as listed (e.g., "cdna" or "genome").
        out: output directory.
    """
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "download.log")
    rc = _run(["vk", "ref", "-v", variants, "-s", sequences, "-d", "-o", out], log)
    return {"exit_code": rc, "out": os.path.abspath(out), "files": sorted(os.listdir(out)), "log": log}


@mcp.tool()
def build_reference(variants: str, sequences: str, out: str, k: int = 51, w: int = 47, threads: int = 8) -> str:
    """Build a custom varseek reference from a variant table (CSV/TSV with HGVS-style variants) and
    a matching FASTA (genome, cDNA or CDS). Runs in the background; returns a job ID for job_status.

    Args:
        variants: path to the variant CSV/TSV (or a supported database name, e.g., "cosmic_cmc").
        sequences: path to the matching reference FASTA (or "genome"/"cdna" for supported databases).
        out: output directory for the index, t2g and VCRS fasta.
        k: k-mer length (odd, <= 63). w: flank length on each side of the variant (w < k).
    """
    job_id = _new_job("build_reference", out, variants=variants, sequences=sequences, k=k, w=w)

    def work(job_id):
        _set(job_id, state="building")
        rc = _run(["vk", "ref", "-v", variants, "-s", sequences, "-o", out, "-k", str(k), "-w", str(w), "-t", str(threads)], _JOBS[job_id]["log"])
        _set(job_id, state="finished" if rc == 0 else "failed", exit_code=rc, finished=time.time(), reference_dir=os.path.abspath(out))

    threading.Thread(target=_job_wrapper, args=(job_id, work), daemon=True).start()
    return job_id


@mcp.tool()
def genotype_fastqs(fastq_pairs: list[list[str]], out: str, reference_dir: str | None = None, index: str | None = None,
                    t2g: str | None = None, sample_names: list[str] | None = None, k: int = 51, threads: int = 16) -> str:
    """Genotype local paired-end bulk or plate-based single-cell (e.g., Smart-seq2) FASTQs against a
    varseek reference. Each pair [R1, R2] is one sample or cell. Runs in the background; returns a
    job ID. The finished job's `results` is a table with one row per (sample, variant) with reads
    and `min_fragments` (lower bound on distinct supporting fragments).

    For droplet single-cell data (e.g., 10x Chromium), run `vk count -x 10xv3 ...` directly; cell
    barcodes are then read from the FASTQs rather than assigned per file.
    """
    index, t2g = _resolve_reference(reference_dir, index, t2g)
    names = sample_names or [os.path.basename(p[0]).split("_")[0] for p in fastq_pairs]
    job_id = _new_job("genotype_fastqs", out, n_samples=len(fastq_pairs), index=index)

    def work(job_id):
        table, res = _genotype_pairs(job_id, fastq_pairs, names, index, t2g, k, threads, os.path.abspath(out))
        _set(job_id, state="finished", finished=time.time(), results=table, n_calls_min2=int((res.min_fragments >= 2).sum()))

    threading.Thread(target=_job_wrapper, args=(job_id, work), daemon=True).start()
    return job_id


@mcp.tool()
def screen_sra(accessions: list[str], out: str, reference_dir: str | None = None, index: str | None = None, t2g: str | None = None,
               k: int = 51, threads: int = 32, download_streams: int = 8, keep_fastqs: bool = False) -> str:
    """Screen public SRA runs (paired-end bulk RNA-seq/DNA-seq or plate-based single-cell runs, one
    cell per run) against a variant catalog. Downloads each run with the SRA Toolkit, converts it to
    FASTQ, genotypes all runs in one multiplexed varseek pass, writes a per-run variant table, and
    deletes the FASTQs unless keep_fastqs is True. Runs in the background; returns a job ID.

    Controlled-access data (e.g., dbGaP) require the user's own authorization and are not handled here.
    """
    index, t2g = _resolve_reference(reference_dir, index, t2g)
    for tool in ("prefetch", "fasterq-dump"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} not found on PATH; install the SRA Toolkit")
    job_id = _new_job("screen_sra", out, accessions=accessions, index=index)

    def work(job_id):
        o = os.path.abspath(out)
        sra, fq, tmp = (os.path.join(o, d) for d in ("sra", "fastq", "tmp"))
        for d in (sra, fq, tmp):
            os.makedirs(d, exist_ok=True)
        log = _JOBS[job_id]["log"]
        t0 = time.time()
        _set(job_id, state="downloading")
        from concurrent.futures import ThreadPoolExecutor

        def fetch(acc):
            for _ in range(3):
                if _run(["prefetch", "-q", acc, "-O", sra], log) == 0:
                    break
                time.sleep(5)
            rc = _run(["fasterq-dump", "-q", "-e", "2", "-O", fq, "-t", tmp, os.path.join(sra, acc, acc + ".sra")], log)
            shutil.rmtree(os.path.join(sra, acc), ignore_errors=True)
            return acc, rc

        with ThreadPoolExecutor(download_streams) as ex:
            done = list(ex.map(fetch, accessions))
        ok = [a for a, rc in done if rc == 0 and os.path.exists(os.path.join(fq, a + "_2.fastq"))]
        _set(job_id, download_seconds=round(time.time() - t0), n_runs_ok=len(ok), runs_failed=[a for a, _ in done if a not in ok])
        if not ok:
            raise RuntimeError("no runs downloaded as paired-end FASTQ")
        pairs = [[os.path.join(fq, a + "_1.fastq"), os.path.join(fq, a + "_2.fastq")] for a in ok]
        table, res = _genotype_pairs(job_id, pairs, ok, index, t2g, k, threads, o)
        if not keep_fastqs:
            shutil.rmtree(fq, ignore_errors=True)
            for f in ("output.bus", "output.unfiltered.bus"):
                p = os.path.join(o, "vkout", "kb_count_out_vcrs", f)
                if os.path.exists(p):
                    os.remove(p)
        _set(job_id, state="finished", finished=time.time(), total_seconds=round(time.time() - t0), results=table,
             n_calls_min2=int((res.min_fragments >= 2).sum()))

    threading.Thread(target=_job_wrapper, args=(job_id, work), daemon=True).start()
    return job_id


@mcp.tool()
def job_status(job_id: str | None = None, out: str | None = None, log_lines: int = 15) -> dict:
    """Report the state of a background job (queued, downloading, genotyping, finished, failed),
    its timings, and the path of its results table. Pass the job ID, or the job's output directory
    to recover a job started in an earlier session."""
    if job_id in _JOBS:
        info = dict(_JOBS[job_id])
    elif out and os.path.exists(os.path.join(out, "job.json")):
        info = json.load(open(os.path.join(out, "job.json")))
    else:
        return {"error": f"unknown job {job_id}"}
    if os.path.exists(info.get("log", "")):
        info["log_tail"] = open(info["log"]).read().splitlines()[-log_lines:]
    info["elapsed_seconds"] = round(info.get("finished", time.time()) - info["started"])
    return info


@mcp.tool()
def query_variants(results: str, min_fragments: int = 2, variant: str | None = None, sample: str | None = None,
                   annotation: str | None = None, gene: str | None = None, limit: int = 50) -> dict:
    """Query a results table produced by genotype_fastqs or screen_sra.

    Args:
        results: path to variants.parquet.
        min_fragments: minimum distinct supporting fragments for a call.
        variant: substring filter on the variant (VCRS) name, e.g., "7:g.55191822T>G".
        sample: restrict to one sample/run accession.
        annotation: optional CSV/TSV/parquet with a 'variant' column and annotation columns
            (e.g., gene, protein change, population allele frequency) merged onto the calls.
        gene: filter on a 'gene' column from the annotation.
        limit: maximum rows returned.
    Returns per-variant summaries (number of samples called, total fragments) and the top rows.
    """
    import pandas as pd

    df = pd.read_parquet(results)
    df = df[df.min_fragments >= min_fragments]
    if variant:
        df = df[df.variant.str.contains(variant, regex=False)]
    if sample:
        df = df[df["sample"] == sample]
    if annotation:
        reader = pd.read_parquet if annotation.endswith(".parquet") else (lambda p: pd.read_csv(p, sep=None, engine="python"))
        df = df.merge(reader(annotation), on="variant", how="left")
        if gene and "gene" in df.columns:
            df = df[df.gene == gene]
    summary = (df.groupby("variant").agg(samples=("sample", "nunique"), fragments=("min_fragments", "sum"))
                 .sort_values("samples", ascending=False).head(limit).reset_index())
    return {"n_calls": int(len(df)), "n_samples_with_calls": int(df["sample"].nunique()),
            "top_variants": summary.to_dict("records"), "rows": df.head(limit).to_dict("records")}


def main():
    ap = argparse.ArgumentParser(description="varseek MCP server")
    ap.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    a = ap.parse_args()
    mcp.run(transport=a.transport)


if __name__ == "__main__":
    main()
