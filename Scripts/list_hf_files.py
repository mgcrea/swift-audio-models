"""Prints, as Swift `ModelFile`s, every file FluidAudio would download from a Hugging Face
repository at a pinned commit for the compiled bundles named, with each file's size and SHA-256.

FluidAudio's repository download (`ModelHub.download`, `repoIncludeRule`, 0.18.4) takes every
file inside each required `.mlmodelc` folder and every `.json` and `.txt` file at the
repository's root; this does the same. LFS files are hashed by Hugging Face (`lfs.oid` is their
SHA-256); the small files Git keeps itself are downloaded and hashed here, so every file of
the list is checked the same way when it is installed.

Only https://huggingface.co is ever asked, the tree's next pages included: a `Link` header
pointing anywhere else stops the script. No token is sent.

Run from anywhere, with the Python the Mac ships:
  python3 -I Scripts/list_hf_files.py FluidInference/parakeet-tdt-0.6b-v3-coreml \\
    7dd20fe6b1797d35f5e3307e8b1732d9a178edfe \\
    Preprocessor.mlmodelc Decoder.mlmodelc JointDecisionv3.mlmodelc \\
    --group Encoder.mlmodelc --group EncoderInt4.mlmodelc

The first list (root metadata and the bundles given as plain arguments) prints as one array;
each `--group` bundle prints as an array of its own, so builds that share most of their files
(Parakeet v3's 8-bit and 4-bit encoders) can share the first.
"""

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request

HOST = "huggingface.co"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to huggingface.co or a host under .hf.co, over HTTPS."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urllib.parse.urlsplit(urllib.parse.urljoin(req.full_url, newurl))
        host = url.hostname or ""
        if url.scheme != "https" or not (host == HOST or host.endswith(".hf.co")):
            raise RuntimeError(f"refused redirect to {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(NoRedirect, urllib.request.ProxyHandler({}))


def get(url):
    split = urllib.parse.urlsplit(url)
    if split.scheme != "https" or split.hostname != HOST:
        raise RuntimeError(f"refused {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "list_hf_files"})
    return OPENER.open(request, timeout=60)


def list_tree(repo, commit):
    url = f"https://{HOST}/api/models/{repo}/tree/{commit}?recursive=1&expand=1"
    entries = []
    while url:
        with get(url) as response:
            entries += json.load(response)
            link = response.headers.get("Link") or ""
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else None
    return [e for e in entries if e["type"] == "file"]


def sha256_of(repo, commit, path):
    quoted = urllib.parse.quote(path)
    digest = hashlib.sha256()
    with get(f"https://{HOST}/{repo}/resolve/{commit}/{quoted}") as response:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def in_bundle(path, bundle):
    return path.startswith(bundle + "/")


def swift(name, files):
    total = sum(f["size"] for f in files)
    lines = [f"  /// {len(files)} files, {total:,} bytes.",
             f"  static let {name}: [ModelFile] = ["]
    for f in files:
        lines += [
            "    ModelFile(",
            f'      path: "{f["path"]}", bytes: {f["size"]:_},',
            f'      sha256: "{f["sha256"]}"),',
        ]
    lines.append("  ]")
    return "\n".join(lines)


def camel(bundle):
    stem = bundle.removesuffix(".mlmodelc")
    return stem[0].lower() + stem[1:] + "Files"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("commit")
    parser.add_argument("bundles", nargs="*", help="bundles every build shares")
    parser.add_argument("--group", action="append", default=[], help="a bundle listed apart")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        sys.exit("the commit must be 40 hex characters")

    files = list_tree(args.repo, args.commit)
    for f in files:
        lfs = f.get("lfs")
        f["sha256"] = lfs["oid"] if lfs else sha256_of(args.repo, args.commit, f["path"])
        if lfs and lfs["size"] != f["size"]:
            sys.exit(f"{f['path']}: tree size {f['size']} differs from LFS size {lfs['size']}")

    shared = [f for f in files
              if ("/" not in f["path"] and f["path"].endswith((".json", ".txt")))
              or any(in_bundle(f["path"], b) for b in args.bundles)]
    print(f"  // {args.repo} @ {args.commit},")
    print("  // listed by Scripts/list_hf_files.py.")
    print(swift("sharedFiles", sorted(shared, key=lambda f: f["path"])))
    for bundle in args.group:
        group = [f for f in files if in_bundle(f["path"], bundle)]
        if not group:
            sys.exit(f"nothing in {bundle}")
        print()
        print(swift(camel(bundle), sorted(group, key=lambda f: f["path"])))


if __name__ == "__main__":
    main()
