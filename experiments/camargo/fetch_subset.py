import argparse
import io
import os
import sys
import urllib.error
import urllib.request
import zipfile

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "*/*",
}

ZIPS = {
    "AB06": "https://data.mendeley.com/public-files/datasets/fcgm3chfff/files/38140606-9761-4eb1-b77c-a9673128bc92/file_downloaded",
    "AB07": "https://data.mendeley.com/public-files/datasets/fcgm3chfff/files/53cfb91a-a6ec-4bf6-8845-542b378dfbdd/file_downloaded",
    "AB08": "https://data.mendeley.com/public-files/datasets/fcgm3chfff/files/87ae2bef-a990-4bf2-9e2a-e1d88a9e57af/file_downloaded",
    "AB09": "https://data.mendeley.com/public-files/datasets/fcgm3chfff/files/05adb3d8-60e1-4464-8280-f1ee3c6e48e4/file_downloaded",
    "AB10": "https://data.mendeley.com/public-files/datasets/fcgm3chfff/files/cad3eff4-8c53-4b4f-b501-8cb7f5016565/file_downloaded",
    "AB11": "https://data.mendeley.com/public-files/datasets/fcgm3chfff/files/f3d515b2-9588-4ef3-9dbf-42c87c417d1f/file_downloaded",
    "AB12": "https://data.mendeley.com/public-files/datasets/fcgm3chfff/files/900890d9-d86c-434f-be9b-b46772717117/file_downloaded",
    "AB13": "https://data.mendeley.com/public-files/datasets/fcgm3chfff/files/27416f15-46e8-488c-9506-e79eda54a498/file_downloaded",
    "AB14": "https://data.mendeley.com/public-files/datasets/fcgm3chfff/files/15ae5d50-223b-4e2b-a841-a0e3e515caaa/file_downloaded",
    # Part 2/3 (doi 10.17632/k9kvm5tn3f.1) and Part 3/3 (doi 10.17632/jj3r5f9pnf.1); ids from the Mendeley public API
    "AB15": "https://data.mendeley.com/public-files/datasets/k9kvm5tn3f/files/789b7453-81fe-4d1b-87c1-df727ac4853a/file_downloaded",
    "AB16": "https://data.mendeley.com/public-files/datasets/k9kvm5tn3f/files/b554466b-48da-49e1-a94d-ded704817aab/file_downloaded",
    "AB17": "https://data.mendeley.com/public-files/datasets/k9kvm5tn3f/files/f31474c4-a718-4354-be12-3dcca6246ae6/file_downloaded",
    "AB18": "https://data.mendeley.com/public-files/datasets/k9kvm5tn3f/files/5e779990-e1e4-406d-97b5-b05ccb488494/file_downloaded",
    "AB19": "https://data.mendeley.com/public-files/datasets/k9kvm5tn3f/files/647b775c-23a2-4031-b890-b0cfe39875a1/file_downloaded",
    "AB20": "https://data.mendeley.com/public-files/datasets/k9kvm5tn3f/files/b4f97255-0721-4342-af38-3f390eac9a2e/file_downloaded",
    "AB21": "https://data.mendeley.com/public-files/datasets/k9kvm5tn3f/files/202ed926-688b-49e4-b6f1-36fe29c2b020/file_downloaded",
    "AB23": "https://data.mendeley.com/public-files/datasets/k9kvm5tn3f/files/422c1fc9-cda8-4a25-9654-4cc87c0de6ab/file_downloaded",
    "AB24": "https://data.mendeley.com/public-files/datasets/k9kvm5tn3f/files/be42627c-0c76-4562-8f2c-f70d2309820d/file_downloaded",
    "AB25": "https://data.mendeley.com/public-files/datasets/k9kvm5tn3f/files/5ed70f75-9d81-41ac-8e21-a58f93f2544e/file_downloaded",
    "AB27": "https://data.mendeley.com/public-files/datasets/jj3r5f9pnf/files/3f30407d-1690-4e7a-9b25-1ad58f9a2e21/file_downloaded",
    "AB28": "https://data.mendeley.com/public-files/datasets/jj3r5f9pnf/files/b2edc2c4-c6d7-42c8-afa2-980011d18622/file_downloaded",
    "AB30": "https://data.mendeley.com/public-files/datasets/jj3r5f9pnf/files/6a2213ca-f758-4f06-af45-ad97719df8d4/file_downloaded",
}
SENSORS = ("conditions", "ik", "imu", "gcLeft", "gcRight")
BLOCK = 1 << 20


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", **HEADERS})
        try:
            r = urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code} from {e.url}: {e.read(300)!r}") from None
        with r:
            self.url = r.geturl()
            cr = r.headers.get("Content-Range")
            print(f"  resolved to {self.url.split('?')[0]} status={r.status}", flush=True)
            if r.status != 206 or not cr:
                raise RuntimeError("server does not support range requests; aborting before any full download")
            self.size = int(cr.split("/")[-1])
        self.pos = 0
        self.cache = {}
        self.bytes_fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = off
        elif whence == io.SEEK_CUR:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            a = i * BLOCK
            b = min(a + BLOCK, self.size) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}", **HEADERS})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != b - a + 1:
                raise RuntimeError("short range read")
            self.bytes_fetched += len(data)
            self.cache[i] = data
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        out = bytearray()
        end = self.pos + n
        while self.pos < end:
            i, o = divmod(self.pos, BLOCK)
            blk = self._block(i)
            take = min(len(blk) - o, end - self.pos)
            out += blk[o:o + take]
            self.pos += take
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def wanted(name):
    parts = name.split("/")
    return not name.endswith("/") and any(p in SENSORS for p in parts[:-1])


def run(subjects, out_dir, execute, urls=None):
    urls = urls or ZIPS
    grand = 0
    for s in subjects:
        rf = RangeFile(urls[s])
        zf = zipfile.ZipFile(io.BufferedReader(rf, BLOCK))
        sel = [i for i in zf.infolist() if wanted(i.filename)]
        total = sum(i.compress_size for i in sel)
        grand += total
        print(f"{s}: {len(sel)} files, {total / 1e6:.1f} MB compressed (zip is {rf.size / 1e6:.0f} MB)", flush=True)
        if not execute:
            continue
        for i in sel:
            dest = os.path.join(out_dir, i.filename)
            if os.path.exists(dest) and os.path.getsize(dest) == i.file_size:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with zf.open(i) as src, open(dest, "wb") as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
        print(f"  {s}: wrote files; {rf.bytes_fetched / 1e6:.1f} MB fetched", flush=True)
    print(f"total selected (compressed): {grand / 1e6:.1f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", nargs="+", default=["AB06", "AB07", "AB08", "AB09", "AB10"])
    p.add_argument("--out_dir", default=os.path.join(os.path.expanduser("~"), "Downloads", "camargo"))
    p.add_argument("--execute", action="store_true", help="without this flag only the sizes are printed")
    a = p.parse_args()
    run(a.subjects, a.out_dir, a.execute)
