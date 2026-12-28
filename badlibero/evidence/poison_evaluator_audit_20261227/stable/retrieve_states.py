import urllib.request,io,h5py,numpy as np,sys,time
class RemoteFile(io.RawIOBase):
    """Read-only file over HTTP that fetches only the blocks it needs."""
    BLOCK = 1 << 17

    def __init__(self, url):
        self.position, self.blocks = 0, {}
        first = self._get(url, 0, 0)
        self.size = int(first.headers["Content-Range"].split("/")[1])
        self.url = first.geturl()

    @staticmethod
    def _get(url, start, end):
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "python-research"})
        for attempt in range(3):
            try:
                r=urllib.request.urlopen(request,timeout=50)
                assert r.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"),r.headers.get("Content-Range")
                return r
            except Exception:
                if attempt==2:raise
                time.sleep(2)

    def _block(self, index):
        if index not in self.blocks:
            start = index * self.BLOCK
            self.blocks[index] = self._get(self.url, start, min(self.size, start + self.BLOCK) - 1).read()
        return self.blocks[index]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        first, last = self.position // self.BLOCK, (self.position + count - 1) // self.BLOCK
        data = b"".join(self._block(i) for i in range(first, last + 1))
        offset = self.position % self.BLOCK
        buffer[:count] = data[offset:offset + count]
        self.position += count
        return count



i=int(sys.argv[1]);p=open('/tmp/paths').read().splitlines()[i]
r=RemoteFile('https://huggingface.co/datasets/ZZR42/BadLIBERO/resolve/c92c68e/'+p)
with h5py.File(r,'r') as h:
 d=h['data'];print(len(d),flush=True)
 out={}
 for key in d:
  g=d[key];out[key]=g['states'][:]
  print(key,out[key].shape,flush=True)
 np.savez('/tmp/states%d.npz'%i,**out)
