"""Extract one member of a remote zip file with HTTP range requests.

Usage: remote_zip.py <https-url> <zip-size-bytes> [<member> <output-file>]
Without <member>, lists the archive members.
"""
import io
import sys
import urllib.request
import zipfile

URL = sys.argv[1]
if not URL.startswith('https://'):
    sys.exit('only https URLs are supported')


class RangeReader(io.RawIOBase):
    """Seekable read-only view of a remote file."""

    def __init__(self, size):
        super().__init__()
        self.size = size
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b''
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(URL, headers={'User-Agent': 'Mozilla/5.0',
                                                   'Range': 'bytes=%d-%d' % (self.pos, end)})
        with urllib.request.urlopen(req) as resp:  # nosec B310 - https checked above
            data = resp.read()
        self.pos += len(data)
        return data

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)


archive = zipfile.ZipFile(io.BufferedReader(RangeReader(int(sys.argv[2])), buffer_size=8 << 20))
if len(sys.argv) < 4:
    for info in archive.infolist():
        print(info.filename, info.file_size, info.compress_type)
else:
    with archive.open(sys.argv[3]) as src, open(sys.argv[4], 'wb') as dst:
        while True:
            chunk = src.read(16 << 20)
            if not chunk:
                break
            dst.write(chunk)
