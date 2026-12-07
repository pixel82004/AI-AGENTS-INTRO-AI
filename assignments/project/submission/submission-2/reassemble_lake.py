"""Verify every ordered binary part, then atomically reassemble the complete ZIP."""
from pathlib import Path
import hashlib,json,os,sys,zipfile

def main():
    here=Path(__file__).resolve().parent
    manifest=json.loads((here/'LAKE-PARTS-MANIFEST.json').read_text(encoding='utf-8'))
    destination=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here/manifest['archive_name']
    if destination.exists():raise RuntimeError('Refusing to replace an existing archive')
    temporary=destination.with_name(destination.name+'.partial')
    whole=hashlib.sha256();count=0
    try:
        with temporary.open('xb') as output:
            for entry in manifest['parts']:
                path=here/entry['path'];part=hashlib.sha256();size=0
                with path.open('rb') as source:
                    for block in iter(lambda:source.read(1024*1024),b''):
                        part.update(block);whole.update(block);output.write(block);size+=len(block);count+=len(block)
                if size!=entry['bytes'] or part.hexdigest()!=entry['sha256']:raise RuntimeError('Part hash or size mismatch: '+entry['path'])
            output.flush();os.fsync(output.fileno())
        if count!=manifest['archive_bytes'] or whole.hexdigest()!=manifest['archive_sha256']:raise RuntimeError('Whole archive mismatch')
        with zipfile.ZipFile(temporary) as z:
            if len(z.namelist())!=manifest['archive_members'] or z.testzip() is not None:raise RuntimeError('Archive CRC/member-count mismatch')
        temporary.rename(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(json.dumps({'path':str(destination),'bytes':count,'sha256':whole.hexdigest(),'crc_verified':True,'members':manifest['archive_members']}))
if __name__=='__main__':main()
